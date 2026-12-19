"""Offline compiler merging COMBS and PL catalogs into one `vdm-unified-catalog-v1` index."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
import struct
from tempfile import TemporaryDirectory
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import zlib

import numpy as np
from Bio.SeqUtils import seq1

from . import file_sha256 as _sha256_file
from .unified_catalog import (
    CELL,
    CHANNEL_CODES,
    SOURCE_CHANNEL_COMBS,
    SOURCE_CHANNEL_PL_EXACT,
    SOURCE_CHANNEL_PL_TYPED,
    UNIFIED_CATALOG_FORMAT,
    UNIFIED_CATALOG_FORMAT_V2,
    cell_code,
    ideal_ala_to_canonical_transform,
    schema_key,
)

CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAINCHAIN = {"N", "CA", "C", "O", "OXT"}
CHUNK_ROWS = 65536
OBS_CHUNK_ROWS = 131072
COMBS_MOTIF_CHUNK = 16384
_NPY_HEADER_LEN = 128
_IO_BUFFER_BYTES = 4 << 20
_BINARY_COLUMNS = frozenset(("obs_id_bytes", "obs_contact_bytes"))
_HEX_LUT = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)


def _bytes_to_hex_ascii(raw_bytes_2d: np.ndarray) -> np.ndarray:
    """Convert contiguous (N, K) uint8 bytes to (N, 2*K) uint8 lowercase ASCII hex."""
    n, k = raw_bytes_2d.shape
    out = np.empty((n, k, 2), dtype=np.uint8)
    out[:, :, 0] = _HEX_LUT[raw_bytes_2d >> 4]
    out[:, :, 1] = _HEX_LUT[raw_bytes_2d & 0x0F]
    return out.reshape(n, 2 * k)


def _move_file(src: Path, dst: Path) -> None:
    try:
        src.rename(dst)
    except OSError:
        shutil.move(str(src), str(dst))


def _valid_presorted_cells(cells: np.ndarray, count: int) -> bool:
    raw = np.asarray(cells)
    if raw.dtype.kind not in ("i", "u"):
        return False
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) == 0:
        return False
    if raw.dtype.kind == "u" and np.any(raw > np.iinfo(np.int64).max):
        return False
    c = np.ascontiguousarray(raw, dtype=np.int64)
    if np.any(c[:, 0] < 0):
        return False
    if int(c[0, 1]) != 0 or int(c[-1, 2]) != count:
        return False
    if np.any(c[:, 1] >= c[:, 2]):
        return False
    if len(c) > 1:
        if np.any(c[1:, 0] <= c[:-1, 0]) or np.any(c[1:, 1] != c[:-1, 2]):
            return False
    return True


def _is_lossless_float_cast(src_dtype: np.dtype, dst_dtype: np.dtype) -> bool:
    src = np.dtype(src_dtype)
    dst = np.dtype(dst_dtype)
    return src.kind == "f" and dst.kind == "f" and src.itemsize <= dst.itemsize


def _validate_dict_codes(raw: np.ndarray, dict_len: int, col_name: str, cg_name: str) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"COMBS dictionary column {col_name} in {cg_name} must be integer dtype, got {arr.dtype}")
    if arr.dtype.kind == "u":
        if np.any(arr >= dict_len):
            raise ValueError(f"COMBS dictionary code out of range for {col_name} in {cg_name} (size={dict_len})")
        return np.asarray(arr, dtype=np.int64)
    codes = np.asarray(arr, dtype=np.int64)
    if np.any((codes < 0) | (codes >= dict_len)):
        raise ValueError(f"COMBS dictionary code out of range for {col_name} in {cg_name} (size={dict_len})")
    return codes


class _UnifiedBuilder:
    """Stream observation columns and descriptor entries directly into `.npy`/`.bin` files."""

    def __init__(
        self,
        directory: Path,
        *,
        descriptor_dtype: str = "float64",
        sidechain_dtype: str = "float64",
        omit_empty_pdb_id: bool = False,
    ):
        if descriptor_dtype not in ("float32", "float64"):
            raise ValueError("descriptor_dtype must be float32 or float64")
        if sidechain_dtype not in ("float32", "float64"):
            raise ValueError("sidechain_dtype must be float32 or float64")
        self.directory = directory
        self.descriptor_dtype = np.dtype(descriptor_dtype)
        self.sidechain_dtype = np.dtype(sidechain_dtype)
        self.omit_empty_pdb_id = bool(omit_empty_pdb_id)
        self._has_nonempty_pdb_id = False
        self.layouts: Dict[Tuple[str, Tuple[str, ...]], int] = {}
        self.layout_list: List[List[Any]] = []
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.finalized_entries: Dict[str, Dict[str, Any]] = {}
        self.row_cursor = 0
        self.xyz_cursor = 0
        self.cell_cursor = 0
        self.counts_by_channel = dict.fromkeys(CHANNEL_CODES, 0)
        self.n_obs = 0
        self.columns: Dict[str, Any] = {}
        self.buffered_bytes = 0
        self.types: Dict[str, Optional[np.dtype]] = {}
        self.var_lengths = {"obs_sc": 0, "obs_id": 0, "obs_contact": 0}
        for name in ("obs_sc_offsets", "obs_id_offsets", "obs_contact_offsets"):
            self._append(name, np.zeros(1, dtype=np.int64))
        self.descriptors = None

    def close(self):
        if self.descriptors is not None:
            self.descriptors.close()
            self.descriptors = None
        for stream in self.columns.values():
            stream.close()

    def _append(self, name, values):
        if name not in self.columns:
            dtype = None if name in _BINARY_COLUMNS else (values.dtype if isinstance(values, np.ndarray) else None)
            mode = "w+b" if dtype is not None else "wb"
            stream = (self.directory / name).open(mode, buffering=_IO_BUFFER_BYTES)
            self.types[name] = dtype
            self.columns[name] = stream
            if dtype is not None:
                stream.write(b"\x00" * _NPY_HEADER_LEN)
        self.columns[name].write(values)

    def _variable(self, prefix, data):
        name = prefix + ("_xyz" if prefix == "obs_sc" else "_bytes")
        self._append(name, data)
        delta = int(data.size) if prefix == "obs_sc" else len(data)
        self.var_lengths[prefix] += delta
        self._append(prefix + "_offsets", struct.pack("=q", self.var_lengths[prefix]))

    def _layout_id(self, aa: str, names: Sequence[str]) -> int:
        ordered = tuple(sorted(str(n) for n in names))
        key = (aa, ordered)
        if key not in self.layouts:
            self.layouts[key] = len(self.layout_list)
            self.layout_list.append([aa, list(ordered)])
        return self.layouts[key]

    def add_observation(
        self,
        *,
        channel: str,
        aa: str,
        sidechain_names: Sequence[str],
        local_sc_xyz: np.ndarray,
        c_score: float,
        support_count: int,
        phi: float,
        psi: float,
        dssp: str,
        hbond: bool,
        observation_id: str,
        pdb_id: str,
        contact_annotation: Optional[Mapping[str, Any]] = None,
    ) -> int:
        raw_names = [str(n) for n in sidechain_names]
        order = np.argsort(raw_names, kind="stable")
        ordered_names = [raw_names[i] for i in order]
        layout_id = self._layout_id(aa, ordered_names)
        sc_f64 = np.asarray(local_sc_xyz, dtype=np.float64).reshape(len(raw_names), 3)[order]
        if not np.isfinite(sc_f64).all():
            raise ValueError("non-finite sidechain coordinates")
        sc = np.ascontiguousarray(sc_f64, dtype=self.sidechain_dtype)
        if not np.isfinite(sc).all():
            raise ValueError("non-finite sidechain coordinates after dtype cast")
        if pdb_id:
            self._has_nonempty_pdb_id = True
        self._variable("obs_sc", sc.reshape(-1))
        self._variable("obs_id", str(observation_id).encode("utf-8"))
        self._variable("obs_contact", json.dumps(
            contact_annotation, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode("utf-8") if contact_annotation else b"")
        for name, value, dtype in (
            ("channel", CHANNEL_CODES[channel], "u1"), ("layout", layout_id, "u4"),
            ("aa", aa, "U1"), ("c_score", c_score, "f8"), ("support_count", support_count, "i4"),
            ("phi", phi, "f8"), ("psi", psi, "f8"), ("dssp", dssp or "", "U1"),
            ("hbond", hbond, "?"), ("pdb_id", pdb_id or "", "U12"),
        ):
            self._append("obs_" + name, np.asarray(value, dtype=dtype))
        self.n_obs += 1
        return self.n_obs - 1

    def add_observations_batch(
        self,
        *,
        channel: np.ndarray,
        layout: np.ndarray,
        aa: np.ndarray,
        sc_xyz: np.ndarray,
        sc_lengths: np.ndarray,
        c_score: np.ndarray,
        support_count: np.ndarray,
        phi: np.ndarray,
        psi: np.ndarray,
        dssp: np.ndarray,
        hbond: np.ndarray,
        pdb_id: np.ndarray,
        id_bytes: Union[bytes, bytearray, memoryview, np.ndarray],
        id_lengths: np.ndarray,
        contact_bytes: Union[bytes, bytearray, memoryview, np.ndarray],
        contact_lengths: np.ndarray,
    ) -> int:
        ch_arr = np.asarray(channel)
        if ch_arr.ndim != 1:
            raise ValueError(f"batch column obs_channel must be 1D, got {ch_arr.shape}")
        m = int(ch_arr.shape[0])

        sc_len_arr = np.asarray(sc_lengths, dtype=np.int64)
        id_len_arr = np.asarray(id_lengths, dtype=np.int64)
        ct_len_arr = np.asarray(contact_lengths, dtype=np.int64)
        for lname, larr in (("sc_lengths", sc_len_arr), ("id_lengths", id_len_arr), ("contact_lengths", ct_len_arr)):
            if larr.ndim != 1 or larr.shape != (m,):
                raise ValueError(f"batch {lname} must be 1D of length {m}, got {larr.shape}")
            if np.any(larr < 0):
                raise ValueError(f"batch {lname} must be non-negative")

        sc_arr = np.ascontiguousarray(sc_xyz, dtype=self.sidechain_dtype).reshape(-1)
        if not np.isfinite(sc_arr).all():
            raise ValueError("non-finite sidechain coordinates")
        sc_offs = self.var_lengths["obs_sc"] + np.cumsum(sc_len_arr, dtype=np.int64)
        expected_sc_len = int(sc_offs[-1]) - self.var_lengths["obs_sc"] if m > 0 else 0
        if expected_sc_len != len(sc_arr):
            raise ValueError("batch obs_sc_xyz length mismatch")

        id_buf = id_bytes.tobytes() if isinstance(id_bytes, np.ndarray) and not id_bytes.flags.c_contiguous else id_bytes
        id_nbytes = id_buf.nbytes if isinstance(id_buf, (np.ndarray, memoryview)) else len(id_buf)
        id_offs = self.var_lengths["obs_id"] + np.cumsum(id_len_arr, dtype=np.int64)
        expected_id_len = int(id_offs[-1]) - self.var_lengths["obs_id"] if m > 0 else 0
        if expected_id_len != id_nbytes:
            raise ValueError("batch obs_id_bytes length mismatch")

        ct_buf = contact_bytes.tobytes() if isinstance(contact_bytes, np.ndarray) and not contact_bytes.flags.c_contiguous else contact_bytes
        ct_nbytes = ct_buf.nbytes if isinstance(ct_buf, (np.ndarray, memoryview)) else len(ct_buf)
        ct_offs = self.var_lengths["obs_contact"] + np.cumsum(ct_len_arr, dtype=np.int64)
        expected_ct_len = int(ct_offs[-1]) - self.var_lengths["obs_contact"] if m > 0 else 0
        if expected_ct_len != ct_nbytes:
            raise ValueError("batch obs_contact_bytes length mismatch")

        cols: List[Tuple[str, np.ndarray]] = []
        for name, arr, dtype in (
            ("channel", ch_arr, "u1"), ("layout", layout, "u4"),
            ("aa", aa, "U1"), ("c_score", c_score, "f8"), ("support_count", support_count, "i4"),
            ("phi", phi, "f8"), ("psi", psi, "f8"), ("dssp", dssp, "U1"),
            ("hbond", hbond, "?"), ("pdb_id", pdb_id, "U12"),
        ):
            raw = np.asarray(arr)
            if raw.ndim != 1 or raw.shape != (m,):
                raise ValueError(f"batch column obs_{name} must be 1D of length {m}, got {raw.shape}")
            cols.append((name, np.ascontiguousarray(raw, dtype=dtype)))

        if m == 0:
            return self.n_obs

        self.var_lengths["obs_sc"] = int(sc_offs[-1])
        self._append("obs_sc_xyz", sc_arr)
        self._append("obs_sc_offsets", sc_offs)

        self.var_lengths["obs_id"] = int(id_offs[-1])
        self._append("obs_id_bytes", id_buf)
        self._append("obs_id_offsets", id_offs)

        self.var_lengths["obs_contact"] = int(ct_offs[-1])
        self._append("obs_contact_bytes", ct_buf)
        self._append("obs_contact_offsets", ct_offs)

        for name, col in cols:
            if name == "pdb_id" and not self._has_nonempty_pdb_id and np.any(col != ""):
                self._has_nonempty_pdb_id = True
            self._append("obs_" + name, col)

        first_oid = self.n_obs
        self.n_obs += m
        return first_oid

    def _spill(self, bucket):
        data = bucket["data"]
        if data:
            if self.descriptors is None:
                self.descriptors = (self.directory / "descriptors").open("w+b", buffering=_IO_BUFFER_BYTES)
            bucket["blocks"].append((self.descriptors.tell(), len(data)))
            self.descriptors.write(data)
            self.buffered_bytes -= len(data)
            data.clear()

    def add_descriptor(
        self,
        entry_key: str,
        *,
        channel: str,
        signature: str,
        descriptor_xyz: np.ndarray,
        oid: int,
        frame_id: int = -1,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if entry_key in self.finalized_entries:
            raise ValueError(f"entry already finalized directly: {entry_key}")
        arr = np.asarray(descriptor_xyz, dtype=self.descriptor_dtype).reshape(-1, 3)
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite descriptor in {entry_key}")
        width = int(arr.size)
        bucket = self.entries.get(entry_key)
        if bucket is None:
            meta: Dict[str, Any] = {
                "channel": channel,
                "signature": signature,
                "width": width,
                "support": {},
            }
            if extra_meta:
                meta.update(extra_meta)
            bucket = self.entries[entry_key] = {
                "meta": meta,
                "data": bytearray(), "blocks": [], "count": 0,
                "dtype": np.dtype([("obs", "i8"), ("frame", "i4"),
                                   ("xyz", self.descriptor_dtype, arr.shape)]),
            }
        elif bucket["meta"]["width"] != width:
            raise ValueError(f"descriptor width mismatch for {entry_key}")
        bucket["data"].extend(struct.pack("=qi", oid, frame_id))
        bucket["data"].extend(arr.tobytes())
        bucket["count"] += 1
        self.buffered_bytes += bucket["dtype"].itemsize
        # Cap both the largest single signature and the aggregate of many small ones.
        if len(bucket["data"]) >= 4 << 20:
            self._spill(bucket)
        if self.buffered_bytes >= 128 << 20:
            for pending in self.entries.values():
                self._spill(pending)

    def write_entry_direct(
        self,
        entry_key: str,
        *,
        channel: str,
        signature: str,
        descriptor_xyz: np.ndarray,
        obs_ids: np.ndarray,
        frame_ids: np.ndarray,
        support: Optional[Mapping[str, int]] = None,
        extra_meta: Optional[Mapping[str, Any]] = None,
        presorted_cells: Optional[np.ndarray] = None,
    ) -> None:
        obs_arr = np.asarray(obs_ids, dtype=np.int64)
        frame_arr = np.asarray(frame_ids, dtype=np.int32)
        if obs_arr.ndim != 1:
            raise ValueError(f"obs_ids must be 1D for {entry_key}: {obs_arr.shape}")
        count = int(obs_arr.shape[0])
        if frame_arr.ndim != 1 or frame_arr.shape != (count,):
            raise ValueError(f"frame_ids must be 1D of length {count} for {entry_key}: {frame_arr.shape}")
        if count == 0:
            return
        if entry_key in self.entries or entry_key in self.finalized_entries:
            raise ValueError(f"duplicate direct entry: {entry_key}")
        descriptor_xyz = np.asarray(descriptor_xyz)
        if descriptor_xyz.ndim != 3 or descriptor_xyz.shape[0] != count or descriptor_xyz.shape[2] != 3:
            raise ValueError(f"invalid descriptor_xyz shape for {entry_key}: {descriptor_xyz.shape}")
        width = int(descriptor_xyz.shape[1] * 3)
        support_map = {str(k): int(v) for k, v in support.items()} if support else {}
        meta: Dict[str, Any] = {
            "channel": channel,
            "signature": signature,
            "width": width,
            "support": support_map,
        }
        if extra_meta:
            meta.update(extra_meta)

        use_presorted = False
        cells: Optional[np.ndarray] = None
        if (
            presorted_cells is not None
            and _is_lossless_float_cast(descriptor_xyz.dtype, self.descriptor_dtype)
            and _valid_presorted_cells(presorted_cells, count)
        ):
            cells = np.ascontiguousarray(presorted_cells, dtype=np.int64)
            use_presorted = True

        stream_names = ("descriptor_xyz", "descriptor_obs", "descriptor_frame", "cells")
        saved_positions: Dict[str, Optional[int]] = {
            name: (self.columns[name].tell() if name in self.columns else None)
            for name in stream_names
        }
        try:
            if use_presorted and cells is not None:
                cell_starts = cells[:, 1]
                cell_ends = cells[:, 2]
                for start in range(0, count, CHUNK_ROWS):
                    stop = min(start + CHUNK_ROWS, count)
                    xyz_block = np.ascontiguousarray(descriptor_xyz[start:stop], dtype=self.descriptor_dtype)
                    if not np.isfinite(xyz_block).all():
                        raise ValueError(f"non-finite descriptor in {entry_key}")
                    centers = xyz_block.mean(axis=1, dtype=np.float64)
                    actual_codes = cell_code(np.floor(centers / CELL))
                    c_lo = int(np.searchsorted(cell_ends, start, side="right"))
                    c_hi = int(np.searchsorted(cell_starts, stop, side="left"))
                    sub = cells[c_lo:c_hi]
                    seg_starts = np.maximum(sub[:, 1], start)
                    seg_ends = np.minimum(sub[:, 2], stop)
                    expected_codes = np.repeat(sub[:, 0], seg_ends - seg_starts)
                    if not np.array_equal(actual_codes, expected_codes):
                        raise ValueError(f"presorted cells do not match descriptor centroids for {entry_key}")
                    self._append("descriptor_xyz", xyz_block.reshape(-1))
                    self._append("descriptor_obs", np.ascontiguousarray(obs_arr[start:stop]))
                    self._append("descriptor_frame", np.ascontiguousarray(frame_arr[start:stop]))
                self._append("cells", cells)
                cell_count = len(cells)
            else:
                codes = np.empty(count, dtype=np.int64)
                for start in range(0, count, CHUNK_ROWS):
                    stop = min(start + CHUNK_ROWS, count)
                    xyz_block = np.asarray(descriptor_xyz[start:stop], dtype=self.descriptor_dtype)
                    if not np.isfinite(xyz_block).all():
                        raise ValueError(f"non-finite descriptor in {entry_key}")
                    centers = xyz_block.mean(axis=1, dtype=np.float64)
                    codes[start:stop] = cell_code(np.floor(centers / CELL))
                order = np.argsort(codes, kind="stable")
                for start in range(0, count, CHUNK_ROWS):
                    idx = order[start:start + CHUNK_ROWS]
                    xyz_block = np.ascontiguousarray(descriptor_xyz[idx], dtype=self.descriptor_dtype)
                    self._append("descriptor_xyz", xyz_block.reshape(-1))
                    self._append("descriptor_obs", np.ascontiguousarray(obs_arr[idx]))
                    self._append("descriptor_frame", np.ascontiguousarray(frame_arr[idx]))
                sorted_codes = codes[order]
                begin = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
                cells = np.ascontiguousarray(
                    np.column_stack((sorted_codes[begin], begin, np.r_[begin[1:], count])),
                    dtype=np.int64,
                )
                self._append("cells", cells)
                cell_count = len(cells)
        except BaseException:
            for name, pos in saved_positions.items():
                stream = self.columns.get(name)
                if stream is None:
                    continue
                if pos is None:
                    self.columns.pop(name, None)
                    self.types.pop(name, None)
                    stream.close()
                    (self.directory / name).unlink(missing_ok=True)
                else:
                    stream.seek(pos)
                    stream.truncate(pos)
            raise

        meta.update(
            count=count,
            row_start=self.row_cursor,
            xyz_start=self.xyz_cursor,
            cell_start=self.cell_cursor,
            cell_count=cell_count,
        )
        self.finalized_entries[entry_key] = meta
        self.counts_by_channel[channel] += count
        self.row_cursor += count
        self.xyz_cursor += count * width
        self.cell_cursor += cell_count

    def set_support(self, entry_key: str, support: Mapping[str, int]) -> None:
        normalized = {str(k): int(v) for k, v in support.items()}
        if entry_key in self.entries:
            self.entries[entry_key]["meta"]["support"] = normalized
        elif entry_key in self.finalized_entries:
            self.finalized_entries[entry_key]["support"] = normalized

    def write(self, output_dir: Path, source_receipts: Mapping[str, Any], started: float) -> Dict[str, Any]:
        output_dir = output_dir.resolve()
        temporary = output_dir.with_name(output_dir.name + ".building")
        if output_dir.exists() or temporary.exists():
            raise FileExistsError(f"unified catalog output already exists: {output_dir}")
        temporary.mkdir(parents=True)
        try:
            manifest = self._publish(temporary, source_receipts, started)
            temporary.rename(output_dir)
            return manifest
        except BaseException:
            shutil.rmtree(temporary)
            raise

    def _write_group(self, bucket):
        # Sort only one signature's cell keys. Gather its coordinates in bounded blocks.
        dtype = bucket["dtype"]
        count = bucket["count"]
        if bucket["blocks"]:
            self._spill(bucket)
            self.descriptors.flush()
            rows = np.memmap(self.directory / "group", mode="w+", dtype=dtype, shape=(count,))
            cursor = 0
            for offset, size in bucket["blocks"]:
                self.descriptors.seek(offset)
                end = cursor + size // dtype.itemsize
                rows[cursor:end] = np.frombuffer(self.descriptors.read(size), dtype=dtype)
                cursor = end
            self.descriptors.seek(0, 2)
        else:
            rows = np.frombuffer(bucket["data"], dtype=dtype)
        codes = np.empty(count, dtype=np.int64)
        for start in range(0, count, CHUNK_ROWS):
            block = slice(start, start + CHUNK_ROWS)
            centers = rows["xyz"][block].mean(axis=1, dtype=np.float64)
            codes[block] = cell_code(np.floor(centers / CELL))
        order = np.argsort(codes, kind="stable")
        for start in range(0, count, CHUNK_ROWS):
            block = rows[order[start:start + CHUNK_ROWS]]
            for name in ("xyz", "obs", "frame"):
                self._append("descriptor_" + name, np.ascontiguousarray(block[name]))
        codes = codes[order]
        begin = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        cells = np.ascontiguousarray(
            np.column_stack((codes[begin], begin, np.r_[begin[1:], count])),
            dtype=np.int64,
        )
        self._append("cells", cells)
        return len(cells)

    def _publish(self, temporary, source_receipts, started):
        manifest_entries = dict(self.finalized_entries)
        row_cursor = self.row_cursor
        xyz_cursor = self.xyz_cursor
        cell_cursor = self.cell_cursor
        counts_by_channel = dict(self.counts_by_channel)
        for entry_key in sorted(self.entries):
            bucket = self.entries.pop(entry_key)
            meta = bucket["meta"]
            count = bucket["count"]
            cell_count = self._write_group(bucket)
            meta.update(count=count, row_start=row_cursor, xyz_start=xyz_cursor,
                        cell_start=cell_cursor, cell_count=cell_count)
            manifest_entries[entry_key] = meta
            counts_by_channel[meta["channel"]] += count
            row_cursor += count
            xyz_cursor += count * meta["width"]
            cell_cursor += cell_count
        manifest_entries = {k: manifest_entries[k] for k in sorted(manifest_entries)}

        n_obs = self.n_obs
        drop_pdb_id = self.omit_empty_pdb_id and not self._has_nonempty_pdb_id
        empty = {"obs_channel": "u1", "obs_layout": "u4", "obs_aa": "U1", "obs_c_score": "f8",
                 "obs_support_count": "i4", "obs_phi": "f8", "obs_psi": "f8", "obs_dssp": "U1",
                 "obs_hbond": "?", "obs_sc_xyz": self.sidechain_dtype,
                 "descriptor_xyz": self.descriptor_dtype, "descriptor_obs": "i8",
                 "descriptor_frame": "i4", "cells": "i8"}
        if not drop_pdb_id:
            empty["obs_pdb_id"] = "U12"
        for name, dtype in empty.items():
            if name not in self.columns:
                self._append(name, np.empty(0, dtype=dtype))
        for name in ("obs_id_bytes", "obs_contact_bytes"):
            self._append(name, b"")
        for name, stream in list(self.columns.items()):
            path = self.directory / name
            if drop_pdb_id and name == "obs_pdb_id":
                stream.close()
                path.unlink(missing_ok=True)
                self.columns.pop(name, None)
                continue
            dtype = self.types[name]
            if dtype is None:
                stream.close()
                _move_file(path, temporary / (name + ".bin"))
                continue
            stream.flush()
            data_bytes = stream.tell() - _NPY_HEADER_LEN
            size = data_bytes // dtype.itemsize
            shape = (cell_cursor, 3) if name == "cells" else (size,)
            header_buf = io.BytesIO()
            np.lib.format.write_array_header_1_0(
                header_buf, dict(descr=dtype.str, fortran_order=False, shape=shape)
            )
            header = header_buf.getvalue()
            if len(header) == _NPY_HEADER_LEN:
                stream.seek(0)
                stream.write(header)
                stream.close()
                _move_file(path, temporary / (name + ".npy"))
            else:
                stream.seek(_NPY_HEADER_LEN)
                with (temporary / (name + ".npy")).open("wb", buffering=_IO_BUFFER_BYTES) as dest:
                    dest.write(header)
                    shutil.copyfileobj(stream, dest, length=8 << 20)
                stream.close()
                path.unlink()

        files_manifest: List[Dict[str, Any]] = []
        for path in sorted(temporary.rglob("*")):
            if not path.is_file():
                continue
            stat = path.stat()
            item: Dict[str, Any] = {
                "file": str(path.relative_to(temporary)),
                "bytes": stat.st_size,
                "sha256": _sha256_file(path),
            }
            if path.suffix == ".npy":
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                item["shape"] = list(arr.shape)
                item["dtype"] = str(arr.dtype)
            files_manifest.append(item)

        manifest_format = UNIFIED_CATALOG_FORMAT_V2 if drop_pdb_id else UNIFIED_CATALOG_FORMAT
        manifest_version = 2 if drop_pdb_id else 1
        manifest: Dict[str, Any] = {
            "format": manifest_format,
            "version": manifest_version,
            "coordinate_frame": "CA-origin-orthonormal-NCA-C",
            "local_quantize_decimals": None,
            "cell_size_A": CELL,
            "descriptor_dtype": str(self.descriptor_dtype),
            "sidechain_dtype": str(self.sidechain_dtype),
            "sources": dict(source_receipts),
            "counts": {
                **counts_by_channel,
                "total_observations": n_obs,
                "total_descriptors": row_cursor,
            },
            "sidechain_layouts": self.layout_list,
            "entries": manifest_entries,
            "files": files_manifest,
            "compile_seconds": time.perf_counter() - started,
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return manifest


def _ingest_combs_catalog(
    builder: _UnifiedBuilder,
    combs_dir: Path,
    *,
    groups_filter: Optional[Set[str]] = None,
    max_entries_per_group: Optional[int] = None,
) -> Dict[str, Any]:
    combs_dir = combs_dir.resolve()
    catalog_json = combs_dir / "catalog.json"
    if not catalog_json.is_file():
        raise FileNotFoundError(f"COMBS catalog.json not found: {catalog_json}")
    from .compiled_catalog import CompiledCatalog
    database = Path(json.loads(catalog_json.read_text())["source_root"])
    combs_manifest = CompiledCatalog(combs_dir, database).manifest
    sources = json.loads((combs_dir / "source_manifest.json").read_text())
    if len(sources) != combs_manifest["source_files"]:
        raise ValueError("COMBS source inventory does not reconcile")
    listed = {item["file"] for item in combs_manifest["files"]}
    actual = {str(path.relative_to(combs_dir)) for path in combs_dir.rglob("*")
              if path.is_file() and path != catalog_json}
    if listed != actual:
        raise ValueError("COMBS file inventory does not reconcile")
    for root, files in ((combs_dir, combs_manifest["files"]), (database, sources)):
        for item in files:
            path = root / item["file"]
            if _sha256_file(path) != item.get("sha256"):
                raise ValueError(f"COMBS SHA-256 mismatch for {path}")

    origin_ideal, rot_ideal = ideal_ala_to_canonical_transform()
    ingested_cgs = 0
    ingested_motifs = 0
    combs_channel_code = CHANNEL_CODES[SOURCE_CHANNEL_COMBS]

    for cg_name, cg_meta in sorted(combs_manifest.get("cgs", {}).items(), key=lambda kv: kv[0] + ":"):
        if groups_filter is not None and cg_name not in groups_filter:
            continue
        schemas = cg_meta.get("schemas") or {}
        if not schemas or not cg_meta.get("motifs"):
            continue
        cg_path = combs_dir / cg_name
        dictionaries = json.loads((cg_path / "dictionaries.json").read_text(encoding="utf-8"))
        offsets = np.load(cg_path / "offsets.npy", mmap_mode="r", allow_pickle=False)
        coords_all = np.load(cg_path / "coords.npy", mmap_mode="r", allow_pickle=False)
        scores = np.load(cg_path / "score.npy", mmap_mode="r", allow_pickle=False)
        cg_col = np.load(cg_path / "CG.npy", mmap_mode="r", allow_pickle=False)
        rota_col = np.load(cg_path / "rota.npy", mmap_mode="r", allow_pickle=False)
        probe_offsets = np.load(cg_path / "probe_offsets.npy", mmap_mode="r", allow_pickle=False)
        probe_bytes_path = cg_path / "probe_bytes.bin"
        probe_bytes = (
            np.memmap(probe_bytes_path, mode="r", dtype=np.uint8)
            if probe_bytes_path.stat().st_size > 0 else np.empty(0, dtype=np.uint8)
        )
        chain_list = [str(v) for v in dictionaries["chain"]]
        x_code = chain_list.index("X") if "X" in chain_list else -1
        resname_to_aa_list: List[str] = []
        for raw_res in dictionaries["resname"]:
            try:
                aa1 = seq1(str(raw_res))
            except Exception:
                aa1 = ""
            resname_to_aa_list.append(aa1 if aa1 in CANONICAL else "")
        resname_to_aa = np.asarray(resname_to_aa_list, dtype="U1")
        name_list = [str(n) for n in dictionaries["name"]]
        name_is_sc = np.array(
            [not (n in MAINCHAIN or n.lstrip("0123456789").startswith(("H", "D"))) for n in name_list],
            dtype=bool,
        )
        unique_names = sorted(set(name_list))
        name_to_rank = {name: i for i, name in enumerate(unique_names)}
        name_rank = np.array([name_to_rank[n] for n in name_list], dtype=np.int64)
        max_rank = max(0, len(unique_names) - 1)
        name_shift = max(1, max_rank.bit_length())
        can_pack_sort_key = (
            max_rank < (1 << 30)
            and (name_shift + int(COMBS_MOTIF_CHUNK).bit_length() < 63)
        )
        dssp_clean = np.asarray([str(s).strip()[:1] for s in dictionaries["dssp"]], dtype="U1")

        chain_arr = np.load(cg_path / "chain.npy", mmap_mode="r", allow_pickle=False)
        resname_arr = np.load(cg_path / "resname.npy", mmap_mode="r", allow_pickle=False)
        name_arr = np.load(cg_path / "name.npy", mmap_mode="r", allow_pickle=False)
        dssp_arr = np.load(cg_path / "dssp.npy", mmap_mode="r", allow_pickle=False)
        resnum_arr = np.load(cg_path / "resnum.npy", mmap_mode="r", allow_pickle=False)
        phi_arr = np.load(cg_path / "phi.npy", mmap_mode="r", allow_pickle=False)
        psi_arr = np.load(cg_path / "psi.npy", mmap_mode="r", allow_pickle=False)
        hbond_arr = np.load(cg_path / "hbond.npy", mmap_mode="r", allow_pickle=False)

        n_motifs = len(offsets) - 1
        used_mask = np.zeros(n_motifs, dtype=bool)
        schema_specs = []
        for skey, smeta in sorted(schemas.items()):
            descs = np.load(cg_path / f"{skey}.descriptors.npy", mmap_mode="r", allow_pickle=False)
            mids = np.load(cg_path / f"{skey}.motif_ids.npy", mmap_mode="r", allow_pickle=False)
            if (schema_key(smeta) != skey or mids.shape != (smeta["count"],) or
                    descs.shape != (len(mids), len(smeta["correspond_names"]), 3)):
                raise ValueError(f"invalid compiled COMBS schema for {cg_name}:{skey}")
            limit = len(mids) if max_entries_per_group is None else min(len(mids), int(max_entries_per_group))
            if limit > 0:
                used_mask[mids[:limit]] = True
            schema_specs.append((skey, smeta, descs, mids, limit))

        motif_to_oid = np.full(n_motifs, -1, dtype=np.int64)
        kept_mids = np.flatnonzero(used_mask)
        if x_code >= 0 and len(kept_mids):
            contact_false = json.dumps(
                {"cg": cg_name, "hbond": False}, separators=(",", ":"), sort_keys=True, allow_nan=False
            ).encode("utf-8")
            contact_true = json.dumps(
                {"cg": cg_name, "hbond": True}, separators=(",", ":"), sort_keys=True, allow_nan=False
            ).encode("utf-8")
            layout_cache: Dict[Tuple[str, bytes], int] = {}

            for c0 in range(0, len(kept_mids), COMBS_MOTIF_CHUNK):
                chunk_mids = kept_mids[c0:c0 + COMBS_MOTIF_CHUNK]
                n_chunk = len(chunk_mids)
                if int(chunk_mids[-1]) - int(chunk_mids[0]) + 1 == n_chunk:
                    lo0 = int(offsets[chunk_mids[0]])
                    hi0 = int(offsets[chunk_mids[-1] + 1])
                    rel_off = (offsets[chunk_mids[0]:chunk_mids[-1] + 2] - lo0).astype(np.int64)
                    c_chain = chain_arr[lo0:hi0]
                    c_resnum = resnum_arr[lo0:hi0]
                    c_resname = resname_arr[lo0:hi0]
                    c_name = name_arr[lo0:hi0]
                    c_coords = coords_all[lo0:hi0]
                    c_phi = phi_arr[lo0:hi0]
                    c_psi = psi_arr[lo0:hi0]
                    c_dssp = dssp_arr[lo0:hi0]
                    c_hb = hbond_arr[lo0:hi0]
                else:
                    begs = np.asarray(offsets[chunk_mids], dtype=np.int64)
                    ends = np.asarray(offsets[chunk_mids + 1], dtype=np.int64)
                    rel_off = np.empty(n_chunk + 1, dtype=np.int64)
                    rel_off[0] = 0
                    np.cumsum(ends - begs, out=rel_off[1:])
                    if int(rel_off[-1]) > 0:
                        atom_idx = np.concatenate(
                            [np.arange(int(b), int(e), dtype=np.int64) for b, e in zip(begs.tolist(), ends.tolist())]
                        )
                    else:
                        atom_idx = np.empty(0, dtype=np.int64)
                    c_chain = chain_arr[atom_idx]
                    c_resnum = resnum_arr[atom_idx]
                    c_resname = resname_arr[atom_idx]
                    c_name = name_arr[atom_idx]
                    c_coords = coords_all[atom_idx]
                    c_phi = phi_arr[atom_idx]
                    c_psi = psi_arr[atom_idx]
                    c_dssp = dssp_arr[atom_idx]
                    c_hb = hbond_arr[atom_idx]

                c_chain = _validate_dict_codes(c_chain, len(chain_list), "chain", cg_name)
                c_resname = _validate_dict_codes(c_resname, len(resname_to_aa), "resname", cg_name)
                c_name = _validate_dict_codes(c_name, len(name_list), "name", cg_name)
                c_dssp = _validate_dict_codes(c_dssp, len(dssp_clean), "dssp", cg_name)

                is_center = (c_chain == x_code) & (c_resnum == 10)
                center_pos = np.flatnonzero(is_center)
                first_center = np.full(n_chunk, -1, dtype=np.int64)
                if len(center_pos):
                    center_motif = np.searchsorted(rel_off[1:], center_pos, side="right")
                    first_mask = np.r_[True, center_motif[1:] != center_motif[:-1]]
                    first_center[center_motif[first_mask]] = center_pos[first_mask]

                has_center = first_center >= 0
                aa_arr = np.full(n_chunk, "", dtype="U1")
                if np.any(has_center):
                    aa_arr[has_center] = resname_to_aa[c_resname[first_center[has_center]]]
                valid_motif = aa_arr != ""
                valid_local = np.flatnonzero(valid_motif)
                n_valid = len(valid_local)
                if n_valid == 0:
                    continue

                valid_mids = chunk_mids[valid_local]
                valid_center = first_center[valid_local]
                aa_valid = aa_arr[valid_local]

                phi_raw = np.asarray(c_phi[valid_center], dtype=np.float64)
                phi_out = np.where(np.isfinite(phi_raw), phi_raw, np.nan)
                psi_raw = np.asarray(c_psi[valid_center], dtype=np.float64)
                psi_out = np.where(np.isfinite(psi_raw), psi_raw, np.nan)
                dssp_out = dssp_clean[c_dssp[valid_center]]

                hb_all = np.zeros(n_chunk, dtype=bool)
                hb_pos = np.flatnonzero(c_hb)
                if len(hb_pos):
                    hb_all[np.searchsorted(rel_off[1:], hb_pos, side="right")] = True
                hb_out = hb_all[valid_local]

                is_sc = is_center & name_is_sc[c_name]
                sc_pos = np.flatnonzero(is_sc)
                if len(sc_pos):
                    sc_motif = np.searchsorted(rel_off[1:], sc_pos, side="right")
                    sc_keep = valid_motif[sc_motif]
                    sc_pos = sc_pos[sc_keep]
                    sc_motif = sc_motif[sc_keep]
                else:
                    sc_motif = np.empty(0, dtype=np.int64)

                if len(sc_pos):
                    sc_xyz_all = (np.asarray(c_coords[sc_pos], dtype=np.float64) - origin_ideal) @ rot_ideal
                    if not np.isfinite(sc_xyz_all).all():
                        raise ValueError("non-finite sidechain coordinates")
                    sc_name_codes = c_name[sc_pos]
                    sc_ranks = name_rank[sc_name_codes]
                    if can_pack_sort_key:
                        sort_key = (sc_motif.astype(np.int64) << name_shift) | sc_ranks
                        if len(sort_key) > 1 and np.any(sort_key[1:] < sort_key[:-1]):
                            sc_order = np.argsort(sort_key, kind="stable")
                            sc_xyz_all = sc_xyz_all[sc_order]
                            sc_name_codes = sc_name_codes[sc_order]
                    else:
                        need_sort = len(sc_motif) > 1 and np.any(
                            (sc_motif[1:] < sc_motif[:-1])
                            | ((sc_motif[1:] == sc_motif[:-1]) & (sc_ranks[1:] < sc_ranks[:-1]))
                        )
                        if need_sort:
                            sc_order = np.lexsort((sc_ranks, sc_motif))
                            sc_xyz_all = sc_xyz_all[sc_order]
                            sc_name_codes = sc_name_codes[sc_order]
                    sc_counts = np.bincount(sc_motif, minlength=n_chunk)[valid_local].astype(np.int64)
                else:
                    sc_xyz_all = np.empty((0, 3), dtype=np.float64)
                    sc_name_codes = np.empty(0, dtype=np.int64)
                    sc_counts = np.zeros(n_valid, dtype=np.int64)

                sc_ends = np.cumsum(sc_counts, dtype=np.int64)
                sc_starts = np.r_[0, sc_ends[:-1]]
                sc_name_bytes = np.ascontiguousarray(sc_name_codes, dtype=np.int64).tobytes()
                layout_out = np.empty(n_valid, dtype=np.uint32)
                for idx_v, (s, e, aa_k) in enumerate(zip(sc_starts.tolist(), sc_ends.tolist(), aa_valid.tolist())):
                    cache_key = (aa_k, sc_name_bytes[s * 8:e * 8])
                    lid = layout_cache.get(cache_key)
                    if lid is None:
                        lid = builder._layout_id(aa_k, [name_list[c] for c in sc_name_codes[s:e].tolist()])
                        layout_cache[cache_key] = lid
                    layout_out[idx_v] = lid

                p_begs_arr = np.asarray(probe_offsets[valid_mids], dtype=np.int64)
                p_ends_arr = np.asarray(probe_offsets[valid_mids + 1], dtype=np.int64)
                if np.any((p_begs_arr < 0) | (p_ends_arr < p_begs_arr) | (p_ends_arr > len(probe_bytes))):
                    raise ValueError(f"invalid COMBS probe_offsets in {cg_name}")
                p_begs = p_begs_arr.tolist()
                p_ends = p_ends_arr.tolist()
                cgs_v = cg_col[valid_mids].tolist()
                rotas_v = rota_col[valid_mids].tolist()
                id_parts = [
                    f"{c}_{r}_".encode("utf-8") + probe_bytes[pb:pe].tobytes()
                    for c, r, pb, pe in zip(cgs_v, rotas_v, p_begs, p_ends)
                ]
                id_bytes = b"".join(id_parts)
                # Each prefix ends with ASCII '_', so validating the joined buffer validates every probe slice.
                id_bytes.decode("utf-8")
                id_lengths = np.fromiter((len(b) for b in id_parts), dtype=np.int64, count=n_valid)

                contact_bytes = b"".join(contact_true if h else contact_false for h in hb_out.tolist())
                contact_lengths = np.where(hb_out, len(contact_true), len(contact_false)).astype(np.int64)

                first_oid = builder.add_observations_batch(
                    channel=np.full(n_valid, combs_channel_code, dtype=np.uint8),
                    layout=layout_out,
                    aa=aa_valid,
                    sc_xyz=sc_xyz_all.reshape(-1),
                    sc_lengths=sc_counts * 3,
                    c_score=np.asarray(scores[valid_mids], dtype=np.float64),
                    support_count=np.full(n_valid, -1, dtype=np.int32),
                    phi=phi_out,
                    psi=psi_out,
                    dssp=dssp_out,
                    hbond=hb_out,
                    pdb_id=np.full(n_valid, "", dtype="U12"),
                    id_bytes=id_bytes,
                    id_lengths=id_lengths,
                    contact_bytes=contact_bytes,
                    contact_lengths=contact_lengths,
                )
                motif_to_oid[valid_mids] = first_oid + np.arange(n_valid, dtype=np.int64)

        ingested_cgs += 1
        for skey, smeta, descs, mids, limit in schema_specs:
            if limit <= 0:
                continue
            oids = motif_to_oid[mids[:limit]]
            valid = oids >= 0
            if not np.any(valid):
                continue
            if np.all(valid):
                valid_idx = None
                oids_valid = oids
                n_valid = int(limit)
            else:
                valid_idx = np.flatnonzero(valid)
                oids_valid = oids[valid_idx]
                n_valid = int(len(valid_idx))
            n_atoms = int(descs.shape[1])
            tmp_memmap_path: Optional[Path] = None
            d_canon: Optional[np.ndarray] = None
            try:
                if n_valid > CHUNK_ROWS:
                    tmp_memmap_path = builder.directory / "combs_group.tmp"
                    d_canon = np.memmap(
                        tmp_memmap_path,
                        mode="w+",
                        dtype=builder.descriptor_dtype,
                        shape=(n_valid, n_atoms, 3),
                    )
                else:
                    d_canon = np.empty((n_valid, n_atoms, 3), dtype=builder.descriptor_dtype)
                for s0 in range(0, n_valid, CHUNK_ROWS):
                    s1 = min(s0 + CHUNK_ROWS, n_valid)
                    raw_chunk = descs[s0:s1] if valid_idx is None else descs[valid_idx[s0:s1]]
                    chunk_f64 = np.asarray(raw_chunk, dtype=np.float64)
                    d_canon[s0:s1] = (chunk_f64 - origin_ideal) @ rot_ideal
                entry_key = f"{SOURCE_CHANNEL_COMBS}:{cg_name}:{skey}"
                extra_meta = {
                    "cg": cg_name,
                    "schema_key": skey,
                    "represent_name": smeta.get("represent_name"),
                    "correspond_resname": smeta.get("correspond_resname"),
                    "correspond_names": smeta.get("correspond_names"),
                }
                builder.write_entry_direct(
                    entry_key,
                    channel=SOURCE_CHANNEL_COMBS,
                    signature=f"{cg_name}:{skey}",
                    descriptor_xyz=d_canon,
                    obs_ids=oids_valid,
                    frame_ids=np.full(len(oids_valid), -1, dtype=np.int32),
                    extra_meta=extra_meta,
                )
            finally:
                if isinstance(d_canon, np.memmap) and d_canon._mmap is not None:
                    d_canon._mmap.close()
                d_canon = None
                if tmp_memmap_path is not None:
                    tmp_memmap_path.unlink(missing_ok=True)
        ingested_motifs += int(np.count_nonzero(motif_to_oid >= 0))

    return {
        "path": str(combs_dir),
        "catalog_sha256": _sha256_file(catalog_json),
        "source_manifest_sha256": combs_manifest.get("source_manifest_sha256"),
        "cgs_ingested": ingested_cgs,
        "motifs_ingested": ingested_motifs,
    }


def _load_pl_build_and_remaining(catalog: Path) -> Tuple[Dict[str, Any], Set[str]]:
    build = json.loads((catalog / "build.json").read_text())
    # The installed v1 compiler spells the successful terminal state "complete".
    if (build.get("schema") != "protein-ligand-contact-v1" or
            build.get("status") not in {"completed", "complete"}):
        raise ValueError("PL catalog requires a completed protein-ligand-contact-v1 build")
    planned = build.get("planned_sources")
    parts = build.get("parts")
    if (type(planned) is not int or planned < 0 or planned != build.get("completed_sources")
            or not parts or len({part["file"] for part in parts}) != len(parts)):
        raise ValueError("PL source inventory does not reconcile")
    manifest_path = catalog / build.get("source_manifest", "source_manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"Missing PL source manifest {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != build.get("source_manifest_sha256"):
        raise ValueError(f"PL source manifest SHA-256 mismatch for {manifest_path}")
    sources = json.loads(manifest_bytes).get("sources")
    if not isinstance(sources, list) or len(sources) != planned:
        raise ValueError("PL source inventory count differs from the pinned manifest")
    remaining: Set[str] = set()
    for entry in sources:
        source_path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(source_path, str) or not source_path or source_path in remaining:
            raise ValueError("Invalid or duplicate PL source path in pinned manifest")
        remaining.add(source_path)
    return build, remaining


def _verified_pl_build(catalog, *, raw):
    build, remaining = _load_pl_build_and_remaining(catalog)
    parts = build["parts"]
    if raw:
        for part in parts:
            path = catalog / part["file"]
            if path.stat().st_size != part.get("bytes") or _sha256_file(path) != part.get("sha256"):
                raise ValueError(f"PL shard size or SHA-256 mismatch for {path}")
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                metadata = dict(db.execute("SELECT * FROM metadata"))
                if (metadata.get("complete") != "true" or metadata.get("snapshot_id") !=
                        part.get("source_snapshot_id", build["snapshot_id"])):
                    raise ValueError(f"incomplete or mismatched PL shard {path}")
                for source_path, in db.execute("SELECT path FROM sources"):
                    if source_path not in remaining:
                        raise ValueError(f"Unexpected or duplicate PL source in shard inventory: {source_path}")
                    remaining.remove(source_path)
        if remaining:
            raise ValueError("PL shard source inventory does not cover the pinned manifest")
    return build


def _ingest_pl_compiled(
    builder: _UnifiedBuilder,
    pl_catalog_dir: Path,
    compiled_pl_dir: Path,
    *,
    groups_filter: Optional[Set[str]] = None,
    max_entries_per_group: Optional[int] = None,
) -> Dict[str, Any]:
    from .compile_pl_index import FORMAT as PL_INDEX_FORMAT
    from .pl_spatial import SpatialPL

    pl_catalog_dir = pl_catalog_dir.resolve()
    compiled_pl_dir = compiled_pl_dir.resolve()
    build_path = pl_catalog_dir / "build.json"
    build = _verified_pl_build(pl_catalog_dir, raw=False)
    spatial = SpatialPL(compiled_pl_dir, pl_catalog_dir, build, PL_INDEX_FORMAT, None)

    required = {"cells", "coordinates", "observations", "rows", "sidechain_offsets",
                "sidechain_types", "sidechain_xyz"}
    if not required.issubset(spatial.manifest["files"]):
        raise ValueError("compiled PL array inventory incomplete")
    if spatial.manifest["source_count"] != build["completed_sources"]:
        raise ValueError("compiled PL source inventory does not reconcile")
    for name, reference in spatial.manifest["files"].items():
        if _sha256_file(compiled_pl_dir / (name + ".npy")) != reference["sha256"]:
            raise ValueError(f"compiled PL SHA-256 mismatch for {name}")
    n_pl_obs = len(spatial.observations)
    pl_oid_to_unified = np.full(n_pl_obs, -1, dtype=np.int64)
    first_oid = builder.n_obs

    selected: List[Tuple[str, str, str, Mapping[str, Any]]] = []
    for key, entry in sorted(spatial.manifest["entries"].items()):
        channel = SOURCE_CHANNEL_PL_TYPED if key.startswith("r") else SOURCE_CHANNEL_PL_EXACT
        sig = key[1:]
        if groups_filter is not None and sig not in groups_filter and key not in groups_filter:
            continue
        selected.append((f"{channel}:{sig}", channel, sig, entry))
    selected.sort(key=lambda item: item[0])

    obs_first_channel = np.full(n_pl_obs, 255, dtype=np.uint8)
    for _ekey, channel, _sig, entry in reversed(selected):
        count = int(entry["count"])
        limit = count if max_entries_per_group is None else min(count, int(max_entries_per_group))
        if limit <= 0:
            continue
        row_start = int(entry["row_start"])
        obs_first_channel[spatial.rows[row_start:row_start + limit]["obs"]] = CHANNEL_CODES[channel]

    pl_layouts = spatial.manifest["sidechain_layouts"]
    n_pl_layouts = len(pl_layouts)
    layout_is_canonical = np.array([str(aa) in CANONICAL for aa, _ in pl_layouts], dtype=bool)
    if n_pl_obs:
        keep_mask = (obs_first_channel != 255) & layout_is_canonical[spatial.sidechain_types]
        kept_oids = np.flatnonzero(keep_mask)
    else:
        kept_oids = np.empty(0, dtype=np.int64)

    if len(kept_oids):
        used_layout_ids = np.unique(spatial.sidechain_types[kept_oids]).tolist()
        layout_unified_id = np.zeros(n_pl_layouts, dtype=np.uint32)
        layout_aa = np.full(n_pl_layouts, "", dtype="U1")
        layout_n_floats = np.zeros(n_pl_layouts, dtype=np.int64)
        layout_float_perm: List[Optional[np.ndarray]] = [None] * n_pl_layouts
        non_identity_perms: List[Tuple[int, np.ndarray]] = []
        for lid in used_layout_ids:
            aa, names = pl_layouts[int(lid)]
            raw_names = [str(n) for n in names]
            order = np.argsort(raw_names, kind="stable")
            ordered_names = [raw_names[i] for i in order]
            layout_unified_id[lid] = builder._layout_id(str(aa), ordered_names)
            layout_aa[lid] = str(aa)
            layout_n_floats[lid] = 3 * len(raw_names)
            if len(raw_names) > 1 and not np.array_equal(order, np.arange(len(raw_names))):
                fp = np.concatenate(
                    [np.arange(3 * int(p), 3 * int(p) + 3, dtype=np.int64) for p in order]
                )
                layout_float_perm[lid] = fp
                non_identity_perms.append((int(lid), fp))

        key_width = int(spatial.observations.dtype["key"].itemsize)
        hex_len = 2 * key_width
        n_parts = len(build["parts"])
        part_blobs = [f'{{"source_part":{p}}}'.encode("ascii") for p in range(n_parts)]
        part_lens = np.array([len(b) for b in part_blobs], dtype=np.int64)

        nan_buf = np.full(OBS_CHUNK_ROWS, np.nan, dtype=np.float64)
        sup_buf = np.full(OBS_CHUNK_ROWS, -1, dtype=np.int32)
        dssp_buf = np.full(OBS_CHUNK_ROWS, "", dtype="U1")
        hb_buf = np.zeros(OBS_CHUNK_ROWS, dtype=bool)
        pdb_buf = np.full(OBS_CHUNK_ROWS, "", dtype="U12")
        id_len_buf = np.full(OBS_CHUNK_ROWS, hex_len, dtype=np.int64)

        for c0 in range(0, len(kept_oids), OBS_CHUNK_ROWS):
            pl_oids = kept_oids[c0:c0 + OBS_CHUNK_ROWS]
            m = len(pl_oids)
            is_contiguous = int(pl_oids[-1]) - int(pl_oids[0]) + 1 == m
            if is_contiguous:
                p0, p1 = int(pl_oids[0]), int(pl_oids[-1]) + 1
                chunk_types = np.asarray(spatial.sidechain_types[p0:p1], dtype=np.int64)
                obs_chunk = spatial.observations[p0:p1]
                off_slice = np.asarray(spatial.sidechain_offsets[p0:p1 + 1], dtype=np.int64)
                actual_lens = off_slice[1:] - off_slice[:-1]
                expected_lens = layout_n_floats[chunk_types]
                if not np.array_equal(actual_lens, expected_lens):
                    raise ValueError("sidechain coordinate length mismatch")
                beg, fin = int(off_slice[0]), int(off_slice[-1])
                sc_chunk = np.asarray(spatial.sidechain_xyz[beg:fin], dtype=np.float64)
                if not np.isfinite(sc_chunk).all():
                    raise ValueError("non-finite sidechain coordinates")
                rel_off = off_slice[:-1] - beg
                for lid, fp in non_identity_perms:
                    idx = np.flatnonzero(chunk_types == lid)
                    if len(idx):
                        if not sc_chunk.flags.writeable or np.may_share_memory(sc_chunk, spatial.sidechain_xyz):
                            sc_chunk = sc_chunk.copy()
                        starts = rel_off[idx]
                        nf = len(fp)
                        dst = starts[:, None] + np.arange(nf, dtype=np.int64)[None, :]
                        src = starts[:, None] + fp[None, :]
                        sc_chunk[dst] = sc_chunk[src]
            else:
                chunk_types = np.asarray(spatial.sidechain_types[pl_oids], dtype=np.int64)
                obs_chunk = spatial.observations[pl_oids]
                begs = np.asarray(spatial.sidechain_offsets[pl_oids], dtype=np.int64)
                ends = np.asarray(spatial.sidechain_offsets[pl_oids + 1], dtype=np.int64)
                actual_lens = ends - begs
                expected_lens = layout_n_floats[chunk_types]
                if not np.array_equal(actual_lens, expected_lens):
                    raise ValueError("sidechain coordinate length mismatch")
                out_ends = np.cumsum(actual_lens, dtype=np.int64)
                out_starts = np.r_[0, out_ends[:-1]]
                sc_chunk = np.empty(int(out_ends[-1]), dtype=np.float64)
                for lid in np.unique(chunk_types).tolist():
                    nf = int(layout_n_floats[lid])
                    if nf == 0:
                        continue
                    idx = np.flatnonzero(chunk_types == lid)
                    fp = layout_float_perm[lid]
                    if fp is None:
                        fp = np.arange(nf, dtype=np.int64)
                    src = begs[idx, None] + fp[None, :]
                    dst = out_starts[idx, None] + np.arange(nf, dtype=np.int64)[None, :]
                    sc_chunk[dst] = spatial.sidechain_xyz[src]
                if not np.isfinite(sc_chunk).all():
                    raise ValueError("non-finite sidechain coordinates")

            raw_keys = np.ascontiguousarray(obs_chunk["key"]).view(np.uint8).reshape(m, key_width)
            hex_bytes = _bytes_to_hex_ascii(raw_keys)

            raw_parts = np.asarray(obs_chunk["part"])
            if raw_parts.dtype.kind not in ("i", "u"):
                raise ValueError("PL observation part must be an integer dtype")
            if raw_parts.dtype.kind == "u":
                if np.any(raw_parts >= n_parts):
                    raise ValueError(f"compiled PL observation part index out of range (n_parts={n_parts})")
                parts = raw_parts.astype(np.int64, copy=False)
            else:
                parts = np.asarray(raw_parts, dtype=np.int64)
                if np.any((parts < 0) | (parts >= n_parts)):
                    raise ValueError(f"compiled PL observation part index out of range (n_parts={n_parts})")
            change = np.flatnonzero(parts[1:] != parts[:-1]) + 1
            starts = np.r_[0, change]
            ends = np.r_[change, m]
            contact_bytes = b"".join(
                part_blobs[int(parts[s])] * int(e - s) for s, e in zip(starts.tolist(), ends.tolist())
            )
            contact_lengths = part_lens[parts]

            batch_first = builder.add_observations_batch(
                channel=obs_first_channel[pl_oids],
                layout=layout_unified_id[chunk_types],
                aa=layout_aa[chunk_types],
                sc_xyz=sc_chunk,
                sc_lengths=actual_lens,
                c_score=nan_buf[:m],
                support_count=sup_buf[:m],
                phi=nan_buf[:m],
                psi=nan_buf[:m],
                dssp=dssp_buf[:m],
                hbond=hb_buf[:m],
                pdb_id=pdb_buf[:m],
                id_bytes=hex_bytes,
                id_lengths=id_len_buf[:m],
                contact_bytes=contact_bytes,
                contact_lengths=contact_lengths,
            )
            pl_oid_to_unified[pl_oids] = batch_first + np.arange(m, dtype=np.int64)

    can_reuse_cells = bool(
        spatial.centroid
        and spatial.cell_size == CELL
        and _is_lossless_float_cast(spatial.coordinates.dtype, builder.descriptor_dtype)
    )
    for entry_key, channel, sig, entry in selected:
        width = int(entry["width"])
        count = int(entry["count"])
        limit = count if max_entries_per_group is None else min(count, int(max_entries_per_group))
        if limit <= 0:
            continue
        xyz_start = int(entry["xyz_start"])
        row_start = int(entry["row_start"])
        n_atoms = width // 3
        raw_rows = spatial.rows[row_start:row_start + limit]
        obs_ids = pl_oid_to_unified[raw_rows["obs"]]
        frame_ids = raw_rows["frame"]
        descs = spatial.coordinates[xyz_start:xyz_start + limit * width].reshape(limit, n_atoms, 3)

        valid = obs_ids >= 0
        all_valid = bool(np.all(valid))
        if not all_valid:
            obs_ids = obs_ids[valid]
            if len(obs_ids) == 0:
                continue
            frame_ids = frame_ids[valid]
            descs = descs[valid]

        presorted_cells = None
        if can_reuse_cells and all_valid and limit == count and "cell_start" in entry and "cell_count" in entry:
            c0 = int(entry["cell_start"])
            cc = int(entry["cell_count"])
            presorted_cells = spatial.cells[c0:c0 + cc]

        builder.write_entry_direct(
            entry_key,
            channel=channel,
            signature=sig,
            descriptor_xyz=descs,
            obs_ids=obs_ids,
            frame_ids=frame_ids,
            support=entry.get("support"),
            presorted_cells=presorted_cells,
        )

    return {
        "pl_catalog": str(pl_catalog_dir),
        "parts": build["parts"],
        "build_sha256": _sha256_file(build_path),
        "compiled_pl_catalog": str(compiled_pl_dir),
        "compiled_pl_sha256": spatial.manifest_sha,
        "observations_ingested": builder.n_obs - first_oid,
    }


def _ingest_pl_raw(
    builder: _UnifiedBuilder,
    pl_catalog_dir: Path,
    *,
    groups_filter: Optional[Set[str]] = None,
    max_entries_per_group: Optional[int] = None,
) -> Dict[str, Any]:
    pl_catalog_dir = pl_catalog_dir.resolve()
    build_path = pl_catalog_dir / "build.json"
    build = _verified_pl_build(pl_catalog_dir, raw=True)
    first_oid = builder.n_obs
    exact_counts: Dict[str, int] = defaultdict(int)
    typed_counts: Dict[str, int] = defaultdict(int)
    exact_support: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    typed_support: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))

    for part_id, part in enumerate(build["parts"]):
        obs_map: Dict[str, Optional[int]] = {}
        shard_path = pl_catalog_dir / part["file"]
        with closing(sqlite3.connect(shard_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            for row in db.execute("SELECT * FROM observations ORDER BY observation_id"):
                sig = row["chemistry_signature"]
                aa = row["aa"]
                src = json.loads(row["source"])
                pdb_id = str(src.get("pdb_id") or "")
                exact_support[sig][aa].add(pdb_id)
                if groups_filter is not None and sig not in groups_filter and ("e" + sig) not in groups_filter:
                    continue
                if max_entries_per_group is not None and exact_counts[sig] >= int(max_entries_per_group):
                    continue
                if aa not in CANONICAL:
                    obs_map[row["observation_id"]] = None
                    continue
                names = json.loads(row["sidechain_names"])
                local_sc = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                frag_xyz = np.frombuffer(row["fragment_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                contacts = json.loads(row["contacts"]) if row["contacts"] else []
                oid = builder.add_observation(
                    channel=SOURCE_CHANNEL_PL_EXACT,
                    aa=aa,
                    sidechain_names=names,
                    local_sc_xyz=local_sc,
                    c_score=float("nan"),
                    support_count=-1,
                    phi=float(src["phi"]) if src.get("phi") is not None else float("nan"),
                    psi=float(src["psi"]) if src.get("psi") is not None else float("nan"),
                    dssp=str(src.get("dssp") or ""),
                    hbond=False,
                    observation_id=row["observation_id"],
                    pdb_id=pdb_id,
                    contact_annotation={"source_part": part_id, "contacts": contacts, "support_id": row["support_id"]},
                )
                obs_map[row["observation_id"]] = oid
                builder.add_descriptor(
                    f"{SOURCE_CHANNEL_PL_EXACT}:{sig}",
                    channel=SOURCE_CHANNEL_PL_EXACT,
                    signature=sig,
                    descriptor_xyz=frag_xyz,
                    oid=oid,
                    frame_id=-1,
                )
                exact_counts[sig] += 1

            has_roles = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='role_frames'"
            ).fetchone()
            if has_roles:
                for rf in db.execute(
                    "SELECT r.observation_id, r.frame_id, r.role_signature, r.descriptor_xyz, r.aa, "
                    "o.sidechain_names, o.sidechain_xyz, o.source, o.contacts, o.support_id "
                    "FROM role_frames r JOIN observations o USING(observation_id) "
                    "ORDER BY r.observation_id, r.frame_id"
                ):
                    rsig = rf["role_signature"]
                    aa = rf["aa"]
                    src = json.loads(rf["source"])
                    pdb_id = str(src.get("pdb_id") or "")
                    typed_support[rsig][aa].add(pdb_id)
                    if groups_filter is not None and rsig not in groups_filter and ("r" + rsig) not in groups_filter:
                        continue
                    if max_entries_per_group is not None and typed_counts[rsig] >= int(max_entries_per_group):
                        continue
                    if aa not in CANONICAL:
                        continue
                    oid = obs_map.get(rf["observation_id"])
                    if oid is None and rf["observation_id"] not in obs_map:
                        names = json.loads(rf["sidechain_names"])
                        local_sc = np.frombuffer(rf["sidechain_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                        contacts = json.loads(rf["contacts"]) if rf["contacts"] else []
                        oid = builder.add_observation(
                            channel=SOURCE_CHANNEL_PL_TYPED,
                            aa=aa,
                            sidechain_names=names,
                            local_sc_xyz=local_sc,
                            c_score=float("nan"),
                            support_count=-1,
                            phi=float(src["phi"]) if src.get("phi") is not None else float("nan"),
                            psi=float(src["psi"]) if src.get("psi") is not None else float("nan"),
                            dssp=str(src.get("dssp") or ""),
                            hbond=False,
                            observation_id=rf["observation_id"],
                            pdb_id=pdb_id,
                            contact_annotation={"source_part": part_id, "contacts": contacts, "support_id": rf["support_id"]},
                        )
                        obs_map[rf["observation_id"]] = oid
                    if oid is None:
                        continue
                    desc_xyz = np.frombuffer(rf["descriptor_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                    builder.add_descriptor(
                        f"{SOURCE_CHANNEL_PL_TYPED}:{rsig}",
                        channel=SOURCE_CHANNEL_PL_TYPED,
                        signature=rsig,
                        descriptor_xyz=desc_xyz,
                        oid=oid,
                        frame_id=int(rf["frame_id"]),
                    )
                    typed_counts[rsig] += 1

    for sig, aa_map in exact_support.items():
        builder.set_support(f"{SOURCE_CHANNEL_PL_EXACT}:{sig}", {aa: len(pdbs) for aa, pdbs in aa_map.items()})
    for rsig, aa_map in typed_support.items():
        builder.set_support(f"{SOURCE_CHANNEL_PL_TYPED}:{rsig}", {aa: len(pdbs) for aa, pdbs in aa_map.items()})

    return {
        "pl_catalog": str(pl_catalog_dir),
        "parts": build["parts"],
        "build_sha256": _sha256_file(build_path),
        "observations_ingested": builder.n_obs - first_oid,
    }


# ---------------------------------------------------------------------------
# Tier-0 Offline PL Curation & 0.5 A SE(3) Clustering
# ---------------------------------------------------------------------------

_TIER0_CHI1_ATOM: Dict[str, str] = {
    "C": "SG", "D": "CG", "E": "CG", "F": "CG", "H": "CG", "I": "CG1",
    "K": "CG", "L": "CG", "M": "CG", "N": "CG", "P": "CG", "Q": "CG",
    "R": "CG", "S": "OG", "T": "OG1", "V": "CG1", "W": "CG", "Y": "CG",
}
_TIER0_CHI2_ATOMS: Dict[str, Tuple[str, str]] = {
    "D": ("CG", "OD1"), "E": ("CG", "CD"), "F": ("CG", "CD1"), "H": ("CG", "ND1"),
    "I": ("CG1", "CD1"), "K": ("CG", "CD"), "L": ("CG", "CD1"), "M": ("CG", "SD"),
    "N": ("CG", "OD1"), "Q": ("CG", "CD"), "R": ("CG", "CD"), "W": ("CG", "CD1"),
    "Y": ("CG", "CD1"),
}
_TIER0_CHI2_SP3 = frozenset(("E", "I", "K", "L", "M", "Q", "R"))
_TIER0_CHI2_SYM_RING = frozenset(("F", "Y"))
_TIER0_STAGGERED_WELLS = (-60.0, 60.0, 180.0)
_TIER0_PRO_WELLS = (-25.0, 25.0)
_TIER0_SYM_RING_WELLS = (-90.0, 90.0)

_TIER0_POLAR_INTERACTION_KINDS = frozenset((
    "compatible_polar_proximity",
    "hbond",
    "hydrogen_bond",
    "polar",
    "polar_proximity",
    "salt_bridge",
    "electrostatic",
    "halogen_bond",
    "metal_coordination",
))

_TIER0_BUFFER_ADDITIVES = frozenset((
    "GOL", "EDO", "SO4", "PO4", "PEG", "PGE", "PE4", "1PE", "P6G", "MPD", "DMS",
    "ACT", "ACY", "CIT", "TRS", "EPE", "MES", "FMT", "IMD", "ACE", "BME", "IPA",
    "EOH", "MOH", "NO3", "CO3", "SCN", "IOD", "BR", "CL", "F", "NA", "K", "MG",
    "CA", "ZN", "MN", "FE", "FE2", "CU", "CO", "NI", "CD", "HG", "PT", "AU",
    "BA", "SR", "CS", "RB", "LI", "AL", "PB", "AG", "XE", "KR", "AR", "NH4",
    "UNX", "UNL", "HOH", "DOD", "SUL", "TAR", "TLA", "MLA", "FLC", "PG4", "2PE",
    "7PE", "PE8", "P33", "PG0", "C8E", "LDA", "BOG", "LMT", "DDQ", "OLA",
))

_TIER0_N_CANON = (
    1.458 * math.cos(math.radians(111.2)),
    1.458 * math.sin(math.radians(111.2)),
    0.0,
)
_TIER0_CA_CANON = (0.0, 0.0, 0.0)
_NEIGHBOR_27 = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
)

_SPILL_HDR = struct.Struct("=HBBiiHH?ffBHH")
_CLUST_ENTRY_HDR = struct.Struct("=HBHI")
_CLUST_MEDOID_HDR = struct.Struct("=BiiH?ffBdiHH")
_CHANNEL_FROM_CODE = {code: name for name, code in CHANNEL_CODES.items()}


def _dihedral_deg_scalar(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
    p3: Tuple[float, float, float],
) -> float:
    """Fast scalar dihedral angle in degrees [-180, 180]."""
    b0x, b0y, b0z = p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]
    b1x, b1y, b1z = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
    b2x, b2y, b2z = p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]
    b1n = math.sqrt(b1x * b1x + b1y * b1y + b1z * b1z)
    if b1n < 1e-12:
        return 0.0
    inv = 1.0 / b1n
    u1x, u1y, u1z = b1x * inv, b1y * inv, b1z * inv
    d0 = b0x * u1x + b0y * u1y + b0z * u1z
    vx, vy, vz = b0x - d0 * u1x, b0y - d0 * u1y, b0z - d0 * u1z
    d2 = b2x * u1x + b2y * u1y + b2z * u1z
    wx, wy, wz = b2x - d2 * u1x, b2y - d2 * u1y, b2z - d2 * u1z
    x = vx * wx + vy * wy + vz * wz
    cx = u1y * vz - u1z * vy
    cy = u1z * vx - u1x * vz
    cz = u1x * vy - u1y * vx
    y = cx * wx + cy * wy + cz * wz
    return math.degrees(math.atan2(y, x))


def _circ_min_dist(angle: float, wells: Tuple[float, ...]) -> float:
    best = 180.0
    for w in wells:
        diff = abs((angle - w + 180.0) % 360.0 - 180.0)
        if diff < best:
            best = diff
    return best


def _valid_tier0_rotamer(
    aa: str,
    sc_names: Sequence[str],
    sc_xyz: np.ndarray,
    bb_blob: Optional[bytes],
) -> bool:
    if aa in ("G", "A"):
        return True
    g_atom = _TIER0_CHI1_ATOM.get(aa)
    if g_atom is None:
        return True
    cb_idx = -1
    g_idx = -1
    for i, nm in enumerate(sc_names):
        if nm == "CB":
            cb_idx = i
        elif nm == g_atom:
            g_idx = i
    if cb_idx < 0 or g_idx < 0:
        return True

    n_pt = _TIER0_N_CANON
    ca_pt = _TIER0_CA_CANON
    if bb_blob and len(bb_blob) >= 24:
        bb = np.frombuffer(bb_blob, dtype="<f4").reshape(-1, 3)
        ca_x, ca_y, ca_z = float(bb[1, 0]), float(bb[1, 1]), float(bb[1, 2])
        if ca_x * ca_x + ca_y * ca_y + ca_z * ca_z < 0.01:
            n_pt = (float(bb[0, 0]), float(bb[0, 1]), float(bb[0, 2]))
            ca_pt = (ca_x, ca_y, ca_z)

    cb_pt = (float(sc_xyz[cb_idx, 0]), float(sc_xyz[cb_idx, 1]), float(sc_xyz[cb_idx, 2]))
    g_pt = (float(sc_xyz[g_idx, 0]), float(sc_xyz[g_idx, 1]), float(sc_xyz[g_idx, 2]))
    chi1 = _dihedral_deg_scalar(n_pt, ca_pt, cb_pt, g_pt)
    wells1 = _TIER0_PRO_WELLS if aa == "P" else _TIER0_STAGGERED_WELLS
    if _circ_min_dist(chi1, wells1) > 30.0:
        return False

    chi2_pair = _TIER0_CHI2_ATOMS.get(aa)
    if chi2_pair is not None and (aa in _TIER0_CHI2_SP3 or aa in _TIER0_CHI2_SYM_RING):
        a1, a2 = chi2_pair
        i1 = g_idx if a1 == g_atom else -1
        i2 = -1
        for i, nm in enumerate(sc_names):
            if i1 < 0 and nm == a1:
                i1 = i
            elif nm == a2:
                i2 = i
        if i1 >= 0 and i2 >= 0:
            p1 = (float(sc_xyz[i1, 0]), float(sc_xyz[i1, 1]), float(sc_xyz[i1, 2]))
            p2 = (float(sc_xyz[i2, 0]), float(sc_xyz[i2, 1]), float(sc_xyz[i2, 2]))
            chi2 = _dihedral_deg_scalar(ca_pt, cb_pt, p1, p2)
            if aa in _TIER0_CHI2_SP3:
                if _circ_min_dist(chi2, _TIER0_STAGGERED_WELLS) > 35.0:
                    return False
            else:
                if _circ_min_dist(chi2, _TIER0_SYM_RING_WELLS) > 45.0:
                    return False
    return True


def _cluster_se3_medoids(X: np.ndarray, n_desc: int, radius: float) -> List[Tuple[int, int]]:
    """Exact spatial-hash greedy leader clustering at RMSD <= radius with real-member medoids.

    By Cauchy-Schwarz, if RMSD([desc_i, sc_i], [desc_j, sc_j]) <= R over K = n_desc + n_sc atoms,
    then ||mean(desc_i) - mean(desc_j)|| <= R * sqrt(K / n_desc). Hashing leader descriptor
    centroids at cell size h = R * sqrt(K / n_desc) and checking all 27 neighbor cells is exact.
    """
    n = int(X.shape[0])
    if n == 0:
        return []
    if n == 1 or radius <= 0.0:
        return [(i, 1) for i in range(n)]

    k_atoms = int(X.shape[1])
    x_flat = np.ascontiguousarray(X, dtype=np.float64).reshape(n, k_atoms * 3)
    thresh_sq = (radius * radius) * float(k_atoms)
    centroids = X[:, :n_desc, :].mean(axis=1, dtype=np.float64)
    cell_h = radius * math.sqrt(float(k_atoms) / float(max(n_desc, 1))) + 1e-9
    grid = np.floor(centroids / cell_h).astype(np.int64)

    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    leader_cap = min(max(64, n), 1024)
    leaders = np.empty((leader_cap, k_atoms * 3), dtype=np.float64)
    n_clusters = 0
    members: List[List[int]] = []

    for i in range(n):
        gx = int(grid[i, 0])
        gy = int(grid[i, 1])
        gz = int(grid[i, 2])
        cands: List[int] = []
        for dx, dy, dz in _NEIGHBOR_27:
            b = buckets.get((gx + dx, gy + dy, gz + dz))
            if b is not None:
                cands.extend(b)

        xi = x_flat[i]
        best_cid = -1
        if cands:
            if len(cands) == 1:
                cid0 = cands[0]
                diff = leaders[cid0] - xi
                if float(np.dot(diff, diff)) <= thresh_sq:
                    best_cid = cid0
            else:
                cand_arr = np.asarray(cands, dtype=np.int64)
                diff = leaders[cand_arr] - xi
                d2 = np.einsum("ij,ij->i", diff, diff)
                min_pos = int(np.argmin(d2))
                if float(d2[min_pos]) <= thresh_sq:
                    best_cid = int(cand_arr[min_pos])

        if best_cid >= 0:
            members[best_cid].append(i)
        else:
            cid = n_clusters
            n_clusters += 1
            if cid >= leader_cap:
                new_cap = leader_cap * 2
                new_leaders = np.empty((new_cap, k_atoms * 3), dtype=np.float64)
                new_leaders[:leader_cap] = leaders
                leaders = new_leaders
                leader_cap = new_cap
            leaders[cid] = xi
            members.append([i])
            cell_key = (gx, gy, gz)
            b = buckets.get(cell_key)
            if b is None:
                buckets[cell_key] = [cid]
            else:
                b.append(cid)

    results: List[Tuple[int, int]] = []
    for mlist in members:
        sz = len(mlist)
        if sz <= 2:
            results.append((mlist[0], sz))
        else:
            idx = np.asarray(mlist, dtype=np.int64)
            pts = x_flat[idx]
            mean_pt = pts.mean(axis=0)
            diff = pts - mean_pt
            d2 = np.einsum("ij,ij->i", diff, diff)
            results.append((int(idx[int(np.argmin(d2))]), sz))
    return results


def _curate_pl_shards_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        worker_idx,
        pl_catalog_str,
        build_snapshot_id,
        part_items,
        spill_dir_str,
        n_partitions,
        groups_filter,
    ) = args
    pl_catalog_dir = Path(pl_catalog_str)
    spill_dir = Path(spill_dir_str)
    spill_dir.mkdir(parents=True, exist_ok=True)
    exact_code = CHANNEL_CODES[SOURCE_CHANNEL_PL_EXACT]
    typed_code = CHANNEL_CODES[SOURCE_CHANNEL_PL_TYPED]

    part_streams = [
        (spill_dir / f"p{pid:02d}.bin").open("wb", buffering=256 * 1024)
        for pid in range(n_partitions)
    ]
    part_id_cache: Dict[str, int] = {}

    def _pid_for(key: str) -> int:
        pid = part_id_cache.get(key)
        if pid is None:
            pid = zlib.crc32(key.encode("utf-8")) % n_partitions
            part_id_cache[key] = pid
        return pid

    verified_sources: List[str] = []
    entry_support: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    stats: Dict[str, int] = {
        "raw_obs": 0,
        "dropped_obs_noncanonical_aa": 0,
        "dropped_obs_buffer_or_ion": 0,
        "dropped_obs_contact": 0,
        "dropped_obs_rotamer": 0,
        "kept_obs": 0,
        "kept_pl_exact_pre_cluster": 0,
        "raw_rf": 0,
        "dropped_rf_obs_filtered": 0,
        "dropped_rf_1pt": 0,
        "dropped_rf_2pt_nonpolar": 0,
        "dropped_rf_plane_neg": 0,
        "kept_pl_typed_pre_cluster": 0,
    }
    pack_hdr = _SPILL_HDR.pack

    try:
        for part_id, part in part_items:
            shard_path = pl_catalog_dir / part["file"]
            if shard_path.stat().st_size != part.get("bytes") or _sha256_file(shard_path) != part.get("sha256"):
                raise ValueError(f"PL shard size or SHA-256 mismatch for {shard_path}")
            with closing(sqlite3.connect(shard_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                metadata = dict(db.execute("SELECT * FROM metadata"))
                if (metadata.get("complete") != "true" or metadata.get("snapshot_id") !=
                        part.get("source_snapshot_id", build_snapshot_id)):
                    raise ValueError(f"incomplete or mismatched PL shard {shard_path}")
                for source_path, in db.execute("SELECT path FROM sources"):
                    verified_sources.append(source_path)

                obs_cols = {row[1] for row in db.execute("PRAGMA table_info(observations)")}
                bb_expr = "protein_backbone_xyz" if "protein_backbone_xyz" in obs_cols else "NULL"
                kept_obs: Dict[str, Tuple[int, bool, float, float, int, str, bytes, bytes, int]] = {}
                for (
                    obs_id, sig, aa, frag_blob, sc_blob, sc_names_json, bb_blob, src_json, contacts_json
                ) in db.execute(
                    f"SELECT observation_id, chemistry_signature, aa, fragment_xyz, sidechain_xyz, "
                    f"sidechain_names, {bb_expr}, source, contacts FROM observations"
                ):
                    stats["raw_obs"] += 1
                    if aa not in CANONICAL:
                        stats["dropped_obs_noncanonical_aa"] += 1
                        continue

                    src = json.loads(src_json)
                    lig_comp = str((src.get("ligand") or {}).get("component") or "")
                    frag_names = src.get("fragment_atom_names")
                    n_frag_pts = len(frag_blob) // 12
                    if (
                        lig_comp in _TIER0_BUFFER_ADDITIVES
                        or (frag_names is not None and len(frag_names) <= 1)
                        or n_frag_pts <= 1
                    ):
                        stats["dropped_obs_buffer_or_ion"] += 1
                        continue

                    contacts = json.loads(contacts_json) if contacts_json else []
                    min_d = 99.0
                    min_polar_d = 99.0
                    has_aromatic_pi = False
                    has_salt = False
                    for c in contacts:
                        d = float(c.get("distance_A", 99.0))
                        if d < min_d:
                            min_d = d
                        ik = str(c.get("interaction_kind") or "").strip().lower()
                        if ik in _TIER0_POLAR_INTERACTION_KINDS:
                            if d < min_polar_d:
                                min_polar_d = d
                        lt = c.get("ligand_center_type") or {}
                        pt = c.get("protein_contact_type") or {}
                        if lt.get("aromatic") and pt.get("aromatic") and d <= 4.0:
                            has_aromatic_pi = True
                        if (lt.get("charge", 0) * pt.get("charge", 0) < 0) and d <= 4.0:
                            has_salt = True

                    f_polar35 = (min_polar_d <= 3.5) or has_salt
                    if not (f_polar35 or has_aromatic_pi or (min_d <= 3.8)):
                        stats["dropped_obs_contact"] += 1
                        continue

                    sc_names = json.loads(sc_names_json)
                    sc_raw = np.frombuffer(sc_blob, dtype="<f4").reshape(-1, 3)
                    if not np.isfinite(sc_raw).all():
                        raise ValueError("non-finite sidechain coordinates")
                    if not _valid_tier0_rotamer(aa, sc_names, sc_raw, bb_blob):
                        stats["dropped_obs_rotamer"] += 1
                        continue

                    stats["kept_obs"] += 1
                    n_sc = len(sc_names)
                    if n_sc > 1:
                        order = sorted(range(n_sc), key=lambda idx: str(sc_names[idx]))
                        ordered_names = [str(sc_names[i]) for i in order]
                        sc_sorted = np.ascontiguousarray(sc_raw[order], dtype=np.float32)
                    elif n_sc == 1:
                        ordered_names = [str(sc_names[0])]
                        sc_sorted = np.ascontiguousarray(sc_raw, dtype=np.float32)
                    else:
                        ordered_names = []
                        sc_sorted = np.empty((0, 3), dtype=np.float32)

                    layout_bytes = "\x00".join(ordered_names).encode("utf-8")
                    sc_f32_bytes = sc_sorted.tobytes()
                    pdb_id = str(src.get("pdb_id") or "")
                    phi = float(src["phi"]) if src.get("phi") is not None else float("nan")
                    psi = float(src["psi"]) if src.get("psi") is not None else float("nan")
                    dssp_s = str(src.get("dssp") or "").strip()[:1]
                    dssp_ord = ord(dssp_s) if dssp_s and ord(dssp_s) < 128 else 0
                    aa_ord = ord(aa)
                    kept_obs[obs_id] = (aa_ord, f_polar35, phi, psi, dssp_ord, pdb_id, layout_bytes, sc_f32_bytes, n_sc)

                    exact_key = f"{SOURCE_CHANNEL_PL_EXACT}:{sig}"
                    entry_support[exact_key][aa].add(pdb_id)
                    if groups_filter is not None and sig not in groups_filter and ("e" + sig) not in groups_filter:
                        continue
                    frag_arr = np.frombuffer(frag_blob, dtype="<f4").reshape(-1, 3)
                    if not np.isfinite(frag_arr).all():
                        raise ValueError(f"non-finite descriptor in {exact_key}")
                    frag_f32_bytes = np.ascontiguousarray(frag_arr, dtype=np.float32).tobytes()
                    key_bytes = exact_key.encode("utf-8")
                    obs_id_bytes = str(obs_id).encode("utf-8")
                    stream = part_streams[_pid_for(exact_key)]
                    stream.write(pack_hdr(
                        len(key_bytes), exact_code, aa_ord, part_id, -1,
                        n_frag_pts, n_sc, f_polar35, phi, psi, dssp_ord,
                        len(obs_id_bytes), len(layout_bytes),
                    ))
                    stream.write(key_bytes)
                    stream.write(obs_id_bytes)
                    stream.write(layout_bytes)
                    stream.write(frag_f32_bytes)
                    stream.write(sc_f32_bytes)
                    stats["kept_pl_exact_pre_cluster"] += 1

                has_roles = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='role_frames'"
                ).fetchone()
                if has_roles:
                    rf_cols = {row[1] for row in db.execute("PRAGMA table_info(role_frames)")}
                    dk_expr = "descriptor_kind" if "descriptor_kind" in rf_cols else "''"
                    defn_expr = "definition" if "definition" in rf_cols else "NULL"
                    for obs_id, frame_id, rsig, dkind, desc_blob, defn_json in db.execute(
                        f"SELECT observation_id, frame_id, role_signature, {dk_expr}, "
                        f"descriptor_xyz, {defn_expr} FROM role_frames"
                    ):
                        stats["raw_rf"] += 1
                        info = kept_obs.get(obs_id)
                        if info is None:
                            stats["dropped_rf_obs_filtered"] += 1
                            continue
                        n_pts = len(desc_blob) // 12
                        if dkind == "contact_point_v1" or n_pts <= 1:
                            stats["dropped_rf_1pt"] += 1
                            continue
                        aa_ord, f_polar35, phi, psi, dssp_ord, pdb_id, layout_bytes, sc_f32_bytes, n_sc = info
                        if dkind == "contact_axis_v1" or n_pts == 2:
                            if not f_polar35:
                                stats["dropped_rf_2pt_nonpolar"] += 1
                                continue
                        elif dkind == "contact_plane_v1" or n_pts >= 3:
                            if defn_json and "-1" in defn_json:
                                defn = json.loads(defn_json)
                                if int(defn.get("plane_sign", 1)) != 1:
                                    stats["dropped_rf_plane_neg"] += 1
                                    continue

                        typed_key = f"{SOURCE_CHANNEL_PL_TYPED}:{rsig}"
                        entry_support[typed_key][chr(aa_ord)].add(pdb_id)
                        if groups_filter is not None and rsig not in groups_filter and ("r" + rsig) not in groups_filter:
                            continue
                        desc_arr = np.frombuffer(desc_blob, dtype="<f4").reshape(-1, 3)
                        if not np.isfinite(desc_arr).all():
                            raise ValueError(f"non-finite descriptor in {typed_key}")
                        desc_f32_bytes = np.ascontiguousarray(desc_arr, dtype=np.float32).tobytes()
                        key_bytes = typed_key.encode("utf-8")
                        obs_id_bytes = str(obs_id).encode("utf-8")
                        stream = part_streams[_pid_for(typed_key)]
                        stream.write(pack_hdr(
                            len(key_bytes), typed_code, aa_ord, part_id, int(frame_id),
                            n_pts, n_sc, f_polar35, phi, psi, dssp_ord,
                            len(obs_id_bytes), len(layout_bytes),
                        ))
                        stream.write(key_bytes)
                        stream.write(obs_id_bytes)
                        stream.write(layout_bytes)
                        stream.write(desc_f32_bytes)
                        stream.write(sc_f32_bytes)
                        stats["kept_pl_typed_pre_cluster"] += 1
    finally:
        for s in part_streams:
            s.close()

    return {
        "worker_idx": worker_idx,
        "verified_sources": verified_sources,
        "entry_support": {k: dict(v) for k, v in entry_support.items()},
        "stats": stats,
    }


def _cluster_partition_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        pid,
        spill_paths_str,
        out_path_str,
        pruned_exact_keys,
        cluster_radius_A,
        max_entries_per_group,
    ) = args
    pruned_set = set(pruned_exact_keys)
    unpack_hdr = _SPILL_HDR.unpack_from
    hdr_size = _SPILL_HDR.size

    # entry_key -> (ch_code, n_desc, {(aa_ord, layout_bytes, n_sc): [record, ...]})
    entries: Dict[str, Tuple[int, int, Dict[Tuple[int, bytes, int], List[Tuple[Any, ...]]]]] = {}
    pruned_records = 0

    for sp_str in spill_paths_str:
        sp = Path(sp_str)
        if not sp.is_file() or sp.stat().st_size == 0:
            continue
        buf = sp.read_bytes()
        pos = 0
        total = len(buf)
        while pos < total:
            (
                key_len, ch_code, aa_ord, part_id, frame_id,
                n_desc, n_sc, hbond, phi, psi, dssp_ord,
                obs_id_len, layout_len,
            ) = unpack_hdr(buf, pos)
            pos += hdr_size
            key = buf[pos:pos + key_len].decode("utf-8")
            pos += key_len
            obs_id_bytes = buf[pos:pos + obs_id_len]
            pos += obs_id_len
            layout_bytes = buf[pos:pos + layout_len]
            pos += layout_len
            desc_nbytes = n_desc * 12
            desc_bytes = buf[pos:pos + desc_nbytes]
            pos += desc_nbytes
            sc_nbytes = n_sc * 12
            sc_bytes = buf[pos:pos + sc_nbytes]
            pos += sc_nbytes

            if key in pruned_set:
                pruned_records += 1
                continue

            entry = entries.get(key)
            if entry is None:
                groups_map: Dict[Tuple[int, bytes, int], List[Tuple[Any, ...]]] = {}
                entries[key] = (ch_code, n_desc, groups_map)
            else:
                groups_map = entry[2]
            gkey = (aa_ord, layout_bytes, n_sc)
            recs = groups_map.get(gkey)
            rec = (obs_id_bytes, frame_id, part_id, hbond, phi, psi, dssp_ord, desc_bytes, sc_bytes)
            if recs is None:
                groups_map[gkey] = [rec]
            else:
                recs.append(rec)
        sp.unlink(missing_ok=True)

    out_path = Path(out_path_str)
    pack_entry = _CLUST_ENTRY_HDR.pack
    pack_medoid = _CLUST_MEDOID_HDR.pack
    kept_entries = 0
    kept_clusters = 0
    kept_exact_clusters = 0
    kept_typed_clusters = 0
    exact_code = CHANNEL_CODES[SOURCE_CHANNEL_PL_EXACT]

    with out_path.open("wb", buffering=1 << 20) as out:
        for key in sorted(entries):
            ch_code, n_desc, groups_map = entries.pop(key)
            # First pass: cluster every (aa, layout) group in this entry_key
            raw_medoids: List[Tuple[int, bytes, int, Tuple[Any, ...], int]] = []
            total_entry_obs = 0
            for gkey in sorted(groups_map):
                aa_ord, layout_bytes, n_sc = gkey
                recs = groups_map[gkey]
                recs.sort(key=lambda r: (r[0], r[1]))
                n_rec = len(recs)
                total_entry_obs += n_rec
                if n_rec == 1 or cluster_radius_A <= 0.0:
                    for rec in recs:
                        raw_medoids.append((aa_ord, layout_bytes, n_sc, rec, 1))
                else:
                    k_atoms = n_desc + n_sc
                    X = np.empty((n_rec, k_atoms, 3), dtype=np.float64)
                    for i, rec in enumerate(recs):
                        X[i, :n_desc, :] = np.frombuffer(rec[7], dtype=np.float32).reshape(n_desc, 3)
                        if n_sc > 0:
                            X[i, n_desc:, :] = np.frombuffer(rec[8], dtype=np.float32).reshape(n_sc, 3)
                    for med_idx, sz in _cluster_se3_medoids(X, n_desc, cluster_radius_A):
                        raw_medoids.append((aa_ord, layout_bytes, n_sc, recs[med_idx], sz))

            n_clusters = len(raw_medoids)
            if n_clusters == 0:
                continue
            expected = float(total_entry_obs) / float(n_clusters)
            if max_entries_per_group is not None and n_clusters > max_entries_per_group:
                raw_medoids.sort(key=lambda item: (-item[4], item[3][0], item[3][1]))
                raw_medoids = raw_medoids[:max_entries_per_group]

            key_bytes = key.encode("utf-8")
            out.write(pack_entry(len(key_bytes), ch_code, n_desc, len(raw_medoids)))
            out.write(key_bytes)
            for aa_ord, layout_bytes, n_sc, rec, sz in raw_medoids:
                obs_id_bytes, frame_id, part_id, hbond, phi, psi, dssp_ord, desc_bytes, sc_bytes = rec
                c_score = math.log(float(sz) / expected)
                out.write(pack_medoid(
                    aa_ord, part_id, frame_id, n_sc, hbond, phi, psi, dssp_ord,
                    c_score, sz, len(obs_id_bytes), len(layout_bytes),
                ))
                out.write(obs_id_bytes)
                out.write(layout_bytes)
                out.write(desc_bytes)
                out.write(sc_bytes)

            kept_entries += 1
            kept_clusters += len(raw_medoids)
            if ch_code == exact_code:
                kept_exact_clusters += len(raw_medoids)
            else:
                kept_typed_clusters += len(raw_medoids)

    return {
        "pid": pid,
        "pruned_records": pruned_records,
        "kept_entries": kept_entries,
        "kept_clusters": kept_clusters,
        "kept_exact_clusters": kept_exact_clusters,
        "kept_typed_clusters": kept_typed_clusters,
    }


def _ingest_pl_curated(
    builder: _UnifiedBuilder,
    pl_catalog_dir: Path,
    *,
    groups_filter: Optional[Set[str]] = None,
    max_entries_per_group: Optional[int] = None,
    cluster_radius_A: float = 0.5,
    prune_pl_exact_max_support: int = 10,
    workers: int = 1,
) -> Dict[str, Any]:
    pl_catalog_dir = pl_catalog_dir.resolve()
    build_path = pl_catalog_dir / "build.json"
    build, remaining = _load_pl_build_and_remaining(pl_catalog_dir)
    parts = build["parts"]
    first_oid = builder.n_obs

    eff_workers = max(1, min(int(workers), len(parts)))
    n_partitions = 64 if len(parts) > 64 else max(1, min(8, len(parts)))
    stage_dir = builder.directory / "tier0_pl"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: parallel cryptographic shard verification + Tier-0 curation + partitioned spill
    worker_batches: List[List[Tuple[int, Dict[str, Any]]]] = [[] for _ in range(eff_workers)]
    for part_id, part in enumerate(parts):
        worker_batches[part_id % eff_workers].append((part_id, part))

    stage1_tasks = [
        (
            w_idx,
            str(pl_catalog_dir),
            build["snapshot_id"],
            batch,
            str(stage_dir / f"spill_w{w_idx}"),
            n_partitions,
            groups_filter,
        )
        for w_idx, batch in enumerate(worker_batches)
        if batch
    ]
    if len(stage1_tasks) == 1:
        stage1_results = [_curate_pl_shards_worker(stage1_tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(stage1_tasks)) as pool:
            stage1_results = list(pool.map(_curate_pl_shards_worker, stage1_tasks))

    # Reconcile source inventory + merge curated PDB support across shards
    merged_support_pdbs: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    curation_stats: Dict[str, int] = defaultdict(int)
    for res in stage1_results:
        for source_path in res["verified_sources"]:
            if source_path not in remaining:
                raise ValueError(f"Unexpected or duplicate PL source in shard inventory: {source_path}")
            remaining.remove(source_path)
        for key, aa_map in res["entry_support"].items():
            dst = merged_support_pdbs[key]
            for aa, pdbs in aa_map.items():
                dst[aa].update(pdbs)
        for sk, sv in res["stats"].items():
            curation_stats[sk] += int(sv)
    if remaining:
        raise ValueError("PL shard source inventory does not cover the pinned manifest")

    entry_support_counts: Dict[str, Dict[str, int]] = {
        key: {aa: len(pdbs) for aa, pdbs in aa_map.items()}
        for key, aa_map in merged_support_pdbs.items()
    }
    del merged_support_pdbs

    # Stage 2: prune rare PL_exact entries with sum(support_aa) <= prune_pl_exact_max_support
    exact_prefix = f"{SOURCE_CHANNEL_PL_EXACT}:"
    pruned_exact_keys: Set[str] = set()
    if prune_pl_exact_max_support > 0:
        for key, smap in entry_support_counts.items():
            if key.startswith(exact_prefix) and sum(smap.values()) <= prune_pl_exact_max_support:
                pruned_exact_keys.add(key)
    curation_stats["pruned_pl_exact_entries"] = len(pruned_exact_keys)

    # Stage 3: parallel per-partition exact 0.5 A SE(3) clustering + medoid selection
    active_w_indices = [res["worker_idx"] for res in stage1_results]
    stage3_tasks = [
        (
            pid,
            [str(stage_dir / f"spill_w{w}" / f"p{pid:02d}.bin") for w in active_w_indices],
            str(stage_dir / f"clustered_p{pid:02d}.bin"),
            pruned_exact_keys,
            float(cluster_radius_A),
            max_entries_per_group,
        )
        for pid in range(n_partitions)
    ]
    stage3_workers = max(1, min(int(workers), n_partitions))
    if stage3_workers == 1 or n_partitions == 1:
        stage3_results = [_cluster_partition_worker(t) for t in stage3_tasks]
    else:
        with ProcessPoolExecutor(max_workers=stage3_workers) as pool:
            stage3_results = list(pool.map(_cluster_partition_worker, stage3_tasks))

    for res in stage3_results:
        curation_stats["pruned_pl_exact_descriptors"] += int(res["pruned_records"])
        curation_stats["kept_entries"] += int(res["kept_entries"])
        curation_stats["kept_clusters"] += int(res["kept_clusters"])
        curation_stats["kept_pl_exact_clusters"] += int(res["kept_exact_clusters"])
        curation_stats["kept_pl_typed_clusters"] += int(res["kept_typed_clusters"])

    # Stage 4: stream clustered medoids into _UnifiedBuilder via batched writes
    n_parts = len(parts)
    part_blobs = [f'{{"source_part":{p}}}'.encode("ascii") for p in range(n_parts)]
    part_lens = np.array([len(b) for b in part_blobs], dtype=np.int64)
    layout_cache: Dict[Tuple[int, bytes], int] = {}
    unpack_entry = _CLUST_ENTRY_HDR.unpack_from
    entry_hdr_size = _CLUST_ENTRY_HDR.size
    unpack_medoid = _CLUST_MEDOID_HDR.unpack_from
    medoid_hdr_size = _CLUST_MEDOID_HDR.size

    for pid in range(n_partitions):
        cpath = stage_dir / f"clustered_p{pid:02d}.bin"
        if not cpath.is_file() or cpath.stat().st_size == 0:
            cpath.unlink(missing_ok=True)
            continue
        buf = cpath.read_bytes()
        pos = 0
        total = len(buf)
        while pos < total:
            key_len, ch_code, n_desc, m = unpack_entry(buf, pos)
            pos += entry_hdr_size
            entry_key = buf[pos:pos + key_len].decode("utf-8")
            pos += key_len
            channel = _CHANNEL_FROM_CODE[ch_code]
            signature = entry_key.split(":", 1)[1]

            ch_arr = np.full(m, ch_code, dtype=np.uint8)
            layout_arr = np.empty(m, dtype=np.uint32)
            aa_arr = np.empty(m, dtype="U1")
            c_score_arr = np.empty(m, dtype=np.float64)
            sup_arr = np.empty(m, dtype=np.int32)
            phi_arr = np.empty(m, dtype=np.float64)
            psi_arr = np.empty(m, dtype=np.float64)
            dssp_arr = np.empty(m, dtype="U1")
            hbond_arr = np.empty(m, dtype=bool)
            pdb_arr = np.full(m, "", dtype="U12")
            frame_arr = np.empty(m, dtype=np.int32)
            sc_len_arr = np.empty(m, dtype=np.int64)
            id_len_arr = np.empty(m, dtype=np.int64)
            part_arr = np.empty(m, dtype=np.int64)
            desc_arr = np.empty((m, n_desc, 3), dtype=np.float32)

            id_chunks: List[bytes] = []
            sc_chunks: List[bytes] = []
            desc_nbytes = n_desc * 12

            for i in range(m):
                (
                    aa_ord, part_id, frame_id, n_sc, hbond, phi, psi, dssp_ord,
                    c_score, sup_cnt, obs_id_len, layout_len,
                ) = unpack_medoid(buf, pos)
                pos += medoid_hdr_size
                obs_id_b = buf[pos:pos + obs_id_len]
                pos += obs_id_len
                layout_b = buf[pos:pos + layout_len]
                pos += layout_len
                desc_b = buf[pos:pos + desc_nbytes]
                pos += desc_nbytes
                sc_nbytes = n_sc * 12
                sc_b = buf[pos:pos + sc_nbytes]
                pos += sc_nbytes

                lkey = (aa_ord, layout_b)
                lid = layout_cache.get(lkey)
                if lid is None:
                    aa_char = chr(aa_ord)
                    names = layout_b.decode("utf-8").split("\x00") if layout_b else []
                    lid = builder._layout_id(aa_char, names)
                    layout_cache[lkey] = lid

                layout_arr[i] = lid
                aa_arr[i] = chr(aa_ord)
                c_score_arr[i] = c_score
                sup_arr[i] = sup_cnt
                phi_arr[i] = phi
                psi_arr[i] = psi
                dssp_arr[i] = chr(dssp_ord) if dssp_ord else ""
                hbond_arr[i] = hbond
                frame_arr[i] = frame_id
                sc_len_arr[i] = n_sc * 3
                id_len_arr[i] = obs_id_len
                part_arr[i] = part_id
                desc_arr[i] = np.frombuffer(desc_b, dtype=np.float32).reshape(n_desc, 3)
                id_chunks.append(obs_id_b)
                if sc_nbytes:
                    sc_chunks.append(sc_b)

            sc_all = (
                np.frombuffer(b"".join(sc_chunks), dtype=np.float32)
                if sc_chunks else np.empty(0, dtype=np.float32)
            )
            contact_bytes = b"".join(part_blobs[int(p)] for p in part_arr.tolist())
            contact_lengths = part_lens[part_arr]

            batch_first = builder.add_observations_batch(
                channel=ch_arr,
                layout=layout_arr,
                aa=aa_arr,
                sc_xyz=sc_all,
                sc_lengths=sc_len_arr,
                c_score=c_score_arr,
                support_count=sup_arr,
                phi=phi_arr,
                psi=psi_arr,
                dssp=dssp_arr,
                hbond=hbond_arr,
                pdb_id=pdb_arr,
                id_bytes=b"".join(id_chunks),
                id_lengths=id_len_arr,
                contact_bytes=contact_bytes,
                contact_lengths=contact_lengths,
            )
            obs_ids = batch_first + np.arange(m, dtype=np.int64)
            builder.write_entry_direct(
                entry_key,
                channel=channel,
                signature=signature,
                descriptor_xyz=desc_arr,
                obs_ids=obs_ids,
                frame_ids=frame_arr,
                support=entry_support_counts.get(entry_key),
            )
        cpath.unlink(missing_ok=True)

    shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "pl_catalog": str(pl_catalog_dir),
        "parts": parts,
        "build_sha256": _sha256_file(build_path),
        "observations_ingested": builder.n_obs - first_oid,
        "tier0_curation": {
            "enabled": True,
            "cluster_radius_A": float(cluster_radius_A),
            "prune_pl_exact_max_support": int(prune_pl_exact_max_support),
            "stats": dict(sorted(curation_stats.items())),
        },
    }


def compile_unified_catalog(
    output_dir: Union[str, Path],
    *,
    combs_catalog: Optional[Union[str, Path]] = None,
    pl_catalog: Optional[Union[str, Path]] = None,
    compiled_pl_catalog: Optional[Union[str, Path]] = None,
    groups: Optional[Iterable[str]] = None,
    max_entries_per_group: Optional[int] = None,
    descriptor_dtype: str = "float64",
    sidechain_dtype: Optional[str] = None,
    omit_empty_pdb_id: Optional[bool] = None,
    curate_tier0: bool = False,
    cluster_radius_A: float = 0.5,
    prune_pl_exact_max_support: int = 10,
    workers: int = 1,
) -> Dict[str, Any]:
    """Compile optional COMBS and/or PL catalogs into a single `vdm-unified-catalog-v1` directory."""
    if combs_catalog is None and pl_catalog is None:
        raise ValueError("compile_unified_catalog requires at least one of combs_catalog or pl_catalog")
    if compiled_pl_catalog is not None and pl_catalog is None:
        raise ValueError("compiled_pl_catalog requires pl_catalog")
    if max_entries_per_group is not None and int(max_entries_per_group) < 1:
        raise ValueError("max_entries_per_group must be a positive integer")
    if float(cluster_radius_A) < 0.0:
        raise ValueError("cluster_radius_A must be non-negative")
    if int(prune_pl_exact_max_support) < 0:
        raise ValueError("prune_pl_exact_max_support must be non-negative")
    if int(workers) < 1:
        raise ValueError("workers must be a positive integer")

    eff_sc_dtype = sidechain_dtype if sidechain_dtype is not None else ("float32" if curate_tier0 else "float64")
    eff_omit_pdb = bool(omit_empty_pdb_id) if omit_empty_pdb_id is not None else bool(curate_tier0)

    started = time.perf_counter()
    groups_filter = set(groups) if groups is not None else None
    destination = Path(output_dir).resolve()
    if destination.exists() or destination.with_name(destination.name + ".building").exists():
        raise FileExistsError(f"unified catalog output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work, closing(
        _UnifiedBuilder(
            Path(work),
            descriptor_dtype=descriptor_dtype,
            sidechain_dtype=eff_sc_dtype,
            omit_empty_pdb_id=eff_omit_pdb,
        )
    ) as builder:
        source_receipts: Dict[str, Any] = {}

        if combs_catalog is not None:
            source_receipts["combs"] = _ingest_combs_catalog(
                builder,
                Path(combs_catalog),
                groups_filter=groups_filter,
                max_entries_per_group=max_entries_per_group,
            )

        if pl_catalog is not None:
            if curate_tier0:
                source_receipts["pl"] = _ingest_pl_curated(
                    builder,
                    Path(pl_catalog),
                    groups_filter=groups_filter,
                    max_entries_per_group=max_entries_per_group,
                    cluster_radius_A=float(cluster_radius_A),
                    prune_pl_exact_max_support=int(prune_pl_exact_max_support),
                    workers=int(workers),
                )
            elif compiled_pl_catalog is not None:
                source_receipts["pl"] = _ingest_pl_compiled(
                    builder,
                    Path(pl_catalog),
                    Path(compiled_pl_catalog),
                    groups_filter=groups_filter,
                    max_entries_per_group=max_entries_per_group,
                )
            else:
                source_receipts["pl"] = _ingest_pl_raw(
                    builder,
                    Path(pl_catalog),
                    groups_filter=groups_filter,
                    max_entries_per_group=max_entries_per_group,
                )

        return builder.write(Path(output_dir), source_receipts, started)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile COMBS and/or PL catalogs into a unified vdm-unified-catalog-v1 directory"
    )
    parser.add_argument("--combs_catalog", type=Path, default=None, help="Path to combs-immutable-arrays-v1 directory")
    parser.add_argument("--pl_catalog", type=Path, default=None, help="Path to protein-ligand-contact-v1 directory")
    parser.add_argument("--compiled_pl_catalog", type=Path, default=None, help="Path to vdm.pl-descriptors.v1 directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for vdm-unified-catalog-v1")
    parser.add_argument("--groups", type=str, default=None, help="Comma-separated CG names or PL signatures to include")
    parser.add_argument("--max_entries_per_group", type=int, default=None, help="Cap descriptors per group (for canary builds)")
    parser.add_argument("--descriptor_dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument(
        "--sidechain_dtype", "--sidechain-dtype",
        dest="sidechain_dtype", choices=("float64", "float32"), default=None,
        help="Storage dtype for obs_sc_xyz.npy (default: float32 with --curate_tier0, else float64)",
    )
    parser.add_argument(
        "--curate_tier0", "--curate-tier0",
        dest="curate_tier0", action="store_true",
        help="Enable Tier-0 PL curation, plane_sign dedup, rare PL_exact pruning, and SE(3) clustering",
    )
    parser.add_argument(
        "--cluster_radius", "--cluster-radius",
        dest="cluster_radius", type=float, default=0.5,
        help="SE(3) greedy-leader clustering RMSD radius in Angstroms for --curate_tier0 (default: 0.5)",
    )
    parser.add_argument(
        "--prune_pl_exact_max_support", "--prune-pl-exact-max-support",
        dest="prune_pl_exact_max_support", type=int, default=10,
        help="Prune PL_exact entries with sum(support_aa) <= N under --curate_tier0 (default: 10)",
    )
    parser.add_argument(
        "--omit_empty_pdb_id", "--omit-empty-pdb-id",
        dest="omit_empty_pdb_id", action="store_true", default=None,
        help="Omit obs_pdb_id.npy when all obs_pdb_id strings are empty (default: enabled with --curate_tier0)",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel worker processes for --curate_tier0 shard curation and clustering (default: 1)",
    )
    args = parser.parse_args(argv)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()] if args.groups else None
    manifest = compile_unified_catalog(
        args.output_dir,
        combs_catalog=args.combs_catalog,
        pl_catalog=args.pl_catalog,
        compiled_pl_catalog=args.compiled_pl_catalog,
        groups=groups,
        max_entries_per_group=args.max_entries_per_group,
        descriptor_dtype=args.descriptor_dtype,
        sidechain_dtype=args.sidechain_dtype,
        omit_empty_pdb_id=args.omit_empty_pdb_id,
        curate_tier0=args.curate_tier0,
        cluster_radius_A=args.cluster_radius,
        prune_pl_exact_max_support=args.prune_pl_exact_max_support,
        workers=args.workers,
    )
    print(json.dumps({
        "status": "complete",
        "format": manifest["format"],
        "output_dir": str(args.output_dir.resolve()),
        "counts": manifest["counts"],
        "compile_seconds": manifest["compile_seconds"],
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
