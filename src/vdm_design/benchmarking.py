"""Controlled replay of real parent schedules through the public scientific core."""
from __future__ import annotations

from dataclasses import asdict
from contextlib import closing
import cProfile
import json
import os
from pathlib import Path
import platform
import pstats
import sqlite3
import subprocess
import time
import traceback

from .diagnostics import proposal_identity, sampling_summary
from .state import digest, file_reference


def _dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def matched_edit_draw(original, count):
    """Consume the native edit-count RNG decision, then apply the paired control."""
    if type(count) is not int or count < 1:
        raise ValueError("Matched edit count must be a positive integer")

    def draw(rng, limit):
        original(rng, limit)
        if count > limit:
            raise ValueError("Matched edit count exceeds the current mutable-site bound")
        return count
    return draw


def bank_census(path):
    """Post-run census, outside proposal timing; retain producer counter meanings."""
    path = Path(path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        meta = ({key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
                if "metadata" in names else {})
        placements = db.execute("SELECT count(*) FROM placements").fetchone()[0]
        identities = db.execute("SELECT count(*) FROM (SELECT pos,aa FROM placements GROUP BY pos,aa)").fetchone()[0]
        source_ids = (db.execute("SELECT count(DISTINCT source_id) FROM placement_sources").fetchone()[0]
                      if "placement_sources" in names else None)
    return {"bank": str(path), "unique_placements": placements,
            "position_amino_acid_identities": identities, "unique_source_record_ids": source_ids,
            "producer_scan_statistics": meta.get("scan_statistics"),
            "traversal": meta.get("goal_reference", {}).get("traversal"),
            "qualification": "Stored placement/source-record counts describe this materialized page. "
                             "They are not complete-domain observations, feasible sequences or independent sources."}


def run_replay(job_path, trajectory, output, *, arm="baseline", installation_overrides=None,
               force_matched_edits=False, limit=None, profile=False):
    """Execute every selected attempt, persist failures, and publish reproducible receipts.

    The complete recorded parent schedule, mutable masks and seeds are reused.
    Different arms use fresh engine output directories. OS caches are unchanged.
    """
    from .engine import DesignEngine
    from .request import DesignRequest, ProposalInfeasible
    from . import engine as engine_module

    job_path, trajectory, output = Path(job_path), Path(trajectory), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Benchmark output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    job = json.loads(job_path.read_text())
    workload_path, records_path = trajectory / "workload.json", trajectory / "records.jsonl"
    workload = json.loads(workload_path.read_text())
    reference = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    if workload["schedule"] != [r["parent"] for r in reference]:
        raise ValueError("Reference records do not match the frozen parent schedule")
    if "seeds" in workload and workload["seeds"] != [r["seed"] for r in reference]:
        raise ValueError("Reference records do not match the frozen seeds")
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= len(reference):
            raise ValueError("limit must select a nonempty recorded prefix")
        reference = reference[:limit]
    parents = {p["id"]: p for p in workload["parents"]}
    installation = {**job["installation"], **(installation_overrides or {}),
                    "output_dir": str(output / "native")}
    source = Path(engine_module.__file__).resolve()
    git = subprocess.run(["git", "-C", str(source.parent), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(source.parent), "status", "--porcelain"],
                            capture_output=True, text=True)
    core_sources = {str(p.relative_to(source.parent)): file_reference(p)["sha256"]
                    for p in sorted(source.parent.rglob("*.py"))}
    manifest = {
        "schema": "vdm_design.controlled_replay.v1", "arm": arm,
        "job": file_reference(job_path), "workload": file_reference(workload_path),
        "reference_records": file_reference(records_path), "core_entry": file_reference(source),
        "core_commit": git.stdout.strip() if git.returncode == 0 else None,
        "core_sources": core_sources, "core_sources_sha256": digest(core_sources),
        "core_git_status": status.stdout.splitlines() if status.returncode == 0 else None,
        "installation": installation, "force_matched_edits": force_matched_edits,
        "planned_attempts": len(reference), "recorded_attempts": len(workload["schedule"]),
        "recorded_prefix_only": limit is not None, "profile_enabled": profile,
        "host": platform.node(), "python": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "environment": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "timing": "One perf_counter interval around public propose; engine-open and full wall reported separately. "
                  "Fresh engine/banks, OS page cache not cleared. Bank census and physical audits excluded.",
    }
    _dump(output / "manifest.json", manifest)
    profiler = cProfile.Profile() if profile else None
    rows, banks = [], set()
    initialization_failure = abort_failure = None
    first_attempt_latency = first_delivery_latency = None
    current_step = None
    whole_started = time.perf_counter()
    if profiler:
        profiler.enable()
    try:
        try:
            engine = DesignEngine.open(**installation)
        except Exception as exc:
            initialization_failure = {"error_type": type(exc).__name__, "message": str(exc),
                                      "traceback": traceback.format_exc()}
            engine = None
        opened = time.perf_counter() - whole_started
        if engine is not None:
            with engine:
                opened = time.perf_counter() - whole_started
                manifest["backend_source_sha256"] = engine.backend_source_sha256
                manifest["library_references"] = engine.library_references
                original_draw = engine._draw_edit_count
                for old in reference:
                    current_step = old["step"]
                    parent = parents[old["parent"]]
                    request = DesignRequest(**{**job["request"], "structure": parent["path"],
                        "parent_id": old["parent"], "mutable_sites": old["eligible_positions"],
                        "seed": old["seed"], "step": old["step"], "edit_budget": workload["budget"]})
                    parent_ref = file_reference(request.structure)
                    if old.get("parent_sha256") and old["parent_sha256"] != parent_ref["sha256"]:
                        raise ValueError("Frozen parent coordinates changed")
                    forced = None
                    if force_matched_edits and old.get("success", True):
                        forced = old.get("telemetry", {}).get("mutation_count")
                        if type(forced) is not int or not 1 <= forced <= request.edit_budget:
                            raise ValueError("Successful matched reference lacks a valid actual edit count")
                    engine._draw_edit_count = (matched_edit_draw(original_draw, forced)
                                               if forced is not None else original_draw)
                    row = {"arm": arm, "step": old["step"], "parent": old["parent"],
                           "parent_reference": parent_ref, "request": asdict(request),
                           "forced_actual_edits": forced, "cache_state": "unknown"}
                    control_error = None
                    started = time.perf_counter()
                    try:
                        proposal = engine.propose(request)
                    except ProposalInfeasible as exc:
                        seconds = time.perf_counter() - started
                        if first_attempt_latency is None:
                            first_attempt_latency = time.perf_counter() - whole_started
                        row.update(success=False, reason=exc.reason, message=str(exc))
                    except Exception as exc:
                        seconds = time.perf_counter() - started
                        if first_attempt_latency is None:
                            first_attempt_latency = time.perf_counter() - whole_started
                        row.update(success=False, reason="execution_error", message=str(exc),
                                   error_type=type(exc).__name__, traceback=traceback.format_exc())
                    else:
                        delivered_at = time.perf_counter()
                        seconds = delivered_at - started
                        if first_attempt_latency is None:
                            first_attempt_latency = delivered_at - whole_started
                        if forced is not None:
                            parent_sequence = parent.get("seqs", {}).get(request.receptor_chain)
                            if not parent_sequence or len(parent_sequence) != len(proposal.sequence):
                                control_error = "Matched control lacks a same-length frozen parent sequence"
                            else:
                                actual = sum(a != b for a, b in zip(parent_sequence, proposal.sequence))
                                if actual != forced or len(proposal.edits) != forced:
                                    control_error = "Proposal violated the matched actual-edit control"
                        if first_delivery_latency is None and control_error is None:
                            first_delivery_latency = delivered_at - whole_started
                        evidence = proposal.evidence
                        row.update(success=True, sequence=proposal.sequence, edits=proposal.edits,
                                   preview=proposal.preview, evidence=evidence,
                                   cache_state=evidence.get("geometry", "unknown"),
                                   identity=proposal_identity(proposal.sequence,
                                       receptor_chain=request.receptor_chain, edits=proposal.edits))
                        if evidence.get("placement_bank"):
                            banks.add(evidence["placement_bank"])
                        if control_error:
                            row.update(success=False, reason="matched_control_violation", message=control_error)
                    row["seconds"] = seconds
                    rows.append(row)
                    with (output / "records.jsonl").open("a") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    if control_error:
                        raise ValueError(control_error)
    except Exception as exc:
        abort_failure = {"step": current_step, "error_type": type(exc).__name__, "message": str(exc),
                         "traceback": traceback.format_exc()}
    finally:
        wall = time.perf_counter() - whole_started
        if profiler:
            profiler.disable()
            profiler.dump_stats(str(output / "profile.pstats"))
            with (output / "profile.txt").open("w") as stream:
                pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumtime").print_stats(60)
    summary = sampling_summary(rows)
    summary.update(engine_open_seconds=opened, total_wall_seconds=wall,
                   first_attempt_latency_seconds=first_attempt_latency,
                   first_proposal_latency_seconds=first_delivery_latency,
                   execution_errors=sum(r.get("reason") == "execution_error" for r in rows)
                                    + int(initialization_failure is not None) + int(abort_failure is not None),
                   initialization_failure=initialization_failure, abort_failure=abort_failure,
                   unexecuted_attempts=len(reference) - len(rows))
    manifest["completed_attempts"] = len(rows)
    _dump(output / "manifest.json", manifest)
    _dump(output / "summary.json", summary)
    census = []
    for path in sorted(banks):
        try:
            census.append(bank_census(path))
        except Exception as exc:
            census.append({"bank": path, "census_error": str(exc)})
    _dump(output / "banks.json", census)
    return summary
