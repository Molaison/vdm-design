"""Built-in physical scoring and the optional resident subprocess observer.

Commands are argv arrays and are never interpreted by a shell. Missing observers,
timeouts and malformed replies are errors, not negative scientific observations.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading

from .interaction_contract import ENERGY_POLICY_SHA256, FAST_ENERGY_POLICY_SHA256
from .fast_scorer import FastPhysicalObserver, _canonical_endpoint


PREFIX = "VDM_VALIDATION "
FAST_CONFIG_FIELDS = {
    "binder_chains", "target_chains", "ligand_query_groups", "protein_roles",
    "covalent_bonds", "parent_cache_maxsize", "allow_heuristic_ligand_typing",
}


def _asset(value, name):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict) or (isinstance(value, str) and value.strip()):
        return value
    raise ValueError(f"{name} requires a path or mapping")


def _fast_config(value):
    if not isinstance(value, dict):
        raise ValueError("fast_physical config must be a mapping")
    unknown = set(value) - FAST_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"Unknown fast_physical config fields: {sorted(unknown, key=str)}")
    config = dict(value)
    for name in ("binder_chains", "target_chains"):
        if name in config:
            config[name] = FastPhysicalObserver._validate_chains(name, config[name])
    if set(config.get("binder_chains", ())).intersection(config.get("target_chains", ())):
        raise ValueError("Binder and target chains must be disjoint")
    size = config.get("parent_cache_maxsize", 16)
    if type(size) is not int or size <= 0:
        raise ValueError("parent_cache_maxsize must be a positive integer")
    if type(config.get("allow_heuristic_ligand_typing", False)) is not bool:
        raise ValueError("allow_heuristic_ligand_typing must be boolean")
    if config.get("protein_roles") is not None:
        config["protein_roles"] = _asset(config["protein_roles"], "protein_roles")
    groups = config.get("ligand_query_groups")
    if isinstance(groups, (list, tuple)):
        config["ligand_query_groups"] = [_asset(item, "ligand_query_groups") for item in groups]
    elif isinstance(groups, dict) and not {"atom_types", "groups"}.intersection(groups):
        config["ligand_query_groups"] = {k: _asset(v, "ligand_query_groups") for k, v in groups.items()}
    elif groups is not None:
        config["ligand_query_groups"] = _asset(groups, "ligand_query_groups")
    bonds = config.get("covalent_bonds", ())
    if not isinstance(bonds, (list, tuple)):
        raise ValueError("covalent_bonds must be a sequence of endpoint pairs")
    for bond in bonds:
        if not isinstance(bond, (list, tuple)) or len(bond) != 2:
            raise ValueError("Invalid covalent bond")
        for endpoint in bond:
            chain, _, atom = _canonical_endpoint(endpoint)
            if not isinstance(chain, str) or not chain or not isinstance(atom, str):
                raise ValueError("Invalid covalent endpoint")
    try:
        return json.loads(json.dumps(config, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("fast_physical config must be JSON-compatible") from exc


def configuration(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("interaction_validation must be a configuration mapping")
    mode = value.get("mode", "external")
    if mode == "fast_physical":
        unknown = set(value) - {"mode", "config"}
        if unknown:
            raise ValueError(f"Unknown interaction_validation fields: {sorted(unknown, key=str)}")
        return {"mode": mode, "config": _fast_config(value.get("config", {}))}
    if mode != "external":
        raise ValueError("interaction_validation.mode must be fast_physical or external")
    unknown = set(value) - {"mode", "command", "env", "config", "timeout_seconds"}
    if unknown:
        raise ValueError(f"Unknown interaction_validation fields: {sorted(unknown)}")
    command = value.get("command")
    if (not isinstance(command, (list, tuple)) or not command
            or any(not isinstance(arg, str) or not arg for arg in command)):
        raise ValueError("interaction_validation.command requires a nonempty argv list")
    env, config = value.get("env", {}), value.get("config", {})
    if (not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                        for k, v in env.items()) or not isinstance(config, dict)):
        raise ValueError("Invalid interaction_validation env or config")
    timeout = value.get("timeout_seconds", 120.)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("interaction_validation.timeout_seconds must be finite and positive")
    result = dict(command=list(command), env=dict(env), config=dict(config), timeout_seconds=float(timeout))
    json.dumps(result, allow_nan=False)
    return result


def policy_sha256_for(settings):
    """Resolve normalized observer settings without starting a subprocess."""
    if settings is None or settings.get("mode") == "fast_physical":
        return FAST_ENERGY_POLICY_SHA256
    if settings.get("mode", "external") != "external":
        raise ValueError("Unknown interaction_validation mode")
    return ENERGY_POLICY_SHA256


def open_observer(settings, directory, *, default_fast_config=None):
    """Fill request-specific fast defaults only when opening the observer."""
    settings = configuration(settings)
    if settings is not None and "command" in settings:
        return NativeObserver(settings, directory)
    if settings is None:
        settings = {"mode": "fast_physical", "config": {}}
    defaults = {} if default_fast_config is None else _fast_config(default_fast_config)
    config = {**defaults, **settings["config"]}
    if not {"binder_chains", "target_chains"} <= config.keys():
        raise ValueError("fast_physical requires binder_chains and target_chains")
    observer = FastPhysicalObserver(**config)
    observer.settings = settings
    observer.effective_settings = {"mode": "fast_physical", "config": config}
    observer.policy_sha256 = FAST_ENERGY_POLICY_SHA256
    return observer


class NativeObservationError(RuntimeError):
    """The native observer failed; this is not candidate exhaustion."""


class NativeObserver:
    policy_sha256 = ENERGY_POLICY_SHA256

    def __init__(self, settings, directory):
        self.settings = configuration(settings)
        if self.settings is None or "command" not in self.settings:
            raise ValueError("A native interaction observer is required")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.log_path = directory / "interaction-observer.log"
        self.log = self.log_path.open("a", buffering=1)
        self.process = subprocess.Popen(
            self.settings["command"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1,
            env={**os.environ, **self.settings["env"], "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.responses = queue.Queue()
        self.counter = 0
        self.closed = False
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                if line.startswith(PREFIX):
                    self.responses.put(line[len(PREFIX):])
                else:
                    self.log.write(line)
        finally:
            self.responses.put(None)

    def request(self, *, preview, parent, required_states):
        if self.closed or self.process.poll() is not None:
            raise NativeObservationError(f"Interaction observer is not running; see {self.log_path}")
        self.counter += 1
        request_id = str(self.counter)
        payload = dict(request_id=request_id, preview=str(preview), parent=str(parent),
                       required_states=required_states, config=self.settings["config"])
        try:
            self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
            self.process.stdin.flush()
            raw = self.responses.get(timeout=self.settings["timeout_seconds"])
        except (BrokenPipeError, OSError, queue.Empty) as exc:
            self.close()
            raise NativeObservationError(f"Interaction observer did not complete; see {self.log_path}") from exc
        if raw is None:
            raise NativeObservationError(f"Interaction observer closed before its reply; see {self.log_path}")
        try:
            result = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise NativeObservationError("Malformed native interaction reply") from exc
        if (not isinstance(result, dict) or result.get("request_id") != request_id
                or result.get("status") != "ok" or not isinstance(result.get("observation"), dict)):
            raise NativeObservationError(f"Native interaction observer failed: {result}")
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=5.)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=2.)
        self.process.stdout.close()
        self.log.close()
