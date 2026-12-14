#!/usr/bin/env python3
"""Reproduce same-parent, native-validated proposals through the public core API.

This driver never changes the placement bank, mutable mask, sampler, or gates.
The recorded seed schedule selects native first edit-count draws of 1, 2 and 4
for the corresponding budget, so the benchmark covers the requested edit sizes.
A walltime stop is an unfinished computation, never scientific exhaustion.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import signal
import subprocess
import time
import traceback

from vdm_design import DesignEngine, DesignRequest
from vdm_design.request import ProposalInfeasible
from vdm_design.state import digest, file_reference
import vdm_design.engine as engine_module


class WalltimeExpired(BaseException):
    """Operational limit, deliberately outside scientific rejection handling."""


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def next_seed(start, budget):
    seed = start
    while random.Random(seed).randint(1, budget) != budget:
        seed += 1
    return seed, seed - start


def source_receipt():
    source = Path(engine_module.__file__).resolve()
    hashes = {str(p.relative_to(source.parent)): file_reference(p)["sha256"]
              for p in sorted(source.parent.rglob("*.py"))}
    git = subprocess.run(["git", "-C", str(source.parent), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    return {"core_entry": file_reference(source), "core_sources": hashes,
            "core_sources_sha256": digest(hashes),
            "core_commit": git.stdout.strip() if git.returncode == 0 else None,
            "driver": file_reference(__file__)}


def proposal_category(receipt):
    """Classify a delivered receipt without double-counting mixed repairs."""
    if receipt.get("accepted") is not True:
        raise ValueError("Only finally accepted proposals have an output category")
    objectives = {objective for module in receipt["requirements"]["modules"]
                  for objective in module["objectives"]}
    if not objectives or not objectives <= {"claimed_hbonds", "joint_packing", "polar_removal"}:
        raise ValueError("Unrecognized validated proposal objectives")
    interaction = bool(objectives & {"claimed_hbonds", "joint_packing"})
    removal = "polar_removal" in objectives
    return ("mixed_interaction_and_polar_removal" if interaction and removal else
            "interaction_only" if interaction else "polar_removal_only")


def verify_proposal(proposal, request, parent_sequence, delivered):
    receipt = proposal.evidence.get("interaction_validation", {})
    if receipt.get("accepted") is not True:
        raise AssertionError("Delivered proposal lacks an accepted native validation receipt")
    if receipt.get("missing_edges") or len(receipt.get("verified_edges", ())) != receipt.get("declared_edges"):
        raise AssertionError("Not all declared heavy-atom interactions were verified")
    if receipt["audit_delta"]["complex"]["new_unsatisfied"]:
        raise AssertionError("Delivered proposal introduces buried unsatisfied atoms")
    if receipt["hydrogen_optimization"].get("performed") is not True:
        raise AssertionError("Hydrogens were not optimized")
    preview = file_reference(proposal.preview)
    if preview["sha256"] != receipt.get("candidate_structure_sha256"):
        raise AssertionError("Delivered coordinates differ from the natively validated pose")
    if file_reference(request.structure)["sha256"] != receipt.get("parent_structure_sha256"):
        raise AssertionError("Native comparison used a different parent")
    actual = sum(a != b for a, b in zip(parent_sequence, proposal.sequence))
    if len(proposal.sequence) != len(parent_sequence) or actual != len(proposal.edits) or not 1 <= actual <= request.edit_budget:
        raise AssertionError("Delivered edit count differs from the actual sequence")
    if proposal.sequence in delivered:
        raise AssertionError("Same-parent sequence repeated across deliveries or resume")
    return {"actual_edit_count": actual, "preview_identity": preview,
            "proposal_category": proposal_category(receipt),
            "sequence_sha256": hashlib.sha256(proposal.sequence.encode()).hexdigest(),
            "declared_edges": receipt["declared_edges"],
            "verified_edges": len(receipt["verified_edges"]),
            "new_complex_buns": len(receipt["audit_delta"]["complex"]["new_unsatisfied"])}


def run(args):
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh or empty benchmark output directory")
    output.mkdir(parents=True, exist_ok=True)
    job = json.loads(args.job.read_text())
    observer = json.loads(args.observer.read_text())
    installation = {**job["installation"], "output_dir": str(output / "core"),
                    "interaction_validation": observer}
    base = {**job["request"], "run_id": args.run_id, "parent_id": 0}
    parent_identity = file_reference(base["structure"])
    manifest = {"schema": "vdm.native_candidate_repair.v1", **source_receipt(),
                "job": file_reference(args.job), "observer": file_reference(args.observer),
                "parent": parent_identity, "installation": installation,
                "budgets": args.budgets, "target_per_budget": args.target_per_budget,
                "max_attempts_per_budget": args.max_attempts_per_budget,
                "walltime_seconds": args.walltime_seconds,
                "seed_schedule": "Increment from recorded job seed; select seeds whose native first randint(1,budget) equals budget. No sampler override.",
                "run_id": args.run_id, "host": platform.node(), "python": platform.python_version(),
                "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "timing": "Public prepare/sample/materialize plus native audit; no OS cache clearing. Snapshot/resume timing reported separately."}
    dump(output / "manifest.json", manifest)
    rows, delivered, phase_results = [], set(), []
    engine = None
    active = None
    seed_cursor = int(base["seed"])
    started = time.perf_counter()
    reason = "completed"
    error = None
    resume = {"requested": args.resume_check, "status": "not_started"}

    def deadline(_signum, _frame):
        raise WalltimeExpired()

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, args.walltime_seconds)

    def attempt(budget, seed, *, phase, selected_skips=0):
        nonlocal active
        step = len(rows) + 1
        request = DesignRequest(**{**base, "edit_budget": budget, "seed": seed, "step": step})
        active = {"step": step, "phase": phase, "request": asdict(request),
                  "skipped_seed_draws": selected_skips, "status": "started",
                  "elapsed_before_seconds": time.perf_counter() - started}
        append(output / "events.jsonl", active)
        attempt_started = time.perf_counter()
        row = dict(active)
        try:
            features = engine.prepare(request)
            prepare_seconds = time.perf_counter() - attempt_started
            sample_started = time.perf_counter()
            sampled = engine.sample(features, budget)
            sample_seconds = time.perf_counter() - sample_started
            materialize_started = time.perf_counter()
            proposal = engine.materialize(sampled, output / "previews", step)
            checks = verify_proposal(proposal, request, features["sequence"], delivered)
            engine.record_dispatched_combination(proposal.sequence)
            delivered.add(proposal.sequence)
            checkpoint = engine.snapshot_state(binding=args.run_id)
            dump(output / "snapshot-progress.json", checkpoint.to_dict())
            row.update(status="accepted", sequence=proposal.sequence, edits=proposal.edits,
                       preview=proposal.preview, evidence=proposal.evidence, checks=checks,
                       checkpoint=file_reference(output / "snapshot-progress.json"),
                       prepare_seconds=prepare_seconds, sample_seconds=sample_seconds,
                       materialize_seconds=time.perf_counter() - materialize_started)
        except ProposalInfeasible as exc:
            row.update(status="scientific_exhaustion", reason=exc.reason, message=str(exc))
        except WalltimeExpired:
            row.update(status="walltime_budget", message="Attempt interrupted at the operational walltime limit; feasible domain remains unresolved.")
            raise
        except Exception as exc:
            row.update(status="execution_error", error_type=type(exc).__name__, message=str(exc),
                       traceback=traceback.format_exc())
            raise
        finally:
            row["seconds"] = time.perf_counter() - attempt_started
            row["observer_counts"] = dict(engine.validation_stats)
            rows.append(row)
            append(output / "records.jsonl", row)
            append(output / "events.jsonl", {"step": step, "phase": phase,
                   "status": row["status"], "seconds": row["seconds"]})
            active = None
        print(json.dumps({"step": step, "budget": budget, "status": row["status"],
                          "checks": row.get("checks"), "seconds": row["seconds"]}), flush=True)
        return row

    try:
        opened = time.perf_counter()
        engine = DesignEngine.open(**installation)
        manifest.update(engine_open_seconds=time.perf_counter() - opened,
                        backend_source_sha256=engine.backend_source_sha256,
                        library_references=engine.library_references)
        dump(output / "manifest.json", manifest)
        for budget in args.budgets:
            phase = {"budget": budget, "delivered": 0, "matching_edit_count": 0,
                     "attempts": 0, "status": "running"}
            phase_results.append(phase)
            for _ in range(args.max_attempts_per_budget):
                seed, skipped = next_seed(seed_cursor, budget)
                seed_cursor = seed + 1
                phase["attempts"] += 1
                row = attempt(budget, seed, phase="budget-" + str(budget), selected_skips=skipped)
                if row["status"] == "accepted":
                    phase["delivered"] += 1
                    phase["matching_edit_count"] += int(row["checks"]["actual_edit_count"] == budget)
                else:
                    phase.update(status=row["status"], reason=row.get("reason"))
                    break
                if phase["matching_edit_count"] >= args.target_per_budget:
                    phase["status"] = "target_met"
                    break
            if phase["status"] == "running":
                phase["status"] = "attempt_budget"
        if args.resume_check and delivered:
            snapshot = engine.snapshot_state(binding=args.run_id)
            dump(output / "snapshot.json", snapshot.to_dict())
            seen = set(snapshot.payload["pool"]["seen"])
            if not delivered <= seen:
                raise AssertionError("Checkpoint omitted a dispatched sequence")
            engine.shutdown()
            engine = DesignEngine.open(**installation)
            engine.restore_state(json.loads((output / "snapshot.json").read_text()), binding=args.run_id)
            first = next(row for row in rows if row["status"] == "accepted")
            resume = {"requested": True, "status": "running", "snapshot": file_reference(output / "snapshot.json"),
                      "retained_sequence_count": len(seen), "repeated_seed": first["request"]["seed"]}
            row = attempt(first["request"]["edit_budget"], first["request"]["seed"], phase="snapshot-resume")
            resume.update(status=row["status"], no_repeated_sequence=row["status"] in ("accepted", "scientific_exhaustion"),
                          accepted_new_sequence=row["status"] == "accepted")
        elif args.resume_check:
            resume.update(status="no_delivery_to_checkpoint")
    except WalltimeExpired:
        reason = "walltime_budget"
        if phase_results and phase_results[-1]["status"] == "running":
            phase_results[-1]["status"] = "walltime_budget"
        if resume["status"] == "running":
            resume["status"] = "walltime_budget"
    except Exception as exc:
        reason = "execution_error"
        if phase_results and phase_results[-1]["status"] == "running":
            phase_results[-1]["status"] = "execution_error"
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if engine is not None:
            engine.shutdown()
    summary = {"schema": "vdm.native_candidate_repair.summary.v1", "termination": reason,
               "wall_seconds": time.perf_counter() - started, "phases": phase_results,
               "attempts": len(rows), "accepted": sum(row["status"] == "accepted" for row in rows),
               "unique_sequences": len(delivered),
               "proposal_categories": {
                   category: sum(row["status"] == "accepted"
                                 and row.get("checks", {}).get("proposal_category") == category
                                 for row in rows)
                   for category in ("interaction_only", "polar_removal_only",
                                    "mixed_interaction_and_polar_removal")},
               "scientific_exhaustions": sum(row["status"] == "scientific_exhaustion" for row in rows),
               "snapshot_resume": resume, "error": error,
               "all_phase_targets_met": bool(phase_results) and len(phase_results) == len(args.budgets)
                    and all(phase["status"] == "target_met" for phase in phase_results),
               "parent_unchanged": file_reference(base["structure"]) == parent_identity}
    dump(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0 if reason == "completed" and summary["all_phase_targets_met"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--observer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--target-per-budget", type=int, default=1)
    parser.add_argument("--max-attempts-per-budget", type=int, default=3)
    parser.add_argument("--walltime-seconds", type=float, default=900.0)
    parser.add_argument("--run-id", default="native-candidate-repair-20261214")
    parser.add_argument("--resume-check", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if (not args.budgets or any(b < 1 for b in args.budgets)
            or args.target_per_budget < 1 or args.max_attempts_per_budget < 1 or args.walltime_seconds <= 0):
        parser.error("Budgets, counts and walltime must be positive")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
