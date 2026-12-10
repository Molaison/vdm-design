"""File-based entry to the same DesignEngine used by Python callers."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import DesignEngine, DesignRequest, ProposalInfeasible
from .files import atomic_text_writer


def main():
    parser = argparse.ArgumentParser(prog="vdm-design")
    command = parser.add_subparsers(dest="command", required=True).add_parser("propose")
    command.add_argument("input", type=Path, help="JSON object with installation and request fields")
    command.add_argument("--resume", type=Path, help="scientific-state JSON from a prior draw")
    command.add_argument("--checkpoint", type=Path, help="write scientific state after this draw")
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text())
        request = DesignRequest(**config["request"])
        with DesignEngine.open(**config["installation"]) as engine:
            if args.resume:
                engine.restore_state(json.loads(args.resume.read_text()), binding=request.run_id)
            try:
                result = asdict(engine.propose(request))
                status = 0
            except ProposalInfeasible as exc:
                result = dict(status="infeasible", reason=exc.reason, message=str(exc))
                status = 2
            if args.checkpoint:
                with atomic_text_writer(args.checkpoint) as stream:
                    json.dump(engine.snapshot_state(binding=request.run_id).to_dict(), stream, allow_nan=False)
            print(json.dumps(result, allow_nan=False))
            return status
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"vdm-design: {exc}\n")
