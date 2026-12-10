"""Run a real controlled schedule; install the desired vdm-design core first."""
import argparse
import json
from pathlib import Path

from vdm_design.benchmarking import run_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", default="baseline")
    parser.add_argument("--installation-overrides", type=Path)
    parser.add_argument("--force-matched-edits", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    overrides = json.loads(args.installation_overrides.read_text()) if args.installation_overrides else None
    result = run_replay(args.job, args.trajectory, args.output, arm=args.arm,
                        installation_overrides=overrides, force_matched_edits=args.force_matched_edits,
                        limit=args.limit, profile=args.profile)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["execution_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
