# Independent review: sampling / early PL no-op elimination

Reviewer: science investigator (did not implement `compact_pl.py`). Date: 2026-12-10.

## Decision

Accept the bounded PL materialization change. The original eligible placement coordinates, source aliases and source records are preserved by differential tests; no-op rows are removed before coordinate transformation. This closes a real producer boundary without rebuilding sequence sampling or deleting alternative non-parent conformers.

## Source evidence

Baseline external Designer: `a5408891cc6f0b9327d313adcc45400b68b76821`.

- `vdm_core/compact_pl.py:_transforms` previously transformed every matched observation/site pair before `insert` compared the candidate AA with the parent AA.
- The patch computes eligibility from the packed observation AA and target residue metadata first. It retains all eligible Exact/Typed source aliases and transforms each eligible observation/site coordinate state once.
- The COMBS goal route already tests parent AA before `_states`; it was correctly left unchanged.
- Sequence selection and compatibility were reviewed independently by the other reviewers. This review does not claim to validate the predictor-side full model-input scheduler.

## Independent verification

```bash
PYTHONPATH=/workspace/scratch/874f3ae4259d/backend_work \
VDM_BASELINE_BACKEND=/workspace/scratch/874f3ae4259d/backend_science \
python -m pytest -q \
  /workspace/scratch/874f3ae4259d/backend_work/tests/test_compact_noop.py
```

All 3 tests passed. A fixture with 6 Exact aliases and 1 Typed alias retained identical eligible coordinate bytes and identical `placements`, `placement_sources` and `source_records` rows. Coordinate transforms fell from 5 to 2. The tests also cover an incomplete-layout no-op observation that is safely skipped without trying to materialize its coordinates.

The comparison intentionally does not claim equality of every skipped/inventory row: an incomplete no-op row is now classified as no-op/noncanonical before structural validation. This is the expected order change and does not remove an eligible placement. Descriptor-hit counters are recorded separately from eligible hits and transformed coordinate rows.

## Limits

This is a correctness and avoided-work result on a controlled differential fixture. The live f102 service failed before a new cold/warm benchmark on full COMBS+PL banks could complete. The fixture does not establish a real-task wall-clock speedup, first-proposal latency or post-prediction quality gain. Those remain explicit acceptance gates, with actual edit count and candidate domain held fixed.
