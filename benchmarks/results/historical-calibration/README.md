# Historical calibration, independently recomputed

This analysis uses the saved `vdM_trajectory_evidence_20261210.zip` corpus,
SHA-256 `aa40ebce41441a2578bc05427aa6265b573dcaca3421a90de2b19ca938364537`.
It predates the composition-4 sampler and does not evaluate the new refinement.
`summary.json` pins each input JSON/CSV by SHA-256; `prediction_rows.jsonl` and
`witness_rows.jsonl` preserve sequence-level and proposal-level results.

Reproduce with:

```sh
python benchmarks/retrospective.py EXTRACTED_EVIDENCE_DIR OUTPUT_DIR
```

The script verifies that each prediction is paired to the exact parent audit
for its sample ID, recomputes the native sequence-level score aggregation, and
checks the archived throughput counts. Five RF3 samples count as one sequence.
Trimmed audit exports lack full polar inventories, so the analysis does not
invent whole-atom deltas from the remaining fragments.

## Model score versus physical burden

| Family / historical arm | Generated / 10 slots | Score improved | Among score improvements: mean BUN worse | Among score improvements: mean interface fa_rep worse |
|---|---:|---:|---:|---:|
| GPCR / old baseline | 3 | 1 | 0 | 1 |
| GPCR / PL candidate | 10 | 4 | 1 | 1 |
| ZBV / old baseline | 3 | 1 | 1 | 1 |
| ZBV / PL candidate | 10 | 7 | 7 | 7 |

The old GPCR evaluator combines ligand confidence and iPSAE. The old ZBV
evaluator averages its existing RF3 weighted score over valid model samples.
These are the original evaluation criteria, not new scores introduced here.
The physical audit uses a separate BUN definition and Rosetta repulsion term.
The result supports recording both vectors and rejects a claim that an improved
model score alone establishes a physically improved pocket.

## Does a fixed-backbone repair survive prediction?

| Two-residue mechanism | Direct ligand contact retained | Second-shell contact retained | Preview net BUN reduction | Predicted net BUN reduction |
|---|---:|---:|---:|---|
| GPCR S88N + W266Q | 1/1 | 1/1 | 0 | 0 |
| ZBV I87Q + V108N | 5/5 | 0/5 | +2 | −7, −7, −7, −5, −10 |

ZBV's direct ligand contact persists while its support contact disappears. Its
mean net packing gain increases from +0.84 to +41.43 Å³, yet the measured polar
burden increases. Thus occupancy gain and local witness retention need separate
whole-pocket checks. This conclusion is specific to these frozen examples.

## What do the proposal witnesses predict?

The 50 earlier `wave3risk` previews contain distinct goal classes:

| Goal witness | Proposals | Positive net packing | Confirmed ligand H-bond repair | Net BUN improved | Introduced any new unsatisfied atom |
|---|---:|---:|---:|---:|---:|
| Cavity | 10 | 10 | 0 | 2 | 3 |
| Ligand | 13 | 6 | 3 | 4 | 7 |
| Pair | 9 | 4 | 4 | 3 | 7 |
| Protein | 12 | 4 | 0 | 7 | 3 |
| Protein–ligand contact | 6 | 6 | 0 | 1 | 1 |

Among 41 previews whose local `unmatched_polar_centers` proxy was zero, 14 still
introduced an unsatisfied atom in the independent audit. The proxy is useful
ordering evidence but does not certify zero new burden. These small, selected
groups are observational and have different targets/edit distributions; they
do not justify numerical sampling weights or a causal policy ranking.

## Decisions supported by these data

- Keep packing and polar repair as different diagnostic outcomes.
- Keep fixed-backbone previews and predicted structures as different evidence
  stages, with explicit contact retention and gained/lost defects.
- Keep sampling-policy changes experimental until tested with matched parents,
  actual edit counts, candidate domains, budgets and evaluator settings.
- Do not certify a model-score improvement, a zero local debt proxy or increased
  occupancy as complete scientific success.

No new-code performance, three-channel contribution or backbone-filter benefit
is claimed from this historical corpus.
