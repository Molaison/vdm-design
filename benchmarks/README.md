# Controlled scientific comparisons

`replay.py` follows a recorded task-260 parent schedule through the public
`DesignEngine.propose` API. It retains every attempted seed and failure. The
runner records parent hashes, the mutable mask, actual substitutions, source
and placement identities, whole previews, source-code hashes, backend/index
receipts, CPU affinity, environment and timing definitions.

```sh
PYTHONPATH=src python benchmarks/replay.py request.json RECORDED_TRAJECTORY NEW_OUTPUT \
    --arm baseline
PYTHONPATH=src python benchmarks/replay.py request.json RECORDED_TRAJECTORY NEW_OUTPUT \
    --arm sequence_first --installation-overrides experimental-options.json \
    --force-matched-edits
```

Use a new output directory per run. `--force-matched-edits` consumes the native
edit-count RNG decision and then substitutes the successful reference draw's
actual edit count. Reference failures remain attempts with the native decision.
The receipt records every forced count. This control does not shrink the mutable
mask or silently replace failed draws. Natural draws and matched draws answer
different questions and must be reported separately.

`--profile` writes `profile.pstats` and a cumulative-time report. Profiled times
measure instrumented execution; compare them with equally instrumented arms or
use them only to identify expensive functions. `--limit` explicitly labels the
result as a recorded prefix, not a complete trajectory.

## Cases and comparison dimensions

The original real schedules are `composition-4/natural/gpcr101`, `drd101`,
`zbv001`, `zbv002`, and `zbv003`. The standalone installation receipts currently
exist for `gpcr101` and covalently bound `zbv003`. Reuse the exact parent structures,
seeds and covalent endpoints. Keep the family-specific evaluator settings frozen.

| Comparison | Control |
|---|---|
| COMBS / COMBS+PL Exact / all channels | Same parent, masks, edit-count policy, seeds and time budget |
| Random / representative-first rotamers | Same complete candidate domain and exact final feasibility checks |
| None / phi-psi / phi-psi+secondary structure | Report discarded placements and lost feasible identities, not just speed |
| New first proposal / repeated parent / changed parent | Separate build and reuse groups; report initialization and whole wall time |
| Geometry / physical repair / prediction outcome | Separate measured stages and evaluator protocol IDs |

The timing around `propose` includes its parent processing, bank access, search
and preview. Engine opening and total lifetime are separate fields. Bank censuses
and physical audits occur after sampling timing. Fresh bank directories do not
mean cold OS page caches; the runner does not clear system caches.

## Diagnostics

`vdm_design.diagnostics` compares the existing physical atom audits. It separates
H-bond repair, polar-atom removal, solvent exposure, loss of interface scope,
new unsatisfied atoms and gained/lost contacts. It reports both interface and
reported-complex polar inventories. A shared atom name after an amino-acid change
does not automatically imply a retained sidechain atom. Both audits must carry
the same method, thresholds, chain groups and ligand-parameter evidence.

`proposal_delta(parent, preview, predicted)` records all three stages; omitting
the predicted audit leaves prediction fields null. Packing and evaluator reports
remain separate measured vectors. No synthetic weighted score is used.

The optional `audit_replay.py` client runs the existing Astrolabe physical audit
on each retained parent and preview. It requires the evaluator's existing
interpreter and protocol command, and does not change the standalone dependency
boundary:

```sh
python benchmarks/audit_replay.py REPLAY_DIR EXISTING_AUDIT_COMMAND.json NEW_AUDIT_DIR
```

`candidate_funnel` uses null for unmeasured stages. The bank census reports source
record IDs under that name; it does not relabel them independent structures or
nonredundant observations. Geometry, observation, placement, sequence and actual
downstream model input remain different identities. A caller that compares model
inputs supplies the complete scientific input, including seed/configuration and
content references for any consumed templates. Identical sequence strings alone
are insufficient for prediction-input deduplication.

## Frozen evidence before this refinement

The original `composition-4/03_acceptance.md` and `01_step_comparison.tsv` show:
50/50 natural draws yielded distinct sequences, with 11/17/11/11 draws containing
1/2/3/4 edits. The 43 successful matched reference steps produced 17.72x speedup
on bank creation and 4.48x on reuse. One complete trajectory (`zbv002`) reached
8.51x, so the universal 10x criterion was not met.

Independent audits of those 50 previews found net interface BUN reduction in 17,
no change in 14, and increase in 19; 38 introduced at least one new unsatisfied
atom. Short-range interface energy improved in 19 and worsened in 31. These
results establish useful geometric/performance baselines and a remaining
physical-quality problem. They do not validate any new refinement.

Historical GPCR `full1` AF3 records contain 4/10 improvements in their frozen
confidence-based evaluator, while its old baseline returned 3/10 proposals and
1 of the 3 improved. That older experiment is neither a three-channel ablation
nor proof that the current previews retain their repairs after reprediction.

`retrospective.py` recomputes archived sequence/sample pairing, native evaluator
aggregation, physical burdens and explicitly retained contact witnesses. See
`results/historical-calibration/summary.json`. In that earlier ZBV batch, all
seven score-improved sequences worsened both mean BUN and mean interface
repulsion. The two-residue ZBV mechanism retained its direct ligand contact in
5/5 predictions and its second-shell contact in 0/5. In the earlier 50-preview
trajectory set, 14 of 41 proposals with zero local unmatched-polar proxy still
introduced an audited unsatisfied atom. These failures justify separate physical
diagnostics; they do not prescribe new sampling weights.
