# Intermediate HB/BUN evidence: gpcr101, first gated run

**Qualification stage: intermediate HB/BUN gates only.** The historical
`accepted` records below do not include the subsequently added native residue-pair
energy and sidechain Etable gates. Reassessment found strong new repulsion in both
delivered proposals. They must not be treated as final qualified candidates.
The original records remain intact so this filter failure stays reproducible.

This is the first real run with the native interaction gate, before the later
soft ordering of protein and pair directions. It uses the original gpcr101
parent, all 25 mutable positions, the recorded seeds, and public
`open → prepare → sample → materialize → record_dispatched_combination` calls.

Two unique proposals passed that intermediate gate: one actual edit and two actual edits.
Each has 1 declared heavy-atom H bond, 1 qualifying native H bond, and no newly
introduced buried unsatisfied polar atom in the full complex. Validation used
fixed heavy atoms, fixed native residue states, deterministic H-only optimization,
HBondSet energy < 0, and bound SASA ≤ 1 Å² for burial. The delivered structure
hashes match the jointly validated previews.

The four-edit attempt was interrupted by the 900-second operational limit.
It did not establish scientific exhaustion. Across the whole run, 281 new
joint-pose observations produced 2 acceptances, 277 rejections for missing
claimed H bonds, and 2 rejections for newly introduced BUNs. Another 394
observation-cache uses checked other witness claims without repeating the
native audit. These are observations along one search, not a random sample
of the full candidate domain.

The driver preserved all attempt records, including `walltime_budget`, before
its final summary failed with a reporting-only `KeyError: status`. `summary.json`
is explicitly marked as reconstructed from those persisted records; the error
and its traceback remain in `run.log.gz`. The corrected driver initializes and
updates unfinished-phase status and saves a public checkpoint after every
successful delivery. The snapshot/resume check did not run before this time limit.

Files:

- `manifest.json`: source hashes, input references, installation and protocol.
- `command.json`: original command and process environment.
- `records.jsonl.gz`: all three attempts and full delivered validation receipts.
- `admissions.jsonl.gz`: every new native observation and its acceptance/rejection.
- `summary.json`: readable, reconstructed outcome with original evidence hashes.
- `run.log.gz`: original process output and reporting-error traceback.
