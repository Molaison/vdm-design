# Final native admission through the existing Astrolabe mutator

The public command `astrolabe run --standalone input.json --proposal-only
--profile` delivered one candidate under the final HB/BUN/energy policy. The
adapter created its resident native observer from the active task and runtime.
No separate user observer script or validation configuration was supplied.

| Property | Observed result |
| --- | --- |
| Edit | A:D273S, one actual sequence substitution |
| Declared interaction | SER OG accepts from NVP N8 |
| Native HBondSet energy | −0.6193718278 REU |
| Complete claimed residue-pair energy | −0.8276610777 REU |
| Declared / verified H bonds | 1 / 1 |
| New buried unsatisfied polar atoms, full complex | 0; existing parent and child counts are both 208 |
| New/worsened unfavorable edited pairs with increased `fa_rep` | 0 |
| Heavy coordinates during H optimization | Exactly unchanged |
| Native joint-pose measurements | 9: eight missing-HB rejections and one acceptance |
| End-to-end elapsed time | 136.575 s, exit code 0 |

The candidate SHA-256 is
`5c9fff1161a3f5e211038219089a42cc4e87dfe44797430b5bf305d3eb7d523f`.
It matches the measured preview and materialization receipt. The parent hash is
`c05127dcf814c9d9a8f8c9110da2a27fefe1031c438d8839919b8903fbce9c2f`.
The energy policy is
`64b66296927c7bb4db4aaf86096d6215f709a0f461165d71327d8e2f02706587`.

Residue labels are one-based physical chain ordinals. D273S comes from core
`placement.position=272` and matches native endpoint `A:273`. These ordinals
are not automatically the PDB/mmCIF author residue numbers.

This canary retained the existing task, seed 47205, original mutable-position
mask and one-edit budget. It used the existing native SIF on CPUs 8,9,
concurrently with a different fixed-parent API benchmark on CPUs 4,5. It
establishes actual runtime wiring and this candidate's coordinate-level
admission. It does not establish a general success rate, affinity, stability
or a speedup.

The five changed Astrolabe code files are delivered in detached commit
`91b33050de0b30a8c567d6d7c654a5dcb38f304c`. Matching vdM source hashes,
native protocol, internal task-derived configuration, H optimization receipt
and final gate evidence are in `summary.json`. Raw artifacts are retained under
`/xcf26/zpzeng/gitrepo/vdm-design/.local/candidate-repair-20261214/native-astrolabe-gpcr-v4`.

The public `structset` catalog contains this explicitly delivered CLI proposal,
its measured HB/pair energies and new-BUN count, and a frozen selection with
validated coordinates and a verified review bundle. Its mapping spec uses the
public proposal receipt; the native-layout importer does not support
proposal-only output. Catalog artifacts are under the task-owned `structset`
directory. Earlier hook-missing runs and the HB/BUN-only D273N output remain
separate historical evidence; the final energy gate rejected D273N.
