# Final gpcr101 benchmark, phase-fair traversal

The fixed original parent and all 25 mutable positions were retained. The run used the final HB/BUN/native-energy policy and original budgets 1, 2 and 4. It stopped at the operational 900-second limit; recorded wall time is 902.638 s including cleanup. No scientific exhaustion was established.

| Phase | Actual result |
| --- | --- |
| Budget 1 | One S175G polar-removal proposal, 32.917 s |
| Budget 2 | Sampling reached the wall-time limit without a delivery |
| Budget 4 | Not entered |
| Native unique continuation after resume | Not entered |

The 212 new native observations comprise 1 ligand, 1 protein, 116 pair and 94 composition goals. Their primary results were: 127 missing claimed H bonds; 40 newly unfavorable repulsive pairs; 24 nonpositive joint packing gains; 9 newly introduced BUNs; 7 unverified native sidechain packing contacts; 4 nonpositive native BUN reductions; and 1 acceptance. Another 198 cache uses reassessed witness claims without a new native pose measurement. These are search observations, not independent random samples of the full candidate domain.

The sole accepted proposal is **polar removal**, not a new interaction: A:S175G has zero declared and zero verified H-bond claims. Its measured full-complex BUN count changes from 88 to 85, with no newly unsatisfied atom and no new unfavorable repulsive edited pair. The exact preview SHA and native policy are retained in summary.json and records.jsonl.gz.

Residue labels use **one-based physical chain ordinals**, not automatically PDB/mmCIF author residue numbers. S175G corresponds to core placement.position=174. The native requirement and observation references use ordinal 175.

A separate short public-API checkpoint roundtrip passed in 0.219 s. DesignEngine.open, restore_state, snapshot_state, replay of the already dispatched sequence, a second snapshot and shutdown preserved the entire state, seen journal and native policy. It made zero native observations and did not call prepare/sample/materialize. This proves state preservation and idempotent dispatch bookkeeping; it does not prove a new unique candidate was generated after native resume.

The original driver summary remains in driver-summary.json. Frozen implementation source, the supplemental phase-order regression test identity, exact command, admission logs and checkpoint script/receipt are retained beside this report. No gates or mask were relaxed to obtain a result.
