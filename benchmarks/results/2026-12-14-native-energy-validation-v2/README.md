# Native energy observer validation

This batch verifies the final native observer policy on archived structures. It
does not generate candidates. Raw source snapshots, responses and logs are retained
under the task-owned remote directory
`/xcf26/zpzeng/gitrepo/vdm-design/.local/candidate-repair-20261214/native-energy-validation-v2`.

| Case | Native observation | Final candidate assessment | Main evidence |
| --- | --- | --- | --- |
| GPCR101 N284K | Completed | Rejected | Unfavorable claimed pair and new unfavorable repulsion |
| Actual ABC-task D273N | Completed | Rejected | Newly unfavorable repulsive edited pairs |
| N284K after D273N | Completed | Rejected identically | Full observation equals the first N284K observation except timing |
| Qualified covalent ZBV parent | Completed | No candidate selection | Qualified loading, fixed-heavy H optimization, Etable and CountPair |

Worker SHA-256:
`868b97e9fe5913861169da900c2ecadeb6342e7234522deeb0955cc6e97c6b9d`.
Energy policy:
`64b66296927c7bb4db4aaf86096d6215f709a0f461165d71327d8e2f02706587`.
The process completed in 48.071 seconds, including runtime startup; the batch
body took 44.224 seconds.

The complete AB parent contains 8,859 short-range EnergyGraph edges; the ABC
parent contains 17,150. For every parent edge, native BB–BB, both directional
BB–SC terms and SC–SC reconstruct weighted Etable `fa_atr`, `fa_rep` and `fa_sol`
within 7.1e-15 REU. The actual `AnalyticEtableEnergy` provider reports
`divides_backbone_and_sidechain_energetics=True`. Only these verified Etable terms
supply sidechain energy evidence. The packing gate uses `fa_atr + fa_rep`;
`fa_sol` remains diagnostic.

Contact geometry uses the same provider's `get_count_pair_function` and native
`CountPairFunction.count` eligibility. It excluded 636 and 1,184 non-scoring
heavy-atom pairs in the two complete parents. The qualified ZBV check examined
191 relevant residue pairs, reconstructed Etable components within 1.6e-14 REU,
and excluded ten non-scoring heavy contacts. Its SG–CAB covalent bond is not
misrepresented as a packing contact. Every evaluated pose retains its loaded
heavy coordinates exactly during H optimization, with explicitly fixed residue states.

The earlier HB/BUN-only acceptances remain historical counterexamples. N284K
changes the K284–Y288 total pair energy from −3.43297 to +39.41112 REU, while
weighted `fa_rep` rises from 0.06218 to 42.75656 REU. D273N changes the A273–A294
pair from −0.66381 to +1.59042 REU. Both are rejected despite their qualifying
native H bond.

Reproduce with `benchmarks/native_energy_validation.py` inside the documented
Astrolabe/PyRosetta runtime. `summary.json` records observations and gate decisions;
gzip JSON responses preserve complete parent/candidate graphs. The earlier
attempt that incorrectly reused the AB configuration for the ABC task remains
in `native-energy-validation-v1`, including its explicit configuration error.
