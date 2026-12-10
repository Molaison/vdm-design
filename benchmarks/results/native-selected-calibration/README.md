# Selected native PL sensitivity experiment

This directory contains measured, byte-pinned evidence from two existing real design parents (GPCR and ZBV). It does not contain a full candidate-bank ablation or a new prediction run. The complete method, original COMBS comparison and no-go conclusions are in [typed-and-backbone-refinement.md](../../../docs/typed-and-backbone-refinement.md).

## Results and denominators

- The input has 20 proposal receipts and 25 PL aliases: 23 observation IDs, 15 PDB IDs, and 16 assembly files. These are different identity domains.
- 15 assembly files exactly match their recorded compressed-file SHA256. The newly downloaded `32rd-assembly1.cif.gz` differs from the original snapshot, so its one alias (`zbv`, proposal `03`, `K17R`) is excluded from all measurements.
- The remaining 24 aliases include 23 Typed aliases and 1 Exact alias. The Typed sensitivity denominator is 23. Exact atom automorphism is absent from the selected receipt, so its RMSD is not reconstructed or included in the Typed grid.
- The 24 measured aliases refer to 22 observation IDs, 14 PDB IDs, 15 assemblies and 14 selected **edit instances**. An edit instance is `(case, proposal ordinal, edit)`, not a proven globally distinct coordinate placement.
- With no added backbone gate, all 24 measured aliases are retained. A circular phi/psi tolerance of 35 degrees retains 10 and rejects 14. Adding collapsed DSSP H/E/L retains the same 10 and rejects the same 14. There are 12 known SS mismatches, all already rejected by phi/psi.
- Both parent structures have complete SS annotations at the selected sites. One source alias has unknown SS because `5v2c-assembly1.cif.gz` exceeds the 30-second DSSP runtime bound; it is already rejected by known phi/psi differences. Missing SS does not count as a mismatch. The result records every per-structure status.
- At position/axis/plane tolerances 0.5 A / 30 deg / 30 deg, 11 of 23 selected Typed aliases pass. At 0.5 / 60 / 60, 17 pass; at 0.75 / 60 / 60, 22 pass. These numbers are retained selected aliases, not improved designs or all-library recall.

All source and target annotations use DSSP 4.4.10 with the native mmCIF summary. Protein input projections preserve original atom-site column values and polymer metadata, removing non-protein atom records so a custom ligand does not need a public CCD entry. Original structure SHA validation occurs before projection. DSSP input SHA and basis are recorded separately. No raw coordinate or native CIF file is included here.

## Reproduction

Use the external Designer checkout at the pinned base with this branch's backend patch applied. Set `PYTHONPATH` to that checkout and put a working DSSP on `PATH`. DSSP 4 requires its matching libcifpp dictionaries and component definitions. The local experiment used the official Debian DSSP 4.4.10 and libcifpp 7.0.9 packages and the bounded public CCD definitions in `dssp-ccd-receipts.json`.

```bash
PYTHONPATH=/path/to/patched/designer \
python benchmarks/calibrate_selected_contacts.py \
  --evidence /path/to/extracted/prior-evidence \
  --sources /path/to/native-assembly-downloads \
  --output /path/to/selected-contact-calibration.json \
  --with-ss
```

The evidence folder must contain `library/selected-full1-chemistry.json`, `gpcr/parent.cif` and `zbv/parent.cif`. Public source URLs and original/downloaded SHA values are in `source-receipts.json`. Preserve and report the excluded mismatch on reproduction; do not replace the frozen source with a newer structure while calling it identical.

The reported 100.6-second run time includes native parsing, original-source verification, original/reference geometry reconstruction and external DSSP work. It is not proposal latency, bank throughput or a comparison against a no-gate sampler. Two earlier setup runs exposed a missing CCD, custom-ligand handling and legacy DSSP format limits; the implementation was corrected and the final run was repeated with the common native-mmCIF annotation path.
