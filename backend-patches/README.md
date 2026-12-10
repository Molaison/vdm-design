# Task-260 Designer refinement patch

`a540889-scientific-refinement.patch` contains the external scientific-backend changes reviewed together with this core. Its base is Designer `a5408891cc6f0b9327d313adcc45400b68b76821`. `manifest.json` records the patch SHA-256 and original/result hashes for each changed source file.

The patch adds early PL identity filtering, optional source-channel ablation, native PL backbone measurements and independent Typed geometry predicates. It also contains differential/native tests; the selected-contact calibration driver is in the core repository's `benchmarks/calibrate_selected_contacts.py`. The core package keeps its existing single external backend boundary; both standalone and Astrolabe resolve the same installed backend. No raw COMBS/PL catalogs or source structures are included.

## Apply to the isolated backend

Inspect HEAD, existing diffs and running workers before applying. Use the isolated worktree recorded in [REMOTE_RECOVERY.md](../docs/REMOTE_RECOVERY.md), not a running production checkout. Validate the original hashes in `manifest.json`; keep any unrelated modifications. A failed patch check must be inspected before proceeding.

```sh
git -C "$VDM_BACKEND" status --short
git -C "$VDM_BACKEND" rev-parse HEAD
git -C "$VDM_BACKEND" apply --check "$VDM_CORE/backend-patches/a540889-scientific-refinement.patch"
```

After that check succeeds, apply the same patch once:

```sh
git -C "$VDM_BACKEND" apply "$VDM_CORE/backend-patches/a540889-scientific-refinement.patch"
```

The local patch check used the retrieved clean base source files and verified that forward application reconstructs every delivered file byte for byte. The complete upstream tree was inaccessible after the remote outage; it is not known whether a new test/verification filename already exists there. The real `git apply --check` above is therefore still required. Do not silently overwrite an existing file or reapply an unknown-outcome remote write.

Use a new installation manifest pointing to this patched backend, compute its new `library_version`, and start a new scientific state. Changing `vdm_core` changes its backend source digest. Existing checkpoints bound to `a540889` must not be relabeled as compatible. The recovery runbook contains an explicit isolated-manifest procedure.

## Verification

Run the core tests from the core directory after installation, supplying the patched backend path for the actual CLI-contract checks:

```sh
VDM_BACKEND_SOURCE="$VDM_BACKEND" python -m pytest -q
```

Run these from the patched Designer directory. `VDM_BASELINE_BACKEND` points to a separate untouched `a540889` checkout, enabling the true frozen-code differential comparison:

```sh
VDM_BASELINE_BACKEND=/path/to/untouched/a540889 python -m pytest -q tests/test_compact_noop.py tests/test_typed_batch.py
PYTHONPATH=. python verification/verify_typed_geometry.py
```

The native batch test compiles the actual `descriptor.cpp` kernel. The minimal test import fixtures are documented in the tests and do not replace the geometry/kernel implementation. The final test receipt states exact counts and commands; these are not full-library latency measurements.

For selected native-source calibration, see [typed-and-backbone-refinement.md](../docs/typed-and-backbone-refinement.md) and its exact source hashes. DSSP is only needed for the secondary-structure arm. Failed/missing annotations are reported; a missing field alone does not reject a candidate. Calibrated selections remain experimental, with default PL filtering disabled and the original Typed criterion preserved.

Real COMBS-only bank publication, all three source-channel arms, real performance and patched Astrolabe proposal/recovery acceptance remain pending. The local CLI-contract test is explicitly narrower than that native acceptance.
