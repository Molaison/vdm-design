# Independent review: Typed matching and PL backbone conditioning

Reviewer: evidence/benchmark owner, who did not implement these modules.
Date: 2026-12-10. Reviewed the isolated `backend_work/vdm_core` source against
the frozen `backend_science/vdm_core` copies. Remote execution became unavailable
during the review; the tests below executed locally.

## Defects found, corrected and independently rechecked

**Zero-tolerance self frames.** The initial `typed_geometry.metrics` used
`acos(dot/(norm*norm))`. An independent 1,000-frame test accepted only 554 exact
float32 self comparisons at zero position/axis/plane tolerance. Maximum spurious
axis error was 1.2074182697257333e-6 degrees, and plane error was
1.7075472925031877e-6 degrees. The original scalar oracle duplicated this formula.
The owner replaced it with stable `atan2(norm(cross), dot)` angles, using an
absolute dot for unsigned planes, and added the exact-self regression. This
corrects numerical membership without adding a biological angular epsilon.

Reproducer: RNG seed 904, 1,000 centers uniform in [-20,20]^3, random SciPy
rotations, frames `[center, center+R[:,0], center+R[:,1]]` cast to float32.

**DSSP CLI and native-format compatibility.** The initial backbone reader
invoked legacy `mkdssp -i INPUT -o OUTPUT`. Initial correction to positional
arguments exposed further real-data problems: a missing CCD dictionary, custom
ligand identifiers, discarded polymer metadata and the legacy DSSP format's
chain-name limit. The final version uses native mmCIF summary output for DSSP 4,
retains the DSSP 3 text path, and preserves original protein atom-site columns
and polymer metadata in its protein input projection. Source SHA validation
precedes the projection; the projected input has a separate hash. Unknown SS
is retained and counted. Failed annotations are not persisted as a permanent
unknown after the runtime is repaired. The final real-data checks below include
multi-character assembly chains and both actual parent structures.

**Production native-query coverage.** Initial tests exercised only the Python
`SpatialPL.query` path. The owner added `tests/test_typed_batch.py`, which builds
the actual `descriptor.cpp`, invokes `batch_pl.search`, and compares all matches
with a dense scalar oracle. Its 172,800 frame/query comparisons span one-, two-
and three-point descriptors, both supported spatial projections and float32
source coordinates. Test centroid generation now uses float64 means, matching
the index publisher. The generic loader shim is only needed because this review
snapshot omits the build loader; the C++ screening kernel itself is not mocked.

## Mathematical and source-boundary checks

The conservative coarse radius is sound. For center error bounded by `e`, axis
lengths `r,s`, and angular tolerance `a`, the axis-point displacement is bounded
by `e + |r-s| + 2 min(r,s) sin(a/2)`. Maxima over measured source/query lengths
remain upper bounds. The plane point deliberately uses `e+r+s`; therefore an
unsigned plane-normal match cannot be lost merely because its virtual third
point has the opposite sign. The existing centroid inequality then applies.

The Exact channel keeps its prior cutoffs and automorphism enumeration when
the Typed policy is absent. Role-signature equality remains explicit, and an
axis-only descriptor adds no torsion constraint around that axis. The plane
criterion refines the exact predicate without making the coarse radius tighter.

Backbone conditioning uses true adjacent peptide atoms, circular phi/psi
differences and a chain-gap check. Missing measurements are retained and counted.
Pinned source-hash mismatches raise instead of silently changing provenance.
The defaults retain the existing candidate domain.

## Acceptance boundary

The local Typed/backbone verification and native dense-oracle test passed after
the corrections. This establishes the checked numerical and search properties.
It does not calibrate biological tolerances, establish better candidate quality,
or validate whole-library runtime and DSSP availability on f102. Those require
the real matched parent/channel/backbone experiments. Experimental settings
should remain optional until those results exist.

## Final selected-native result: independently accepted within its stated scope

Canonical result:
[`selected-contact-calibration.json`](../../benchmarks/results/native-selected-calibration/selected-contact-calibration.json),
SHA-256 `e6ead00870f474400d0891a85c57454221f22012c5270b28e8cb2089b4cb21ac`.
The original selected receipt has SHA-256
`c41f2fd4884967a8ccf879d52b4165ade3a5ba9a3d61b5c9bdd4c5680f0909f1`.
All 16 downloaded files were independently rehashed against both their download
receipt and the original receipt. Fifteen match the original bytes; the sole
mismatch is `32rd-assembly1.cif.gz`. Its ZBV proposal 03 K17R alias is excluded
from all geometric and backbone measurements.

| Identity domain | Original selected receipt | After source-SHA exclusion |
|---|---:|---:|
| PL aliases | 25 | 24 |
| Observation IDs | 23 | 22 |
| PDB IDs | 15 | 14 |
| Assembly files | 16 | 15 |
| Typed aliases in sensitivity grid | 24 | 23 |
| Selected `(case, proposal, edit)` instances | — | 14 |

The last row counts selected edit instances, not globally unique coordinate
placements. The one measured Exact alias lacks its selected atom automorphism
in the archived receipt, so its RMSD is not included in the Typed reconstruction.
PDB/assembly counts also do not imply homolog-independent support.

The offline reviewer
[`verify_selected_calibration.py`](../../benchmarks/verify_selected_calibration.py)
imports no modified scientific module. It reconstructs backbone-local frames
with NumPy, dihedrals with a separate scalar formula, and selected-frame angles
with a scalar normalized-dot oracle. All 96 source/target phi/psi values agree
within `2.85e-14` degrees; all 23 Typed metric vectors agree within `1.21e-13`
in their respective Angstrom/degree units. All 1,472 selected-alias membership
decisions across 64 policies, retained row indices and edit-instance counts
agree. Selected angles are away from zero; exact-self/zero-tolerance stability
is independently covered by the separate float32 regression above.

The reviewer pairs the original aliases in their recorded order. Joining only
on observation ID is insufficient: one observation can have different Typed
descriptors, or both Exact and Typed aliases. The machine-readable check is
[`selected-native-independent-review.json`](../../benchmarks/results/selected-native-independent-review.json).

### Actual DSSP and final backbone comparison

The reviewer directly ran DSSP 4.4.10 with native mmCIF output, independently
parsed its assignments, and compared them with the final `pl_backbone` v5
reader. For GPCR/ZBV, the protein projections' complete atom-site column values
were first checked against the original parent. For `1ho4-assembly1`, the
independent call used the original complete native assembly.

All 573 GPCR, 238 ZBV and 1,936 `1ho4` assignments agree, including the `B-2`
assembly chain. The 24 selected target annotations and four selected `1ho4`
source annotations also agree with the final calibration rows. The label-chain,
author-chain, model-serial-7 and insertion-code-B regression and atom-column
projection regression passed. See
[`selected-native-dssp-independent-review.json`](../../benchmarks/results/selected-native-dssp-independent-review.json).

| Backbone arm on the 24 measurable aliases | Retained | Rejected |
|---|---:|---:|
| No additional gate | 24 | 0 |
| Circular phi/psi, 35 degrees | 10 | 14 |
| Same phi/psi plus DSSP H/E/L | 10 | 14 |

Fourteen source assembly files have measured SS and one (`5v2c`) reaches the
30-second external-DSSP bound. Its one selected alias already fails the known
phi/psi criterion. All 24 selected target SS values are known, and all ten
retained aliases have known compatible SS. The experiment therefore measures
no additional membership change from SS in this selected sample. It does not
estimate whether discarded candidates would improve or worsen designs.

### Typed dimensions remain experimentally distinguishable

For the same 23 measured Typed aliases, holding the center tolerance at
`0.5 Angstrom` gives the following independently checked counts. Limits apply
only to directions defined by the existing descriptor kind.

| Axis limit | Plane limit | Retained aliases | Selected edit instances covered |
|---|---|---:|---:|
| Disabled | Disabled | 17 | 12 |
| 30 degrees | Disabled | 12 | 9 |
| Disabled | 30 degrees | 15 | 10 |
| 30 degrees | 30 degrees | 11 | 8 |

These are sensitivity measurements, not recommended thresholds. The original
selected source-center audit lists 55 contacts classified as `packing_proximity`;
it does not provide a verified polar-contact distribution for calibrating
hydrogen-bond tolerances. Selection under the original matcher also excludes
unselected candidates. The supported no-go decision is to retain the optional
status of new thresholds and gates until matched whole-domain sampling and new
predicted physical outcomes exist.

The final review reran eight geometry/backbone tests, the actual-C++ batch test,
and three compact-materialization tests. The frozen-backend comparator initially
skipped because its required `VDM_BASELINE_BACKEND` was unset; rerunning that
specific test with the byte-pinned `backend_science` checkout passed. All twelve
tests are thus independently covered; the skip was not counted as a pass.

## Additional independent source-alias regression

The final support recount initially paired repeated observations by the first
same-channel entry. The native reconstruction review exposed two distinct
Typed descriptors for one observation, and root corrected `support_evidence.py`
to pair by archived channel and exact recorded RMSD, then verify query atoms.
Exact RMSD equality identifies the historical record here; it introduces no
new scientific tolerance.

Independent verification recomputed the complete support result from the raw
archive and obtained exact equality with `selected-source-support.json`.
For ZBV proposal `05`, edit `A12K`, observation
`6c37e7d709304549fabca4bb743d615502f51c6bcb2146a14b5fb206e3bacee1`,
the assertion requires two distinct chemical signatures and both original
`(signature, source_frame_id, query_atoms)` tuples:

| Signature prefix | Source frame | Query atoms |
|---|---:|---|
| `c85e53a1` | 16 | C3A, CMA |
| `aa7ae2f8` | 8 | C3A, C2A, C4A |

The corrected recount retains totals of 25 aliases, 23 observations, 16 assembly
files, 15 PDB IDs, 17 source residue–ligand pairs and 55 packing-proximity
contacts. Independent source support remains null. Full hashes and the actual
asserted tuples are in
[`source-alias-independent-review.json`](../../benchmarks/results/source-alias-independent-review.json).
