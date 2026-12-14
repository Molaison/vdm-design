# vdm-design Architecture & Engineering Design Document

> 基准：vdm-design 0.2.0；2026-12-14 main  
> main commit：7b2c5d854594cb5e4ccd59f611c81e26a79bf512  
> 科学修复：6198ac4631abbc96df1a7fee817c760e3f29b014  
> Astrolabe main 接入：2c76c7a4e74eb837926997aab499c9a174c02775  
> 外部 Designer：a5408891cc6f0b9327d313adcc45400b68b76821

## 0. 证据状态与核心结论

本文区分：
- **Verified**：当前源码、真实运行回执或独立测试支持。
- **Observed / Suspected**：已观察或从代码推导，但尚未完成普遍性验证。
- **Proposed**：未来架构方向，不代表已实现。

关键边界：

1. Python controller、CLI 和 Astrolabe adapter 已统一入口；COMBS / PL 的原始 catalog、索引及查询实现仍由外部 Designer 提供，尚未合并成一个物理数据库。
2. 当前几何迁移以 AA backbone frame 为基础；CG-centric 全局预筛是 Proposed。
3. 当前有精确 placement identity、source alias、site-AA 分组和 full-sequence 去重；没有完成全库近似 RMSD 聚类或完整 COMBS 两级代表构象压缩。
4. 0.2.0 已将 native interaction admission 接入实际 proposal 路径。旧版 proximity-only 交付缺口已修复。
5. 历史 10× profile 不等于 0.2.0 完整 native admission 后仍有 10× throughput。新 admission 成本必须独立计时。

## 1. 项目目的与边界

vdM 设计器从当前 protein–ligand parent structure 出发，在任务允许的 mutable positions 中检索可迁移的侧链构象，将它们组合成 mutation set，并对最终联合 proposal 进行物理验收。

输入：
- parent complex、receptor/ligand chain、CCD/ligand chemistry；
- mutable mask、protected positions、allowed amino acids；
- edit budget、random seed、parent identity；
- COMBS / PL catalogs、compiled indexes、atom map、安装清单；
- covalent endpoints、native observer 配置及验证协议。

输出：
- 唯一的完整 receptor sequence；
- mutation list；
- full-complex preview；
- placement/source provenance；
- repair witness；
- native interaction validation receipt；
- 可恢复的 scientific state。

不负责：
- Astrolabe trajectory scheduler、predictor、evaluator、acceptance 和 journal；
- 结合自由能、实验活性或整体折叠稳定性预测；
- 把 descriptor hit、source frequency 或 clash-free placement 直接称为成功 interaction；
- 在每个数据库候选上运行昂贵全结构能量计算；
- 用多个 rotamer 或 source alias 虚增 unique proposals。

## 2. 仓库结构与模块职责

当前 main 的主要结构：

    src/vdm_design/
      request.py              Request / Proposal contract
      engine.py               DesignEngine 生命周期与主流程
      assets.py               installation/catalog discovery and validation
      files.py                asset/file identity helpers
      live.py                 resident Designer session and parent goal context
      bank.py                 compact SQLite PlacementBank
      priors.py               source/support and sampling priors
      eligibility.py          parent-local candidate eligibility
      goal_order.py            goal modules, witnesses, phase traversal
      polar_geometry.py        polar geometry heuristics
      packing.py               occupancy and packing calculations
      constraints.py           lazy finite-domain combination search
      geometry.py              atom identity, sidechain geometry and clashes
      preview.py               full-complex preview serialization
      interaction_contract.py  versioned goal and energy policy
      interaction_client.py    native observer client
      native_worker.py         PyRosetta worker entry
      admission.py             final joint-pose admission
      diagnostics.py           parent/candidate audit deltas
      state.py                 checkpoint identity and recovery
      benchmarking.py          benchmark instrumentation
      cli.py                   command line entry

Other important paths:
- integration/astrolabe/: current adapter bundle, patch and activation receipts.
- backend-patches/: reviewed patch against pinned external Designer.
- docs/: implementation map, candidate audit/repair, COMBS/RIF references and reviews.
- benchmarks/: replay drivers, native validation drivers and immutable run evidence.
- tests/: contracts, search, native admission, energy policy, state and benchmark tests.

### 2.1 Ownership boundaries

| Layer | Owns | Must not own |
|---|---|---|
| Astrolabe adapter | task/stage config, selectors, mutation budget, trajectory/evaluator lifecycle | duplicate vdM search |
| vdm_design core | parent context, bank consumer, goal order, combination search, admission, preview, recovery | predictor scheduling |
| Resident Designer | COMBS/PL catalog query and native placement materialization | Astrolabe trajectory state |
| Native observer | H optimization, HBondSet, SASA/BUN audit, pair energy, LJ/CountPair evidence | candidate generation |
| External assets | databases, compiled indexes, chemistry, atom maps and checksums | runtime proposal decisions |

The core calls the installed Designer through its resident process protocol. It does not carry a second executable copy of the scientific backend. Raw source catalogs remain external.

### 2.2 Public entrypoints

Python:

    with DesignEngine.open(**job["installation"]) as engine:
        proposal = engine.propose(DesignRequest(**job["request"]))

CLI:

    vdm-design propose request.json --checkpoint state.json
    vdm-design propose next.json --resume state.json --checkpoint state.json

Astrolabe retains its native vdm_ligand type, VDMLigand alias, selectors, multi_site, Designer parameters and stage mutation allocation. The adapter calls the shared core; it does not create a second trajectory controller.

## 3. Scientific entities and target classes

Do not conflate four entities:

1. **Target**: chemical atom/group, buried polar atom, pocket void or retained sidechain blocking a possible replacement.
2. **Mutable position**: a residue allowed by the task mask.
3. **Observation / placement**: source-derived local geometry transferable to a target backbone.
4. **Proposal**: complete mutation set / resulting sequence.

Current goal classes:

| Goal | Meaning | Final evidence |
|---|---|---|
| Ligand polar interaction | New sidechain intended to contact a specific ligand atom | Exact atom pair qualifies in same native joint pose; pair energy favorable |
| Protein polar interaction | New sidechain supplies a partner to retained protein polar atom | Exact atom pair, actual residue state, native HBondSet and pair energy |
| Polar removal | Parent BUN removed or satisfied | Parent audit confirms BUN; child removes it without new BUN |
| Cavity / packing | New sidechain occupies a relevant pocket region | Positive joint occupancy plus actual eligible sidechain contact and improved favorable native LJ evidence |
| Displacement / cooperative replacement | New sidechain is blocked by an old mutable sidechain | Required partner retained; full joint geometry validated |

A distance-only proximity witness is not an H-bond. A clash-free placement is not a physical-quality certificate.

### 3.1 Accessibility and potential pairing

The live parent-context builder estimates polar-site accessibility and potential partners to prioritize targets. Historical implementation records a 162-direction-point accessibility estimate and a 2.4–3.5 Å potential-pairing heuristic. These are cheap target-discovery heuristics, not universal H-bond cutoffs and not final admission rules.

Correct position in the pipeline:

    parent
      -> polar inventory
      -> accessibility / possible partner heuristic
      -> goal priority
      -> source geometry retrieval

Distance must be conditioned on chemical roles and state. The final 0.2.0 gate uses exact atom claims and a native observer rather than treating the heuristic as proof.

### 3.2 Backbone context

Current transfer geometry uses target residue N/CA/C backbone context. COMBS backbone policies may use center-residue phi/psi and DSSP/ABPLE enrichment, depending on contact class and catalog. There is no universal rule that every COMBS observation must pass one identical phi/psi+DSSP hard gate.

The current implementation map documents COMBS backbone range logic and optional PL backbone predicates. Default PL backbone gate is none; optional variants remain experiments.

## 4. Source databases and observation model

### 4.1 COMBS

COMBS observations describe natural protein residue / chemical-group local environments.

Historical task-260 source scale:

| Item | Scale |
|---|---:|
| Contact-group categories | 18 |
| Parquet files | 354 |
| Atom rows | 143,036,805 |
| Motif observations | 4,523,015 |
| Compiled artifact | ~6.20 GB |
| One-time compile | 101.28 s |
| Peak RSS | ~5.88 GiB |

These are historical source/compile measurements, not current online bank size.

COMBS contributes source context, backbone-conditioned geometry, contact labels, cluster support and rotamer representatives. A transferred sidechain does not automatically transfer its original complete interaction network.

### 4.2 Protein–Ligand observations

PL observations are extracted from PDB biological assemblies. Historical frozen curation used X-ray, resolution ≤2.5 Å, heavy-atom occupancy ≥0.9, B-factor ≤60 Å², altloc exclusion, complete CCD ligand heavy atoms and a 4.5 Å contact domain.

Historical frozen extraction:
- 374,692 assemblies in source inventory;
- 241,427 passed structural curation;
- 133,265 excluded;
- 1,613 shards;
- ~170.47 GB source observations;
- 76,348 chemical signatures;
- 14,725,936 Exact descriptors;
- 79,268,715 Typed frames;
- seven mmap arrays totaling ~6.00 GB.

170.47 GB is the source collection, not per-trajectory resident memory. Compiled arrays are accessed through indexed, memory-mapped ranges.

PL may contain packing proximity, coordination, covalent ambiguity and other local arrangements. A PL hit is not automatically an H-bond or noncovalent support.

### 4.3 Exact and Typed

Exact matching compares local chemical graph and geometry, including elements, bond orders, aromaticity, formal charge, hydrogen state and allowed symmetry.

Typed matching compares declared interaction-role signature and local reference frame. A frame may contain center, directed axis and an in-plane point when chemically meaningful. A two-point frame leaves rotation around its axis unconstrained. sp3 / freely rotating anchors may use only an axis reference.

The 0.5 Å spatial cell and 0.5 Å descriptor RMSD limit are distinct. Neither is the COMBS prevalence-cluster cutoff or sidechain representative cutoff.

### 4.4 Runtime placement bank

The external Designer provides immutable compiled catalogs and source data. The Python core consumes a compact runtime bank.

Current bank schema: astrolabe.vdm_ligand_placement_bank.v2, stored in SQLite. It contains:
- placement rows;
- AA atom dictionaries and radii;
- site metadata;
- goal-reference context;
- source records / aliases;
- compact coordinate blobs and source IDs.

PlacementBank opens the database read-only with immutable mode and mmap. materialize retrieves one selected geometry; large provenance collections remain on disk.

This is a parent-specific compact runtime bank, not the entire COMBS/PL source catalog.

### 4.5 Provenance and independence

Keep these counts separate:
- descriptor hits;
- source observations;
- source aliases;
- unique structures / assemblies;
- unique geometry placements;
- site-AA identities;
- full sequences;
- delivered proposals.

Repeated chains, assembly copies, symmetry permutations and Typed frames are not automatically independent biological evidence. PL source counts must not be added to COMBS C_score.

## 5. Coordinate frames

### 5.1 Current AA-backbone frame

Current transfer uses N, CA and C to define the target AA local frame. Source geometry is transformed into the target residue frame, then sidechain coordinates are materialized in the current parent world frame.

For position i:

    T(A_i <- G) = inverse(T(W <- A_i)) * T(W <- G)

This expresses ligand CG relative to target backbone.

### 5.2 Proposed CG-centric prefilter

CG-centric query is Proposed, not current deployed behavior. Build one local frame per ligand CG, transform all mutable backbone frames into it, and reject only positions that cannot plausibly reach the group under conservative AA-specific reachability bounds.

    T(G <- A_i) = inverse(T(W <- G)) * T(W <- A_i)

Recommended roles:
- CG frame: batch target-centric direction/distance prefilter.
- AA frame: canonical source representation, placement identity and geometry comparison.
- Parent world frame: sidechain/environment and joint proposal clash checks.

Do not use CA–CG distance alone as a hard filter. Sidechain length, CB direction, backbone orientation, chemistry, symmetry and rotamer reachability matter. Prove recall against current AA-frame exact queries before making the prefilter authoritative.

## 6. Runtime data flow

### 6.1 Initialization

1. Resolve and verify installation manifest, catalogs, atom map, chemistry and Designer version.
2. Start one resident Designer session for the engine lifetime.
3. Parse parent once; validate atom elements, chains, ligand chemistry and covalent endpoints.
4. Construct parent identity from sequence, chains, mask, chemistry/bonds, coordinate path/content and relevant configuration.
5. Build parent-specific placement bank and goal context.
6. Build WeightedSites, goal representatives and eligibility views.

### 6.2 Goal context

Live context contains parent-dependent polar inventory, target roles/states, chains, cavity grid, amino-acid role catalog, backbone context and parent references. It is not reusable across a changed parent coordinate state unless identity matches exactly.

### 6.3 Candidate bank and sequence identity

PlacementBank stores immutable geometry and source references. WeightedSites groups candidates by target position and amino-acid identity. Alternative conformers remain accessible internally; source alias multiplicity does not directly multiply sequence prior.

The runtime bank is a partial demand-driven materialization of a larger source domain. A width-8 page is not a full-library census. Expansion must continue through the declared complete source domain before declaring exhaustion.

### 6.4 Goal ordering

GoalOrder builds cheap repair witnesses and prioritizes ligand polar repair, protein polar repair, cavity packing, displacement and cooperative pairs. It uses target role, local proximity, risk and occupancy estimates to order exploration.

Goal ordering is not final scientific acceptance. Missing witness is not proof of infeasibility; fallback must pass the same final admission predicate.

### 6.5 Combination search

CompatibleSites performs lazy finite-domain search with sparse conflict memoization and forward checking. A candidate colliding only with an old sidechain at another mutable position becomes conditionally blocked and records a required replacement. Collisions with immutable environment reject that branch.

For a joint assignment:
- old mutable sidechains are provisionally vacated only when the same proposal replaces them;
- new–new compatibility is checked;
- required partner sites are protected;
- only complete assignments at the real edit budget are considered;
- final serialized whole-proposal geometry is checked again.

Do not use singleton pruning that destroys a valid pair rescue. Do not build a dense all-pairs matrix across every conformer.

### 6.6 Native admission

InteractionAdmission is mandatory in 0.2.0:
1. Serialize actual preview heavy coordinates to delivery precision.
2. Convert search witness into explicit target claims and required residue states.
3. Ask native observer to construct full parent/candidate chemistry.
4. Fix heavy coordinates and declared microstates; perform H-only optimization.
5. Evaluate exact declared atom pairs using one native HBondSet observation.
6. Check required residue-pair energies and new unfavorable repulsive pairs.
7. Check new BUNs and objective-specific polar-removal / packing evidence.
8. Return a versioned certificate bound to parent, candidate preview, native protocol and energy policy.

Only validated candidates are dispatched and added to durable sequence-seen state. A failed conformer does not reserve its sequence; another conformer or witness for the same mutation identity may still pass.

### 6.7 Final proposal

External identity is the full resulting sequence / mutation set. Internally preserve placement paths, conformer witnesses, source aliases, goal modules, exact atom claims, native validation and failure reasons. Multiple rotamers or source aliases for one sequence are not multiple proposals.

## 7. Identity and deduplication contracts

| Identity | Semantics |
|---|---|
| Source observation | Source structure / assembly / residue / atom mapping |
| Descriptor hit | Chemical signature + frame/permutation match |
| Placement | Parent position + AA + canonical heavy-coordinate identity |
| Source alias | Additional observation supporting an existing placement |
| Site-AA identity | (zero-based polymer position, replacement AA); conformers share it |
| Joint mutation identity | Sorted set of (chain, position, new AA) |
| Full sequence | Exact resulting receptor sequence |
| Model input identity | Complex, templates, MSA, ligand, seed and predictor settings; caller-owned |

Current exact placement identity is coordinate- and atom-label-sensitive. It does not perform full approximate RMSD radius clustering or complete chemical graph automorphism canonicalization.

Same-parent full-sequence seen/reservation deduplication exists in the multi-site path. Dispatch is durable; failed/unvalidated proposals must not enter durable seen state. Cross-parent history influences ordering but is not a global guarantee across independent engines/runs.

## 8. Scientific acceptance policy

### 8.1 Polar claims

A polar claim identifies exact chain, one-based physical chain ordinal and atom name at both endpoints. All required claims for a module must coexist in the same native joint pose and compatible microstate. Another H-bond elsewhere cannot substitute for a missing declared edge.

### 8.2 BUN policy

Current policy rejects newly reported buried unsatisfied polar atoms. Existing parent BUNs may remain unless explicitly claimed and proven removed. Pure BUN removal is a valid, separately reported proposal category.

### 8.3 Packing policy

Packing cannot be certified by voxel gain alone. Current policy requires:
- positive joint occupancy gain on one frozen parent grid;
- actual eligible heavy-atom sidechain contact in declared anchor/joint group;
- LJ surface gap ≤0.5 Å under recorded native radii/CountPair protocol;
- negative and improved strict sidechain fa_atr + fa_rep;
- negative complete residue-pair energy;
- no new buried unsatisfied polar atoms.

Shared new voxels count once. Shared old occupancy is lost only when every old owner is replaced. Joint packing must be recomputed on the combined proposal; single-site gains cannot simply be summed.

### 8.4 Repulsion policy

Versioned policy uses ref2015 weighted short-range EnergyGraph terms. For each pair with at least one edited endpoint, reject if candidate pair energy rises above max(parent_pair_energy, 0) while weighted fa_rep also increases. Numerical tolerance is 1e−6 REU. Parent/candidate graph coverage, scorefunction weights, protocol and residue domain must match before absent sparse edges can be interpreted as zero.

Native Etable BB/SC partition and CountPair are used for packing contact attribution. Do not substitute a generic residue-pair energy map for strict sidechain energy.

This is a local proposal admission protocol, not binding free energy or global folding energy.

### 8.5 Proposal categories

Delivered unique proposals are mutually exclusive:
- interaction_only
- polar_removal_only
- mixed_interaction_and_polar_removal

Mixed proposals count once. Pure removal contributes to BUN-repair output, not newly formed interaction output.

## 9. Performance architecture and profile

### 9.1 Historical 10× native replay

The 2026-12-10 native replay used five historical trajectories, 10 complete native mutate calls per trajectory, same SIF/CPU affinity/parent schedule/seed logic, with mutator lifecycle included.

| Case | Old total | New median | Speedup |
|---|---:|---:|---:|
| GPCR101 | 202.303 s | 9.995 s | 20.24× |
| ZBV003 | 140.731 s | 12.929 s | 10.89× |
| DRD101 | 204.540 s | 9.335 s | 21.91× |
| ZBV001 | 68.297 s | 6.217 s | 10.98× |
| ZBV002 | 71.850 s | 5.910 s | 12.16× |

14/15 individual new runs met 10×. Including process/container/test startup, observed speedups were 4.69–10.51×. This was native CPU replay, not GPU throughput or a guarantee for arbitrary cold starts. Model prediction and acceptance were outside this timing.

### 9.2 Time and memory profile

| Metric | GPCR101 old → new | ZBV003 old → new |
|---|---:|---:|
| Cumulative geometry | 198.36 → 7.44 s | 136.93 → 10.57 s |
| First step | 70.38 → 4.25 s | 69.49 → 8.21 s |
| Same-parent successful mutate median | 376 → 33 ms | 318 → 44 ms |
| Peak RSS | 7.25 → 1.05 GiB | 4.41 → 1.22 GiB |

Geometry construction was >97% of baseline time in the two main cases. Main gains: compact arrays, indexed retrieval, skip irrelevant geometry, fewer repeated deserializations/fits/materializations and same-parent parsed-state reuse.

New draw work was not free: pair checks, polar burden and occupancy checks increased cumulative draw time. This must remain visible in profiling.

### 9.3 Optimization status

| Technique | Status | Actual use / boundary |
|---|---|---|
| Packed arrays / SoA | Verified in compiled backend | Reduce object creation and repeated parsing |
| mmap | Verified | Immutable indexed arrays and SQLite placement bank |
| Precomputation | Verified | Source chemistry and descriptor indexes; parent geometry remains dynamic |
| Batch query | Verified | Chemical signatures / spatial ranges |
| Vectorization | Verified | Backbone predicates and geometry filters |
| Incremental computation | Partial | Same-parent parse/cache and occupancy deltas; parent changes rebuild dependent context |
| Sparse search | Verified in controller | Sparse conflicts, conditional displacement and forward checking |
| Lazy materialization | Verified | Load selected geometry/source only when needed |
| Search expansion | Verified | Demand-driven pages; partial page is not full-domain exhaustion |
| State recovery | Quiescent checkpoint verified | In-flight native worker crash is separate test |

### 9.4 Cost of current native admission

The 2026-12-14 current-main Astrolabe CLI canary generated A:D273S on the exact fixed parent and seed. It took 307.583 s end-to-end and performed 29 native observations, with one accepted admission. The earlier v4 adapter canary took 136.575 s and 9 native observations. Search order differed; neither is a controlled before/after throughput benchmark.

GPCR101 v5 public-API run delivered one S175G pure polar-removal proposal in 32.917 s. The 2-edit search reached a 900 s operation budget without delivery; 4-edit search was not entered. It stopped at walltime_budget, not scientific exhaustion. This shows the stronger admission gate changes the cost profile; it is not a new 10× result.

## 10. Problems and suspicious points

### 10.1 Database and source

| Issue | Status | Why it matters / next check |
|---|---|---|
| PL source volume ~170 GB | Verified | Not per-trajectory RAM; measure actual pages/bytes read per query |
| Full PL COMBS-style geometric clustering | Gap | Exact dedup and aliases do not remove all near-identical geometries; run full source-level clustering census |
| Source independence | Gap | PDB IDs, assembly copies and homologs are not independent evidence; add optional independence clusters |
| Unified COMBS/PL physical database | Proposed | Current backend catalogs/query paths remain source-specific; define canonical observation schema and parity tests |
| 0.5 Å meanings | Risk | Spatial cell, descriptor RMSD, interaction clustering and representative cutoff are different parameters |

### 10.2 Geometry

| Issue | Status | Why it matters / next check |
|---|---|---|
| CG-centric prefilter | Proposed | May reduce position × CG queries; prove recall against AA-frame exact route |
| AA-frame approximate dedup | Gap | Current identity is exact coordinate bytes; build per-position/per-AA RMSD census |
| Chemical symmetry | Scoped audit | D/E/F/Y symmetry normalization added zero merges in audited page; broader variants untested |
| Typed angular predicates | Experimental | Selected-only calibration insufficient for universal defaults |
| COMBS backbone filters | Policy-dependent | Preserve contact-specific ABPLE/DSSP/phi-psi semantics; no universal hard gate |

### 10.3 Candidate quality / physical evidence

| Issue | Status | Why it matters / next check |
|---|---|---|
| Proximity vs actual H-bond | Fixed in 0.2.0 admission | Audit every delivered certificate |
| Histidine state fidelity | Certificate-bound, downstream caveat | Heavy-only preview does not encode H/tautomer; revalidate after predictor/relax |
| Broad clash threshold | Old failure mechanism | Broad geometry remains cheap screen; native pair energy is final local admission |
| Voxel-only packing | Fixed in final admission | Require joint voxel + eligible LJ contact + energy gate |
| Joint packing | Fixed | Recompute shared occupancy on complete proposal |
| New BUN burden | Fixed in admission | Keep full-context parent/candidate audit |
| Predicted structure outcome | Open | Revalidate exact claims after prediction/relax |

### 10.4 Search, identity and recovery

| Issue | Status | Why it matters / next check |
|---|---|---|
| Rotamer multiplicity | Intentionally retained | Alternatives can rescue pair feasibility; quantify redundancy without deleting rescue |
| Full sequence dedup | Current-parent multi-site path | Cross-parent / independent-run policy remains caller-owned |
| Pair search | Conditional sparse search implemented | Audit required partner closure and no false exhaustion |
| Phase starvation | Fixed in 0.2 | Preserve fairness tests and category distribution |
| Recovery | Quiescent boundary verified | Fault-inject observer, preview and dispatch boundaries |
| Exact edit budget | Verified | Pagination must never silently reduce mutation count |

### 10.5 GPCR101 candidate bank audit

The 2026-12-14 read-only census used first parent of ADRB2–NVP, width=8, incomplete traversal. It is a census of the materialized page, not full library.

| Item | Observed |
|---|---:|
| Placements | 45,345 |
| Site-AA identities | 451 |
| Source links | 52,088 |
| Distinct source IDs | 31,051 |
| COMBS | 12 |
| COMBS_goal | 35,382 (~78%) |
| PL | 9,951 |
| Additional merged geometry matches | 6,743 |
| Deferred source assignments | 31,198,541 |
| Single placements passing old broad clash | 29,453 |
| Conditional placements requiring another mutable replacement | 10,901 |
| Fixed-environment clash placements | 4,990 |

No exact duplicate coordinate placements were found. Six near-duplicate groups appeared only when coordinates were rounded to three decimals; direct heavy-sidechain RMSDs were ~0.00020–0.00071 Å. This is not an exhaustive RMSD-radius census. D/E/F/Y symmetry normalization added zero aliases in this page.

451 site-AA identities are not 451 valid proposals. 45,345 placements are internal geometry alternatives. 31,051 source IDs are not independent PDB structures. The page did not exhaust all deferred assignments.

### 10.6 Historical quality failure and correction

Before 0.2.0, current-parent filter admitted proposals using geometry clash, exact edit count and unseen sequence. It did not require all claimed polar interactions to qualify in a single native joint pose. In three archived GPCR proposals, four pair modules declared eight polar proximity edges; prior native audit qualified one edge and no pair module had both required edges. This was a selected counterexample set, not a random bank precision estimate.

H-only native validation then exposed another failure: candidates with verified H-bonds could still create severe repulsive residue pairs. Examples: N284K (total score delta +47.02; fa_rep delta +50.70), V86R+Y171T (+103.59; +90.36), V86A+S179K (+17.83; +16.69). Final per-pair energy policy rejects them.

Current positive canary: A:D273S, SER OG to NVP N8–H, HBondSet energy −0.61937 REU, residue-pair energy −0.82766 REU, no new unfavorable repulsive pair, no new BUN, heavy coordinates unchanged during H-only optimization. This validates one canary, not a general success rate.

## 11. Proposed target architecture

### 11.1 Unified canonical interaction observation

Convert COMBS and PL observations into one logical schema:
- chemical group graph and atom roles;
- amino-acid identity and backbone context;
- AA-frame relative geometry;
- sidechain heavy coordinates / conformer identity;
- interaction evidence and uncertainty;
- source provenance and independence metadata.

Keep raw source records and source adapters. Unify query and filtering contract, not evidence semantics. Missing PL crystallographic metadata remains unknown; COMBS C-score must not be fabricated for PL.

### 11.2 Hierarchical clustering

Keep three identity levels:

1. **Interaction geometry cluster**: compare chemical-group geometry relative to aligned N/CA/C backbone, with chemistry-aware atom mapping.
2. **Sidechain conformer subcluster**: compare sidechain coordinates in same AA frame.
3. **Proposal compatibility**: compare placements in current parent world frame.

COMBS references include ~0.5 Å backbone+chemical-group clustering and finer representative selection (~0.1 Å in relevant workflow). These are reference values, not approved universal cutoffs for merged PL+COMBS catalog.

Do not use one cutoff for spatial cells, descriptor retrieval, interaction clustering and rotamer representatives. Calibrate independently. Preserve low-frequency observations when they add distinct interaction modes or rescuing conformers. Popularity is a prior, not a hard deletion rule.

### 11.3 CG-centric prefilter + AA-frame verification

Build one frame per ligand CG and batch-transform all mutable backbone frames. Use conservative reachability/direction checks to reduce impossible positions. Then query the canonical descriptor service and perform AA-frame exact verification. Benchmark recall before making prefilter authoritative.

### 11.4 Sequence-centric output

Position × AA is the unit-site mutation identity. Rotamers/placements remain internal alternatives. Pair search may inspect multiple conformers; final delivery emits one mutation identity set and one resulting sequence. Failed conformer does not reserve sequence; successful certificate does.

### 11.5 Dedicated pair index only if profiling supports it

Current conditional sparse pair search already handles required partners and forward checking. A precomputed residue-pair index is justified only if pair discovery dominates measured cost. Specify pair descriptor/frame, required-partner semantics, chemistry/symmetry, conformer retention, sequence identity, sparse construction and exhaustive finite-domain recall tests first.

## 12. Benchmark and acceptance plan

### 12.1 Correctness
- indexed retrieval vs independent exhaustive oracle;
- range boundaries and symmetry;
- parent identity/cache invalidation;
- edit-budget preservation under paging;
- conditional displacement and pair rescue;
- exact-edge HBond in one joint pose;
- parent/candidate BUN delta;
- pair-energy and CountPair coverage;
- joint occupancy;
- checkpoint restore and duplicate reservation.

### 12.2 Performance
Report separately:
- source/catalog open and page faults;
- parent parse;
- live target inventory;
- backend query;
- placement materialization;
- geometry/clash;
- goal ordering;
- pair enumeration;
- native observer;
- preview write;
- checkpoint/recovery;
- end-to-end time per delivered unique proposal.

Use same parent, mutable mask, seed schedule, edit budget, attempts and native admission policy. Report CPU, affinity, memory limit, page-cache condition, Designer build, asset hashes and process/container startup. Do not compare geometry-only old path with native-admission new path and call it pure search speedup.

### 12.3 Scientific quality
For every unique sequence record:
- mutation count and mutation identity;
- goal categories;
- declared / verified exact interaction edges;
- new / removed / exposed BUNs;
- new unfavorable residue pairs;
- joint packing gain and verified contact;
- source observations and independent support;
- predictor outcome and post-prediction revalidation, if available.

Separate interaction_only, polar_removal_only and mixed. Count unique sequences once.

### 12.4 Status at 2026-12-14

| Area | Status |
|---|---|
| Core / CLI / Astrolabe main integration | Verified; actual current-main CLI canary |
| Native interaction admission | Implemented; actual positive canary |
| Native energy partition / CountPair | Tested; negative examples rejected |
| Regression suite | 203 passed, 0 skipped |
| Historical native geometry speedup | Verified under old timing scope |
| 0.2.0 full native 10× throughput | Not established |
| Full PL source RMSD clustering | Not implemented |
| Canonical unified COMBS+PL storage | Proposed |
| CG-centric all-position prefilter | Proposed |
| Universal Typed/backbone cutoffs | Not calibrated |
| Post-prediction interaction retention | Not established |
| In-flight crash recovery | Not established |

## 13. Engineering rules

1. Do not introduce a second Designer lookup, CLI, dispatch or Astrolabe lifecycle implementation.
2. Do not copy raw COMBS/PL catalogs into Git.
3. Bind every compiled asset by checksum/version and source manifest.
4. Every performance claim identifies timing scope and workload.
5. Every scientific claim identifies parent, coordinates, state, observer protocol and source.
6. Proximity witness is never an H-bond certificate.
7. Clash-free geometry is never a physical-quality certificate.
8. Source alias is not independent observation by default.
9. Rotamer is not an additional unique sequence proposal.
10. Partial page is not full-domain exhaustion.
11. Failed conformer does not reserve a sequence.
12. Parent coordinate change invalidates dependent geometry, goal context and occupancy.
13. Expensive native validation belongs at proposal admission, not every broad database comparison.
14. Do not tighten cutoffs without measuring recall, false merges/splits and rescued pair solutions.
15. Preserve negative controls and failed runs.

## 14. Primary evidence

Internal:
- docs/CURRENT_IMPLEMENTATION_MAP.md
- docs/CANDIDATE_FILTER_AUDIT_20261214.md
- docs/CANDIDATE_REPAIR_20261214.md
- docs/COMBS_FILTER_REFERENCE_20261214.md
- docs/COMBS_RIF_COMPARISON_20261214.md
- benchmarks/results/20261214-candidate-filter-audit/
- benchmarks/results/20261214-candidate-repair/
- benchmarks/results/2026-12-14-native-astrolabe-main/
- benchmarks/results/2026-12-14-native-astrolabe-v4/
- benchmarks/results/2026-12-14-native-gpcr101-v5/
- benchmarks/results/2026-12-14-native-energy-validation-v2/
- benchmarks/results/2026-12-14-native-validation-suite/

External:
- Polizzi & DeGrado, 2020, “A defined structural unit enables de novo design of small-molecule–binding proteins”, Science, DOI 10.1126/science.abb8330.
- Lu et al., 2024, “De novo design of drug-binding proteins with predictable binding energy and specificity”, Science, DOI 10.1126/science.adl5364.
- COMBS2024 source at c17476366b07e1861a94e133da5bf3a61ba5d6ee: https://github.com/npolizzi/Combs2024
- Rosetta score types: https://docs.rosettacommons.org/docs/latest/rosetta_basics/scoring/score-types

---
文档维护规则：代码或 native policy 变化时更新 implementation map 和 evidence links。Proposed 架构只有在实现并通过 acceptance plan 后，才能改标为 Verified。
