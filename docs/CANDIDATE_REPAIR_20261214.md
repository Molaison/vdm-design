# Candidate 筛选与去重：根因、修复和实测

日期：2026-12-14。旧实现基线：`main c99bee0`；修复包版本：`0.2.0`。

## 1. 结论与证据范围

已定位的主要错误是 **把检索机会当成最终 interaction 已实现，同时让过松的排斥检查漏掉明显冲突**。精确 placement 去重已经生效；扩大候选数量的主要来源是广泛的天然侧链构象搜索、位点级 support 扩展，以及缺少最终目标验收。直接限制每个位点保留的数量会掩盖这些错误，还可能删掉协同替换需要的备选构象。

本轮将当前骨架上的候选验证放进实际 `DesignEngine.sample` 和 `materialize` 路径：完整联合结构、同一组明确化学状态、显式 H-only 优化、指定原子对的原生 Hbond 与 residue-pair 能量验证、不得新增或加重净不利的排斥接触、实际 sidechain packing / polar removal 检查，以及不得新增已测量 BUN。失败构象不会提前占用该序列的去重名额。

这里的通过结论限定于交付的 heavy coordinates、回执记录的化学状态和 native audit 协议。后续结构预测或 relax 改变坐标后，需要在新结构上重新验证；heavy-only preview 本身不编码 His tautomer 或优化后的 H。结合自由能、结构预测后的目标保持和实验功能是后续不同的 readout。

## 2. 同一个真实骨架暴露了什么

对象为 ADRB2–NVP，归档 `composition-4/natural/gpcr101` 的首父本。该 bank 是 `width=8, complete=false` 的已物化页面，不是全库穷举。

| 观察 | 实测 | 解释 |
|---|---:|---|
| 精确 heavy placements | 45,345 | 当前骨架中的位置、AA、规范原子顺序及精确坐标 |
| 精确重复 placements | 0 | 精确去重有效 |
| source–placement 关联 | 52,088 | 其中额外 6,743 条来源关联没有增加 placement |
| site–AA identities | 451 | 不是 451 条完整设计序列 |
| COMBS_goal 来源 | 35,382 | 占 bank 约 78%；使用天然侧链构象，在当前骨架重找目标 |
| COMBS_goal 中仅因 displacement support 位点扩展而入库 | 4,537 | 无 polar/cavity/secondary 标记，仍可能为协同替换提供构象 |
| mask 内 placement | 45,344 | 另外 1 条在当前 mask 外 |
| 单独通过原 broad clash 检查 | 29,453 | 这不是完整 native 能量或 interaction 通过数 |
| 需共同替换其他侧链 | 10,901 | 需要保留协同搜索，不能作为单点直接交付 |
| 固定环境 clash | 4,990 | 可使用已有 clash predicate 前置排除 |

不同身份域不能相加或直接构成单调 funnel。上述统计及 SQL/脚本来源见 [旧 candidate 审计](CANDIDATE_FILTER_AUDIT_20261214.md) 和 [COMBS/RIF 代码对照](COMBS_RIF_COMPARISON_20261214.md)。

### 三个归档 proposal 的实际反例

旧 step 1–3 的四个 pair modules 共声明八条 polar edges。既有 native audit 只确认一条；三个 proposal 均缺少所声明的必要边。随后固定全部 heavy atoms 和 imported microstates，显式执行 H-only packing，仍为 **1/8**。每个 pose 有 52–53 个 H 改变，最终 heavy coordinates 保持不变。

例如 step 1 的 Asp179 OD2–Ser175 OG 距离 2.932 Å，仍没有通过该 native Hbond 判据；Asp179 OD1–Ser136 OG 距离 3.942 Å，也未通过。距离接近并不足以确认方向正确。Step 3 的其他 backbone Hbond 不能代替缺失的目标边。

这三个归档样本是用于复现错误的反例，不是随机样本，不能用 1/8 推算整个 bank 的 precision。H-only 复核也没有穷举所有 microstates 或允许 heavy-atom relaxation。

### 氢键通过后，仍发现原排斥检查过松

本轮先加入 exact-edge HB/BUN 验收，再对其真实输出作独立的 native 能量分解。三个不同方案能形成声明氢键且没有新增 BUN，但都增加了明显排斥，因此不能作为最终修复的通过样本：

| 中间版本的方案 | 相对父本 total score 变化 | 相对父本 `fa_rep` 变化 | 具体冲突 |
|---|---:|---:|---|
| N284K | +47.02 | +50.70 | K284–Y288 pair 从 −3.43 变成 +39.41 |
| V86R + Y171T | +103.59 | +90.36 | R86–F141 pair 从 −0.97 变成 +62.08 |
| V86A + S179K | +17.83 | +16.69 | K179–NVP pair 从 −0.40 变成 +9.42 |

数值是同一 fixed-heavy、H-only native 协议下的加权 Rosetta terms / units。`fa_rep` 是不同残基原子间的 Lennard-Jones 排斥项，`fa_dun` 是不同的侧链构象先验；这三例的主要异常不是简单的 AA reference term 变化。原始分解和复现源码见 [能量反例摘要](../benchmarks/results/20261214-candidate-repair/native-energy-failure-summary.json)、[完整观测](../benchmarks/results/20261214-candidate-repair/native-energy-probe.json.gz) 和 [原版 probe/worker](../benchmarks/results/20261214-candidate-repair/native-energy-probe-sources.tar.gz)。[Rosetta 官方能量项定义](https://docs.rosettacommons.org/docs/latest/rosetta_basics/scoring/score-types)

原 broad clash predicate 使用 `0.75 × (radius_i + radius_j)`；C–C 半径各 1.7 Å 时，2.60 Å 的间距会通过其 2.55 Å 界限。COMBS2024 非 Hbond `c_alkyl` 分支的相应 clash 界限为 3.3 Å。这是明确的类型/协议差别，不能把原 broad check 的“无 clash”当成完整的物理资格。

Packing 也有独立的逻辑反例：当前开放口袋 voxel shell 中，距 ligand C 达 6.60 Å 的新 Ala CB 仍可得到 +18 voxels；2.60 Å 的压缩 C–C 则可得到 +21。它们由实际 grid/clash/contract 函数复现，native observation 使用显式 synthetic 测试夹具，不能当作 GPCR native 统计。这说明填入 voxel 既可能没有实际近接触，也可能奖励过度压缩。`observed_pl_contact` 不能仅凭 voxel gain 取得当前目标接触的资格。

## 3. 与 COMBS / RIF 原始设计策略的对照

| 设计问题 | 原始策略 | 本项目的缺口与处理 |
|---|---|---|
| 来源能否转移到当前目标 | COMBS 匹配 backbone 与 interacting chemical group；RIFGen 在当前 target 上构建 polar/apolar interaction field | `COMBS_goal` 只提取并放置侧链 heavy conformer，原始 iFG interaction 没有完整转移；PL 也明确标记 heavy-distance-only。来源标签保留，但不再自动赋予有效 interaction 身份。 |
| Hbond 是否成立 | COMBS 使用显式 H、acceptor-base、距离与角度；RIF 使用方向性 Hbond rays 和 target score | 当前 role complement + 4 Å 只作为搜索与排序。最终按同一联合 pose 的 native HBondSet 验证确切 atom pair。 |
| 接触是否被其他局部排斥抵消 | COMBS 区分 atom-type-specific clash/contact；RIF 用 rotamer–target 及联合 packing 能量筛选 | 原 0.75 radii 只保留作 broad geometric predicate；最终还检查实际 native residue pairs，不能让一条弱 HB 抵消别处新出现的强排斥。 |
| Packing 是否真实参与接触 | COMBS 对当前原子对做 contact 分类；RIF apolar 生成使用 target energy cuts | voxel gain 之外必须有声明范围内的新侧链近接触及改善的 native sidechain LJ 贡献；`observed_pl_contact` 明确要求当前 ligand-chain 接触。 |
| 多条边能否同时成立 | COMBS 的 pose/network 检查；RIF 最后 packing 并可重算 satisfaction | 所有必要边必须由同一实际 microstate 和同一次 joint observation 支持；不能拼合不相容 aliases/states。 |
| 去重与搜索压缩 | COMBS 区分 source context、vdM cluster、rotamer representatives；RIF 使用 6D bins 和有限容量 | 保留精确 placement 去重、source aliases、完整序列去重。没有把 RIF 的近似 top-capacity 当成无损去重，也没有任意新增 top-N 截断。 |
| backbone 适配与统计先验 | COMBS 可按 ABPLE/DSSP、φ/ψ、cluster enrichment 等筛选/排序 | 已有可选 backbone/Typed filters 继续保持明确配置语义。未用少数已选样本给所有化学类型制定新的默认阈值。 |
| 后续设计改变接触 | COMBS 2024 观察到末轮优化破坏 intended vdM，随后在 relaxed backbone 重跑搜索 | 验证绑定实际交付坐标；预测/relax 后必须复验。 |
| 新的极性负担 | COMBS 2024 最终筛选检查 protein 与 ligand 的 buried donors 和 acceptors | 对局部 proposal 采用增量规则：允许保留父本已有 BUN，拒绝新增已测量 BUN；packing 收益不能交换新的极性负担。 |

原始论文与固定版本源码的详细依据分别见 [COMBS 对照](COMBS_FILTER_REFERENCE_20261214.md) 和 [RIF 对照](COMBS_RIF_COMPARISON_20261214.md)。原软件的约束和能量筛选有配置条件；本报告没有假设任意 COMBS/RIF 默认调用都自动保证全部 Hbond。

## 4. 已实现的验收规则

### 4.1 全部交付路径使用同一个门控

`InteractionAdmission` 接入目标优先搜索和完整 fallback。它验证 exporter 实际写出的三位小数 heavy coordinates，并重新进行联合 clash 检查。输出必须携带完整验证回执；`materialize` 核对回执、native 协议、父本与最终 preview 内容，不接受仅有 `accepted=true` 的截断信息。

单点、双点和多模块组合都使用同一规则。没有 observer、observer 超时或 native 化学载入失败会产生执行错误，不会降级成 proximity-only 成功，也不会伪称候选穷尽。

### 4.2 明确目标、状态与实际测量

- **Polar contact：**确切 chain/ordinal/atom 的必要边全部通过既有 HBondSet 判据，默认 HB energy < 0；所在 residue pair 的加权 native short-range interaction 也须 < 0。其他 partner 的 Hbond 不能补缺。
- **State：**同时实现一组无冲突的 residue types，包括 His tautomer；H-only packing 固定全部 heavy atoms、His states，关闭 HNQ 翻转。
- **Packing：**在同一 frozen voxel grid 上重新计算联合新增覆盖和联合丢失覆盖，要求净增益 > 0。还必须有 declared anchor / joint group 中实际改变的 sidechain 参与近接触：在 native CountPair-eligible heavy-atom pairs 中，LJ surface gap ≤ 0.5 Å、严格 SC 分解的加权 `fa_atr + fa_rep < 0` 且比父本改善、完整 residue pair 也 < 0。被 CountPair 排除的共价近邻不能作为该接触证据。`observed_pl_contact` 的 partner 限定为当前 ligand chain。重叠的新增 voxel 只算一次；joint 目标允许 cooperative support，不强迫每个成员独自改善。
- **Polar removal：**原目标在同协议 parent audit 中确实是 BUN，替换确实移除该极性负担，且报告范围内 BUN 减少。
- **所有类型共同满足：**`compare_audits(parent, candidate).complex.new_unsatisfied` 为空。该集合检查强于“BUN 总数不增加”。
- **所有类型共同满足的排斥规则：**对至少一端发生编辑的每个 native pair，若 candidate pair energy 高于 `max(parent pair energy, 0)`，同时 `fa_rep` 增加，则拒绝。逐 pair 检查避免许多旧负能量项掩盖新局部冲突。仅使用 1e−6 REU 数值容差；未把整个 protein 的 total-score 差或 RIF 特定阈值移植为硬门。

EnergyGraph 必须声明完整覆盖，parent/candidate 的 scorefunction、weights、protocol 和 residue domain 必须相符，才能把不存在的稀疏图 edge 解释为零。Packing 的 sidechain energy 使用 Rosetta 原生 Etable BB/SC 分区与 CountPair；只读取已确认严格分解的 `fa_atr` / `fa_rep`，并记录 `fa_sol` 作诊断，不能把通用 SC_SC API 的完整 EMap 当成纯 sidechain energy。该原生分区也包含与侧链重原子相连的 H。

0.5 Å 是本次明确记录的 packing spatial-gap policy，使用 native LJ radii，并与能量、占据和 BUN 条件联合使用；它不单独证明有利接触，也不冒充 COMBS 原子类型半径定义。`fa_dun`、整体折叠稳定性和结合自由能不在这项局部 pair 验证的覆盖范围。

BUN 的范围是 audit 中报告且 source-present 的 polar atoms，包括 interface 外条目。采用现有 buried SASA 阈值 1 Å² 和 qualifying-Hbond 满足定义；不将其称为另一个 BUN 算法或实验自由能。任何不同协议必须显式记录并作为新的轨迹状态。

用户于本轮确认保留纯 BUN 移除作为独立修复。已交付的 unique proposals 分为三个互斥类别：`interaction_only`（仅有 verified polar contact / packing 目标）、`polar_removal_only`（仅移除 BUN）、`mixed_interaction_and_polar_removal`（同时包含两类目标）。Benchmark 根据最终通过回执中的实际 objectives 分类，混合方案只计一次；interaction 产出统计明确区分是否包含 mixed，纯 removal 不计入新 interaction 数。

### 4.3 防止错误拒绝与目标漂移

同一个 heavy pose 可继续尝试全部可用 atom/state 描述；只拒绝第一种描述不能让整个 sequence 提前 exhausted。有初始目标时，替代描述必须保留目标原子、anchor 位点及 pair 关系，不能把失败的 polar 目标改标 packing/removal。无初始 witness 的完整 fallback 明确建立自己的目标。

额外修复了跨链相同 ordinal 被混淆、保留 backbone target 错误禁止侧链替换，以及 edit budget 改变时复用过期 eligibility/goal-plan 缓存的问题。

### 4.4 去重、恢复与成本

精确 bank 和 aliases 不变。请求局部的 `EligibleSites` 使用已有 clash predicate、必要替换预算和依赖闭包排除不可能的条目，保留可行的 cooperative replacements。穷举小型 native-clash oracle 验证过滤前后可行组合相同。

同一 parent 的已交付完整序列及 batch reservations 继续排除。未交付和验证失败不会污染 durable seen 集合；snapshot/resume 保留序列状态并绑定验证配置及实际 native 协议。新策略使用 `compositional-validated-v3`，旧的 proximity-only checkpoint 不会被静默当成新验证状态。

组合遍历还修复了独立的重复工作：原 DFS 会固定一个失败 pair，先与大量其他模块组合，也会重复检查仅模块顺序不同的同一组合。现在按 rank 逐步展开各 partition，在形成完整组合前排除共享位点/保留 partner 冲突；只去掉排列重复，不因某个 joint pose 失败而删除该模块。原小域回归中的 81 / 484 次完整验收分别降至 3 / 3 次；40 个连续共享 anchor 的模块后，1 次完整验收即可到达第一个合法成功组合。这些是控制 admission 的搜索回归，不是 native 成功率或 10× 吞吐证据。

另外，旧 soft overlap 只看 ligand，而且先挑每个 site–AA–target 的第一代表构象，随后才应用风险排序。现在把保留 protein 的压缩也纳入 soft risk，并在挑优先代表前排序，沿用相同的 bonded/conditional replacement 排除。元素半径在这里仅用于排序；完整 bank 和 fallback 保留，最终交由 typed native 能量验收。

单点搜索另有 phase 排序错误：旧实现把 ligand、protein、cavity 等目标各自整段排列，有限 lookahead 在大量失败 ligand 目标后才访问其他类型。修复仅将 size=1 的各 phase 轮流取一个，保留各 phase 内排序、所有模块及原 atom/state/target 声明。小域反例含 256 个失败 ligand 目标时，合格 protein 和 cavity 目标分别在第 2、3 次完整验收到达；空 phase 不阻塞，size=2 和所有科学门控不变。

每条 trajectory 使用常驻 native worker；同一 preview、同一完整化学状态和同一配置下的其他 atom/witness 声明复用 observation。His tautomer 等状态改变会独立执行 H-only 优化和 native audit。Packing/preview 也缓存。请求局部 eligibility 缓存按 parent、mask、budget 区分。`interaction-validation/admissions.jsonl` 记录新的 native 测量和成功输出，提供具体 missing edges/new BUN；汇总计数还包括所有被缓存的声明尝试。

## 5. 实测记录

### 5.1 实际 Astrolabe 入口产生的最终正例

基于当前 Astrolabe `main` 的最小适配，使用实际安装的 `vdm-design 0.2.0`，经现有 `astrolabe run --standalone input.json --proposal-only --profile`，在原任务、原 seed 47205、原 mutable mask 和单点预算下生成 **A:D273S**。Runtime 挂载安装包而非 repo 的 `src`。适配器从 task/runtime 自动建立 observer，无需额外用户脚本或 observer 配置。

本报告中的 D273S、S175G 等位置使用 one-based physical chain ordinal，即从 1 开始的链内顺序；原 core placement 的 `position` 从 0 开始。Native edge 使用前者。它们不自动等同于原 mmCIF/PDB 的 author residue number。

| 检查 | 实测 |
|---|---|
| 确切原子对 | SER OG 接受 NVP N8–H 的氢键 |
| Native HBondSet energy | −0.61937 REU |
| 所在完整 residue-pair 加权能量 | −0.82766 REU |
| 声明 / 验证的必要氢键 | 1 / 1 |
| 新增不利排斥 pair | 0 |
| 新增 BUN | 0；parent / child 报告数均为 208 |
| H-only 优化中的 heavy coordinates | 完全保持 |
| 独立 native joint-pose 测量 | 29 次，1 次通过 |
| 端到端时间 | 307.583 秒，exit 0 |

材料化后的 preview 与被测结构内容相同，也与先前适配 checkout 的 D273S 正例逐字节相同。证据、原 task/runtime、完整 validation receipt 与 source manifest 见 [当前 main + 安装包的最终运行](../benchmarks/results/2026-12-14-native-astrolabe-main/README.md)。先前 v4 运行的 9 次测量 / 136.575 秒及可查看结构包保留在 [历史适配正例](../benchmarks/results/2026-12-14-native-astrolabe-v4/README.md)；两个运行的搜索排序不同，这些时间不构成通用提速结论。本次运行证明实际 mutator 入口接线以及该候选在记录坐标/状态中的资格，不据单个正例推断全库成功率。

Main 接入还通过 23 项 architecture ratchet、4 项 selected/disabled/null vdM 资源回归；在真实 SIF 中主动禁止导入 `vdm_design` 后，共享 startup/recovery/base、非 vdM 和 disabled/null 路径的 9 项检查仍通过。仅实际使用 vdM 的任务才要求新 package 与 PyRosetta。

### 5.2 原生能量和恢复检查

[原生 energy observer 验证](../benchmarks/results/2026-12-14-native-energy-validation-v2/README.md) 对 N284K、D273N 和重复 N284K 执行 A–B–A 状态顺序检查。两种历史 HB/BUN 通过方案均被最终能量门拒绝；重复 N284K 的完整观测除计时外相同。AB / ABC parent 完整图分别有 8,859 / 17,150 条边，Etable 四个 BB/SC 分区重构误差不超过 7.1e−15 REU。Qualified ZBV parent 也通过载入、固定 heavy、分区与 CountPair 验证，其共价 SG–CAB 不被计为非键 packing contact；这项检查未产生新的 ZBV proposal。

包含实际 Designer parser-contract 的最终自动化回归为 **203 passed，0 skipped**。回归覆盖 exact atom/state、同 pose 联合成立、BUN/能量/packing 反例、替代 witness、单点/双点/组合、最终三位小数坐标、序列去重、checkpoint 失配以及 phase 公平遍历。命令、环境和完整日志见 [自动化回归记录](../benchmarks/results/2026-12-14-native-validation-suite/)。自动化回归与真实候选产出分别记录。

### 5.3 同一个 GPCR101 骨架的 public-API 重跑

最终 v5 使用原 parent、原 25 个可变位点、CPU 4/5 和相同的 seed 分配规则，依次请求实际 1、2、4 edits；没有缩小 mask、关闭双残基协同或放宽物理门。

| 验证项目 | 实际结果 |
|---|---|
| 1 edit | S175G 通过，32.917 秒；属于 polar removal，0 条声明/新验证 HB，0 个新增 BUN |
| 2 edits | 搜索在总计 900 秒的操作预算处中止，未交付通过方案 |
| 4 edits | 本轮尚未进入 |
| 恢复后生成另一条 unique proposal | 本轮尚未进入 |
| 原生 joint-pose 测量 | 212 次，交付 1 条上述 removal 方案 |
| 科学穷尽结论 | 0 次；时间限制记录为 `walltime_budget` |
| 含正常收尾的总时间 | 902.638 秒 |

同一最终能量门下，phase 修复前的 v4 在 78 个 ligand observations 之后才访问并接受 S175G，用时 362.474 秒。v5 在第 2 个 native observation 就访问并接受该 protein 目标。更可靠的改进证据是目标被实际访问的次序；这些单次时间未控制 OS cache，也不是完整轨迹吞吐基准。

运行结束后，另以真实 v5 `snapshot-progress.json` 执行 public-API `open → restore_state → snapshot_state → shutdown`：0.219 秒完成，完整 identity/payload 相等，S175G 的已发序列仍在 `seen`，重复记录该既有 sequence 保持幂等，native identity/protocol/energy policy 保留。该检查未调用 `prepare/sample/materialize`、未产生 native observation；它验证真实状态和去重记录保留，不代替一条新的 native 续采正例。

完整输入、原记录、拒绝原因、冻结源码与短恢复回执见 [GPCR101 最终 public-API 运行](../benchmarks/results/2026-12-14-native-gpcr101-v5/README.md)。S175G 的收益是移除已验证的未满足极性负担，统计中单独记录，未计入新形成 interaction 的产出。

后续 10× 有效 proposal 吞吐、GPU utilization 和结构预测后的目标保持需要同资源、同预算的完整轨迹比较，本次局部筛选修复不据静态测试宣称这些目标已经完成。

## 6. 交付与实际启用

`vdm-design` 更新为 **0.2.0**，核心筛选/去重修复提交为 `6198ac4`。当前 f102 的 Astrolabe `main` 已 fast-forward 到经过真实 CLI 验收的适配提交 `2c76c7a`。现有 CPU Python 环境与 CLI 的 `core-only` 挂载均已升级，实际 import 检查确认版本 0.2.0 且存在 native worker。发布安装包的 23 个 runtime Python 模块与 canary 使用的安装包逐字节一致；差别仅为 README 元数据更新。

使用者继续通过已有 `_type: vdm_ligand`、selectors 与 stage mutation budget 进入；observer 化学配置由 task 自动生成。接入基于实际 main，只移植必需的 adapter、审计/化学 owner 和条件性 runtime/recovery 接线，没有合并旧任务分支其余差异。

实际启用回执见 [activation-receipt.json](../integration/astrolabe/activation-receipt.json)，包回执见 [release-package-receipt.json](../integration/astrolabe/release-package-receipt.json)。`activation-inventory.json` 是升级前记录。Astrolabe 自身的远端在本轮未推送；其已启用的完整增量提交通过 [适配 bundle 与 patch](../integration/astrolabe/README.md) 随本仓库交付。
