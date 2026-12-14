# COMBS 对照：从候选搜索到实际 interaction 验收

日期：2026-12-14。比较基线：vdm-design `main c99bee0`；本文件记录 COMBS 原始论文、官方源码，以及本轮新增的 interaction contract。RIFGEN/RIFDOCK 的独立对照由另一份研究负责。

## 1. 结论

现有问题主要发生在搜索结果进入最终 proposal 的边界：4 Å 内的互补 polar centers、vdM 命中、cluster popularity 和 clash-free placement，都没有单独证明指定原子对在最终联合 pose 上形成 hydrogen bond。COMBS 原始流程也没有把这些量当成同一件事：库构建筛数据质量，几何匹配和聚类缩小搜索，contact 计算与可配置约束检查实际 pose，后续设计仍需重新匹配和验证。

我们需要保留宽搜索及替代 conformer，同时把 witness 编译为明确要求，在一次原生化学状态一致的 observation 上验收全部声明边。没有 witness 的 fallback 必须生成完整目标证据或被拒绝。Packing 与 polar removal 使用各自的联合测量；不能用任意新增 Hbond 替代指定边，也不能把它们统称为 Hbond repair。

这次修复选择复用已存在的 Rosetta HBondSet 定义，不把 COMBS 的距离/角度数字直接移植成新的默认阈值。两者不是已经证明等价的 acceptance policy；heavy-only bank 也没有完整复现 COMBS 判据所需的 H 与 acceptor-base 信息。

## 2. 原始来源与版本

| 来源 | 本轮核查范围 | 可追溯版本 |
|---|---|---|
| Polizzi & DeGrado, *Science* 2020, “A defined structural unit enables de novo design of small-molecule–binding proteins” | vdM 定义、0.5 Å 聚类、sidechain/rotamer 与 cluster 的区别 | [DOI 10.1126/science.abb8330](https://doi.org/10.1126/science.abb8330)；[作者稿 PDF](https://escholarship.org/content/qt5h76n246/qt5h76n246_noSplash_1770d1f56d85a9648433299bb7ad4596.pdf?t=qhgvkv) |
| COMBS 2020 原始公开代码 | 原始 apixaban 实现；明确 archived repository | [npolizzi/combs_pub](https://github.com/npolizzi/combs_pub/tree/a649d6104d7fb81cd75d9a838d630fda1ec5cc4e) |
| Lu et al., *Science* 2024, “De novo design of drug-binding proteins with predictable binding energy and specificity” | 早期失效原因、交替 COMBS/Rosetta、最终筛选条件 | [DOI 10.1126/science.adl5364](https://doi.org/10.1126/science.adl5364)；[最终期刊作者稿 PDF](https://escholarship.org/content/qt1n36t5kk/qt1n36t5kk.pdf) |
| COMBS2024 官方代码 | 当前 `_sample` 入口、库构建、contact 与 Hbond 几何、官方 tutorial | [npolizzi/Combs2024](https://github.com/npolizzi/Combs2024/tree/c17476366b07e1861a94e133da5bf3a61ba5d6ee) |

2024 最终期刊作者稿第 3–5 页直接说明：先前末轮 sequence/backbone optimization 曾使关键侧链偏离 intended vdM；作者采用 backbone-dependent vdM，并在 Rosetta 改变骨架后重新搜索至收敛。最终选择同时考虑 vdM score、protein/ligand 所有潜在 buried donors **和 acceptors** 的满足、低 Rosetta energy，以及与相关配体的 clash。该陈述来自最终期刊版本，不能用 preprint 中不同的实验数目或筛选表述替换。

## 3. 分层对照与具体问题

| 环节 | 原始 COMBS 已核实的做法 | 对我们流程的含义与修复 |
|---|---|---|
| Source quality | `parse/comb.py` 要求可用 φ/ψ，剔除 clash；局部 residue 记录使用 RSCC ≥ 0.8、RSR ≤ 0.4、RSRZ ≤ 2，所选原子 B-factor 1–60、occupancy ≥ 0.99；同链接触排除序列距离 ≤ 8；检查 CG 原子完整性 | 来源可靠性是独立证据。Bank alias 数量不能替代独立来源数量；重新安装库时要保留这些来源筛选与原子完整性记录。上述数字是核查到的具体代码条件，不声称是所有 COMBS 运行的统一策略。 |
| Source 去重 | `parse/nr.py` 对接触两端的局部序列上下文聚类；这里的距离是 sequence mismatch fraction，不是空间 RMSD | 一个 PDB、多个 descriptor hit、多个 source alias 不应被当作独立支持次数。来源去重与放置坐标去重必须分开。 |
| vdM clustering | 2020 定义对齐 backbone + interacting chemical group，以 0.5 Å 聚类；sidechain 不在该对齐中，一个 cluster 可以包含多个 rotamers。2024 还提取 CG/sidechain 多级 representatives，并处理对称原子置换 | Cluster ID 不能当作唯一 sidechain placement ID。几何去重应在同一 parent frame、同一 position/AA、明确对称映射下做；删除冗余时保留不同 conformer 与 provenance。 |
| Popularity / backbone | `C = ln(cluster_size / average_cluster_size)`；2024 `_load_res` 可依 ABPLE/DSSP、Cscore、top rank、rotamer/φψ 条件选 reps | 这是先验与搜索优先级。高 score 并不确认目标 pose 上的 exact interaction，φ/ψ 设置也不是所有接触都统一启用的硬门。 |
| Clash 与 contact | `contacts.py` 使用 atom-type radii、overlap tolerances，并区分 clash、close/wide contact、Hbond；polar overlap 是否容许还依赖显式 Hbond 几何 | 当前简单 clash scale 和 4 Å role complement 只完成部分检查。Packing contact 不能借由“极性原子靠近”升级成 Hbond。 |
| Pose / network | 实际入口为 `design._sample`。`find_poses` 先剔除 clash，算 ligand contacts，再执行配置的 contact/burial 等约束；2020 `_make_nonpairwise_en` 已对整组选择重算 contacts、BUN 与 ligand constraints | 最终联合组合必须再验收。几条分别可行的边，可能要求不兼容的 microstate/H orientation；单边不同 pose 的结果不能合并。 |
| Post-design | 2024 论文在 backbone/sequence 改动后重跑 COMBS，并用结构与实验检验设计 | 验收必须绑定被交付的坐标与状态；若后续预测/relax 改了结构，旧 witness 的通过结果不能继承为新结构通过。 |

源码依据：[`parse/comb.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/comb.py)、[`parse/nr.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/nr.py)、[`parse/cluster.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/cluster.py)、[`parse/reps.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/reps.py)、[`contacts.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/contacts.py)、[`_sample.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/_sample.py)、[2020 `sample.py` 的联合组合评分](https://github.com/npolizzi/combs_pub/blob/a649d6104d7fb81cd75d9a838d630fda1ec5cc4e/combs_pub/design/sample.py#L891-L920)。

必须保留一个区别：COMBS 包提供了可配置约束和软评分，不代表调用任意 COMBS API 都自动执行严格的全网络 certification。例如 `_sample.check_csts` 在无约束时返回 true；若干 clash/BUN/constraint 项在组合优化中是有限 penalty。我们加入统一 admission gate，是为兑现本项目对交付 candidate 的明确要求，而不是声称原始 COMBS 的每个候选天然都已通过同样的硬门。

## 4. COMBS 几何能否直接变成轻量 hard filter？

### 4.1 官方完整判据需要哪些坐标

COMBS2024 `hbond_test` 同时要求 D–A ≤ 3.9 Å、H–A ≤ 2.6 Å，以及 ∠D–H–A、∠A2–A–D、∠A2–A–H 全部 > 80°。Sulfur acceptor 有单独的 4.2 Å / 3.0 Å 距离分支。2020 archive 的普通 H–A 阈值为 2.5 Å；不能把两个版本混写。

这里 D 是 donor heavy atom，H 是其显式 hydrogen，A 是 acceptor，A2 是 residue-specific base 坐标。A2 并非一概取“最近重原子”：`get_hbond_atom_coords` 从映射指定的两个原子取中心。源码：[`hbond.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/hbond.py#L23-L122)、[`dataframe.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/dataframe.py#L10-L56)、[2020 Hbond 实现](https://github.com/npolizzi/combs_pub/blob/a649d6104d7fb81cd75d9a838d630fda1ec5cc4e/combs_pub/apps/hbond.py)。

| Acceptor | COMBS2024 A2 定义 | heavy-only bank 能直接提供什么 |
|---|---|---|
| Backbone O/OXT | C | D–A 与 A2–A–D |
| ASN OD1 / ASP OD1、OD2 | CG | D–A 与 A2–A–D |
| GLN OE1 / GLU OE1、OE2 | CD | D–A 与 A2–A–D |
| MET SD | mean(CE, CG) | D–A 与 A2–A–D |
| SER OG、THR OG1 | mean(HG, CB)、mean(HG1, CB) | 缺 H，不能精确计算 A2 方向 |
| TYR OH、CYS SG | mean(HH, CZ)、mean(HG, CB) | 缺 H，不能精确计算 A2 方向 |
| HIS | 依实际 H presence 决定该 N 是否为 acceptor，再使用专用 ring mapping | 需先确定 tautomer；不能从普通 `HIS` residue name 或所有 states 的角色并集推断 |

映射依据：[`constants.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/constants.py#L378-L425)。其中官方 HIS ND1 的 base tuple 写为 `(ND1, CG, CD2)`，NE2 写为 `(NE2, CD2, CE1)`。本研究记录原代码，不把它擅自更换为一般教材中的邻接原子定义；采用 native authority 时应由 native residue type 提供其自己的 base/化学参数。

### 4.2 可实施的快筛边界

Heavy-only 阶段可以精确检查原子存在、位点身份、同一 residue 是否要求冲突状态、角色与允许的化学态是否相容，并计算真实重原子距离。Carbonyl/carboxylate 还可提供明确的 acceptor-base 方向，适合作为排序和诊断字段。

把重原子方向变成硬门需要一个额外论证：它必须是最终 native acceptance 的必要条件，或者我们明确选择独立的 COMBS acceptance policy。目前没有证据证明 COMBS 的 3.9 Å / 80° 条件是 Rosetta HBondSet 的无假阴性外包络，因此本轮不新增这些数值硬门。对 hydroxyl/thiol 更不能用 CB/CZ 代替 COMBS 含 H 的 A2 后仍声称复现了 COMBS。

官方代表库明确保留 SER/THR/TYR/CYS 的 polar H（`keep_H`），说明同一 heavy-atom placement 可以具有不同 H 方向。若能按确切 source provenance 找回这些 H，并验证同一 rigid transform 与全部重原子一致，可把它们迁移为初始构象。某个迁移 H 未通过不能否定该 placement：目标环境下 H-only reorientation 可能改变结果。平面 amide/guanidinium/ring H 也可以按模板重建，但该模板必须与最终 residue type 和 microstate 一致。源码：[保留 polar H 的代表聚类](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/cluster.py)、[`constants.keep_H`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/constants.py#L577-L580)。

## 5. 本地根因与最小修复

基线 `goal_order._direct/_pair` 使用 role complement + radius 产生 witness；`polar_geometry.errors` 对 protein target 直接返回距离误差。`geometry.replace_preview_sidechain` 写普通三字母残基名与重原子，不保证 witness 指定的 HIS_D 状态在 native import 后保留。`constraints.draw_unique` 的完整库 fallback 曾可不带目标证据返回组合；`engine` 交付前没有统一 exact-edge native gate。单突变 `_packing_gain` 的增益也不能在多突变中直接求和。这些是代码中可定位的缺口，修复不依赖猜测新的距离 cutoff。

新增 `src/vdm_design/interaction_contract.py` 提供两个独立于 PyRosetta 的接口：

```python
requirements = build_requirements(rows, witness, context)
decision = assess(requirements, observation, parent_observation=None, packing=None)
```

`build_requirements` 支持 single/pair/composition；将每条声明边编译为 exact AtomRef pair，统一为 chain 内 1-based ordinal，保留全部 required residue states 和目标模块。它拒绝缺 witness、冲突状态、缺少原子、重复或漏覆盖的位置，以及后续突变破坏了原本要保留的 partner sidechain。不同 alias 不能拼出同一残基的两种状态。

后续独立边界审查还修正了两种假 exhaustion：完整 fallback 现在枚举同一 pose 的全部 direct/replacement/pair atom 和 microstate 描述，不能因为距离排名第一的声明失败就跳过其他声明；prioritized path 若被其他声明挽救，返回实际通过的 witness。另提供明确的 `joint_packing` witness 覆盖整个 selected 组合，因为相互补回旧覆盖的两个编辑即使单体 gain 为 0、−1，联合 gain 仍可能为 +1；该情形不能靠虚构两个单体的正收益来表达。

有初始 witness 时，替代描述还要通过 `same_goal_intent`：保留 anchor 位点、确切 target/retained-partner AtomRef，以及 pair 位点关系；可以改变 candidate atom 或 His state。失败的 polar intent 不能通过改标 packing/removal 获准。初始没有 witness 的完整 fallback 则可构建并明确记录自己的实际目标。

`assess` 使用一次 joint native observation，核对实际 residue type、原生 polar role 和所有指定边。HBondSet 的 `qualifying` 必须与同份 provenance 的 energy cutoff 一致；本模块不创造新 Hbond 阈值。一个 donor 的多个 H 命中同一 acceptor 只验证一条 heavy-atom edge。来自其他 partner 的 Hbond 不可补缺。候选 hash、原生 protocol、实际 states 与可选 H-only/heavy-atom receipts 随结果保留；没有 H optimization receipt 时保持缺失，不声称已优化。

Packing 要求 actual joint voxel gain > 0，并绑定 parent/candidate hashes。多个 cavity 模块的该条件是整个联合 proposal 的共同 packing 目标，不宣称每个单突变各自贡献相加。本轮后续发现 voxel-only 仍会接受远离实际接触或过度压缩的构象，因此最终版本还要求声明范围内 CountPair-eligible 的 SC 近接触、严格 native SC LJ 吸引贡献及相对 parent 改善。Polar removal 要求原目标在 parent native audit 中确实 buried/unsatisfied，candidate 上该位置的 sidechain polar removal 实际发生，且同协议 parent→candidate 的 reported-polar-inventory BUN 总数减少。未知测量明确拒绝。该 BUN 定义沿用现有 atom audit，不冒充独立的 DAlphaBall BuriedUnsatHbonds 指标。

统一 admission 还要求所有候选的 paired native audit 中 `complex.new_unsatisfied` 为空，保留父本已经存在的 BUN，但拒绝新增已测量的 BUN；因此不能用新 BUN 换取 packing，或用“移除两个、新增一个”的净下降绕过。这里 `complex` 指 audit 中所有报告且 source-present 的 polar atoms，包含 interface 以外的条目，不外推到未报告部分。Sidechain residue identity 或 polar role 改变后仍未满足的极性原子算新负担；它不是单纯的 BUN 总数不增加规则。

Engine/native adapter 现已共同承担所有交付路径的 gate、native 所需 ligand params、H-only 重原子/microstate 保持，以及验收坐标/状态的下游回执。拒绝一个 placement 不会把该 sequence 的其他 conformer 提前耗尽。实际运行版本、原生反例与最终集成结果统一见 [修复报告](CANDIDATE_REPAIR_20261214.md)，不以单独的 contract 单元测试替代集成结果。

## 6. 已有反例与修复验收

最初审计使用 gpcr101 的 parent 0、归档 step 1–3：4 个 pair modules 声明 8 条 polar edges，既有 native audit 确认 1 条；3 个 proposal 都至少缺一条声明边。例：step 1 的 Asp179 OD2–Ser175 OG 为 2.932 Å，Asp179 OD1–Ser136 OG 为 3.942 Å，均未被该 audit 标为 qualifying。step 3 虽有另外两条 Arg86–backbone Hbond，它们不符合声明边，不能补足 Arg–Glu、Gln–Tyr 或 Gln–Asn 目标。

本轮后续固定全部重原子和实际 imported microstates，显式执行 native H-only packing：每个 pose 改变了 52–53 个 H，重原子最终位移为 0，所有 residue types 保持，声明边总计仍为 1/8。由此可判断：这个指定 H-only 协议没有挽救这三个 witness；“只有缺 H optimization”不足以解释这些实例。它没有枚举全部其他 microstate 或允许 heavy-atom relaxation 的构象。

数据来源：归档审计在 `benchmarks/results/20261214-candidate-filter-audit/interaction-checks.json`；额外 H-only 复核见 [`fixed-heavy-honly-audit.json`](../benchmarks/results/20261214-candidate-repair/fixed-heavy-honly-audit.json)，其 manifest SHA256 为 `2631f68d3a6bcae5d9e40144ac65fead85afc35e8dea447a9bd1ae5d6a654c1d`。H-only 单次优化耗时约 0.28–0.30 s，后续完整 audit 约 0.87–0.91 s，初始化约 4.38 s；这些是该机器、这三个结构的观测，因此采用 persistent worker 以复用初始化有实际依据。

`tests/test_interaction_contract.py` 固化了八条真实声明边与对应 native contact 的最小投影，并额外验证状态冲突、exact-pair matching、不同 pose 混合、缺 witness、非联合 packing 与缺少 parent native BUN 的拒绝行为。`tests/test_goal_validation.py` 检查同一 pose 的其他 atom/state 仍可到达、正联合 gain 不被单体排名遗漏、共享 voxel 的新旧覆盖正确计数、partial-page miss 不缓存 sequence infeasibility，以及返回实际通过的替代 witness。这三个选择性归档样本仅作为回归反例，不能拿 1/8 推算完整 bank 的 precision。

## 7. 仍需单独衡量的事项

本轮要求解决的是“交付的 candidate 是否实现所声明的局部目标”。通过 native exact-edge 验收仍只支持所给坐标、化学状态和协议中的 interaction。新增已测量 BUN 已由本轮共同门控控制。更完整的多中心竞争、后续结构预测的接触保持、结合自由能和实验亲和力，仍须作为单独 readout；不能由 cluster size、一次静态 Hbond 或一次 H-only 优化自动推出。

最终版本还要求 polar claim 所在的 native residue pair 净能量为负，并逐一排除 edited sites 新增或恶化的净不利排斥 pair。原因来自真实中间输出：N284K 虽形成弱 HB，却使 K284–Y288 pair 从 −3.43 升到 +39.41 REU。既有 0.75 radii broad clash 不能覆盖这一物理问题。完整的新 energy policy、CountPair/SC 分区验证和剩余 `fa_dun` 边界均在上述修复报告中说明。

若将来要用轻量几何降低 native 调用量，应先在同一标注集比较 proxy 与 native 的漏检/误检，保留每一处 disagree 的化学类型与状态。只有证明必要条件或明确更换验收政策后，才将该 proxy 变成硬门。
