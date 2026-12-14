# COMBS / RIF 与当前 candidate 策略对照（2026-12-14）

## 核心判断

当前主要缺口是：将检索到的构象、目标附近的几何机会和最终目标已满足混为一个 candidate 资格。精确 placement 去重已生效；现有首父本 bank 中没有精确坐标重复。应优先恢复“当前目标上的接触判定、联合 pose 检查、明确的目标满足要求”，再考虑近似聚类和容量限制。

实际 45,345 条 placement 中，35,382 条来自 `COMBS_goal`。这条路径从 COMBS 提取天然侧链构象，在当前骨架放置后重新寻找 polar/cavity/support 机会；它不保留原天然 iFG 与残基的完整相互作用几何作为入库条件。PL 来源目前也明确记录 `heavy_distance_only`，不能直接视为经氢键几何确认的接触。

本文件记录 RIF 原始论文、固定版本官方源码，以及本项目实际 library/producer 语义。COMBS 原始算法的独立文献与源码细节见 [COMBS 筛选对照](COMBS_FILTER_REFERENCE_20261214.md)；最终验收规则和真实 native 反例、正例见 [本轮修复报告](CANDIDATE_REPAIR_20261214.md)。下文对当前 `COMBS_goal` 的判断来自实际部署代码和实际 bank，不由方法名称推断。

## 1. 证据范围与身份

- 原始 RIF 方法：Dou et al., *Nature* 561, 485–491 (2018), [De novo design of a fluorescence-activating β-barrel](https://pmc.ncbi.nlm.nih.gov/articles/PMC6275156/), DOI [10.1038/s41586-018-0509-0](https://doi.org/10.1038/s41586-018-0509-0)。Methods 的 “Rotamer Interaction Field (RIF) docking” 区分生成、索引、docking 与最终 packing；后续 sequence design 和模型检查另行执行。
- 官方代码：[`rifdock/rifdock@62c3a1a19438f443a7bc391cce5c0574bea8b02b`](https://github.com/rifdock/rifdock/tree/62c3a1a19438f443a7bc391cce5c0574bea8b02b)，提交日期 2024-05-16。具体默认值属于该代码版本，不等同于 2018 年所有实验配置。
- 本项目实测：`composition-4/natural/gpcr101` 首父本、当前 `width=8`、`complete=false` bank。完整既有 census 见 [bank-census.json](../benchmarks/results/20261214-candidate-filter-audit/bank-census.json)；背景见 [candidate filter 审计](CANDIDATE_FILTER_AUDIT_20261214.md)。这不是全库或全部突变组合穷举。

| 身份／数据 | 当前含义 | 不能据此推断 |
|---|---|---|
| source observation / source alias | 一条来源记录或一条来源与 placement 的关联 | 一个独立天然结构或一个有效 proposal |
| 精确 heavy placement | chain、residue、AA 与规范原子顺序下的精确 heavy coordinates | 唯一的 H 取向或 microstate |
| site–AA | 某位点的一种突变 identity；其下可有多个构象 | 一条完整序列或一个可行联合方案 |
| 同 parent 的完整序列 | 当前 multi-site dispatch 的去重对象 | 跨所有 parent/run 的全局序列唯一性 |
| 验证通过的 proposal | 同一联合 pose 满足其声明目标和物理判据 | 实验上必然结合或有功能 |

当前 bank 有 45,345 个精确 placement、52,088 条 source–placement 关联，额外 6,743 条关联已合并而没有增加 placement。精确重复为 0。三位小数 rounding 发现 6 组近同构象，但该检查不是完整 RMSD 邻域搜索；没有证据支持“缺少近似去重是 45k 规模主因”。

## 2. `COMBS_goal` 实际转移了什么

部署后端位于：

```
/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff/designer-allowed-pl/vdm_core
```

### 2.1 源 iFG interaction 在此路径被降为侧链构象来源

`compile_conformers.py::extract_arrays` 仅请求完整 central X10 侧链 heavy atoms 加 N/CA/C/O，从 `chain == X`、`resnum == 10` 提取坐标。输出包括 `motif_ids`、`coords`、`backbone`、phi/psi/dssp 和 score；没有把 partner iFG 坐标和原始 donor–H–acceptor/base 几何作为 query 数组一并保留。

`goal_domains.py::BackboneRanges` 按 AA 收集各个 CG 的 conformer groups。原始 CG 和 motif ID 留作可追溯来源，但当前目标不必与原始 iFG 匹配。`GoalDomainQuery._states` 使用 `residue['tf'].apply(local)` 把这些侧链构象放到当前骨架。随后 native kernel 完成 immutable-clash、精确 heavy-geometry 去重和新的目标查询。

因此，此分支的准确名称是“COMBS 来源的天然侧链构象搜索”；不能将它整体称为“已经迁移并保留原天然 interaction 的 vdM”。这项结论只针对 `COMBS_goal`，不混同另外的普通 COMBS chemical-group matcher。

### 2.2 新目标的初筛比完整 interaction 判定宽

`GoalDomainQuery.__init__` 读取 `polar_center_radius_A`，默认 4.0 Å。`goal.cpp::direct` 对不同位点的目标，只要求 role bit 兼容和重原子距离不超过该 radius；没有检查显式 H、供体／受体角度或 interaction energy。

该函数还对本位点上已确认的旧 polar target 设置目标位，用来表示替换／移除旧极性中心的机会。因此，`target_mask > 0` 也不能全部解释为“形成新的 polar contact”。

入库不只由 polar 机会决定：

- cavity 路径检查当前 frozen grid 的占据机会；它不是能量判定。
- `_secondary_batch` / `_secondary` 寻找与其他直接候选的 polar support proximity；两条构象能否一起成立仍需联合检查。
- `_publish` 对处于 `self.displaced` 的位点接纳该位点全部 legal conformers；其他位点取 polar、cavity 或 secondary 的并集。

`run` 传给 `_publish` 的 displacement 条件是 `pos in self.displaced`，是**位点级 support 扩展**。它不等于每一条 placement 自身都需要 displacement，也不等于已经找到可共同成立的替换伙伴。

### 2.3 当前首父本的实际入库标记

下表限定 `placement_data.goal_only = 1`，总数恰为 metadata 中的 `COMBS_goal = 35,382`。

| 标记／集合 | placement 数量 | 准确解释 |
|---|---:|---|
| `target_mask > 0` | 14,501 | polar 目标机会，包含本位点已确认极性中心的替换／移除；并非全部是新 contact |
| `cavity_hit = 1` | 23,942 | cavity grid 机会 |
| `secondary_polar = 1` | 21,995 | 与候选前沿的 polar proximity |
| `secondary_displacement = 1` | 34,874 | 位点位于广泛的 displacement support 扩展集合 |
| 只有 displacement 标记 | **4,537** | 没有 polar、cavity 或 secondary_polar 标记，仍因位点级扩展而入库 |
| `target_mask = 0` | 20,881 | 没有 polar 目标标记，可由其他路径入库 |

前四行有重叠，不能相加。35,382 条约占完整 bank 的 78.0%；该扩展策略是当前大 candidate domain 的直接可见来源。它可能帮助找到协同替换，不能在未验证联合可行性前把其全部条目标作有效 proposal；也不能为了缩小数目直接删除所有 support 构象。

复现查询：

```sql
SELECT count(*) FROM placement_data WHERE goal_only = 1;

SELECT (target_mask > 0), cavity_hit, secondary_polar,
       secondary_displacement, count(*)
FROM placement_data
WHERE goal_only = 1
GROUP BY 1, 2, 3, 4;

SELECT count(*) FROM placement_data
WHERE goal_only = 1 AND target_mask = 0 AND cavity_hit = 0
  AND secondary_polar = 0 AND secondary_displacement = 1;
```

原生回执：`vdm-dedup-goal-flags-census-01`；源码回执：`vdm-dedup-goal-slice-0` 至 `-4`、`vdm-dedup-goal-key-0` 至 `-2`、`vdm-dedup-goal-classnames-01`。其中少数长源码回执在末尾达到输出上限；上述关键函数、kernel predicate 和完整统计均有完整的小段回执。

## 3. PL 与 COMBS 的 H / microstate 语义不同

| 数据源 | 实际保存的内容 | 可以直接支持的判断 |
|---|---|---|
| `compiled-conformers` | heavy sidechain、backbone、motif IDs、score/phi/psi/dssp；所有 group 的 elements 均无 H/D | 放置与 heavy-atom 几何；不能仅凭这些数组验证显式 H 方向 |
| `compiled-combs/<cg>` atom store | 全原子 `coords/name/chain/resnum/offsets`，包括源 H | 对 H 完整且可追溯的 motif，可恢复 source-H 几何 |
| 原始 COMBS parquet | `c_D_*`、`c_H1_*` 至 `c_H4_*`、`c_A1_*`、`c_A2_*`、`atom_type_label` 等 | 原始 donor/H/acceptor-base 信息仍在源文件；当前 compact conformer 未带上这些信息 |
| `compiled-pl` 与 PL observations | heavy sidechain/backbone、source、quality、contacts；ligand role frames 含 center/base/plane 定义 | 当前 source evidence 是 typed/heavy proximity，不能宣称已验证 Hbond |

实际 `full_catalog_v5/part-00000.sqlite` 前三条 T/F/H observations 的 quality 均为 `hydrogen_state=CCD_explicit_graph`、`contact_annotation=heavy_distance_only`；contacts 中还明确有 `hydrogen_bond_verified=false`。`CCD_explicit_graph` 表示化学图信息，不表示已保存可用于方向检查的三维 H 坐标。该抽查确认实际 schema 与示例记录的含义，不是对全库每条 annotation 的普查。

COMBS 的恢复入口已验证：`compiled-conformers/coo/S/motif_ids.npy` 中 motifs 3、15、32 均可在 `compiled-combs/coo` 恢复 HG；coo/H motifs 35、72、84 的 ring H 分别为 HD1+HE2、仅 HE2、仅 HD1。这六个样本的 atom-store heavy coordinates 与 conformer coordinates 最大差异均为 0.0 Å。可以对其 H 应用同一个 placement 变换，无需为恢复这些已有 source H 启动 PyRosetta；这不是全库 H 完整性的证明。

有两个实现要求：

1. 相同 heavy placement 的 aliases 可能带有不同 H 取向或 His protonation pattern。heavy-coordinate 去重可以保留，但 validator 需要显式区分可恢复的 H/state 变体。
2. 不能从一个 alias 取一条合格边，再从另一个不相容 alias 取另一条边，合称网络满足。所有必要 contact 必须由同一个联合 pose 与同一组自洽 states 同时支持。

原生 schema 回执：`vdm-dedup-hschema-03/04/06/07/08/09`。`protein-roles.json` 当前只给出 native residue types 的 heavy-atom donor/acceptor roles；不能把多个状态的 role 并集视为一种实际 microstate。

## 4. RIFGen：先建立当前 target 上的作用，而后压缩搜索

### 4.1 Polar 与 apolar 生成有不同物理判据

原论文基于 Hbond geometry 生成 polar rotamers，对 apolar rotamers 进行 docking 和能量筛选，然后把结果存入约 0.5 Å 的六维 backbone 索引。索引负责查找可能对齐的构象，随后还有联合 packing。[原始论文 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6275156/)

官方源码的具体入口：

| 代码／参数 | 固定版本中的行为 | 不应机械复制的部分 |
|---|---|---|
| [`RifGeneratorSimpleHbonds::generate_rif`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/rif/RifGeneratorSimpleHbonds.cc) | 先 `score_rotamer_v_target_sat`，再以 `score_threshold` 拒绝较差放置 | 不能把这套 score 的阈值直接用于 COMBS C-score 或本项目 ordering error |
| [`ScoreRotamerVsTarget::score_rotamer_v_target_sat`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/ScoreRotamerVsTarget.hh) | 组合 target atom-type field 与方向性 Hbond ray 打分；还可使用专门的 grid scorer | 不等同于已校准的实验结合自由能 |
| 同文件 `score_hbond_rays` | 使用供体 H、受体位置／orbital direction、距离和两端方向 | 不能用一个重原子距离阈值冒充相同判据 |
| [`RifGeneratorApoHSearch::generate_rif`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/rif/RifGeneratorApoHSearch.cc) | global 与 AA-specific energy cuts 取更严格者，并加入 backbone repulsion | AA-specific cut 依赖其 scoring model，不能直接应用到统计库得分 |

[`rifgen.cc`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/rifgen.cc) 在此版本中的默认值为 `score_threshold=-0.5`、`hbond_weight=2.0`、`min_hb_quality_for_satisfaction=-0.6`。Apolar 表中 VAL、LEU、PHE、TRP 的基准分别为 −1.0、−1.5、−2.8、−3.4，再受 `score_cut_adjust` 和 global cut 影响。这些数字用于说明筛选存在，不能据此给当前 mixed-source library 设未经校准的共用 energy gate。

### 4.2 RIF 分箱与 top 容量是近似压缩，不是精确去重

[`RifAccumulators::insert`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/rif/RifAccumulators.hh) 通过 transform hasher 获取六维 bin。每个 bin 的 [`RotamerScores::add_rotamer`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/schemelib/scheme/objective/storage/RotamerScores.hh) 合并同一 rotamer ID，或考虑替换有限数组中的条目；它不比较完整原子坐标是否精确相同。

[`create_rif_factory`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/RifFactory.cc) 为每个 bin 配置的例子是 `RotScore` 12 个条目、`RotScore64` 28 个、`RotScore128` 60 个、`RotScoreSat` 14 个。这些是 bin 的容量，不是每个 site–AA 保留多少构象的科学标准。带 satisfaction 的存储还允许合并同一 rotamer 的部分 satisfaction 数据；粗索引中的标签因此不能取代选定放置的重新评价。

官方 [Iterating with RifDock](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/help/some_rifdock_documentation.md) 明确讨论低分辨率非物理解占据 beam 和 bin 边界漏掉优良解。直接照搬容量限制会改变本项目完整-domain/fallback 的语义，不能继续把截断后的搜索失败解释为全域无解。

### 4.3 最终 packing、satisfaction 与 Rosetta 检查分开

[`RifFactory.cc`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/RifFactory.cc) 在 full-resolution packing 前重新计算实际 backbone 位置上的 rotamer–target score。[`HackPack`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/schemelib/scheme/search/HackPack.hh) 使用 one-body 和 two-body 能量寻找联合方案，不只是逐个位点保留最低分构象。

当启用相应 satisfaction 数据时，`RifFactory.cc` 在选定 rotamers 后清空 `is_satisfied_`，按实际坐标再次调用 `score_rotamer_v_target_sat`，随后在 `nsat < require_satisfaction` 时拒绝。注意 [`rif_dock_test.hh`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/rif_dock_test.hh) 的 `require_satisfaction` 默认是 0，普通 `RotScore` 也没有 satisfaction slots；不能把 RIF 软件所有默认／特殊路径都概括成“所有 Hbond 已保证”。User hotspots 另有 score override，亦需明确记录。

最后的 [`RosettaScoreAndMinTasks`](https://github.com/rifdock/rifdock/blob/62c3a1a19438f443a7bc391cce5c0574bea8b02b/apps/rosetta/riflib/rifdock_tasks/RosettaScoreAndMinTasks.cc) 是独立阶段。官方使用文档建议 production 启用相应 scoring/minimization，但是否执行及执行比例依赖配置；不能只因使用 RIF 就假设已经完成 refinement。

## 5. 应移植的判据与应保留的性质

| 优先级 | 本项目调整 | 理由与边界 |
|---|---|---|
| P0 | 所有输出路径共享当前联合 pose 的声明目标检查；polar pair 验证特定 atom pair，网络要求必要边同时成立 | 修复 interaction 资格；不以来源标签、soft ordering 或任意其他接触代替声明目标 |
| P1 | 前移原生 fixed-context clash 和 budget 必要条件 | 无需引入新阈值；保留条件替换与联合复查 |
| P2 | 对 Exact/Typed/COMBS_goal 的实际目标重新检查 mapping、roles、几何和适用的目标改善 | 天然 source contact 与当前 target contact 需要分开；PL heavy-only 记录不能自动升级为 Hbond |
| P3 | 在有覆盖损失和性能数据后再选择近似聚类／代表构象 | 保留不同 contact target、状态和 displacement 依赖，避免删掉协同 rescue |

需要保留的现有性质：精确 heavy-placement 去重和全部来源 aliases；compact bank 的 uniform site–AA prior；同 AA 的多个备选构象；最终联合 native clash；partial-page 不允许发出全库 exhaustion。

“每个突变必须直接与 ligand 形成 Hbond”不适合直接作为这里的规则，因为 second-shell support、cavity packing 和移除极性负担是现有设计目标。应验证各 candidate 实际声明的目标，而不是用一种 contact 标准覆盖全部目标。

## 6. 请求局部的原生 eligibility 视图

新模块 `src/vdm_design/eligibility.py::EligibleSites` 已接入 engine，实现既有 broad native-clash predicate 的前移；它不替代本轮新增的精确 native energy/contact 门控：

```python
view = EligibleSites(weighted, pool, ligand_chain, edit_budget=budget)
```

它对当前 page、mask 和 parent 读取 compact coordinates，避免逐条载入 source-record JSON，然后调用 `_LigandPool.clash`，暂时 vacate 本页可变位点的旧侧链。仅移除固定环境冲突、必要替换数超过最大预算、或依赖已没有任何可行构象位点的 placement。不会自行生成 interaction 结论或全库 exhaustion。

`bank` / `db` 仍是原库；直接执行 SQL 的消费者需要调用 `allows(path)`。`representatives`、`identity_counts`、`identities`、`sites` 和 `values()` 体现过滤后的视图；`count` 保留原 bank 行数语义，另有 `eligible_count` 和 `eligibility_stats`。metadata 和 `goal_reference.traversal` 保持原样。

纯派生 eligibility facts 缓存在当前物理 parent pool 内，key 包括 bank 路径、本页允许位点/site–AA 计数、ligand chain 和预算上限，最多缓存四个视图。缓存不保存 DB handle 或 RNG；新的 parent pool 自然失效，显式改变 pool identity 或替换 environment/tree 也会失效。同一 parent 关闭连接、重新打开同一 bank 后可复用结果，避免每个 proposal 重扫整个页面。统计中的 `cache_hit` 为本次命中标记，`native_clash_calls` 和 `scan_seconds` 记录本次实际扫描成本。

`tests/test_eligibility.py` 用实际 `_LigandPool.clash` 建立小型 final-pose 穷举 oracle，对 random 与 representatives-first 两种遍历验证过滤前后的所有可行 1–2 edit 构象组合相同，并验证备选构象 rescue、无 source JSON 预扫、源 bank 哈希不变和空 partial-page 行为。缓存测试还覆盖关闭旧连接后复用、预算/mask/parent 改变失效，以及公开 metadata 的修改不会污染缓存。初次独立模块验证为 4 passed，最终完整测试见修复报告。该模块本身不替代最终 whole-proposal 检查；实际 engine 接线与生产 bank 性能由集成验证记录。

## 7. Chemical symmetry 去重：当前页新增可合并条数为 0

当前 canonical atom order 只规范原子名的排列。`placement_bank.py::_insert_compact` 与 `compact_pl.py::_transforms/insert` 按 atom names 排序后哈希坐标；`goal_domains.py::BackboneRanges` 要求名称已经排序，`_publish` 同样按坐标 bytes 建 key。`goal.cpp::states` 的 `memcmp` 也不枚举原子对称置换。当前 kernel 会先应用 `stored()` 的小数／consumer precision，这仍不构成 chemical symmetry normalization。

对前述首父本当前页的 45,345 条 placement 做了完整只读扫描。在相同 site、AA 内，仅增加以下四类 heavy-atom graph 对称操作；F/Y 的两对原子同时交换：

| AA | 检查的置换 | 当前页 placement 数 | exact 新增合并 | 坐标 round(3) 新增合并 |
|---|---|---:|---:|---:|
| ASP | OD1 ↔ OD2 | 2,767 | 0 | 0 |
| GLU | OE1 ↔ OE2 | 2,068 | 0 | 0 |
| PHE | CD1 ↔ CD2，同时 CE1 ↔ CE2 | 2,207 | 0 | 0 |
| TYR | CD1 ↔ CD2，同时 CE1 ↔ CE2；CZ/OH 不变 | 1,340 | 0 | 0 |
| 合计 |  | 8,382 | **0** | **0** |

全 bank 的 exact unique count 仍为 **45,345**；按 `numpy.round(coords, 3)` 得到的 unique count 仍为 **45,339**，没有在已有 6 组量化重合之外发现新增的对称换名重合。扫描耗时 1.315 秒，扫描前后 bank SHA-256 一致。完整命令、结果、化学范围、当前源码 SHA 和原生回执见 [symmetry-dedup-audit.json](../benchmarks/results/20261214-candidate-repair/symmetry-dedup-audit.json)。

因此，本轮保持 bank identity。对称换名没有解释这个当前页的候选数量；更直接的已测来源仍是宽泛的 goal-domain 扩展。该页 `complete=false`，结果不外推为全库结论，round(3) 也不是完整的 RMSD 半径邻居搜索。D/E 的置换仅按标准去质子化 carboxylate heavy graph 检查；它不证明不同 protonation/H states 或 atom-name-specific contact claims 等价。未来若引入库级 symmetry normalization，需要保存可逆 atom-name 映射和全部 source aliases，并同步转换 interaction witness；不能只替换 hash key。
