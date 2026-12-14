# 单骨架 candidate filter 审计（2026-12-14）

## 结论

现有默认实现支持**精确 placement 去重**，并在当前 multi-site 路径中对同一 accepted parent 的已派发完整序列去重；它**没有把声明的 interaction 全部成立作为最终硬筛选**。因此，当前输出不能统一标为“interaction 已验证的 candidates”。

本次同时将 scientific refinement 和 Astrolabe adapter delivery 合入 `main`。审计记录现有行为，不依据这批小样本选择新的科学阈值。Astrolabe bundle 内的 `feat/vdm-design-core` 是另一个仓库的 integration ref，不属于本仓库需要删除的分支。

## 数据和版本范围

读取 f102 的 `composition-4/natural/gpcr101`（ADRB2–NVP）首父本、当前已生成的 placement bank，并检查该父本已有的三条 proposal。完整原始路径、父本、坐标身份、SQL、执行脚本及回执保存在：

- [bank-census.json](../benchmarks/results/20261214-candidate-filter-audit/bank-census.json)
- [interaction-checks.json](../benchmarks/results/20261214-candidate-filter-audit/interaction-checks.json)
- [merge-validation.json](../benchmarks/results/20261214-candidate-filter-audit/merge-validation.json)

这是此前保存的产物，不是合并后的新运行，也不是新 refinement 的效果实验。源码复核确认：`goal_order.py`、`constraints.py`、`geometry.py`、`live.py` 和 `preview.py` 在旧基线与 refinement 间未改变；引擎新增实验选项保持默认关闭或原策略。新主线仍有下述 interaction 验证缺口。后端新 patch 的部署及非默认选项必须单独记录。

该 bank 是 `width=8`、`complete=false` 的当前页，仍有 31,198,541 个 source assignments 延后遍历。本次完整扫描当前 bank，不代表已经穷举全库或所有突变组合。

## 1. 去重：实现了哪一种身份

| 身份 | 检查结果 | 解释范围 |
|---|---:|---|
| bank placement | 45,345 条 | 按物理 chain、residue、AA 和规范原子顺序下的精确 float64 世界坐标确定身份 |
| 精确 `(position, AA, coordinates)` 重复 | 0 组、0 多余行 | 当前 bank 中精确 placement 去重成立 |
| source–placement 关联 | 52,088 条 | 6,743 次额外来源关联合入已有 placement；不能把来源别名当独立候选或独立天然结构 |
| site–AA | 451 种 | 同一突变保留不同侧链构象；此数既不是完整序列数，也不是有效 proposal 数 |
| 坐标保留三位小数的相同分组 | 6 组，每组 2 条 | 对应直接侧链 RMSD 0.00020–0.00071 Å；这是近同构象的存在证据，不是完整 RMSD 邻域搜索 |

后端目前没有化学对称原子重新标号去重或 RMSD 近似聚类。精确重复不能解释当前大量 placement；在有实际意义的几何容差下，还剩多少近重复尚未测量。直接按 site–AA 删除所有备选构象会丢失可能救回双残基组合的构象。

同一 accepted parent 下，multi-site sampler 使用 `pool.seen` 和 batch reservations 拒绝重复完整序列，dispatch 后写入状态，checkpoint 恢复该状态。在同一 run 中，parent ID、sequence 和链身份不变而仅更新坐标时，保留其派发历史。换成新 accepted parent 后保留的 `past_edits` 用于排序，不能据此声称整条轨迹跨所有父本的序列永不重复。以上结论不外推到单点 legacy 调用路径或独立新 engine。

## 2. 当前 bank 中哪些 placement 能通过原生碰撞规则

复用现有 `_LigandPool.build` 和 `_LigandPool.clash`，扫描 mask 内全部 45,344 条 placement。扫描耗时 5.12 秒，没有枚举组合，也没有重新生成 bank。其余 1 条不在当前 mask 内，由 consumer 排除。

| mask 内单体状态 | 数量 | 后续含义 |
|---|---:|---|
| 单独替换即可通过当前碰撞规则 | 29,453 | 仍需 interaction 检查和最终组合检查 |
| 需要同一 proposal 同时替换其他允许位点 | 10,901 | 只识别了必要依赖，尚未证明存在互相兼容的联合构象 |
| 暂时移除全部允许旧侧链后仍碰撞 | 4,990 | 在当前固定骨架模型下，不能靠修改允许侧链解决；后续原生检查会拒绝 |

4,990 条拒绝中，首先触发的原因分别为 ligand 930、backbone 1,454、其他 retained atoms 2,606。一条 placement 可能还有其他碰撞，分类不是全部冲突的枚举。

10,901 条条件 placement 分别需要额外修改 1／2／3／4 个位点：8,701／2,102／97／1 条。最后一条至少要求总计 5 个 edits，超出此 job 的预算 4。所有组合仍须在联合 pose 中复查新侧链之间及新旧侧链之间的碰撞。

bank 还有 24 条 Gly placement，没有侧链坐标；它们可以代表移除侧链的真实突变，但“没有侧链碰撞”不能证明产生了新侧链 interaction。`placements_in_pool` 记录完整 bank 行数，不能作为最终过滤后有效候选的计数。

## 3. 声明的 interaction 目前不是硬筛选

源码显示，默认 polar-center 搜索半径为 4.0 Å。compatible donor/acceptor role 与距离可以形成 proximity witness；方向误差参与排序，`_pair` 没有完整方向硬判据。最终输出主要强制检查实际编辑数、未见过的序列与联合碰撞。完整 bank 的 fallback 可以返回 `goal_evidence=None`；materialize 没有调用 native HBondSet 验证。

对首父本三个 retained proposals 的已有 native audit 逐条对应**声明的原子对**：

| 观察对象 | 数量 |
|---|---:|
| 已保留的 proposals | 3 |
| 声明的 pair modules | 4 |
| 这些模块声明的 polar atom-pair contacts | 8 |
| 被既有 HBondSet 标为 qualifying 的声明边 | 1 |
| 两条声明边同时被确认的 pair modules | 0 / 4 |

这是选定三个已输出 proposal 的逐边核查，不是全 bank 的成功率估计。step 1 的 `T136S + S179D` 给出具体例子：Asp179 OD2–Ser175 OG 相距 2.932 Å，Asp179 OD1–Ser136 OG 相距 3.942 Å；两条声明边在该 audit 中均没有 qualifying Hbond。仅有合理距离不足以确认完整氢键几何。

该 audit 在读取 retained heavy coordinates 后添加 H，再计算 ref2015/HBondSet；源码没有单独执行 H 优化或 relax，archive 也没有保存所有可能的外部全局初始化 flags。因此，正确结论是**该协议没有确认这些声明 interaction**，而不是“这些接触在任何氢定向、质子化态或局部调整下都不可能形成”。这已经足以否定“当前 filter 自动保证所有声明 interaction 成立”。

还有两个会影响认证的实现边界：

- **化学状态必须一致。** 目标搜索可记录 HIS/HIS_D 等状态，但 preview 只写普通 HIS 的重原子，没有保证 witness 声明的 microstate 被后续 audit 使用。
- **组合必须整体评价。** 每个 placement 相对 parent 的 cavity gain 不能直接相加作为联合 gain；可以复用现有 packing audit，在同一冻结 grid 上对完整 preview 重算。

## 4. 下一轮需要共同确定的验收规则

候选的声明目标决定它应通过哪一种检查。以下是待采用的契约建议，不是已经实现的新 gate：

| candidate 声明的目标 | 建议验证对象 |
|---|---|
| 单个 polar/Hbond 接触 | 在物理一致的原子角色、质子化态和 H 定向下，确认声明的特定 atom pair；不能用任意其他氢键替代 |
| 双残基协同网络 | 两条或多条必要接触在同一个联合 pose 同时满足，保留协同 rescue 的可能 |
| cavity/packing 改善 | 相对同一 parent grid 的联合净占据变化及完整碰撞；无需凭空声明新氢键 |
| 移除未满足极性或旧侧链冲突 | 明确被移除的负担及新增负担；不能当作“新 interaction 已证实” |

最有区分力的下一步是在同一父本上，明确固定重原子/H 优化协议，逐条对照 claimed contacts 与 actual contacts，再决定是否把该判据作为 dispatch 前硬筛选。若允许重原子局部调整，需保存调整幅度并在调整后的同一 pose 中重新检查所有声明边和碰撞。

现有证据支持将“检索到的 placement”“可构成无碰撞 proposal”“声明目标已验证的 proposal”分别计数。筛选是否过松，应通过最后一类占比以及对有效协同方案的保留情况判断。

## 合并验证

合并工作树通过 core 41 项测试（包含 8 项实际 backend parser contract），隔离 backend snapshot 通过 geometry/backbone、native C++ recall 和 compact differential 共 12 项测试；合计 53 项通过、最终运行无 skip。外部测试首次缺少 `polars`，补入临时 test dependencies 后重跑通过。

backend patch 只在隔离 snapshot 中应用并校验；原生产 Designer 保持原版本。上述测试覆盖代码、接口和既有几何契约，候选 interaction 的证据范围仍以本报告的逐边审计为准。原有 scientific worktree 中未提交文件保留，分支删除不删除这些文件。
