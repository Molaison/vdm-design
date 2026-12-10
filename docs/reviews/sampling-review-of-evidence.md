# Independent review：统计先验与实验记录

审查者 sampling-engine 未参与被审查模块的实现。依据实际源码、测试和冻结运行字段。

## 已确认的边界

`priors.py` 分开命中、observation、来源结构和有外部完整聚类映射的独立支持；权重
在位点和 stratum 内归一化，默认 sampler 不变。`diagnostics.py` 拒绝审计参数/链组
不一致，将新增 H-bond、极性原子移除、暴露、移出 interface 和新增 BUN 分开。未评价
阶段保持 null，失败时间保留在分母。model-input hash 是诊断功能，不等于已对 evaluator
实施去重；真实输入仍需 caller 证据。

| 问题 | 源码 | 发现与处理 |
|---|---|---|
| R1 | priors.summarize_support | 缺失 observation_id 原会静默合并为1；已修正拒绝缺失/空身份，独立复测通过 |
| R2 | 同上 | 同一 observation 原可声称不同 AA；已修正固定 source+AA，允许不同目标位点，独立复测通过 |
| R3 | benchmarking.run_replay | 原 timer 包含 bookkeeping/traceback；已修正并独立复核 |
| R4 | matched-control setup | 缺 mutation_count 原会回退；现拒绝并核对返回序列差异/edits，独立复测通过 |
| R5 | request/hash setup | 原 hash/构造错误不写 summary；现保留 abort/unexecuted receipt，独立复测通过 |
| R6 | first latency | 原漏掉中间准备；现从整段起点测量，独立复核 |
| R7 | invalid-control latency | 违反 matched control 的返回原仍计首条 proposal；现只在控制通过后设置，独立复测通过 |

R1/R2 先用最小输入复现，再独立读取修正代码并运行 `tests/test_priors.py`：11项通过。
另独立重跑已归档真实来源记录的 recount：25 条 selected aliases、23 个 observations、
15 个 PDB IDs、16 个 assembly 文件、17 个 residue–ligand pairs；独立支持仍为 null。
逐行核对 input_row_unit 为 placement_source_alias，descriptor_hits 为 null，未冒充 raw hits。
diagnostics/benchmark 共15项独立复测通过；R7 后又针对 benchmark 复测6项通过。
冻结 workload 实际含 parent.seqs，新的编辑数检查使用存在的原始字段。
没有以本审查为由增加默认统计权重或综合分数。
