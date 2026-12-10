# Wave 1：采样与身份核查

调查者 sampling-engine；实际核查 core `3739a12`、Designer `a5408891` 的源码。

| 能力 | 源码与实际状态 |
|---|---|
| COMBS no-op | `goal_domains.py:497` 已在 `_states` 前排除 parent AA，无需重写 |
| PL no-op | 基线 `compact_pl.insert` 在 `_transforms` 后排除，存在不必要坐标读取 |
| position × AA | `WeightedSites._index` compact 路径已使用 uniform identity prior，构象数不直接增加序列权重 |
| sequence first | `CompatibleSites.draw_unique` 先选择序列，再 `_geometry` 搜索完整构象域 |
| lazy rotamer | `_candidate` 按需读取并缓存；`values` 原为随机 OFFSET 后完整循环 |
| 多点组合 | `GoalOrder.draw` 已组合 single/pair，检查重复位点、极性伙伴和联合碰撞；VDM-01 未重写 |
| mutation budget | engine 在窄页固定真实编辑数，扩页后不降低；派发前再次核对序列差异 |
| 去重 | 同父本 seen 与 batch reservations 已避免相同序列因不同来源重复派发；实际 predictor 输入仍由 caller 构建 |
| checkpoint | 保留 bank/goals/seen/past edits，校验配置与资源内容；派生几何缓存不持久化 |
| warm views | standalone 每次创建/关闭 WeightedSites/CompatibleSites，goal plans 缓存；未经 profiling，未修改生命周期 |

身份层次：observation / descriptor hit → placement 及来源别名 → position × AA →
可行完整序列 → preview / Proposal → caller 模型输入。每层计数分母不同。

## 本轮结果与限制

PL 改为在读取坐标前按 packed AA/site 排除 no-op、未映射和非标准 AA。有效 placement
坐标字节、来源别名与 exact/typed 原始命中数保持一致。早筛使 no-op 先于不完整侧链
诊断，skipped 分类并非逐字相同；新增 materialization statistics 分别记录各层数量。

新增实验选项 `rotamer_policy="representatives_first"`：先试该身份已有的各个 goal
representatives，之后保留完整原域。默认仍为 random。engine 转发科学实验选项并将
非默认选项绑定 checkpoint；全默认配置的新增字段不改变状态身份。更换 backend 源码
仍改变既有 backend hash，旧 checkpoint 会正常被拒绝，不宣称跨 backend 恢复兼容。

核心 7 项测试通过：完整域、备用 rotamer rescue、清缓存重放、40:1 构象数下 AA 采样、
no-op/已见序列不物化、状态身份。受控案例中相同可行序列的物化数从 2 降为 1。
backend 的 3 项测试直接对照冻结源码：同 7 个 jobs，实际坐标变换从 5 行降为 2 行；
输出同一 placement、2 条来源别名，坐标与来源 JSON 逐字节一致。这些是算法 fixture，
不能外推为真实任务的速度或质量提升。

GPCR101 冷启动 profiling 在原生命令时限退出（exit 124），没有产生首条 proposal。
日志保留在远程 profile-gpcr101，所拥有的 Python/Designer PIDs 随后确认退出。
从已有 final/state.json 恢复、意在定位 controller 的 profiling 遇到 Agenvo 服务错误，
结果尚不可读。若窄页无 witness，sample 仍可扩页；实际是否产生额外索引读取尚待核验。
未重复提交。因此未实施 warm-view cache，未声称新 10× 或预测后改善。
恢复访问后先读取已启动任务结果，再按同父本、实际编辑数、seed、预算和缓存状态验收。
