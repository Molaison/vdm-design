# Independent integration contract review

审查范围：core 新选项到外部 Designer 的参数传递、实际 compact publish 路径、恢复身份
与默认行为。未启动远程任务，未改 git index。此轮以实际可读源码和局部边界测试验收。

| 选项 | 已核实路径 | 结论 |
|---|---|---|
| source_channels | `DesignEngine.open/__init__/_sample` → `--source_channels` → sampler `main` 配置 → `pl_enabled` / `query_catalog` / `batch_pl.matches` | 名称、值和默认 all 一致；combs 跳过 PL probe，combs_exact 不构造 typed families |
| pl_backbone_gate | core → 同名 CLI → `config.pl_backbone_gate` → `BackboneFilter` → indexed/unindexed 命中筛选 | none 默认不筛选；两种实验模式都收到目标结构和真实来源记录 |
| typed_tolerances | core JSON → `--pl_typed_tolerances` → `validate_tolerances` → `matches/search` 或 scalar 查询 | position/axis/plane 值完整传递；None 保留原 RMSD 路径 |
| rotamer_policy | core → `WeightedSites(..., rotamer_policy=...)` → `values` | 由 controller 管理，不需发给 backend；random 默认保持原循环顺序 |
| compact provenance | `matches` 保留 definition → `_publish` → `compact_pl.insert` → `_descriptor` | Typed policy 进入来源元数据，RMSD 只作诊断时有明确标记；materialization counters 回到 scan statistics |
| checkpoint | `_state_identity` 记录非默认 experimental_options，`ScientificState.validate` 比较完整身份 | 四类选项任一不同均拒绝旧状态；默认新增字段不改变身份；更换 backend 仍受原有源码 hash 约束 |

## 可验证的默认行为

core 在默认 all / none / None 下不发送新增 backend flags，因此仍可调用冻结的旧 backend。
新 backend 的 argparse 默认与 core 一致，每次 `main` 创建新的 VdMSamplerConfig；未见
resident 请求之间复用上次实验配置。原 COMBS `backbone_gating=True`、35° 容差和 exact
indexed gate 保留。新 PL backbone 或 Typed 判据未被强制设为默认。

## 本轮实际测试

`tests/test_integration_contract.py` 在指定 VDM_BACKEND_SOURCE 时执行：

- core 的真实 `_sample` argv 构造，接到 backend 源码中真实 `main` 的 argparse、JSON
  校验和 config 赋值，再检查进入 processing 函数的实际配置；4 组配置通过。
- 用真实 DesignEngine 的 snapshot/restore，验证相同默认配置恢复成功，而改变上述
  四类实验选项任意一项都拒绝恢复；4 组通过。

总计 **8 项通过**。为隔离缺失的原始库/运行依赖，测试直接编译该源码的 main 函数，
数据检索与 bank publication 使用明确 fixture；没有复制一套参数 parser。
这证明参数/恢复边界，不是 native 科学采样或性能实验。此前 compact writer 的3项测试
另外覆盖真实坐标变换、SQLite 写入、来源别名和冻结源码逐字节对照。

## 尚未验收的实际路径

`source_channels=combs` 后仍进入 `GoalDomainQuery.run`，其中调用
`external_goals.register_external/publish_external`。当前本地未取得 external_goals.py
及 placement_bank.py 的完整源码，远程服务不可用。因此尚不能确认“无 PL tables 的
bank → goal domain 发布”的完整 native 行为。没有凭名称推断正确，也没有添加猜测性 guard。
恢复访问后应先读取这两个现存模块，再跑真实 COMBS-only 父本；其失败不得记作科学 no-go。

原始 COMBS/PL 资产、resident 进程实际启动、Astrolabe 原生配置暴露及重新预测链路仍
依赖远程验收。本报告没有把局部契约通过表述为这些链路已经运行通过。

## 最终交付文档复核

独立对照源码、historical-calibration 结果和 selected-source-support.json，审读
CURRENT_IMPLEMENTATION_MAP.md、SCIENTIFIC_REFINEMENT.md 与 README 新增段。
历史四组结果及 25 aliases / 23 observations / 16 assemblies / 15 PDB IDs /
17 assembly-specific residue–ligand pairs 均与保存记录一致。5→2 与 2→1 的收益明确
属于 differential/finite-domain fixture，没有写成真实库加速。

已纠正 dispatch 方法名为 record_dispatched_combination；将 audit 完整性表述改为
比较已报告 inventory，whole-complex 结论需要调用方提供完整 inventory；README 明确
position_A 必需、角度可选，以及缺失骨架维度不拒绝命中但已测得的不相容仍会拒绝。
native-selected-calibration 最终结果由科学 owner 单独交付，本轮未替其验收尚未落盘的文件。

本地冻结 backend 只有 13 个非缓存源码文件，没有完整 Git tree 或 tests 清单。
tests/test_compact_noop.py、tests/test_typed_batch.py、verification/verify_typed_geometry.py
与 verification/calibrate_selected_contacts.py 在此子集中不存在，但与完整 baseline 的
路径冲突仍为未知。应用 patch 前应在真实固定版本树执行 git apply --check；本轮未查远程、
未改 git index。
