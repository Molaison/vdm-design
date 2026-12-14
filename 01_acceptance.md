# f102 本地验收 · 2026-12-10

本页记录 0.1.0 对旧归档输出的字节重放结果；当前 0.2.0 的 interaction/能量验收与实际启用情况见[本轮修复报告](docs/CANDIDATE_REPAIR_20261214.md)。

独立包 `vdm-design==0.1.0` 的科学代码提交为 `23a979bbd2afb7a9118d92967c6f6585a7f59e1c`。Astrolabe 集成分支 `feat/vdm-design-core` 的提交为 `4f5de2ce5f17048473a0578d5d3494b4afcf6daf`，直接父提交为 `1e9f6bf77d219e6da8dcb5c6b894e9c2eb422828`。这两个提交都保留在本地。下文的 `.local/evidence/` 是本机证据目录，Git 仅跟踪验收说明和可复用的重放程序。

## 实际入口和结果

| 入口与输入 | 结果 | 计时 |
|---|---|---|
| 独立 CLI，`gpcr101` 的第 1 步、seed `3706692381`、预算 4 | 产生 T136S、S179D。完整受体序列、placement、来源、repair witness 和 mmCIF 预览与源版一致 | 4.90 秒，含进程启动、建库和关闭 |
| 独立 Python，ADRB2–NVP `gpcr101` | 10/10 步一致，3 个父本建库，7 次复用，实际 1/2/3/4 位编辑分别为 2/4/2/2 | 10 次 `propose` 合计 11.31 秒 |
| 独立 Python，BL1–ZBV `zbv003`，声明 A 链 Cys13 SG–B 链 CAB 共价端点 | 10/10 步一致，2 个父本建库，8 次复用，实际 1/2/3/4 位编辑分别为 1/4/3/2 | 同口径 10.07 秒 |
| Astrolabe `scripts/astrolabe run --standalone … --proposal-only --profile`，三链 NVP 和共价 ZBV 的原始 CLI 配置 | 各返回 10/10，重复均为 0。20 个候选按照原顺序逐项比较，序列、队列实际 edits、placed residues 和全复合体预览字节一致 | NVP 22.71 秒，ZBV 25.65 秒，包含容器启动和 profile |
| 集成工作树的 `test_vdm_live_resume.py`，`gpcr101` | 真实 `mutate` 入口先运行 10 步并在第 6 步保存状态，再在新进程中复现后 4 步；逐步比较序列、placement 和 witness。旧策略状态被拒绝 | 原进程测试 17.79 秒，恢复测试 11.74 秒 |
| 历史同策略科学快照 → 新 CLI | 使用原 binding 和链配置，恢复源提交第 6 步 checkpoint，第 7 步复用 bank。序列、placement、证据与预览均与源记录一致 | 见 `final/old-state.json` |
| 历史真实约束、分页与 witness 回归 | 5 个测试通过，包含 1+1+2 模块组合、窄页预留后 GPCR 和 ZBV 扩至宽度 64、整组碰撞和确定性重放 | 20.01 秒 |

API 重放使用隔离安装与 `python -I`，20 次抽样均检查宿主没有导入 Astrolabe。Designer 子进程使用基线解释器。所有任务隐藏 GPU、仅用即时 CPU，没有提交队列任务。计时为本次实测，未控制操作系统文件缓存。各行有重叠输入，不合计为独立设计数。

原始对照来自 `native-benchmark/composition-4/natural/{gpcr101,zbv003}`、`cli/{gpcr,zbv}` 与 `03_acceptance.md`。`tests/01_replay.py` 对每次 draw 检查实际序列和来源、编辑数、分页、父本复用、跨父本历史、几何 witness 和完整预览。ZBV 的 PL `query_groups_sha` 依赖工作目录中的共价连接文件路径。重放比较两侧实际引用的化学描述、端点与连接证据，保留其他来源字段的原值。初次直接比较该字段产生的差异保存在 `.local/evidence/zbv003-diagnostic.log`。

## 本机复现

在独立仓库根目录执行。`TASK260` 指向已有任务 260 实验目录，`INTEGRATION` 指向上述 Astrolabe 集成工作树。`.local/evidence/*.json` 保存使用本机资产路径的输入。新一轮 native 运行应将输入和 runtime profile 的输出目录改为新的可写目录。

```bash
e="$PWD/.local/evidence"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.local/cpu/bin/vdm-design propose "$e/gpcr101.json" > proposal.json
.local/cpu/bin/python -I tests/01_replay.py "$e/gpcr101.json" "$TASK260/native-benchmark/composition-4/natural/gpcr101" --cli-result proposal.json
.local/cpu/bin/python -I tests/01_replay.py "$e/zbv003.json" "$TASK260/native-benchmark/composition-4/natural/zbv003"
ASTROLABE_RUNTIME_CONFIG="$e/final/native-gpcr/runtime.json" "$INTEGRATION/scripts/astrolabe" run --standalone "$e/final/native-gpcr/input.json" --proposal-only --profile
```

- 结果总表和绝对证据路径见 `.local/evidence/final/comparison.json`。逐步计时及预览路径在同目录的 `gpcr101.jsonl` 和 `zbv003.jsonl`。CLI 原生回执及 checkpoint 在 `cli.json`、`state.json`、`old-state.json`。
- `final/native-{gpcr,zbv}/` 保存实际输入、runtime profile、日志、wall time 和原生 `proposals.json`。`final/recovery/{original,resume}.sh` 是两个进程的完整命令，旁边有测试日志、时间和状态。分页回归的实际命令与日志在 `.local/evidence/controls/`。
- `final/guardrails.log` 记录真实资产输入下的跨 run 恢复拒绝、空 seed 拒绝和指定目录缺 index 的错误。Astrolabe 的 architecture ratchet 通过，见 `.local/evidence/architecture.log`。
- 额外尝试普通 `generated_structure` Trial 时，基线已有的配置检查要求独占 RFD4 producer，启动被拒绝。见 `.local/evidence/native-trajectory/console.log`。此次通过的证据覆盖原生 proposal batch 和真实 `mutate` 队列；未执行该普通 Trial 的 evaluator、能量评分、GPU 折叠或完整轨迹日志跨版迁移。

## 两条实现路线

两名独立只读代理对照了 controller 库和额外 engine 进程的边界。现有 Designer 的 `--resident` 保存昂贵索引，通过逐行 JSON 接受请求，在磁盘写 SQLite placement bank。若把整个 controller 再包装成服务，还需为预取、派发确认和恢复增加协议。本次保留已有进程，抽出 Python controller 和几何，Astrolabe 继续持有轨迹、预算解析、queue 和 evaluator。独立 reviewer 发现并修正了旧单点掩码、跨 run 的状态绑定、独立调用的 step 及 seed 契约。对照包括这些修正后的真实入口。

`87457b7a` 实际可解析为 Astrolabe 分支 `zewu/bv5yu-complete-20261210` 的提交 `87457b7ab1a326c471ccdce2c99f695f6db11e1a`。其 `docs/development/vdm_pocket_repair.md`、`vdm_ligand_manifest` 和 `vdm_ligand_repairs` 对接另一版 Designer `2ea8ac4a66a84eae2ec6f60acc2726b6b0e826bc` 的 JSONL manifest、可变位点文件与 mmap 索引。该路线用天然 residue-pair 库和父本 rotamer 建节点、伙伴义务和完整局部搜索，区分搜索上限与穷尽。可复用线索包括显式父本、CCD、可变位点、来源与预览，但两边的库、约束、候选排序及恢复身份不同。没有直接合入算法或注册插件。尚未找到同名 `VanDerMer_beads` 仓库的身份映射，也未取得名为 `VDM_PL_design_and_evidence_20261210.md` 的文件。这里用实际 Git 对象、源码和运行回执界定覆盖范围。
