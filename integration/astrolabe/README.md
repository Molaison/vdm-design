# Astrolabe 适配交付

`vdm-design-core.bundle` 保存本轮基于当前 Astrolabe `main` 的最小接入，包含 core adapter、native interaction observer 及其必要的现有化学与审计 owner。目标 Astrolabe 仓库需已有基线 `ea2f6b26b8f9153e14d3b52b6d7f9cf77f0b6bf0`；确切 prerequisite 和交付提交以 [delivery-receipt.json](delivery-receipt.json) 及 `git bundle verify` 为准。Bundle 只有 `HEAD` 引用，不新增命名分支。

在目标 Astrolabe 仓库中，令 `VDM_ASTROLABE_BUNDLE` 指向本目录 bundle 的绝对路径：

```bash
git bundle verify "$VDM_ASTROLABE_BUNDLE"
git fetch "$VDM_ASTROLABE_BUNDLE" HEAD
git show --no-patch --format="%H %s" FETCH_HEAD
```

## 0.2 原生 interaction 验收

新 core 的输出必须通过 native interaction 验证。Bundle 已包含全部接线；`validation-adapter.patch` 是同一基线上的完整可读差异，供审阅或选择 patch 方式应用。两种交付形式只需使用一种。适配器将当前 task 的 physical chains、covalent endpoints、CCD 和既有 params 自动接入常驻 observer；审计扩展仅在现有 private pose clone 上增加预处理入口。

worker 随 `vdm_design` 包安装，入口为 `python -m vdm_design.native_worker`，由当前 Astrolabe runtime interpreter 启动。普通任务复用现有 `setup_extra_residues` owner；共价任务复用 qualified bound-chemistry loader。任务的化学输入保存在 mutator 输出目录内，用户沿用 `_type: vdm_ligand`、selectors 与 stage mutation budget。

同一 heavy preview、同一完整化学状态和同一配置下的其他 atom/witness 声明复用 native observation；His tautomer 等状态变化需要独立 H-only 优化和 audit。最终 mutation telemetry 保留 `interaction_validation`，其中包含确切目标、verified edges、实际 residue states、H-only 回执、paired BUN delta、完整 native pair 能量与 packing contact 证据。Heavy-only preview 本身不编码 His tautomer；下游若改变坐标或重新选择状态，需要重新验收。

当前 main 适配与已安装 0.2.0 package 的实际 CLI 已在原 task、seed 和 mask 下产生 D273S：SER OG–NVP N8 氢键能量 −0.61937 REU，所在 residue-pair 能量 −0.82766 REU，没有新增不利排斥 pair 或 BUN。29 次 native 联合结构测量后交付 1 条方案；端到端 307.583 秒。完整回执见 [最终 main CLI 运行](../../benchmarks/results/2026-12-14-native-astrolabe-main/README.md)。Astrolabe architecture ratchet 的 23 项检查、4 项资源需求回归以及主动屏蔽新库的 9 项非 vdM 冷启动检查均通过。

部署需要同时具备此适配器和 `vdm-design 0.2.0`。只升级 Python package 不会使仍内嵌 legacy sampler 的 Astrolabe checkout 使用新门控。运行记录明确绑定各自的 Astrolabe 源码、core 和 runtime；历史运行的配置作为复现材料保留。

f102 现有 Astrolabe `main` 已启用提交 `2c76c7a`，CPU Python 和原 `core-only` runtime bind 均已实际加载 0.2.0，见 [activation-receipt.json](activation-receipt.json)。升级前快照保留在 `activation-inventory.json`，`delivery-receipt.json` 记录交付时的源状态。Astrolabe 自身远端本轮未推送；本目录 bundle 包含已启用的增量提交。

先前基于任务 260 分支的适配提交 `91b33050` 及其 prerequisite `1e9f6bf` 只保留在 [v4 历史证据](../../benchmarks/results/2026-12-14-native-astrolabe-v4/) 内，用于复现该次运行。当前主交付基于上面的 main baseline，不要求合并旧任务分支的其他改动。

真实 public-API 和 Astrolabe CLI 验收见 [修复报告](../../docs/CANDIDATE_REPAIR_20261214.md)。与旧归档字节一致的 CPU replay 是旧实现的证据，不能作为新 interaction gate 的验收结果。
