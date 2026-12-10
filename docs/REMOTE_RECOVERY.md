# f102 恢复与受控重放

本文件记录 2026-12-10 本轮任务的远程状态和恢复顺序。Agenvo 的
`internal_error` 中断了查询通道；它不能证明已经接受的任务失败或退出。
先确认既有任务、产物和代码内容，再运行下列命令。以下新目录与命令是恢复方案，
不是已执行结果。

## 1. 已确认位置与冻结边界

| 对象 | 已确认路径或 revision |
|---|---|
| 冻结 standalone core | `/xcf26/zpzeng/gitrepo/vdm-design`，`3739a12f36812669a74ba9d0c936ca4fd1b31a3e` |
| core 隔离工作树 | `/xcf26/zpzeng/gitrepo/vdm-design__worktrees/scientific-refinement-20261210`，分支 `feat/scientific-refinement-20261210` |
| 冻结 Designer | `/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff/designer-allowed-pl`，`a5408891cc6f0b9327d313adcc45400b68b76821` |
| Designer 隔离工作树 | `/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff/scientific-refinement/designer`，分支 `feat/vdm-scientific-refinement-20261210`；创建成功时仍为 `a540889`，最终 patch 未确认部署 |
| Astrolabe integration | `/xcf26/zpzeng/gitrepo/Astrolabe__worktrees/vdm-design-integration`，冻结 `4f5de2ce5f17048473a0578d5d3494b4afcf6daf` |
| 数据与历史运行根目录 | `/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff` |
| 已编译 assets | 上述任务目录的 `native-assets`；不重建、不修改原数据 |
| standalone Python | `/xcf26/zpzeng/gitrepo/vdm-design/.local/cpu/bin/python` |
| Designer Python | `/xcf26/zpzeng/miniconda/bin/python`；实际每个 job 的 `installation.python_bin` 为准 |
| 原始 job | `/xcf26/zpzeng/gitrepo/vdm-design/.local/evidence/gpcr101.json`、`zbv003.json` |
| 原始 schedule | 任务目录的 `native-benchmark/composition-4/natural/gpcr101`、`zbv003` |

原始 schedule 的 `workload.json` 和 `records.jsonl` 已含父本、每步 seed、
mutable sites、预算和成功步骤的实际 `telemetry.mutation_count`。保留这些文件，
以及 job 中 ZBV 的 covalent 配置。不可用另一批历史导出替代本组 schedule。

## 2. 先查询这些任务，禁止重复启动

所有下表 process ID 都属于 Agenvo `ywl-current` 的 `command/exec`，
通过 SSH 执行 f102 工作；不是 f102 的 Linux PID。

| processId | 最后确认状态 | 产物或范围 |
|---|---|---|
| `vdm-evidence-baseline-gpcr101` | 已接受、曾返回 running；最终状态未知 | core 工作树的 `.local/evidence/scientific-refinement/baseline-gpcr101` |
| `vdm-sampling-restored-profile` | 已接受、曾返回 running；最终状态未知 | 同一 evidence 根目录的 `profile-gpcr101-restored`，预期 `profile.json`、`warm.prof`、`proposals/` |
| `vdm-evidence-publish-owned-2` | 调用返回 internal_error，执行状态未知 | 意图更新 diagnostics、benchmarking、两个测试、replay、audit_replay 和 benchmarks README；远端可能是旧版或部分更新 |
| `vdm-evidence-historical-diagnostics` | 调用返回 internal_error，执行状态未知 | 同一 evidence 根目录的 `historical-diagnostics.jsonl`；意图读取 50 个 composition-4 完整 audit |
| `vdm-adapter-final-map-1210` | 只读调用结果未知 | integration 最终源码映射查询，没有计划中的写操作 |
| `vdm-sampling-warm-profile` | **已确认 exit 124**；相关进程随后确认退出 | 同一 evidence 根目录的 `profile-gpcr101`；约 120 秒前未产生首条 proposal |
| `vdm-evidence-publish-owned-1` | 已确认成功 | 仅第一次同步的初版五个 observer/测试文件，不代表当前完整交付已部署 |

冷 profile 的准确 ID 是 `vdm-sampling-warm-profile`。先前交流中的
`vdmsamplingwarmprofile` 是文字输入错误，不是第二个任务。

通过已有 Agenvo 通道先读原 ID，不创建同名替代任务：

```json
{
  "deviceId": "b20cacf1-1a8b-4b1c-90c5-d960d0c56023",
  "instanceId": "ywl-current",
  "method": "command/exec/read",
  "params": {
    "processId": "vdm-evidence-baseline-gpcr101",
    "yieldTimeMs": 1000
  }
}
```

对未知 ID 逐个读一次；连接仍不可用时停止提交。恢复连接后，用新的**只读**
查询 ID 经相同 ywl→f102 SSH 路线核查 Linux 进程和产物。原路径已证实可用：

```json
{
  "deviceId": "b20cacf1-1a8b-4b1c-90c5-d960d0c56023",
  "instanceId": "ywl-current",
  "method": "command/exec",
  "params": {
    "command": ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "f102", "REMOTE_COMMAND"],
    "processId": "vdm-recovery-inspect-UNIQUE",
    "yieldTimeMs": 1000,
    "disableTimeout": true
  }
}
```

`REMOTE_COMMAND` 使用下面的 bounded 只读脚本。baseline 最后观测到的 PID
为 `3650198`（Python）、`3650566`（Designer）、`3650161`（shell）；它们只是
定位线索。PID 会重用，必须核对命令、开始时间和输出路径，不能据此直接 kill。

```sh
ps -eo pid,ppid,lstart,etime,args | rg 'scientific-refinement|3650198|3650566|3650161' | head -80
```

再读取各目录的 `manifest.json`、`summary.json`、`records.jsonl` 行数与末行、
`banks.json`，以及最后一个 `native/*/designer.log`。Agenvo 输出约 4096 bytes
即会截断，应分次读取摘要和具体文件；不要递归输出资产目录。只有进程结束且
产物完整才能标记成功；有结束码或明确异常才能标记失败。部分 records 不代表
完整 schedule，缺少 summary 也不证明仍在运行。将查询回执保留在新的 recovery
目录，不覆盖原目录。

restored profile 使用 CPU 4–7、冻结 core 和原 `final/state.json`，重复 seed
`3706692382` 五次。它可能因为窄页缺少 witness 而扩页并启动 Designer，因此
实际 profile 才能决定可归因范围；不能预先称为纯 controller 性能或整段吞吐实验。

## 3. 初版 baseline observer 的可比性限制

未知状态的 `baseline-gpcr101` 使用原 core `3739a12` 和原安装 manifest，
通过扩展 `vdm_design.__path__` 载入隔离工作树的初版 observer。其控制为
CPU 8–11、四个数学库线程变量均为 1、`CUDA_VISIBLE_DEVICES` 为空；没有
清理 OS page cache。它保留原生编辑数抽样，**未启用 matched edits**。

初版 observer 在 `propose` 返回后仍把少量身份记录工作计入逐步时间；初版
manifest 未覆盖全部 core `.py` hash/dirty status，初始化和中途 abort 的
最终回执也不如交付版完整。这些问题已在本地最终 observer 修复，并有独立测试。
若远程作业完成，其 proposal 与失败记录仍可审查，但不得把该时间直接与最终
observer 的时间计算 speedup。需要相同最终 observer 的新 baseline；原产物保留。

hybrid baseline 的 `manifest.core_sources` 来自原 scientific core 路径。
另外保存本次实际载入的 `benchmarking.py`、`diagnostics.py`、`replay.py` 的
SHA-256，避免把相同 scientific revision 误当作相同计时器。

## 4. 恢复最终代码与隔离安装

以下 shell 变量仅作命令示例，路径来自已确认工作树。每一阶段先确认前一阶段
完成，不与已有重型 baseline/profile 并行争用磁盘。

```sh
export VDM_FROZEN=/xcf26/zpzeng/gitrepo/vdm-design
export VDM_CORE=/xcf26/zpzeng/gitrepo/vdm-design__worktrees/scientific-refinement-20261210
export VDM_TASK=/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff
export VDM_BACKEND=/xcf26/zpzeng/practice_arena/260_van_der_mer_merge_sbff/scientific-refinement/designer
export VDM_PY=/xcf26/zpzeng/gitrepo/vdm-design/.local/cpu/bin/python
export VDM_RECOVERY="$VDM_CORE/.local/evidence/scientific-refinement/recovery-final-observer"

git -C "$VDM_FROZEN" status --short
git -C "$VDM_FROZEN" rev-parse HEAD
git -C "$VDM_CORE" status --short
git -C "$VDM_CORE" rev-parse HEAD
git -C "$VDM_BACKEND" status --short
git -C "$VDM_BACKEND" rev-parse HEAD
```

读取交付分支的实际提交及 patch receipt 后，同步最终 core 到其已有隔离工作树；
先比较未知 publish 的文件 hash，保留任何已有修改。禁止硬 reset 或覆盖不能解释的
修改。最终 backend patch 位于交付 core 的
`backend-patches/a540889-scientific-refinement.patch`；先做 `git apply --check`，
确认目标仍是预期 `a540889` 内容且没有重复应用，再应用。若检查失败，查看现有 diff，
不能用强制选项绕过。

```sh
if git -C "$VDM_BACKEND" apply --check "$VDM_CORE/backend-patches/a540889-scientific-refinement.patch"; then
  git -C "$VDM_BACKEND" apply "$VDM_CORE/backend-patches/a540889-scientific-refinement.patch"
else
  exit 1
fi
```

不要修改 `native-assets` 的原 installation。下面为两种 ligand 创建只包含
manifest 的隔离目录，沿用原数据的绝对路径，改变实际 backend 并重新计算
`library_version`。这是 `assets.load_index` / `DesignEngine.open` 所要求的
安装方式；只把 Python core 指向新路径不会更新 Designer。

```sh
PYTHONPATH="$VDM_CORE/src" "$VDM_PY" - <<'PY'
import hashlib, json, os
from pathlib import Path
from vdm_design.assets import load_index

frozen = Path(os.environ['VDM_FROZEN'])
backend = Path(os.environ['VDM_BACKEND'])
root = Path(os.environ['VDM_RECOVERY'])
root.mkdir(parents=True, exist_ok=False)
assets = root / 'installation-manifests'
assets.mkdir()
for case in ('gpcr101', 'zbv003'):
    source_job = frozen / '.local/evidence' / (case + '.json')
    job = json.loads(source_job.read_text())
    original = job['installation']
    index, ref = load_index(original['asset_root'], original['cg_atommap'])
    if original.get('library_version') != ref['sha256']:
        raise ValueError('Original installation no longer matches frozen job: ' + case)
    index['backend'] = str(backend)
    index['repo_path'] = str(backend)
    manifest = assets / Path(ref['path']).name
    manifest.write_text(json.dumps(index, indent=2) + '\n')
    job['installation'] = dict(original, asset_root=str(assets),
        library_version=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (root / (case + '.json')).write_text(json.dumps(job, indent=2) + '\n')
    (root / (case + '-original-installation.json')).write_text(
        json.dumps({'job': str(source_job), 'installation': ref}, indent=2) + '\n')
print(root)
PY
```

创建中途失败时保留目录并查看原因，不直接重复执行 `exist_ok=False` 的脚本。
先跑交付 tests、backend Typed/SS 验证并保存代码/patch/hash 与环境回执。需要
DSSP 的 arm 在 f102 实际确认可执行版本、CCD 数据和 source/target SS 覆盖率；
本地安装成功不能替代远程验证。缺失 SS 保留为 unknown，不可称作三路 SS 过滤完成。

## 5. 用最终 observer 重跑冻结 scientific baseline

以下 hybrid import 保持 scientific core 和原 Designer/manifest 均来自冻结安装；
只从交付工作树附加 observer。每个 case 使用新输出目录，matched edits 与下一节一致。

```sh
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum "$VDM_CORE/src/vdm_design/benchmarking.py" "$VDM_CORE/src/vdm_design/diagnostics.py" "$VDM_CORE/benchmarks/replay.py" > "$VDM_RECOVERY/observer.sha256"

PYTHONPATH="$VDM_FROZEN/src" taskset -c 8-11 "$VDM_PY" - <<'PY'
import os
from pathlib import Path
import vdm_design
frozen, core, task, out = (Path(os.environ[k]) for k in
    ('VDM_FROZEN', 'VDM_CORE', 'VDM_TASK', 'VDM_RECOVERY'))
vdm_design.__path__.append(str(core / 'src/vdm_design'))
from vdm_design.benchmarking import run_replay
for case in ('gpcr101', 'zbv003'):
    result = run_replay(frozen / '.local/evidence' / (case + '.json'),
        task / 'native-benchmark/composition-4/natural' / case,
        out / ('frozen-matched-' + case), arm='3739a12-final-observer-matched',
        force_matched_edits=True)
    print(case, result)
    if result['execution_errors']:
        raise RuntimeError('Keep failed receipt and resolve before another timed arm')
PY
```

长任务通过前述 `command/exec` 路线启动时使用新的唯一 processId 和
`disableTimeout:true`，保存 processId 后只轮询同一任务。不要在默认约 120 秒
的 transport timeout 下启动，也不要以失联为由再开一份。

## 6. 最终 core 的 matched-edit 三通道与单因素实验

先生成有明确差异的 options。所有 core API 名称均来自交付 `DesignEngine.open`。
三通道均使用相同新 backend、相同 observer 和原 schedule 的实际编辑数；因而该
比较回答通道贡献，冻结 baseline 的额外比较回答整组工程改动贡献。

```sh
"$VDM_PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['VDM_RECOVERY']) / 'options'
root.mkdir(exist_ok=False)
base = dict(source_channels='all', rotamer_policy='random',
            pl_backbone_gate='none', typed_tolerances=None)
arms = {
    'combs': dict(base, source_channels='combs'),
    'combs_exact': dict(base, source_channels='combs_exact'),
    'all': base,
    'representatives_first': dict(base, rotamer_policy='representatives_first'),
    'phi_psi': dict(base, pl_backbone_gate='phi_psi'),
    'phi_psi_ss': dict(base, pl_backbone_gate='phi_psi_ss'),
}
# These are sensitivity hypotheses from the selected-native grid, not defaults.
for label, axis, plane in (
        ('position_only', None, None), ('axis_only', 30., None),
        ('plane_only', None, 30.), ('axis_plane', 30., 30.)):
    arms['typed_' + label] = dict(base, typed_tolerances={
        'position_A': .5, 'axis_deg': axis, 'plane_deg': plane})
for name, values in arms.items():
    (root / (name + '.json')).write_text(json.dumps(values, indent=2) + '\n')
PY
```

上例 Typed 的 `0.5` 是**中心位移**候选实验值，与旧 virtual-point RMSD 的
`0.5 Å` 不是同一判据；`30°` 也尚不是质量校准后的推荐值。若改动这些值，先保存
完整 options 并给实验新名称；不能看过预测结果后修改同一 arm 定义。

先串行运行完整三通道，每次检查 terminal receipt：

```sh
for VDM_CASE in gpcr101 zbv003; do
  for VDM_ARM in combs combs_exact all; do
    PYTHONPATH="$VDM_CORE/src" taskset -c 8-11 "$VDM_PY" "$VDM_CORE/benchmarks/replay.py" \
      "$VDM_RECOVERY/$VDM_CASE.json" \
      "$VDM_TASK/native-benchmark/composition-4/natural/$VDM_CASE" \
      "$VDM_RECOVERY/$VDM_CASE-$VDM_ARM-matched" \
      --arm "$VDM_ARM" --installation-overrides "$VDM_RECOVERY/options/$VDM_ARM.json" \
      --force-matched-edits || exit "$?"
  done
done
```

随后按同一命令分别运行 `representatives_first`、`phi_psi`、`phi_psi_ss`、
`typed_position_only`、`typed_axis_only`、`typed_plane_only`、`typed_axis_plane`；
将内层 `for VDM_ARM` 列表替换为这些名字。每项都与 `all` 比较，不能把多个
独立选项同时打开后归因单项收益。SS arm 先确认测量覆盖率；Typed 的其他
`.25/.75/1 Å` 与 `15/60°/null` 网格可用同样方法追加，而非更改默认策略。

所有输出目录必须为空或不存在；保留失败、partial 和 aborted runs。已有成功
输出就读取验证，不能再次运行并覆盖。原生编辑数抽样是另一个实验：去掉
`--force-matched-edits` 并改新目录/arm 名，单独报告。`--profile` 只用于定位
瓶颈或同等插桩比较，不混入正常吞吐比。

每组至少检查：`manifest` 的实际源码 hash、backend/index pins、父本 hash、
所有 seed/mask、强制编辑数和返回实际差异；`summary` 中 attempts、失败、
unexecuted、首条有效 proposal latency、整段 wall 和未知 cache-state 时间；
新父本与同父本复用分组；完整序列/位点多样性；`banks` 漏斗的未知字段保持 null。
不能只对成功 proposal 计时，也不能减少实际编辑数来满足速度目标。

## 7. 物理审计、预测和结果状态

固定骨架 parent→preview 审计使用现有协议命令：
`$VDM_TASK/quality/parent-gpcr-packing-v2/command.json` 或
`$VDM_TASK/quality/parent-zbv-packing-v2/command.json`。交付的
`benchmarks/audit_replay.py REPLAY_DIR COMMAND.json NEW_OUTPUT` 在已安装
Astrolabe/PyRosetta 的 interpreter 运行。原 evaluator 的 Apptainer 路径是
`/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer`，镜像为
`/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif`，
镜像内 Python 为 `/alphafold3_venv/bin/python`。先读取原 command 的实际 argv、
bind 和 PYTHONPATH，再按相同环境运行审计；不要凭镜像文件名假定 import 成功。

审计脚本不会运行结构预测。新 AF3/RF3 配对实验必须复用对应家族已验收的
完整 model input、seed/sample、模板、ligand/covalent 和 evaluator 配置，
保留全部失败与每个输入的内容身份。重算物理指标、明确对应的 parent/preview/
predicted 后才能回答修复是否保留。当前没有新算法的预测成功率可报告。

| 本轮工作 | 当前证据状态 |
|---|---|
| 初版 observer GPCR 冻结 baseline | **未知**：已启动但 terminal receipt 未取回 |
| 冷启动 profile | **失败**：已确认 exit 124，首条 proposal 前 timeout |
| restored profile、远程 historical diagnostics | **未知**：已经提交，未取回终态 |
| 最终 observer 的 GPCR/ZBV matched baseline | **未执行** |
| 最终 core 的完整 matched 三通道重放 | **未执行** |
| 完整真实 schedule 的 rotamer/backbone/Typed 单因素消融 | **未执行** |
| 新算法 proposal 的配对 AF3/RF3 与物理验收 | **未执行** |
| 本地历史导出重新配对、统计与物理负担核查 | **成功**；见 `benchmarks/results/historical-calibration`，属于旧数据复核 |
| 本地 Typed 数学/float32/原生 C++ 稠密 oracle 验证 | **成功**；见 `docs/reviews/evidence-review-of-science.md`，不是设计效果消融 |
| 本地 selected-native / DSSP 敏感性 | **成功，范围有限**：24 measurable aliases；phi/psi 与 phi/psi+SS 均保留 10、拒绝 14；一条 source SS timeout，已被已知角度拒绝 |

本地 selected-native/DSSP 独立验收见
[`reviews/evidence-review-of-science.md`](reviews/evidence-review-of-science.md)，
最终数据见 [`native-selected-calibration`](../benchmarks/results/native-selected-calibration/README.md)。
它只覆盖两个父本既有 selected PL aliases，不能替代上表尚未执行的完整候选域、
真实采样和重新预测。
