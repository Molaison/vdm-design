# Astrolabe 适配提交

`vdm-design-core.bundle` 保存 Astrolabe 的 `feat/vdm-design-core` 提交 `4f5de2ce5f17048473a0578d5d3494b4afcf6daf`。这是一个增量 Git bundle。目标 Astrolabe 仓库需要已有任务 260 基线 `1e9f6bf77d219e6da8dcb5c6b894e9c2eb422828`。

在目标 Astrolabe 仓库中执行以下命令。`BUNDLE` 指向本目录内 bundle 文件的绝对路径。

```bash
git bundle verify "$BUNDLE"
git fetch "$BUNDLE" refs/heads/feat/vdm-design-core
git show --no-patch --format="%H %s" FETCH_HEAD
```

`FETCH_HEAD` 应为上面的适配提交。需要单独工作树时，执行 `git worktree add --detach ../Astrolabe-vdm-design FETCH_HEAD`。运行依赖、外部资产和 CPU 验收见同仓库 `main` 分支的 README 和 `01_acceptance.md`。
