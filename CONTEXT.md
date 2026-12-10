# vdm-design

任务 260 的 ligand vdM 科学实现由 `vdm_design` 持有。Python 调用方用 `DesignEngine.open(...)` 绑定外部安装，再用 `engine.propose(DesignRequest(...))` 返回一次原生结构提案。命令行 `vdm-design propose REQUEST.json` 消费同一请求。`DesignRequest` 用物理链和从零开始的聚合物序号，`Proposal` 包含完整受体序列、实际编辑、结构预览与几何证据。

Astrolabe 的 VDMLigand 适配器从 protomer、stage 和 active scores 组装请求，保留 segment queue、父本接受、评估、预取窗口及轨迹 checkpoint 的所有权。core 管理当前父本的 placement bank、已派发序列和跨父本编辑历史。已验证的 Designer 通过现有常驻协议提供真实 placement bank。基线、资产和重放方法见 README.md，验收结论见 [01_acceptance.md](01_acceptance.md)，本机运行证据在 `.local/evidence/`。
