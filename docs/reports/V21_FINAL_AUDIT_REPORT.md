# v2.1 实验与交付材料最终复核

2026-12-14。本轮复核同队列 E1、下游 60 格、15 题装置及简历指标。此次没有模型或 Tokenizer 请求，也没有重跑正式 E1 或下游实验。

## 数据修正

| 项目 | 复核结论与修正 |
| --- | --- |
| E1 仓库与时间 | 从冻结清单核对 15 个仓库和完整 Commit。45 格耗时由 timestamp 与 started_at 相减，缺失不填零。共享初建影响组间计时，不能据此比较独立构建速度。 |
| E1 配对状态 | E-04 标为保持可运行。各组同队列 Runnable 从 1/15 到 2/15，均为 PARTIAL，严格交付仍是 0/15。E-02 固定上下文问题仍存在。 |
| 实验规模 | 105 个执行单元中 71 个调用模型，包括 E1 的 11 格和下游的 60 格。正式下游共 12 题，分布在六仓，另有三题 Pilot。 |
| 准备成本 | 补回 idna 的 24.202 秒及 markupsafe 的 21.129 秒历史准备成本。六仓合计 287.582 秒。按仓复用估算的环境组和工作区组均时为 64.66 秒、59.79 秒，高于 raw 的 37.46 秒。 |
| 配对与消融 | 环境对 raw 为 4 胜 0 负 8 平，双侧精确 p=0.125。工作区对 raw 为 4 胜 1 负 7 平，p=0.375。六题消融复用主实验记录，子集选择时点未证实，单列探索性结果。 |
| Prompt 与预算 | 历史赋值 agent.system_prompt 没有改变 CoreCoder 实际读取的 _system，四组共享默认提示。工作区在用户消息中前置 AGENTS.md。原下游账本只有格间软阈值，不能证明逐请求硬预算。 |
| 装置证据 | 原 task_verification.json 仅留存 DS21-15。此次新目录事后复验全部 15 题，不能描述成冻结前完整留存的证据。 |

## 真实零付费验收

15 题全部通过，逐题结果见 [task_checks.json](../../benchmarks/results/processed/v2.1/task_checks.json)。

- 缺陷注入后初始化单提交 Git 历史，检查 AGENTS.md 中的隐藏测试路径和长原始片段。
- 镜像内原始源码在任务挂载时被覆盖。空挂载遮住同一路径后，目标包无法从其他路径独立导入，编辑路径配置存在。
- 挂载真实缺陷副本执行，目标模块导入路径断言通过。
- 空补丁退出码为 1，目标测试实际失败，排除测试收集错误。
- 金标准补丁通过隐藏测试和任务指定回归测试。

证据目录为 `.repoready/acceptance/v21-audit02/`，各题包含 baseline/hidden.json、gold/hidden.json、gold/regression.json 和 probe.log。首次裸镜像探测位于 v21-audit01，因能看到镜像内源码而失败。随后按真实挂载方式补验，两次证据均保留。

60 条历史轨迹中 770 次 shell 执行，对 git log/show/clone/fetch、HEAD~、HEAD^、site-packages 和 pip download 的模式检查为零匹配。这些检查不能排除所有泄漏方式。

## 交付与复现

[下游报告](V21_DOWNSTREAM_REPORT.md)给出主实验矩阵、分母和成本假设。[复测报告](V21_E1_RETEST_REPORT.md)保留同队列定位。README、评测总报告、局限性及架构文档同步更新。算法岗及 Agent 开发岗的长短版集中在 [RESUME_MATERIALS.md](../RESUME_MATERIALS.md)，附指标依据和贡献边界。

四个 v2.1 JSON/CSV 汇总在两个独立临时目录重算，逐字节一致。重算校验仓库 Commit、执行格数及账本和逐格 Token 一致性。图表由 `python -m benchmarks.generate_figures` 使用提交内汇总生成。原始运行记录及 v2.0 冻结数据保留。

离线重算依赖本机 raw 日志和六个准备目录的 result.json，Docker 复验需要本地候选镜像。源码检出可直接运行单元测试和基于处理后数据的绘图，无需私有日志。详见 [benchmarks/README.md](../../benchmarks/README.md)。

## 工程验收

- Ruff check 与 format 检查通过。
- 主仓 pytest 为 406 passed、4 skipped。独立 Git 归档检出（无 raw 和 .repoready）同为 406 passed、4 skipped，47.43 秒。使用现有虚拟环境依赖及固定 CoreCoder 子模块，确认导入的是临时检出的源码，日志位于本地验收目录 clean-checkout-pytest.log。新增六项测试覆盖付费显式开关、证据目录不可覆盖、未知 usage 拒绝续跑、缺失耗时及配对与成本分摊。
- 显式 Docker 验收 sandbox 为 38 passed，builder 为 16 passed，包含普通单测，不能与默认结果相加。
- 15 题真实断网装置复验全部通过。
- CoreCoder 无变更，任务容器残留为零。

原始脚本、初稿汇总及接手工作树在本地提交 `f190a27`。接手时相对 0add76d 的 tracked diff SHA-256 为 `b8ba66e17b0b4e256c1e63048c5e74f15c8bcf7d7bb106019f1ffd11d31cd753`，与历史 provenance 一致。主体审计在 `4b16ca0`。本轮仅本地归档，未推送远端。
