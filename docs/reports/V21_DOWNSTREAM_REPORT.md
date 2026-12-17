# v2.1 下游 Coding Agent 对照实验与复核

2026-12-14 · 6 个开源 Python 仓库，15 个受控缺陷。正式集共 12 题，另 3 题用于 Pilot。两组任务 ID 不重叠，仓库有重叠。结果仅描述本次任务与模型。

## 主实验

每题在三种条件下各跑一次，组序按固定种子打乱。只有补丁在外部断网容器中同时通过隐藏测试和任务指定的回归测试才计为解决。部分回归命令只运行选定测试。全部 36 格都得到判分。

| 条件 | 通过隐藏测试 | 解决 | 环境错误事件 / 涉及任务 | 平均总 Token | 下游均时 | 逐题准备估算 | 按仓复用估算 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 3/12 | 2/12 | 10 / 7 | 55,912 | 37.46 s | 37.46 s | 37.46 s |
| env_ready | 6/12 | 6/12 | 0 / 0 | 54,436 | 40.70 s | 94.11 s | 64.66 s |
| repoready_workspace | 6/12 | 5/12 | 0 / 0 | 64,840 | 35.82 s | 89.24 s | 59.79 s |

![主实验及六题子集](../figures/v21_downstream.svg)

预构建环境比 raw 多解决 4 题，差值为 33.3 个百分点。加上 `AGENTS.md` 后相比仅有环境少解决 1 题，平均总 Token 增加 19.1%。这些数据无法确认上下文长度是否导致退化。环境错误按工具输出预览正则匹配，同一题可重复出现。

| 比较 | 胜 / 负 / 平 | 双侧精确 McNemar p |
|---|---:|---:|
| env_ready 对 raw | 4 / 0 / 8 | 0.125 |
| workspace 对 raw | 4 / 1 / 7 | 0.375 |
| workspace 对 env_ready | 2 / 3 / 7 | 1.000 |

检验仅用于描述，按任务配对，未校正仓库内相关性。小样本不足以确立稳定优势。

## 运行条件与成本

CoreCoder 使用 GLM-4.5-Air、温度 0、bash 工具、16K 上下文、14 次模型和 22 次工具调用上限。历史代码赋值的 `agent.system_prompt` 未被 CoreCoder 的 `_system` 读取，四组实际共享默认系统提示。workspace 组在用户消息中前置 `AGENTS.md`，使用清理过的候选镜像，未单独评估完整交付协议。raw 和 context_only 使用基础镜像和可写用户安装路径。

下游计时不含外部判分。逐题估算给每题加对应仓库的一次历史准备时间，按仓复用则把六仓合计 287.582 秒分摊至 12 题，平均增加 23.97 秒。两种估算都比 raw 更慢。上游模型调用均为 0。idna 和 markupsafe 本轮复用，历史耗时取自准备目录的 `result.json`，原统计漏计。context_only 子集按生成文档也需要准备工作区计算成本。

| 仓库 | itsdangerous | marshmallow | jinja2 | idna | markupsafe | werkzeug |
|---|---:|---:|---:|---:|---:|---:|
| 历史准备秒数 | 69.002 | 40.651 | 45.651 | 24.202 | 21.129 | 86.947 |
| 就绪状态 | READY | READY | PARTIAL | READY | READY | PARTIAL |

## 任务隔离与证据

原始 `task_verification.json` 只保留 DS21-15，无法回溯其余任务在正式运行前的检查结果。此次事后复验 15/15 通过，完整日志保存在本地 `.repoready/acceptance/v21-audit02/`，另有[逐题检查摘要](../../benchmarks/results/processed/v2.1/task_checks.json)。

- 先注入缺陷再初始化单提交 Git 仓库，检查上下文中是否出现隐藏测试路径或长原始片段。
- 单独启动镜像可看到镜像内原始源码。任务运行时挂载缺陷仓库覆盖该目录。首次裸镜像探测见 `v21-audit01`。第二次用空挂载遮住同一路径，检查目标包无法独立导入且编辑路径文件存在，再用真实挂载执行导入路径断言。
- 空补丁的路径断言通过且缺陷测试失败，退出码为 1。参考补丁通过隐藏和指定回归测试。生成阶段允许联网，判分阶段断网。上述检查覆盖已知泄漏路径，不能排除所有外部信息来源。审计 60 条轨迹中的 770 次 shell 执行，未匹配到 git log/show/clone/fetch、HEAD~ 或 HEAD^、site-packages 检查及 pip download 命令。该检查只覆盖这些命令模式。

## 消融与重复

- Pilot 三题依次为 raw 1/3、环境 1/3、环境加上下文 2/3。
- 六仓各一题（03、04、09、10、12、13）复用主实验三组并补跑 context_only。raw 0/6、仅上下文 3/6、仅环境 4/6、两者 4/6。仅上下文对 raw 的双侧精确 p 为 0.25。子集选择时点未证实，属于探索性分析。
- 04、09、13 第二轮分别为 raw 2/3、环境 2/3、环境加上下文 3/3。重复观测不加入主表分母。
- 合计 60 格中，raw 18 格记录 20 次环境错误，context_only 6 格记录 11 次，两种预构建组各 18 格均未记录环境错误。

## 主实验逐题矩阵

| Task | 仓库 | 难度 | `raw` | `env_ready` | `repoready_workspace` |
|---|---|---|---|---|---|
| `DS21-02` | `itsdangerous` | medium | FAIL (0 err, 44.4k) | FAIL (36.8k) | FAIL (45.1k) |
| `DS21-03` | `itsdangerous` | medium | FAIL (0 err, 78.3k) | **PASS** (68.4k) | FAIL (61.3k) |
| `DS21-04` | `marshmallow` | medium | FAIL (2 err, 71.5k) | **PASS** (73.1k) | **PASS** (79.3k) |
| `DS21-06` | `marshmallow` | medium | FAIL (2 err, 59.4k) | FAIL (60.2k) | FAIL (66.6k) |
| `DS21-07` | `jinja2` | medium | **PASS** (1 err, 48.2k) | **PASS** (51.0k) | FAIL (65.7k) |
| `DS21-09` | `jinja2` | medium | FAIL (2 err, 42.5k) | **PASS** (38.4k) | **PASS** (64.7k) |
| `DS21-10` | `idna` | medium | FAIL (1 err, 54.1k) | FAIL (71.0k) | **PASS** (79.4k) |
| `DS21-11` | `idna` | hard | FAIL (0 err, 65.4k) | FAIL (60.1k) | FAIL (64.5k) |
| `DS21-12` | `markupsafe` | medium | FAIL (0 err, 64.6k) | FAIL (61.9k) | **PASS** (73.4k) |
| `DS21-13` | `werkzeug` | medium | FAIL* (hid=1,reg=0, 1 err) | **PASS** (48.1k) | FAIL* (hid=1,reg=0, 69.8k) |
| `DS21-14` | `werkzeug` | medium | FAIL (0 err, 47.4k) | FAIL (47.2k) | FAIL (60.6k) |
| `DS21-15` | `werkzeug` | medium | **PASS** (1 err, 37.4k) | **PASS** (36.8k) | **PASS** (47.7k) |

> `*` `DS21-13` 中 `raw` 与 `repoready_workspace` 均通过了隐藏验收测试（`hid=1`），但在 `tests/test_security.py` 回归测试中失败（`reg=0`），体现了外部回归门禁对防范“补丁过拟合/破坏回归”的必要性。

## 账本与复现

[逐格记录](../../benchmarks/results/processed/v2.1/downstream_v21_all_runs.csv)与[批次汇总](../../benchmarks/results/processed/v2.1/downstream_v21_summary.json)可直接查阅。下游消耗 3,755,569 Token，另有 [E1 复测](V21_E1_RETEST_REPORT.md) 644,981 Token。105 格中 71 格调用模型。合计 4,400,550，低于本次独立额度 4,500,000。历史下游脚本按格检查软阈值，实际用量超过脚本默认的 350 万，无法据此证明逐请求硬限额或供应商账单。详见[复现说明](../../benchmarks/README.md)。
