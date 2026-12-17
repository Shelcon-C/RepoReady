# RepoReady 架构与核心源码导读

> 对照提交 `0add76d`，2026-12-14。适合接手开发、准备项目讲解或跟断点。文中行号对应这个版本，代码变动后按函数名搜索。阅读本页不需要 API 密钥、Docker 或本机实验日志。

RepoReady 接收一个 Python 仓库和 Git 引用，试着把它变成下游 Coding Agent 可以打开、运行测试和修改代码的工作区。**模型可以提出怎么修，程序决定能不能执行，独立验证器判断修完是否可用。** 最终交付还需要证明导出的工作区挂回容器后依然可运行。

先用三个问题读代码。第一，环境是根据哪些仓库证据构建的？第二，失败后谁可以改什么？第三，哪个结果能证明下游拿到的工作区可用？

**阅读路线**　先看第 1、2 节理解一次真实交付。想深挖 Agent 策略，接着读第 5、6 节。想讲清工程隔离和验收，读第 3、4、7 节。第 8 节提供可执行的只读检查和断点清单。

## 1. 先看全局，再跟一次调用

```mermaid
flowchart TD
    A["onboard · 仓库 + ref"] --> B["快照与分析 · RepositoryProfile"]
    B --> C["环境计划 · EnvironmentPlan"]
    C --> D["冻结验证要求 · VerificationConfig"]
    D --> E["容器构建、提交候选镜像、冒烟检查"]
    E -->|失败且允许恢复| F["归因 · FailureReport"]
    F --> G["规则或模型提出 RecoveryPlan"]
    G --> H{"策略允许且还有预算？"}
    H -->|通过| I["产生新计划，保留变更记录"]
    I --> E
    H -->|拒绝或终止| X["记录原因，不再重建"]
    E -->|失败且未开启恢复，或结果未知| X
    E -->|SUCCESS 且有镜像| J["全新断网容器 · IndependentVerifier"]
    D -.原始验证要求.-> J
    J -->|READY| K["导出工作区，重新挂载复验"]
    K -->|复验通过| L["DELIVERED"]
    K -->|复验失败| M["NOT_DELIVERED"]
    J -->|PARTIAL| N["导出带限制的工作区 · DELIVERED_UNVERIFIED"]
    J -->|其他状态| M
```

**第一遍直接读 [OnboardingPipeline.run](../repoready/pipeline.py#L245)**。它控制阶段顺序、预算、落盘与清理。遇到每个子函数先记下输入和返回值，读完主线再深入实现。

| 进入位置 | 关键调用 | 应该跟踪的值 |
| --- | --- | --- |
| [CLI 注册](../repoready/cli.py#L225) → [onboard](../repoready/pipeline.py#L651) | 将 Click 参数装入 `OnboardingConfig` | `source`、`ref`、`mode`、`recover` |
| [加载快照](../repoready/repository.py#L76) → [分析入口](../repoready/analyst.py#L205) | `RepositoryLoader.load` → `analyze_repository` | 固定版本、可见文件、依赖分组、来源与不确定项 |
| [规划](../repoready/planner.py#L59) → [冻结验证配置](../repoready/verifier.py#L116) | `plan_environment` → `build_verification_config` | 可以调整的构建方案、预先确定的测试范围 |
| [构建](../repoready/builder.py#L168) 或 [恢复](../repoready/recovery.py#L44) | 未开启恢复时直接构建，开启后由恢复循环负责初建与重建 | `failure_stage`、`image_id`、最终计划、重建次数 |
| [验证入口](../repoready/pipeline.py#L496) | `IndependentVerifier.verify` | 最终计划 + 最终构建结果 + 初始验证要求 |
| [导出](../repoready/handoff.py#L340) → [挂载复验](../repoready/handoff.py#L466) | `export_workspace` → `validate_workspace` | `readiness`、`delivery_status`、`workspace_dir` |

### 两个独立开关

- `--mode static|agent` 控制分析和规划。即使选 Agent，也先生成静态分析和基线计划。
- `--recover rule_based|agent|agent_rag` 控制构建失败后的恢复。默认不开启。只指定 `--mode static` 仍可能因选择 Agent 恢复而产生模型请求。
- 阅读 Demo 用 `--mode static --recover rule_based`。它不调用模型，安装依赖时仍可能访问网络。实验中的 `hybrid` 和 `agent_injected` 由评测调度器设置，不能直接当成上述 CLI 参数。

## 2. 用真实 Demo 跟一遍失败、恢复与交付

本机留存的 [零模型调用 Demo](../examples/demo/run_zero_paid_demo.sh#L34) 使用 FIX-04。下面取自任务 `b032d4ef349e` 的现有记录，任务目录在 `.repoready/acceptance/v2-zero-paid-demo/` 下，未随 Git 分发。其他机器可从[演示说明](../examples/demo/README.md)复现，任务 ID 会变化。

| 顺序 | 发生了什么 | 相对任务目录的证据 |
| --- | --- | --- |
| 1 | 初建在 `project` 阶段失败。构建后端读取包元数据时导入 Cython，报 `ModuleNotFoundError`。 | `recovery/attempt-000/build_result.json`、`recovery/attempt-000/exec-0004.log` |
| 2 | 归类为 `BUILD_DEPENDENCY`。规则提出增加 Cython，并关闭这次项目安装的 PEP 517 构建隔离。 | `recovery/recovery_history.json` 中的 `failure`、`recovery_plan.actions` |
| 3 | 策略层校验证据和动作，构建依赖从 setuptools 变成 setuptools + Cython，同时保留原始约束。 | 同一记录中的 `diff`，对照 `recovery/initial_environment_plan.json` |
| 4 | 重建一次后候选镜像通过冒烟检查。独立验证收集 1 项、通过 1 项。 | `recovery/attempt-001/build_result.json`、`verification_report.json`、`pytest.xml` |
| 5 | 导出后重新挂载复验成功，结果为 `COMPLETED / READY / DELIVERED`，模型调用为 0。Demo 还单独用下游容器跑了一次 pytest。 | `result.json`、`workspace/.repoready/manifest.json`、[下游执行代码](../examples/demo/run_zero_paid_demo.sh#L69) |

**为什么需要两项修复？** pip 的隔离构建环境可能看不到项目虚拟环境里预装的 Cython。仅安装 Cython 仍可能失败。先补齐构建工具，再让本次项目构建使用已准备的虚拟环境，解决了这次缺包问题。这里调整的是 Python 打包工具的隔离设置，Docker 的权限和验证阶段断网限制保持不变。

**调试时先看哪份计划？** 恢复成功后，流水线会把最后一次产物中的计划写回任务根目录。要还原失败起点，应读 `recovery/initial_environment_plan.json` 或 `attempt-000/`。直接拿根目录计划解释第 0 次失败，可能会误以为最初已经安装了修复所需的包。

## 3. 仓库事实怎样变成安装命令

### 3.1 快照与依赖证据

[repository.py](../repoready/repository.py#L76) 校验 ref 与来源，远端接受公开 GitHub HTTPS 仓库，本地仓库受允许根目录约束。它从提交中提取快照，未提交的工作树改动不会自动进入构建。排查“我明明改过文件”时先核对 `commit_sha`。

[analyzer.py](../repoready/analyzer.py) 负责静态解析配置、AST、依赖文件与测试目录。[analyst.py](../repoready/analyst.py#L205) 先调用静态分析，再按需调用模型补充语义信息。解析 `setup.py` 时读取语法树，真正执行项目构建代码发生在容器阶段。

- [RepositoryProfile](../repoready/schemas.py#L113) 保存仓库事实、命令候选、来源和不确定项。候选命令尚未经过执行验证。
- [declared_dependencies](../repoready/declarations.py#L14) 返回“规范化依赖声明 → 来源路径列表”的字典，供恢复策略查证。诊断工具分页时取有序键列表，避免对字典直接切片。
- `-r` 表示包含安装要求，`-c` 表示限制版本。例如 `requests` 加 `-c constraints/base.txt`，后者只写 `urllib3==2.0.0` 时，运行依赖仍只有 requests。可从[要求文件发现](../repoready/analyzer.py#L175)和[回归测试](../tests/test_v21_improvements.py)检查嵌套引用。

### 3.2 计划与命令生成

[plan_environment](../repoready/planner.py#L59) 选择兼容的 Python、基础镜像、构建与测试依赖、导入目标等。模型模式下，模型返回 `PlanningProposal`，代码把允许的更新合并到基线计划。最终的 [validate_plan](../repoready/environment.py#L166) 再检查来源绑定、依赖、导入目标和安装设置。

[installation_commands](../repoready/environment.py#L301) 把计划转换为逐步执行的参数列表。镜像源参数只用于下载，构建和测试依赖的版本要求依然受约束。读代码时可以用三个问题区分这些对象。

| 对象 | 回答的问题 |
| --- | --- |
| [EnvironmentPlan](../repoready/environment.py#L57) | 根据已知证据，下一次准备怎样构建？ |
| [BuildResult](../repoready/environment.py#L110) | 这次实际执行到了哪一步，退出状态和候选镜像是什么？ |
| [VerificationConfig](../repoready/schemas.py#L147) | 构建之前确定了哪些测试路径、保护文件和验证条件？ |

`commit_sha` 定位 Git 版本，`snapshot_digest` 绑定参与构建的快照，`plan_digest` 绑定具体计划，`image_id` 标识产出的镜像。这些值用途不同，同一个提交可以对应多个计划和镜像。

## 4. Docker 构建和下游运行的边界

从 [build_context](../repoready/builder.py#L57) 顺着 [build_environment](../repoready/builder.py#L168) 往下读。Dockerfile 主要复制快照与状态文件、设置用户和工作目录。依赖安装由程序在容器启动后逐条执行，因此可以独立记录每一步的命令、耗时、错误和日志。

| 环节 | 代码实际做的事 | 设计原因 |
| --- | --- | --- |
| 基础镜像与系统准备 | [DockerExecutor](../repoready/sandbox.py#L80) 校验 Dockerfile。需要系统包时走单独的受控准备阶段 | 将需要高权限的系统安装与普通项目构建分开 |
| 安装 | [安装循环](../repoready/builder.py#L282) 在复制进镜像的仓库上以非特权用户执行，可按配置联网和挂载只读 pip 缓存 | 不直接把宿主原仓库交给构建命令。项目构建和依赖安装有不同超时 |
| 提交与冒烟 | [commit](../repoready/sandbox.py#L856) 使用独立客户端提交镜像。移除安装容器后，每个 [smoke 命令](../repoready/builder.py#L119) 都用新只读容器运行 | 在安装进程退出后检查解释器、pip 依赖一致性、导入和测试收集等 |
| 独立验证 | [verify](../repoready/verifier.py#L522) 从候选镜像新建断网只读容器，校验依赖、完整性和实际测试结果 | 将构建成功和可运行证据分开 |
| 工作区复验 | [validate_workspace](../repoready/handoff.py#L466) 核对产物摘要，只读挂载导出目录，检查解释器并重放标记为 VERIFIED 的命令 | 挂载会覆盖镜像内同路径内容，镜像能运行不保证导出后仍可运行 |
| 下游编码 | [ContainerShell.from_workspace](../repoready/container_shell.py#L61) 读取清单中的镜像 ID，默认断网，以可写方式挂载交付副本 | 下游可以修改工作区，诊断 Agent 没有这个写入能力 |

**仓库和虚拟环境为什么分开？** 仓库位于 `/workspace/repository`，虚拟环境位于 `/workspace/state/venv`。挂载工作区只替换前者，已安装的解释器与依赖可以继续使用。工作区清单引用镜像 ID，单独复制目录到另一台机器并不会自动带走镜像。

## 5. 重点精读恢复循环

主函数 [run_recovery](../repoready/recovery.py#L44) 同时服务于 CLI 和实验。默认自行初建。评测复用已有 `initial_result` 时，先核对提交、快照、磁盘结果、计划摘要与指纹，防止把其他仓库的构建结果混进来。

### 5.1 按执行顺序读这六段

| 位置 | 分支与后果 |
| --- | --- |
| [建立起点](../repoready/recovery.py#L136) | 初建目录为 `attempt-000`。重建才计入 `rebuilds`，因此上限 2 通常允许 1 次初建和 2 次重建。 |
| [先检查结果](../repoready/recovery.py#L188) | Docker 结果未知或清理未确认时停止。首次成功记 `INITIAL_SUCCESS`，重建后成功记 `RECOVERED`。两者都还要验证。 |
| [故障归因](../repoready/failure.py#L366) | 根据失败阶段和日志提取类别、模块、包、证据与错误指纹。非网络错误指纹重复时停止，不再消耗模型额度。 |
| [路由](../repoready/recovery.py#L227) | 纯规则调用 [rule_diagnosis](../repoready/diagnostic.py#L405)。Hybrid 只在首轮优先尝试规则。规则无解时，源码错误与外部服务问题保留 STOP，其余情况可进入模型诊断。 |
| [检查提案](../repoready/recovery_policy.py#L77) | 校验证据引用、知识引用、动作字段及参数，将已有依赖纳入保护，生成新计划并再次验证。源码身份、测试目录、导入目标和原约束不能被替换。 |
| [决定是否重建](../repoready/recovery.py#L412) | 明确 STOP 结束。除合法瞬时重试外，空 diff 或已见计划触发 `NO_PROGRESS`。通过后保存差异、调用下一次构建。 |

**两个指纹解决不同问题。** 错误指纹识别“换了计划却得到同样的错误”，计划指纹识别“准备再次执行已经尝试过的方案”。网络瞬时故障允许受限重试，仍需遵守总时间和重建次数限制。Docker 提交超时且结果未知时，流程停止以避免重复提交。

### 5.2 用三条正式轨迹理解 Hybrid

以下案例来自 `main01` 的 [E2 矩阵](../benchmarks/results/processed/v2.0/main01/e2_matrix.csv) 和本机对应的 `recovery_history.json`，与第 2 节独立 Demo 分开计数。

| 案例 | 实际路径 | 为什么重要 |
| --- | --- | --- |
| FIX-01 | 首轮规则未命中，Agent 先增加 gcc，第二轮再增加 build-essential。2 次重建、11 次模型请求后 READY | 两轮都是模型提出方案。审计里的第二轮标签 `rule_rebuild_failed` 由轮次生成，判断实际执行者要对照每轮 `router_decision` 与 `diff` |
| FIX-04 | 初始计划已含 Cython。这次主要变化是关闭 PEP 517 构建隔离。1 次规则重建、0 次模型调用后 READY | 和 Demo 同名，但初始依赖不同。复盘必须先确认批次与计划 |
| FIX-07 | 规则加入另一种写法的 idna 约束，未改变导致失败的安装顺序。1 次重建后错误指纹重复，0 次模型调用 | 重复失败检查在下一次路由之前，规则失败并不保证进入模型诊断 |

恢复率的分母是 8 个受控可恢复案例，Hybrid 结果为 7/8。它比纯规则多解决 FIX-01、02、05，比纯 Agent 多解决 FIX-03、04、08。E1 的 15 个真实仓库中，各组严格交付均为 0/15，不能把受控恢复率描述成真实仓库交付率。

## 6. Agent 如何看证据、调用工具和控制预算

### 6.1 复用边界

[CoreCoder](../CoreCoder) 提供通用 Agent 对话循环、流式 LLM 适配、Tool 基类和上下文估算。RepoReady 负责定义可见证据、动作约束、执行方式及验收标准。阅读顺序建议从 [diagnose](../repoready/diagnostic.py#L255) 进入 [AgentRuntime.run](../repoready/runtime.py#L722)，再读同文件中的 `_worker`、`_ReadOnlyAgent` 和 `_BudgetModel`。

- [诊断工具表](../repoready/diagnostic.py#L119) 默认提供读取构建日志、文件、环境计划、执行结果和恢复历史五种能力。构建日志有长度限制并脱敏，长依赖列表可通过 `section / offset / limit` 分页读取。
- [上下文拟合](../repoready/context.py) 为生成和协议保留空间，缩短工具输出并按需移除旧轮次。初始固定消息不能靠删历史解决，因此诊断前先压缩依赖与历史差异，优先保留故障相关项。摘要只影响模型输入，安装仍使用原计划。
- 模型输出先转成 [RecoveryPlan](../repoready/recovery_policy.py#L66)。通过数据类型校验只说明结构可解析，能否重建还需通过 `apply_recovery`。例如建议安装某个 Python 包，需要有符合策略的声明依据。

### 6.2 按需检索与自动注入

| 模式 | 谁决定检索 | 应查看的证据 |
| --- | --- | --- |
| CLI `--recover agent_rag` | 注册可选工具 `search_knowledge`，由 Agent 决定是否调用 | 工具执行记录与实际 retrievals，不能根据组名推断检索发生过 |
| 实验 `agent_injected` | 程序根据错误生成查询，用 [BM25Okapi](../repoready/retrieval.py#L135) 检索 Top-3，再按上下文余量装入请求 | `returned_ids` 是检索返回的条目，`sent_ids` 是实际送达，`knowledge_refs` 是提案引用 |
| 实验 `hybrid` | [execute_cell](../benchmarks/v2_runner.py#L1200) 设置 `rule_first=True`，不自动注入 BM25 | 逐轮检查路由、剩余预算和动作执行结果 |

正式消融中，知识库直接覆盖的 4 题均命中且送达，2 题有相关引用。纯 Agent 与注入组恢复的是同样 4 题，全部 10 题总 Token 增加 30.9%。这组结果解释了为什么审计需要把检索、送达、引用和恢复拆开。

### 6.3 三层预算分别管什么

1. **一次任务**由 [SharedBudget](../repoready/pipeline.py#L45) 记录分析、规划、恢复的累计模型调用、工具调用与时间。普通 `onboard` 默认总时限 900 秒、16 次模型调用、48 次工具调用、2 次重建。
2. **一次诊断和单次请求**由 [AgentRuntime](../repoready/runtime.py#L710) 在可终止的子进程里运行。启用动态预留时，[charge](../repoready/runtime.py#L358) 使用最终消息和工具定义请求分词，按“输入计数 + 安全余量 + 最大输出”扣减可用额度，[settle](../repoready/runtime.py#L279) 根据真实 usage 结算。预留不足时拒发。
3. **整个付费评测批次**先过 [evaluate_paid_gate](../benchmarks/v2_runner.py#L366)。[PooledTokenLedger](../benchmarks/records.py#L415) 按池记账，恢复循环为一轮诊断申请额度，子进程再逐请求控制。未结预留和用量未知会阻止继续放款。普通 CLI 不会自动拥有这套实验分池保护。

开发校准和正式实验共 234 次真实模型请求，未观测到超出单次预留。该数字是历史观测，不能当作供应商的计费保证。

## 7. 为什么构建成功后还可能交付失败

[验证器入口](../repoready/verifier.py#L522) 负责采集证据，[evaluate_readiness](../repoready/verifier.py#L293) 负责根据证据作出确定性判定。调试时先确认检查有没有执行，再判断检查结果。

| 状态 | 典型触发条件 | 普通 onboard 的下一步 |
| --- | --- | --- |
| `BLOCKED` | 要求的外部服务缺失，或出现阻塞项 | 不交付，退出码 3 |
| `NOT_VERIFIED` | 未构建成功、检查结果未知、执行超时或报告不可解析 | 通常不交付，退出码 1 |
| `FAILED` | 依赖、导入或完整性检查失败，零测试收集，或所有测试被跳过 | 不交付，退出码 1 |
| `PARTIAL` | 核心环境检查通过，实际测试报告包含失败或错误 | 可导出带限制的工作区，`DELIVERED_UNVERIFIED`，退出码 2 |
| `READY` | 核心检查通过，有实际通过的测试，测试执行成功且未全跳过 | 挂载复验通过才是 `DELIVERED`，退出码 0。复验失败仍为 `NOT_DELIVERED`，退出码 1 |

用户中断单独返回 130。完整映射见 [onboard_exit_code](../repoready/pipeline.py#L615)。`task_status=COMPLETED` 表示任务流程结束，不能代替就绪和交付判定。

**两个反例值得记住。**

- [E1 的 E-04](../benchmarks/results/processed/v2.0/main01/e1_matrix.csv) 初建成功，独立测试中 346 项通过、2 项失败、9 项错误，因此是 `PARTIAL / DELIVERED_UNVERIFIED`。恢复循环不会因验证阶段的失败重新打开。
- [实验调度器](../benchmarks/v2_runner.py#L1123) 默认只为 E1 启用工作区交付。E2 的 FIX-04 可以显示 `READY / NOT_DELIVERED`，原因是实验没请求交付。第 2 节 Demo 实际调用了交付与复验。严格指标要求 [READY、DELIVERED 和 workspace_validated 同时成立](../benchmarks/v2_runner.py#L1017)。

## 8. 如何亲自读一条轨迹

### 本机只读检查

在项目根目录执行以下命令即可读取本机留存的那次 Demo。其他机器需把 `run` 改为实际任务目录。脚本不启动模型或容器。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

run = Path(".repoready/acceptance/v2-zero-paid-demo/b032d4ef349e")
def read(path):
    return json.loads((run / path).read_text(encoding="utf-8"))

initial = read("recovery/attempt-000/build_result.json")
print("initial", initial["status"], initial["failure_stage"])
for entry in read("recovery/recovery_history.json"):
    print("category", entry["failure"]["category"])
    print("changed", entry["diff"])
print("tests passed", read("verification_report.json")["test_summary"]["passed"])
result = read("result.json")
print({k: result[k] for k in ["rebuilds", "model_calls", "readiness", "delivery_status"]})
PY
```

### 推荐的断点与测试

| 想搞懂的问题 | 第一个断点 | 对应测试 |
| --- | --- | --- |
| 哪个阶段决定是否交付？ | [pipeline.py 的验证分支](../repoready/pipeline.py#L496) | [READY、PARTIAL、失败和中断](../tests/test_pipeline.py#L97) |
| 同一个错误为什么没有再问模型？ | [recovery.py 的指纹检查](../repoready/recovery.py#L205) | [Hybrid 重复失败](../tests/test_recovery.py#L170) |
| 模型能否删掉失败测试或擅自换包？ | [apply_recovery](../repoready/recovery_policy.py#L77) | [策略约束](../tests/test_recovery_policy.py) |
| 退出码为 0 还会被拒绝吗？ | [evaluate_readiness](../repoready/verifier.py#L293) | [全跳过、篡改、缩小范围](../tests/test_verifier.py#L299) |
| 为什么镜像通过了却没交付？ | [validate_workspace](../repoready/handoff.py#L466) | [缺文件或虚拟环境损坏](../tests/test_handoff.py#L151) |
| 如何验证预算边界？ | [_BudgetModel.charge](../repoready/runtime.py#L358) | [本地 HTTP 单测](../tests/test_tokenizer_dynamic_reserve.py) |

### 最后把代码与实验对应起来

- **产品路径**从 `pipeline.py` 出发，读 `result.json` 判断是否交付，读 `trace.jsonl` 找到失败阶段。工作区内的 `AGENTS.md`、`.repoready/module_map.json`、`verified_commands.json` 和 `manifest.json` 供下游使用。
- **评测路径**从 [execute_cell](../benchmarks/v2_runner.py#L1102) 出发。先看[共享初建](../benchmarks/v2_runner.py#L764)，再看 [run_recovery 的参数映射](../benchmarks/v2_runner.py#L1247)。对比不同策略前，确认它们基于同一初始产物。
- **离线解释路径**从 [compute_audit](../benchmarks/audit_v2.py#L234) 出发。恢复口径使用 [summarize_recovery_rows](../benchmarks/audit_v2.py#L168)，知识注入使用 [summarize_bm25_case](../benchmarks/audit_v2.py#L189)。[已提交汇总](../benchmarks/results/processed/v2.0/main01/audit_v2_summary.json) 可直接阅读，重新计算还需要本地原始记录。

## 9. 一分钟讲清项目

> 我把仓库接入拆成环境准备和独立验收两部分。先固定 Git 提交，从依赖文件和源码提取构建计划，同时确定测试范围。构建在 Docker 中分步执行，失败时先分析是哪一步出了问题。在混合策略里，规则能处理的先交给规则，需要模型时只给它读日志和查仓库的工具。模型输出结构化动作，程序校验后才重建。如果错误重复或预算耗尽，就停止并保留证据。镜像构建成功后，还要在全新断网容器里检查依赖、文件完整性和测试结果。最后把工作区重新挂载并复验，确认下游能用。受控实验验证了规则和模型的互补性，但真实仓库上的严格交付仍是主要瓶颈。
