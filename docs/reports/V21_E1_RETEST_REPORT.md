# RepoReady v2.1 E1 同队列回归复测报告（Same-Cohort Regression Retest）

> **重要定位声明**：v2.1 的五类工程修复参考了 v2.0 在 E1 队列上的失败归因，因此本轮复测严格定位为 **同队列回归复测（Same-Cohort Regression Retest）**，用于验证工程修复在原失败队列上的真实生效边界，**不得包装为全新未见仓库的泛化评测**。  
> **批次目录**：`benchmarks/results/raw/v2.1/e1_v21_retest_20261214/`  
> **对照基线**：`benchmarks/results/raw/v2.0/main01/`（保留不动，仅只读对照）  
> **代码版本**：Git HEAD `0add76d9424936c7` + 本地 v2.1 工作树修改（diff SHA-256 见 `v21_provenance.json`）  
> **配置与模型**：`benchmarks/configs/v2.1-e1-retest.json`，`glm-4.5-air`，`diagnostic-v3`，`temperature=0.0`，Plan D 动态预留（`request_reserve_cap=24000`），与 v2.0 保持一致  
> **复现脚本**：`benchmarks/run_e1_v21_retest.py`、`benchmarks/analyze_v21_campaign.py`

---

## 1. 总体结果对比（v2.0 vs v2.1，15 真实仓库 × 3 组 = 45 格）

| 组别 | 版本 | 严格交付 (`Strict Delivered`) | 可运行 (`Runnable: READY/PARTIAL`) | 初始构建成功 (`init=SUCCESS`) | 基础设施异常 (`INFRA_ERROR`) | 总 Token | 模型调用 | 重建次数 | 均值耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `static` | v2.0 | 0 / 15 (0.0%) | 1 / 15 (6.7%) | 1 / 15 | 1 | 0 | 0 | 0  | 67.70s |
| `static` | **v2.1** | **0 / 15 (0.0%)** | **2 / 15 (13.3%)** | **2 / 15** | **0** | 0 | 0 | 0  | 101.92s |
| `rule` | v2.0 | 0 / 15 (0.0%) | 1 / 15 (6.7%) | 1 / 15 | 1 | 0 | 0 | 4  | 19.49s |
| `rule` | **v2.1** | **0 / 15 (0.0%)** | **2 / 15 (13.3%)** | **2 / 15** | **0** | 0 | 0 | 5  | 50.00s |
| `hybrid` | v2.0 | 0 / 15 (0.0%) | 1 / 15 (6.7%) | 1 / 15 | 1 | 561,560 | 76 | 5  | 39.04s |
| `hybrid` | **v2.1** | **0 / 15 (0.0%)** | **2 / 15 (13.3%)** | **2 / 15** | **0** | **644,981** | **85** | **7**  | 76.08s |

均时按每格 `timestamp − started_at` 计算。共享初建只在首次执行时计时，组间均时受执行顺序影响。[逐格配对表](../../benchmarks/results/processed/v2.1/e1_v20_vs_v21_paired.csv)按冻结清单核对仓库与完整提交。45 格中 11 格调用模型。

### 核心结论（如实汇报，不粉饰负结果）

1. **Strict Delivery Rate 仍为 `0/15 (0.0%)`**：v2.1 的 5 类通用工程修复使本队列未再记录基础设施错误，E-02 仍因固定上下文超限而无法调用模型，但未改变真实野外重型仓库上“全部上游测试在断网容器中 100% 全绿”的严格交付率。
2. **Runnable 翻倍（`1/15 → 2/15`，`6.7% → 13.3%`）且 `INFRA_ERROR` 归零（`1/15 → 0/15`）**：
   - **新增可运行（1 仓）**：`E-03` (`suadelabs/fire`) 从 v2.0 初始构建失败（`imports` 阶段因 `__init__` 非法导入报错，且 `hybrid` 消耗 `32,048` Token 仍未恢复）变为 v2.1 **三组全部初始构建成功**（`0` Token），在断网验证容器中执行全部 15 个测试（`13/15 passed`，2 个为上游 schema 示例断言失败），达到 `PARTIAL / DELIVERED_UNVERIFIED`。
   - **保持可运行（1 仓）**：`E-04` (`diaoul/subliminal`) 稳定保持 `init=SUCCESS / PARTIAL`（`346/374 passed`，17 skipped，2 failures + 9 errors 为离线视频/外部元数据测试）。
   - **发生退化（0 仓）**：15 × 3 = 45 格中 **0 例从可运行退化为不可运行**。
3. **Token 与调用变化（`561,560 → 644,981`，`+14.9%`）**：增量主要来源于 v2.0 中被前置系统缺陷直接阻断（`0` Token）的 `H-03`（v2.0 上下文溢出提前中止 → v2.1 正常进入模型诊断，消费 `65,258` Token）与 `H-05`（v2.0 `INFRA_UNKNOWN` 崩溃 → v2.1 正常进入模型诊断，消费 `59,843` Token），同时 `E-03` 因初始构建成功节省了 `32,048` Token。

---

## 2. 完整 15 仓库 × 3 组结果矩阵与 v2.0 配对对比

| ID | 仓库 (`commit`) | `static` (v2.0 → v2.1) | `rule` (v2.0 → v2.1) | `hybrid` 终态 (v2.0 → v2.1) | `hybrid` Token (v2.0 → v2.1) | 变化分类 |
|---|---|---|---|---|---:|---|
| `E-01` | `sbi-dev/sbi` (`6f616622cd`) | `commit` → `pytest_collect` | `UNKNOWN_OUTCOME` → `REPEATED_FAILURE` | `UNKNOWN_OUTCOME` → `REPEATED_FAILURE` | 0 → 0 | 消除 commit 超时（持续失败） |
| `E-02` | `dribdat/dribdat` (`156593238c`) | `runtime` → `runtime` | `REBUILD_BUDGET` → `REBUILD_BUDGET` | `MODEL_BUDGET` → `MODEL_BUDGET` | 0 → 0 | 持续失败 |
| `E-03` | `suadelabs/fire` (`840dc18e38`) | `imports` → **`BUILD_SUCCESS (PARTIAL)`** | `UNRECOVERABLE` → **`BUILD_SUCCESS (PARTIAL)`** | `MODEL_BUDGET` → **`BUILD_SUCCESS (PARTIAL)`** | 32,048 → **0** | **新增 Runnable (`+1`)** |
| `E-04` | `diaoul/subliminal` (`67f17cc2e4`) | `BUILD_SUCCESS` → `BUILD_SUCCESS` (`PARTIAL`) | `BUILD_SUCCESS` → `BUILD_SUCCESS` (`PARTIAL`) | `BUILD_SUCCESS` → `BUILD_SUCCESS` (`PARTIAL`) | 0 → 0 | 保持 Runnable |
| `E-05` | `appgate/sdp-operator` (`b9d2e1c156`) | `runtime` → `runtime` | `UNRECOVERABLE` → `UNRECOVERABLE` | `REBUILD_BUDGET` → `MODEL_BUDGET` | 69,648 → 100,324 | 持续失败 |
| `M-01` | `fossasia/eventyay-talk` (`c3d82bdc68`) | `pytest_collect` → `pytest_collect` | `UNRECOVERABLE` → `UNRECOVERABLE` | `MODEL_BUDGET` → `REPEATED_FAILURE` | 67,911 → 36,682 | 持续失败（早停省 Token） |
| `M-02` | `huggingface/accelerate` (`1f7a79b428`) | `pytest_collect` → `pytest_collect` | `UNRECOVERABLE` → `UNRECOVERABLE` | `POLICY_DENIED` → `POLICY_DENIED` | 62,659 → 43,640 | 持续失败 |
| `M-03` | `bluesky/bluesky` (`e2faddddc2`) | `project` → `project` | `UNRECOVERABLE` → `UNRECOVERABLE` | `POLICY_DENIED` → `POLICY_DENIED` | 51,855 → 43,509 | 持续失败 |
| `M-04` | `dynatrace-oss/dynatrace-gcp-monitor` (`f44dcf6c67`) | `runtime` → `runtime` | `UNRECOVERABLE` → `UNRECOVERABLE` | `UNSUPPORTED_ACTION` → `DIAGNOSTIC_FAILED` | 63,145 → 51,407 | 持续失败 |
| `M-05` | `ucl/tlomodel` (`3348552fd9`) | `runtime` → `runtime` | `UNRECOVERABLE` → `UNRECOVERABLE` | `MODEL_BUDGET` → `MODEL_BUDGET` | 96,201 → 100,356 | 持续失败 |
| `H-01` | `numba/llvmlite` (`5c181ff3af`) | `project` → `project` | `UNRECOVERABLE` → `UNRECOVERABLE` | `DIAGNOSTIC_FAILED` → `REPEATED_FAILURE` | 40,627 → 39,356 | 持续失败（需 LLVM C++ 构建链） |
| `H-02` | `karlicoss/hpi` (`35dd5d82a0`) | `project` → `project` | `UNRECOVERABLE` → `UNRECOVERABLE` | `POLICY_DENIED` → `POLICY_DENIED` | 38,163 → 30,818 | 持续失败 |
| `H-03` | `plasmapy/plasmapy` (`b0cecc85d7`) | `project` → `project` | `UNRECOVERABLE` → `UNRECOVERABLE` | `MODEL_BUDGET` (0 tok) → `POLICY_DENIED` | 0 → 65,258 | 消除上下文溢出（策略拦截） |
| `H-04` | `mne-tools/mne-lsl` (`03d5988ea6`) | `imports` → `imports` | `REBUILD_BUDGET` → `REBUILD_BUDGET` | `POLICY_DENIED` → `MODEL_BUDGET` | 39,303 → 73,788 | 持续失败（需 liblsl 原生库） |
| `H-05` | `datamol-io/graphium` (`3efa7f106e`) | `INFRA_UNKNOWN` → `runtime` | `INFRA_UNKNOWN` → `UNRECOVERABLE` | `INFRA_UNKNOWN` → `POLICY_DENIED` | 0 → 59,843 | 消除基础设施故障（策略拦截） |

---

## 3. v2.1 五类工程修复的实证对应关系

| v2.1 工程修复 | 对应目标样本 | 复测实证结果 |
|---|---|---|
| **Fix 1：大依赖列表上下文压缩与分页读取** | `H-03`, `E-02` | **部分生效**：`H-03` 不再因固定 Prompt 超出 16K 窗口而被零 Token 拒发，正常执行了完整模型诊断（`65,258` Token）并被安全策略明确终止（`POLICY_DENIED`）；`E-02` 仍因超大依赖集与受限预算停在 `MODEL_BUDGET`。 |
| **Fix 2：requirements 发现与可选/硬件依赖过滤** | `H-05` | **有效**：`H-05` 不再因无条件纳入硬件专用 `requirements_ipu.txt` 触发 `INFRA_UNKNOWN`，稳定运行至 `runtime` / `POLICY_DENIED`。 |
| **Fix 3：非法顶层导入目标（`__init__`）统一校验** | `E-03` | **直接生效（新增 Runnable）**：`E-03` (`suadelabs/fire`) 三组全部实现 `init=SUCCESS`，零付费达到 `PARTIAL`（`13/15` 测试通过）。 |
| **Fix 4：只读容器 `pytest-cov` `.coverage` 路径冲突** | 通用验证层 | 未在本次 E1 中观察到 `.coverage` 只读写入冲突，验证流程稳定完成。 |
| **Fix 5：Docker `commit` 独立超时与未知结果处理** | `E-01` | **有效**：`E-01` (`sbi-dev/sbi`) 消除 v2.0 的 `commit` / `UNKNOWN_OUTCOME` 异常，稳定推进至 `pytest_collect` 与 `REPEATED_FAILURE` 早停。 |

---

## 4. 持续失败归因与系统边界分析

v2.1 消除工程基础设施缺陷后，剩余 13 个未达到 Runnable 的真实仓库暴露出 **RepoReady 当前架构的真实能力边界**（主要受安全白名单与单容器无外部服务约束，而非代码 Bug）：

1. **安全策略拦截（`POLICY_DENIED`，5 仓：`M-02`, `M-03`, `H-02`, `H-03`, `H-05`）**：模型提出升级/改写核心依赖约束、安装非白名单系统库或修改构建配置，但被 RepoReady 的确定性安全策略（禁止绕过保护约束与非白名单系统包）拦截。
2. **重型原生/科学计算/系统级依赖（`H-01` LLVM、`H-04` liblsl、`E-01` PyTorch/SBI、`M-05`、`E-05`）**：单次 300s–600s 构建窗口与受限系统包白名单难以在无预置基础镜像下完整构建重型原生扩展或 Kubernetes/云原生测试环境。
3. **测试套件非自包含（`E-03` 2 例上游示例失败、`E-04` 离线测试依赖外部资源）**：严格交付标准要求 `IndependentVerifier` 在断网容器中 0 失败，使得上游存在外网依赖或历史脆弱测试的仓库只能停留在 `PARTIAL`。

---

## 5. 局限性

1. **同队列回归性质**：本轮复用 v2.0 冻结的 15 个真实仓库以精确验证 v2.1 修复收益，不能解释为未见仓库的泛化成功率。
2. **未在 E1 上调整安全策略**：为遵守红线与公平性，未放宽 `POLICY_DENIED` 策略白名单或扩大重建/模型调用上限。
