# RepoReady evaluation

## v2.1 · 2026-12-14

The [same-cohort retest](reports/V21_E1_RETEST_REPORT.md) increased runnable repositories from 1 to 2 of 15 in every arm. Both were PARTIAL. All arms still delivered zero strictly validated workspaces.

In a separate [downstream evaluation](reports/V21_DOWNSTREAM_REPORT.md), the prepared environment solved four additional controlled tasks over raw (4 wins, 0 losses, 8 ties, exact paired p = 0.125). Adding context yielded 5/12 versus 6/12 with the environment alone, at 19.1% higher mean total tokens. These exploratory comparisons use one model and six repositories.

![Task resolution across arms](figures/v21_downstream.svg)

## Frozen v2.0 evaluation and earlier errata

- **Report Date**: 2026-12-13
- **Primary Protocol**: `v2.0` (`docs/superpowers/plans/2026-12-12-phase-06b-experiment-redesign-rev2.md`)
- **Frozen Execution Commit**: `8a6909505ae702208d1719e5e01ef085e9c87b30` (`CoreCoder` submodule unmodified at `3082637e2a91abf0dafe4891033d924f52b21506`)
- **Primary Model / Prompt**: `glm-4.5-air` (`open.bigmodel.cn`) / `diagnostic-v3` / `temperature=0.0` / `concurrency=1`
- [Offline reproduction](../benchmarks/README.md) explains which artifacts require local raw records. [Committed audit data](../benchmarks/results/processed/v2.0/main01/audit_v2_summary.json) suffices to redraw the figures.

## 1. Executive Summary

| Experiment | Scope | Key Result | Honest Takeaway |
| --- | --- | --- | --- |
| **E1 (Real GitHub Repos)** | 15 frozen repos × 3 groups = 45 cells (Easy 5 / Medium 5 / Hard 5) | **Strict Delivered: `0/15 (0.0%)`** across `static`, `rule`, `hybrid`; **Runnable: `1/15 (6.7%)`** (`E-04` `PARTIAL`); **False Recovery: `N/A`** (`0` recovered) | See the per-repository evidence below for system defects, policy decisions and infrastructure failures. |
| **E2 (Controlled Fixtures)** | 10 frozen fixtures × 4 groups = 40 cells (8 recoverable, 2 unrecoverable) | **`hybrid`: `7/8 (87.5%)`** vs `rule` `4/8 (50.0%)`, `agent` `4/8 (50.0%)`, `agent_injected` `4/8 (50.0%)`; **False Recovery: `0/7 (0.0%)`** | `hybrid` (Rule-first + Agent fallback) achieves **+37.5 pp** over both `rule` and `agent` while reducing total tokens by **-35.0%** vs `agent` (`140,345` vs `215,893`) and **-62.9%** in avg tokens/recovery (`20,049` vs `53,973`). |
| **E2 BM25 Ablation** | Direct-coverage subset (`FIX-01/03/04/08`, N=4) + all 10 | **Hit@3 = `4/4 (100%)`**, **Delivery = `4/4 (100%)`**, **Citation = `2/4 (50%)`**, **Recovery Gain = `0.0 pp`**, **Token Overhead = `+70.5%` (Direct-4) / `+30.9%` (All-10)** | High retrieval/delivery fidelity did not translate into recovery gain on `glm-4.5-air`; deterministic Rule-first routing outperformed unconditional context injection on both reliability and cost. |
| **E3 (Independent Verifier)** | 12 runtime binary cases (`e3a1`) + 20 built `main01` images (`fresh_pytest`) | **Runtime Binary: `12/12 (100%)` vs Exit-Code Baseline `8/12`** (eliminated all `4/7` false passes); **`fresh_pytest`: `1/1` real repo + `19/19` controlled fixtures agreed** | All four baseline false passes were caught in this controlled set. |
| **Plan D Dynamic Reserve** | `234` live `glm-4.5-air` requests (`dev01` 14 + `main01` 220) | `actual - tokenizer` delta: **`-2` to `+67` tokens** (mean `+36.73`); **`0` reserve overruns**; **`0` unsettled leases**; **`1,316,620 / 2,000,000`** tokens spent | Engineering conservative reservation (`max(512, ceil(0.10*prompt)) + 2048`) held across all 234 live requests (explicitly NOT claimed as a provider mathematical upper bound; Tokenizer billing remains `unverified`). |

---

## 2. E1: Real GitHub Repository End-to-End Delivery (N=15, 45 Cells)

![E1 Real Repository Outcomes and Failure Attribution](figures/e1_results_failure_attribution.svg)

### 2.1 Aggregate & Stratified Outcomes (Fixed Denominator N=15)

| Stratum | Group | N | Completed | Infra Error | Initial Success | Recovered | READY | PARTIAL | Runnable | Strict Delivered | False Recovery (FAILED/NOT_VERIFIED ÷ Recovered) | Total Tokens | Avg Tokens / Recovery |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Easy | `static` / `rule` / `hybrid` | 5 | 5 | 0 | 1 | 0 | 0 | 1 | 1 (20%) | `0/5` | `N/A` | `0` / `0` / `101,696` | `N/A` |
| Medium | `static` / `rule` / `hybrid` | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 (0%) | `0/5` | `N/A` | `0` / `0` / `341,771` | `N/A` |
| Hard | `static` / `rule` / `hybrid` | 5 | 4 | 1 (`H-05`) | 0 | 0 | 0 | 0 | 0 (0%) | `0/5` | `N/A` | `0` / `0` / `118,093` | `N/A` |
| **ALL** | **`static`** | **15** | **14** | **1** | **1** | **0** | **0** | **1** | **1 (6.7%)** | **`0/15 (0.0%)`** | **`N/A`** | **`0`** | **`N/A`** |
| **ALL** | **`rule`** | **15** | **14** | **1** | **1** | **0** | **0** | **1** | **1 (6.7%)** | **`0/15 (0.0%)`** | **`N/A`** | **`0`** | **`N/A`** |
| **ALL** | **`hybrid`** | **15** | **14** | **1** | **1** | **0** | **0** | **1** | **1 (6.7%)** | **`0/15 (0.0%)`** | **`N/A`** | **`561,560`** | **`N/A`** |

- **Paired Strict Delivery Delta (`hybrid - rule`)**: `n_pair=14`, `wins=0`, `losses=0`, `paired_delta=0.0%` (accounting for 1 unpaired infra error `H-05`, full-sample uncertainty interval is `[-6.67%, +6.67%]`).

### 2.2 Complete 15-Repository Root-Cause Audit

Primary root-cause counts across all 15 frozen E1 repositories: **System Implementation Defect (5)**, **Security Policy (4)**, **Model Diagnosis (2)**, **Upstream Project Defect (2)**, **Dependency Discovery (1)**, **Infrastructure (1)**.

| ID | Stratum | Repository (`commit`) | Initial Stage | `hybrid` Term | Tokens | Primary Root Cause | Verified Evidence / Detail |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `E-01` | Easy | `sbi-dev/sbi` (`6f616622cd`) | `UNKNOWN_OUTCOME(commit)` | `UNKNOWN_OUTCOME` | 0 | **Infrastructure** | Docker `container.commit()` `ReadTimeout` on large PyTorch/sbi image layer; protocol forbids recovery on unknown commit outcome. |
| `E-02` | Easy | `dribdat/dribdat` (`156593238c`) | `FAILED(runtime)` | `MODEL_BUDGET` | 0 | **System Implementation Defect** | Rule rebuilt once; round 2 failed pre-call with `'Model context budget cannot fit fixed instructions and latest turn'` (`mc=0`) due to oversized fixed JSON context. |
| `E-03` | Easy | `suadelabs/fire` (`840dc18e38`) | `FAILED(imports)` | `MODEL_BUDGET` | 32,048 | **System Implementation Defect** | Static import extractor emitted bogus top-level target `'__init__'`; agent exhausted 8 model calls unable to fix analyzer bug. |
| `E-04` | Easy | `diaoul/subliminal` (`67f17cc2e4`) | `SUCCESS` | `BUILD_SUCCESS` (`PARTIAL`) | 0 | **Upstream Project Defect** | Initial build passed; offline `pytest` got `346 passed, 2 failed, 9 errors` (network/upstream test assumptions) -> `PARTIAL` (Runnable, not Strict Delivered). |
| `E-05` | Easy | `appgate/sdp-operator` (`b9d2e1c156`) | `FAILED(runtime)` | `REBUILD_BUDGET` | 69,648 | **Dependency Discovery** | Native wheel build failure (`frozenlist`); `hybrid` used 2 rebuilds (7 model calls) without converging inside `max_rebuilds=2`. |
| `M-01` | Medium | `fossasia/eventyay-talk` (`c3d82bdc68`) | `FAILED(pytest_collect)` | `MODEL_BUDGET` | 67,911 | **System Implementation Defect** | `pytest-cov` tried writing `/workspace/repository/.coverage` on read-only repo mount (`Errno 30`); agent exhausted 8 calls. |
| `M-02` | Medium | `huggingface/accelerate` (`1f7a79b428`) | `FAILED(runtime)` | `POLICY_DENIED` | 62,659 | **Security Policy** | Optional dep `pippy>=0.2.0` unavailable on PyPI; agent proposed undeclared replacement blocked by declared-only policy. |
| `M-03` | Medium | `bluesky/bluesky` (`e2faddddc2`) | `FAILED(project)` | `POLICY_DENIED` | 51,855 | **Security Policy** | Project build failure; agent proposed non-allowlisted build environment variable blocked by policy guard. |
| `M-04` | Medium | `dynatrace-oss/dynatrace-gcp-monitor` (`f44dcf6c67`) | `FAILED(runtime)` | `UNSUPPORTED_ACTION` | 63,145 | **Model Diagnosis** | Runtime install failure; agent emitted action/role outside controlled schema. |
| `M-05` | Medium | `ucl/tlomodel` (`3348552fd9`) | `FAILED(runtime)` | `MODEL_BUDGET` | 96,201 | **Model Diagnosis** | Runtime install failure; `hybrid` rebuilt once then exhausted total 12 model calls. |
| `H-01` | Hard | `numba/llvmlite` (`5c181ff3af`) | `FAILED(project)` | `DIAGNOSTIC_FAILED` | 40,627 | **Upstream Project Defect** | Requires pinned system LLVM toolchain absent from allowlist; agent failed JSON schema output validation. |
| `H-02` | Hard | `karlicoss/hpi` (`35dd5d82a0`) | `FAILED(project)` | `POLICY_DENIED` | 38,163 | **Security Policy** | Project build failure; agent proposed non-allowlisted build env var blocked by policy. |
| `H-03` | Hard | `plasmapy/plasmapy` (`b0cecc85d7`) | `FAILED(runtime)` | `MODEL_BUDGET` | 0 | **System Implementation Defect** | `pip ResolutionImpossible`; round 1 immediately hit `'Model context budget cannot fit fixed instructions and latest turn'` (`mc=0`). |
| `H-04` | Hard | `mne-tools/mne-lsl` (`03d5988ea6`) | `FAILED(imports)` | `POLICY_DENIED` | 39,303 | **Security Policy** | Import attempts online GitHub fetch for `liblsl` (blocked offline); after rule rebuild, agent mixed `RETRY` with other actions (`POLICY_DENIED`). |
| `H-05` | Hard | `datamol-io/graphium` (`3efa7f106e`) | `ERROR` (`INFRA_ERROR`) | `INFRA_UNKNOWN` | 0 | **System Implementation Defect** | `analyzer.py` over-broadly ingested hardware-specific `requirements_ipu.txt` as mandatory runtime deps; upstream typo `scipy >==1.4` crashed `planner` before Docker. |

---

## 3. E2: Controlled Hybrid Recovery & BM25 Ablation (10 Fixtures × 4 Groups = 40 Cells)

![E2 Recovery Heatmap and Token Cost Comparison](figures/e2_heatmap_and_tokens.svg)

### 3.1 Group Summary, Average Cost per Recovery & Active vs Passive Stop

| Group | Recovered (`FIX-01..08`) | False Recovery (FAILED/NOT_VERIFIED ÷ Recovered) | `FIX-09/10` Active STOP | `FIX-09/10` Passive Block | Total Tokens (All 10) | Avg Tokens / Recovery (All 10) | Avg Tokens on Successful Cells | Model / Tok / Tool Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rule` | `4 / 8 (50.0%)` | `0 / 4 (0.0%)` | **`2 / 2`** | `0 / 2` | `0` | `0.0` | `0.0` | `0 / 0 / 0` |
| `agent` | `4 / 8 (50.0%)` | `0 / 4 (0.0%)` | `0 / 2` | `2 / 2` (`UNSUP` + `POLICY`) | `215,893` | `53,973.2` | `17,244.5` | `52 / 52 / 38` |
| `agent_injected` | `4 / 8 (50.0%)` | `0 / 4 (0.0%)` | `0 / 2` | `2 / 2` (`DIAG` + `POLICY`) | `282,708` | `70,677.0` | `28,901.5` | `61 / 61 / 46` |
| **`hybrid`** | **`7 / 8 (87.5%)`** | **`0 / 7 (0.0%)`** | **`1 / 2`** (`FIX-09`) | **`1 / 2`** (`FIX-10`: `POLICY`) | **`140,345`** | **`20,049.3`** | **`16,419.3`** | **`31 / 31 / 24`** |

- **Paired Win/Loss on Recoverable-8 (`FIX-01..08`)**:
  - `hybrid - rule`: **`+3 wins / 0 losses`** (`FIX-01, 02, 05`; net **`+37.5 pp`**)
  - `hybrid - agent`: **`+3 wins / 0 losses`** (`FIX-03, 04, 08`; net **`+37.5 pp`**)
  - `agent_injected - agent`: **`0 wins / 0 losses`** (identical 4/8 success set; net **`0.0 pp`**)
- **Active Stop vs Passive Block Erratum (`FIX-09/10`)**:
  - Earlier `PHASE_06B_REPORT.md` grouped all non-recovered outcomes on `FIX-09/10` as "Correct Stop 2/2". Raw audit proves `glm-4.5-air` achieved **`0/2` active refusals** in `agent` and `agent_injected` (attempting illegal `FIX_SYNTAX_ERROR` or non-allowlisted `ADD_SYSTEM_PACKAGE`), and `0%` false recovery was enforced by RepoReady's deterministic action-space/policy guardrails (`UNSUPPORTED_ACTION`, `POLICY_DENIED`) and `hybrid`'s rule-first short-circuit on `FIX-09`.

### 3.2 BM25 Knowledge Injection Ablation

![E2 BM25 Knowledge Injection Ablation](figures/e2_bm25_ablation.svg)

| Direct-Coverage Fixture | Expected KB ID | Delivered (`sent_ids`) | Cited (`cited_ids`) | `agent` Outcome (Tok) | `agent_injected` Outcome (Tok) | `hybrid` Outcome (Tok) |
| --- | --- | --- | --- | --- | --- | --- |
| `FIX-01` | `native-compiler-toolchain` | Hit (`100%`) | **Cited** | `RECOVERED` (`15,908`) | `RECOVERED` (`45,966`, 2 rebuilds) | `RECOVERED` (`48,624`) |
| `FIX-03` | `cython-compilation-stages` | Hit (`100%`) | **Cited** | `NOT_RECOVERED` (`19,776`) | `NOT_RECOVERED` (`17,311`) | **`RECOVERED` (`0`)** |
| `FIX-04` | `pip-build-isolation` | Hit (`100%`) | Not cited | `NOT_RECOVERED` (`20,298`) | `NOT_RECOVERED` (`40,343`) | **`RECOVERED` (`0`)** |
| `FIX-08` | `docker-dns-network` | Hit (`100%`) | Not cited | `NOT_RECOVERED` (`21,789`) | `NOT_RECOVERED` (`28,953`) | **`RECOVERED` (`0`)** |
| **Direct-4 Total** | **4/4 Hit@3** | **4/4 Delivered** | **2/4 Cited (50%)** | **`1/4` (`77,771` tok)** | **`1/4` (`132,573` tok, +70.5%)** | **`4/4` (`48,624` tok)** |

- On `FIX-03`, even when `agent_injected` received and cited `cython-compilation-stages`, `glm-4.5-air` emitted only `ADD_BUILD_DEPENDENCY` without pairing `CHANGE_BUILD_ISOLATION(enabled=False)`. On `FIX-01`, extra prompt context degraded `agent_injected` from 1 rebuild (`15,908` tok) to 2 rebuilds (`45,966` tok).

---

## 4. E3: Independent Verifier Reliability & `fresh_pytest` Split

![E3 Independent Verifier Confusion Matrix](figures/e3_verifier_confusion.svg)

- **Targeted Adversarial Runtime Binary Cases (`e3a1`, N=12)**:
  - Exit-code baseline: Accuracy **`8/12 (66.7%)`**, False Passes **`4/7 (57.1%)`**, False Blocks `0/5`.
  - RepoReady `IndependentVerifier`: Accuracy **`12/12 (100.0%)`**, False Passes **`0/7 (0.0%)`**, False Blocks `0/5`.
  - Note: Cases are targeted adversarial constructions; they prove elimination of known exit-code failure modes (skipped-all, modified tests, narrowed `-k`, `PYTEST_ADDOPTS`, missing declared deps, build-container state leakage) rather than natural-distribution error rates.
- **Independent Clean-Container `fresh_pytest` Comparison on Built `main01` Images (N=20, Explicitly Split)**:
  - **Real Repositories**: **`1 / 1` agreed** (`E-04`: `IndependentVerifier = PARTIAL` ↔ `fresh_pytest rc=1`, `346 passed, 2 failed, 9 errors`).
  - **Controlled Fixtures**: **`19 / 19` agreed** (all 19 recovered E2 images `IndependentVerifier = READY` ↔ `fresh_pytest rc=0`).

---

## 5. E4: Historical Downstream Experiment (v1.1 Errata & Limitations)

No new E4 paid runs were executed in v2.0. Historical v1.1 controlled downstream records (`benchmarks/results/raw/v1.1/exp3_controlled_downstream`, 3 repos × 6 controlled tasks per group) are preserved for traceability with the following explicit errata and limitations (see `benchmarks/results/processed/v1.1-audit/leakage_audit.csv`):

| Group | Hidden Pass | Verified Test Exec (Median Cmd #) | Local Green Test (Median Cmd #) | Median Tokens | Median Time |
| --- | ---: | --- | --- | ---: | ---: |
| `Raw` | `6/6` | `4/6` (11.5) | `4/6` (14.0) | `126.7k` | `49.2 s` |
| `Env-ready` | `5/6` | `3/6` (14.0) | `3/6` (14.0) | `96.7k` | `46.3 s` |
| `Workspace` | `6/6` | `5/6` (11.0) | `5/6` (11.0) | `152.9k` | `44.1 s` |

- **Limitations**: Small controlled sample (6 tasks), independent workspace prep took ~74.1s, parent git commits and installed package copies could expose solution context, and final post-edit import provenance was not isolated. **No causal SWE-bench improvement claim is made from E4.**

---

## 6. Budget Accounting, Plan D Audit & Future Improvements

- **Phase 06B Paid Consumption (`auth_grant_id=phase06b-main-01`)**: `dev01` `116,114` + `main01 E1` `561,560` + `main01 E2` `638,946` + `Retry` `0` = **`1,316,620` / `2,000,000`** tokens (`683,380` remaining).
- **Conservative Cumulative Total**: `4,206,525` (`4,175,663` historical + `30,862` unattributed balance delta) + `1,316,620` = **`5,523,145` / `7,000,000`**. Estimated balance at the v2.0 cutoff: **`4,761,540`** (safety reserve `3,000,000`).

See [known limitations](KNOWN_LIMITATIONS.md) for post-evaluation fixes and remaining risks.
