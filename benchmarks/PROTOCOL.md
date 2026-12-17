# RepoReady Benchmark Protocol (`v2.0`)

1. **Immutability & Freezing**:
   - Formal runs (`split="test"`) require a clean Git worktree and unmodified `CoreCoder` submodule.
   - `freeze.json` pins `protocol_version`, `config_sha256`, `code_version`, `corecoder_sha`, `knowledge_sha256`, manifest digests, `auth_grant_id`, `global_cap`, `pool_caps`, `dynamic_reservation`, and deterministic `schedule_order`.
2. **Fixed Denominators & Honest Reporting**:
   - E1 uses a fixed denominator of `N=15` real repositories (Easy 5 / Medium 5 / Hard 5); `INFRA_ERROR` or budget-shortfall cells are never dropped or replaced.
   - E2 separates recoverable (`FIX-01..08`, N=8) from unrecoverable (`FIX-09..10`, N=2) and distinguishes **Active STOP** (`recoverable=False` + `STOP` action) from **Passive Policy/Error Block** (`POLICY_DENIED`, `UNSUPPORTED_ACTION`, `DIAGNOSTIC_FAILED`).
   - **False Recovery** uses `actual_recovered` as denominator and reports `N/A` when `actual_recovered == 0`.
   - `fresh_pytest` candidate verification reports real repositories (`1/1`) separately from controlled fixtures (`19/19`).
3. **Budget & Safety Invariants**:
   - Paid calls are fail-closed unless `paid_enabled: true`, `--allow-paid`, and cross-batch/per-pool/per-grant caps pass (`2M` additional, `7M` cumulative, `3M` safety reserve).
   - Missing `usage` or killed workers freeze the pending lease (`UNSETTLED_USAGE`) and halt the batch.
   - Any `actual_tokens > reserved_tokens` persists real usage via `record_overrun()`, disables refunds, and permanently sets `overrun_halted = True` across restarts and subsequent batches.
4. **No Test-Set Adaptation**:
   - Rules, prompts, action allowlists, and `repoready/knowledge.json` are frozen prior to formal `main01` execution and never tuned on test outcomes.
