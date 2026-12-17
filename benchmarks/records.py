"""Shared pure helpers for RepoReady-Bench v1.1 run identity, attempt selection, and budget accounting."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

TRANSIENT_ERROR_CLASSES = frozenset(
    {
        "TRANSIENT_NETWORK",
        "TRANSIENT_GIT_FETCH",
        "TRANSIENT_DOCKER",
        "TRANSIENT_API",
    }
)


def load_config(path: Path) -> tuple[dict, str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw, config_digest(raw)


def config_digest(cfg: dict) -> str:
    return full_digest(cfg)[:16]


def full_digest(cfg: dict) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_identity(record: dict) -> tuple:
    """Unique benchmark execution identity (excluding attempt number)."""
    return (
        record.get("protocol_version"),
        record.get("config_digest"),
        record.get("code_version"),
        record.get("data_version"),
        record.get("experiment"),
        record.get("sample_id"),
        record.get("group"),
        record.get("model"),
        record.get("prompt_version"),
        int(record.get("repeat", 1)),
        *(
            tuple(record.get(k) for k in ("manifest_digest", "split", "commit_sha", "config_sha256"))
            if record.get("protocol_version") == "v2.0"
            else ()
        ),
    )


def allocate_attempt_dir(base_dir: Path) -> tuple[Path, int]:
    """Allocate the next non-existing append-only attempt directory a1, a2, ..."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while True:
        candidate = base_dir / f"a{attempt}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate, attempt
        attempt += 1


def select_attempts(
    records: list[dict],
    *,
    protocol_version: str | None = None,
    config_digest_filter: str | None = None,
    max_infra_retries: int = 1,
) -> list[dict]:
    """Select exactly one canonical record per run_identity.

    Rules:
    - Filter by protocol_version / config_digest when specified.
    - Exclude non-main-table statuses (HISTORICAL_SMOKE_FAILED, INTERRUPTED) if a valid attempt exists.
    - First COMPLETED attempt is always kept (never replaced by a later attempt).
    - Up to `max_infra_retries` retries after transient INFRA_ERROR are considered;
      if attempts 1..(1+max_infra_retries) are all INFRA_ERROR, keep the last allowed INFRA_ERROR
      so the sample remains in the denominator with N=1.
    """
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        if protocol_version is not None and rec.get("protocol_version") != protocol_version:
            continue
        if config_digest_filter is not None and rec.get("config_digest") != config_digest_filter:
            continue
        if rec.get("status") in {"HISTORICAL_SMOKE_FAILED"}:
            continue
        grouped[run_identity(rec)].append(rec)

    selected: list[dict] = []
    max_attempts = 1 + max(0, int(max_infra_retries))
    for _key, items in grouped.items():
        ordered = sorted(items, key=lambda r: (int(r.get("attempt", 1)), str(r.get("timestamp", ""))))
        chosen = None
        for rec in ordered[:max_attempts]:
            status = rec.get("status")
            if status == "COMPLETED":
                chosen = rec
                break
            if status == "BENCHMARK_ERROR":
                chosen = rec
                break
            chosen = rec
        if chosen is not None:
            selected.append(chosen)
    return selected


def summarize_budget(
    records: list[dict],
    *,
    max_paid_tokens: int = 7_000_000,
    paid_models: set[str] | None = None,
    extra_historical_tokens: int = 0,
    acknowledged_unknown_run_dirs: set[str] | None = None,
) -> dict:
    """Aggregate all known and unknown token usage across all paid runs (including INTERRUPTED/ERROR)."""
    known_prompt = 0
    known_comp = 0
    unknown_runs = 0
    paid_run_count = 0
    ack_dirs = acknowledged_unknown_run_dirs or set()

    for rec in records:
        model = rec.get("model")
        if not model:
            continue
        if paid_models is not None and model not in paid_models:
            continue
        if rec.get("api_host") in {"127.0.0.1", "localhost"}:
            continue
        paid_run_count += 1
        pt = rec.get("prompt_tokens")
        ct = rec.get("completion_tokens")
        # Only count as unknown if the model was actually invoked (or status implies usage may exist)
        if pt is None or ct is None:
            if (
                rec.get("initial_build_status") in {"SUCCESS", "ERROR"}
                and int(rec.get("model_calls", 0)) == 0
            ):
                continue
            if rec.get("run_dir") in ack_dirs:
                continue
            unknown_runs += 1
        else:
            known_prompt += int(pt)
            known_comp += int(ct)

    known_total = known_prompt + known_comp + int(extra_historical_tokens)
    remaining = max(0, int(max_paid_tokens) - known_total)
    return {
        "paid_run_count": paid_run_count,
        "known_prompt_tokens": known_prompt,
        "known_completion_tokens": known_comp,
        "extra_historical_tokens": int(extra_historical_tokens),
        "known_total_tokens": known_total,
        "unknown_usage_runs": unknown_runs,
        "max_paid_tokens": int(max_paid_tokens),
        "remaining_paid_tokens": remaining,
    }


def can_afford_batch(estimated_tokens: int, budget_summary: dict) -> tuple[bool, str]:
    """Gate before launching any paid LLM batch."""
    if budget_summary.get("unknown_usage_runs", 0) > 0:
        return (
            False,
            f"Paused: {budget_summary['unknown_usage_runs']} paid run(s) have unknown token usage",
        )
    remaining = int(budget_summary.get("remaining_paid_tokens", 0))
    if estimated_tokens > remaining:
        return (
            False,
            f"Budget exceeded: estimated {estimated_tokens} > remaining {remaining} paid tokens",
        )
    return True, "OK"


def classify_error_class(error_text: str) -> tuple[str, str]:
    """Return (status, error_class) distinguishing transient infra vs permanent/benchmark errors."""
    low = (error_text or "").lower()
    if "not our ref" in low or "repository not found" in low:
        return "INFRA_ERROR", "UPSTREAM_REF_UNAVAILABLE"
    if any(k in low for k in ("validation error", "must be new", "unsupported", "invalid")):
        return "BENCHMARK_ERROR", "BENCHMARK_CONFIG_ERROR"
    if any(
        k in low
        for k in ("rpc failed", "gnutls", "early eof", "timed out", "connection reset", "git fetch failed")
    ):
        return "INFRA_ERROR", "TRANSIENT_GIT_FETCH"
    return "INFRA_ERROR", "INFRA_UNKNOWN"


class TokenLedger:
    """Single-writer append-only reservations. Unresolved workers block all later grants."""

    def __init__(self, path: Path, limit: int):
        if type(limit) is not int or limit < 0:
            raise ValueError("Invalid cap")
        self.path = path
        self.limit = limit
        self.pending = None
        self.spent = 0
        self.keys = set()
        if path.exists():
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event["limit"] != limit:
                    raise ValueError("Budget changed")
                self._apply(event)

    @property
    def available(self):
        return 0 if self.pending else self.limit - self.spent

    def _apply(self, event):
        key = event["key"]
        if "grant" in event:
            grant = event["grant"]
            if key in self.keys or type(grant) is not int or not 0 < grant <= self.available:
                raise ValueError("Duplicate key, incomplete ledger or insufficient credit")
            self.pending = (key, grant)
            self.keys.add(key)
        else:
            if not self.pending or self.pending[0] != key:
                raise ValueError("Unmatched settlement")
            cost = 0
            for i, item in enumerate(event["requests"], 1):
                if item["request_id"] != i:
                    raise ValueError("Unexpected request id")
                for field in ("prompt_tokens", "completion_tokens"):
                    v = item[field]
                    if type(v) is not int or v < 0:
                        raise ValueError("Incomplete usage")
                    cost += v
            if cost > self.pending[1]:
                raise ValueError("Usage above grant")
            self.spent += cost
            self.pending = None

    def _append(self, **event):
        import os

        event["limit"] = self.limit
        self._apply(event)
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(event) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def reserve(self, key, grant):
        self._append(key=key, grant=grant)

    def settle(self, key, requests):
        self._append(key=key, requests=requests)


def authorized_limit(*, authorized=None, balance=None, accounted=None):
    """Fail closed without current comparable balances and explicit authorization."""
    if any(type(x) is not int or x < 0 for x in (authorized, balance, accounted)):
        return 0
    return max(0, min(authorized, 2_000_000, 7_000_000 - accounted, balance - 3_000_000))


def compute_pool_caps(
    budget_cfg: dict,
    global_cap: int,
    *,
    budget_mode: str = "formal",
    dev_rollover_to_e1: int = 0,
    prior_spent_by_pool: dict[str, int] | None = None,
) -> dict[str, int]:
    """Compute per-pool token caps for 'formal' (2M proportional) or 'dev_only' (dev-only <=120k),
    deducting any prior cross-batch spent tokens per pool."""
    if type(global_cap) is not int or global_cap < 0:
        raise ValueError("global_cap must be a nonnegative integer")
    if type(dev_rollover_to_e1) is not int or dev_rollover_to_e1 < 0:
        raise ValueError("dev_rollover_to_e1 must be a nonnegative integer")
    if budget_mode not in {"formal", "dev_only"}:
        raise ValueError(f"Unsupported budget_mode: {budget_mode}")
    pools = ("dev", "e1", "e2", "retry")
    prior = {p: int((prior_spent_by_pool or {}).get(p, 0)) for p in pools}
    if budget_mode == "dev_only":
        if dev_rollover_to_e1:
            raise ValueError("dev_rollover_to_e1 is forbidden in dev_only mode")
        dev_max = max(0, int(budget_cfg.get("dev", 120_000)) - prior["dev"])
        dev_cap = min(global_cap, dev_max)
        return {"dev": dev_cap, "e1": 0, "e2": 0, "retry": 0}

    base_limit = int(budget_cfg.get("additional_limit", 2_000_000))
    raw = {p: int(budget_cfg.get(p, 0)) for p in pools}
    if global_cap == 0 or base_limit <= 0:
        return {p: 0 for p in pools}
    # Scale against total cumulative additional budget (global_cap + prior_total) then deduct prior per pool
    prior_total = sum(prior.values())
    gross_cap = min(base_limit, global_cap + prior_total)
    if gross_cap >= base_limit:
        caps = dict(raw)
    else:
        caps = {p: (raw[p] * gross_cap) // base_limit for p in pools}
    if dev_rollover_to_e1:
        if dev_rollover_to_e1 > caps["dev"]:
            raise ValueError("dev_rollover_to_e1 exceeds dev pool cap")
        caps["dev"] -= dev_rollover_to_e1
        caps["e1"] += dev_rollover_to_e1
    return {p: min(global_cap, max(0, caps[p] - prior[p])) for p in pools}


def cross_batch_v2_usage(raw_v2_root: Path, *, exclude_batch: str | None = None) -> dict:
    """Aggregate spent tokens (total, per-pool, per-grant) and unresolved leases across other v2 batches."""
    root = Path(raw_v2_root)
    pools = ("dev", "e1", "e2", "retry")
    prior_spent = 0
    prior_by_pool: dict[str, int] = {p: 0 for p in pools}
    prior_by_grant: dict[str, int] = {}
    pending_batches: list[str] = []
    overrun_batches: list[str] = []
    corrupt_batches: list[str] = []
    batch_spent: dict[str, int] = {}
    if not root.is_dir():
        return {
            "prior_spent_tokens": 0,
            "prior_spent_by_pool": prior_by_pool,
            "prior_spent_by_grant": prior_by_grant,
            "pending_batches": [],
            "overrun_batches": [],
            "corrupt_batches": [],
            "batch_spent": {},
        }
    for req_file in sorted(root.glob("*/requests.jsonl")):
        batch_name = req_file.parent.name
        if exclude_batch and batch_name == exclude_batch:
            continue
        lines = [line for line in req_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            continue
        try:
            first = json.loads(lines[0])
            freeze_p = req_file.parent / "freeze.json"
            grant_id = "default"
            if freeze_p.is_file():
                grant_id = str(
                    json.loads(freeze_p.read_text(encoding="utf-8")).get("auth_grant_id") or "default"
                )
            if first.get("auth_grant_id"):
                grant_id = str(first["auth_grant_id"])

            if "global_limit" in first and "pool_limits" in first:
                ledger = PooledTokenLedger(
                    req_file,
                    int(first["global_limit"]),
                    dict(first["pool_limits"]),
                    auth_grant_id=first.get("auth_grant_id"),
                )
                spent = ledger.spent_total
                has_pending = ledger.pending is not None
                has_overrun = ledger.overrun_halted
                for p, v in ledger.spent_by_pool.items():
                    prior_by_pool[p] = prior_by_pool.get(p, 0) + int(v)
            else:
                ledger_legacy = TokenLedger(req_file, int(first["limit"]))
                spent = ledger_legacy.spent
                has_pending = ledger_legacy.pending is not None
                has_overrun = False
            batch_spent[batch_name] = spent
            prior_spent += spent
            prior_by_grant[grant_id] = prior_by_grant.get(grant_id, 0) + spent
            if has_pending:
                pending_batches.append(batch_name)
            if has_overrun:
                overrun_batches.append(batch_name)
        except Exception:
            corrupt_batches.append(batch_name)
    return {
        "prior_spent_tokens": prior_spent,
        "prior_spent_by_pool": prior_by_pool,
        "prior_spent_by_grant": prior_by_grant,
        "pending_batches": pending_batches,
        "overrun_batches": overrun_batches,
        "corrupt_batches": corrupt_batches,
        "batch_spent": batch_spent,
    }


class _PoolLedgerView:
    """Pool-scoped adapter matching TokenLedger interface expected by run_recovery."""

    def __init__(self, parent: PooledTokenLedger, pool: str):
        self._parent = parent
        self.pool = pool

    @property
    def available(self) -> int:
        return self._parent.pool_available(self.pool)

    @property
    def overrun_halted(self) -> bool:
        return self._parent.overrun_halted

    def reserve(self, key: str, grant: int) -> None:
        self._parent.reserve(key, grant, pool=self.pool)

    def settle(self, key: str, requests: list[dict]) -> None:
        self._parent.settle(key, requests, pool=self.pool)

    def record_overrun(self, key: str, requests: list[dict]) -> None:
        self._parent.record_overrun(key, requests, pool=self.pool)


class PooledTokenLedger:
    """Single-writer append-only ledger enforcing both global and per-pool token caps."""

    def __init__(
        self,
        path: Path,
        global_limit: int,
        pool_limits: dict[str, int],
        *,
        auth_grant_id: str | None = None,
    ):
        if type(global_limit) is not int or global_limit < 0:
            raise ValueError("Invalid global_limit")
        if not pool_limits or any(type(v) is not int or v < 0 for v in pool_limits.values()):
            raise ValueError("Invalid pool_limits")
        self.path = Path(path)
        self.global_limit = global_limit
        self.pool_limits = dict(pool_limits)
        self.auth_grant_id = auth_grant_id
        self.pending: tuple[str, str, int] | None = None  # (key, pool, grant)
        self.spent_total = 0
        self.spent_by_pool = {p: 0 for p in self.pool_limits}
        self.keys: set[str] = set()
        self.overrun_halted = False
        self.overrun_events: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("global_limit") != global_limit or event.get("pool_limits") != self.pool_limits:
                    raise ValueError("Ledger budget caps changed")
                self._apply(event)

    @property
    def available(self) -> int:
        if self.pending or self.overrun_halted:
            return 0
        return max(0, self.global_limit - self.spent_total)

    def pool_available(self, pool: str) -> int:
        if pool not in self.pool_limits:
            raise ValueError(f"Unknown budget pool: {pool}")
        if self.pending or self.overrun_halted:
            return 0
        return min(self.available, max(0, self.pool_limits[pool] - self.spent_by_pool[pool]))

    def pool_view(self, pool: str) -> _PoolLedgerView:
        if pool not in self.pool_limits:
            raise ValueError(f"Unknown budget pool: {pool}")
        return _PoolLedgerView(self, pool)

    def summary(self) -> dict:
        return {
            "global_limit": self.global_limit,
            "spent_total": self.spent_total,
            "available_total": self.available,
            "overrun_halted": self.overrun_halted,
            "overrun_events": list(self.overrun_events),
            "pending": (
                {"key": self.pending[0], "pool": self.pending[1], "grant": self.pending[2]}
                if self.pending
                else None
            ),
            "pools": {
                p: {
                    "limit": self.pool_limits[p],
                    "spent": self.spent_by_pool[p],
                    "available": self.pool_available(p),
                }
                for p in self.pool_limits
            },
        }

    def _apply(self, event: dict) -> None:
        key = event["key"]
        pool = event["pool"]
        if pool not in self.pool_limits:
            raise ValueError(f"Unknown budget pool: {pool}")
        if "grant" in event:
            if self.overrun_halted:
                raise ValueError("Ledger halted due to reserve overrun")
            grant = event["grant"]
            if key in self.keys or type(grant) is not int or not 0 < grant <= self.pool_available(pool):
                raise ValueError("Duplicate key, incomplete ledger, or insufficient pool/global credit")
            self.pending = (key, pool, grant)
            self.keys.add(key)
        elif event.get("overrun") is True:
            if not self.pending or self.pending[0] != key or self.pending[1] != pool:
                raise ValueError("Unmatched overrun settlement")
            cost = 0
            req_overrun = 0
            for i, item in enumerate(event["requests"], 1):
                if item.get("request_id") != i:
                    raise ValueError("Unexpected request id")
                for field in ("prompt_tokens", "completion_tokens"):
                    val = item.get(field)
                    if type(val) is not int or val < 0:
                        raise ValueError("Incomplete usage")
                    cost += val
                req_overrun += max(0, int(item.get("reserve_overrun") or 0))
            grant_overrun = max(0, cost - self.pending[2])
            self.spent_total += cost
            self.spent_by_pool[pool] += cost
            self.overrun_halted = True
            self.overrun_events.append(
                {
                    "key": key,
                    "pool": pool,
                    "grant": self.pending[2],
                    "actual_cost": cost,
                    "grant_overrun": grant_overrun,
                    "request_reserve_overrun": req_overrun,
                }
            )
            self.pending = None
        else:
            if not self.pending or self.pending[0] != key or self.pending[1] != pool:
                raise ValueError("Unmatched settlement")
            cost = 0
            for i, item in enumerate(event["requests"], 1):
                if item.get("request_id") != i:
                    raise ValueError("Unexpected request id")
                for field in ("prompt_tokens", "completion_tokens"):
                    val = item.get(field)
                    if type(val) is not int or val < 0:
                        raise ValueError("Incomplete usage")
                    cost += val
            if cost > self.pending[2]:
                raise ValueError("Usage above grant")
            self.spent_total += cost
            self.spent_by_pool[pool] += cost
            self.pending = None

    def _append(self, **event) -> None:
        import os

        event["global_limit"] = self.global_limit
        event["pool_limits"] = self.pool_limits
        if self.auth_grant_id is not None:
            event["auth_grant_id"] = self.auth_grant_id
        self._apply(event)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def reserve(self, key: str, grant: int, *, pool: str) -> None:
        self._append(key=key, pool=pool, grant=grant)

    def settle(self, key: str, requests: list[dict], *, pool: str) -> None:
        self._append(key=key, pool=pool, requests=requests)

    def record_overrun(self, key: str, requests: list[dict], *, pool: str) -> None:
        """Persist actual usage on reserve/grant overrun, disable refunds, and halt ledger permanently."""
        self._append(key=key, pool=pool, requests=requests, overrun=True)
