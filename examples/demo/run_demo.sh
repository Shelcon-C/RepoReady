#!/usr/bin/env bash
# End-to-end reproducible RepoReady demo:
#   Initial Build Failure -> Diagnostic Agent Recovery -> Independent Verifier READY
#   -> Workspace Handoff (AGENTS.md + manifest.json) -> Offline Downstream ContainerShell Test
#
# Exits non-zero immediately if any stage fails or does not reach READY/DELIVERED.
# Never fabricates success output.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "[DEMO ERROR] OPENAI_API_KEY is not set. Configure .env or export OPENAI_API_KEY first." >&2
  exit 1
fi

export REPOREADY_PIP_INDEX_URL="${REPOREADY_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export REPOREADY_APT_MIRROR="${REPOREADY_APT_MIRROR:-http://mirrors.tuna.tsinghua.edu.cn/debian}"
if [ -d "$REPO_ROOT/.repoready/repoready-pip-cache" ]; then
  export REPOREADY_PIP_CACHE_DIR="$REPO_ROOT/.repoready/repoready-pip-cache"
fi

PYTHON="${REPO_ROOT}/.venv/bin/python"
REPOREADY="${REPO_ROOT}/.venv/bin/repoready"
DEMO_OUT="${1:-${REPO_ROOT}/.repoready/demo_run_$(date +%Y%m%d_%H%M%S)}"

echo "[1/4] Preparing controlled fault repository (FIX-02: Python 3.12 incompatibility, requires 3.11)..."
FIX_INFO="$("$PYTHON" -c '
import json
from benchmarks.fixtures.build_fixtures import build_all
info = build_all()["FIX-02"]
print(info["path"] + "|" + info["commit_sha"])
')"
FIX_PATH="${FIX_INFO%%|*}"
FIX_SHA="${FIX_INFO##*|}"
echo "      Fixture: $FIX_PATH @ $FIX_SHA"

echo "[2/4] Running real repoready onboard (--mode static --recover agent) into $DEMO_OUT ..."
mkdir -p "$DEMO_OUT"
RESULT_JSON="$DEMO_OUT/onboard_stdout.json"
"$REPOREADY" onboard "$FIX_PATH" --ref "$FIX_SHA" --mode static --recover agent --output "$DEMO_OUT" --json > "$RESULT_JSON"

echo "[3/4] Validating initial failure -> recovery -> READY -> DELIVERED contract..."
WS_DIR="$("$PYTHON" - "$RESULT_JSON" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"      initial_build_status = {data.get('initial_build_status')}", file=sys.stderr)
print(f"      rebuilds             = {data.get('rebuilds')}", file=sys.stderr)
print(f"      readiness            = {data.get('readiness')}", file=sys.stderr)
print(f"      delivery_status      = {data.get('delivery_status')}", file=sys.stderr)
print(f"      tokens (prompt/comp) = {data.get('prompt_tokens')}/{data.get('completion_tokens')}", file=sys.stderr)
print(f"      total_duration_s     = {data.get('total_duration_s')}s", file=sys.stderr)
if data.get("initial_build_status") != "FAILED":
    raise SystemExit("DEMO FAILED: expected initial build to fail before recovery")
if int(data.get("rebuilds") or 0) < 1:
    raise SystemExit("DEMO FAILED: expected at least 1 recovery rebuild")
if data.get("readiness") != "READY" or data.get("delivery_status") != "DELIVERED":
    raise SystemExit(f"DEMO FAILED: did not reach READY/DELIVERED (got {data.get('readiness')}/{data.get('delivery_status')})")
ws = data.get("workspace_dir")
if not ws or not Path(ws).is_dir():
    raise SystemExit("DEMO FAILED: workspace_dir missing")
print(ws)
PY
)"

echo "[4/4] Running offline downstream pytest inside delivered workspace via ContainerShell..."
"$PYTHON" - "$WS_DIR" <<'PY'
import sys
from pathlib import Path
from repoready.container_shell import ContainerShell

ws = Path(sys.argv[1])
assert (ws / "AGENTS.md").is_file(), "AGENTS.md missing"
assert (ws / ".repoready/manifest.json").is_file(), "manifest.json missing"
with ContainerShell.from_workspace(ws, network=False, timeout=60) as shell:
    res = shell.run("pytest -q -o cache_dir=/tmp/pytest_cache", timeout=60)
print(f"      downstream exit_code = {res['exit_code']} ({res['duration_s']}s)")
print(f"      downstream stdout    = {res['stdout'].strip()}")
if res["exit_code"] != 0:
    print(f"      downstream stderr    = {res['stderr'].strip()}", file=sys.stderr)
    raise SystemExit("DEMO FAILED: downstream pytest did not pass")
PY

echo "[DEMO PASSED] Delivered workspace: $WS_DIR"
