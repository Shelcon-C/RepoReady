"""Static screening only. Never import, install or run a candidate."""

import hashlib
import json
import time
import tomllib
from pathlib import Path

from benchmarks.runner import _ensure_git_proxy
from repoready.analyzer import analyze_static
from repoready.environment import PYTHON_VERSIONS, snapshot_digest
from repoready.package_policy import compatible_minor
from repoready.repository import RepositoryLoader, RepositorySnapshot, safe_path

DATA = Path("benchmarks/datasets")
META = Path(".repoready/envbench-metadata")
CACHE = Path(".repoready/v2_screen_cache")
OUT = DATA / "v2.0/e1"


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def write(path, items):
    path.write_text("".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in items))


def stratum(hard, tests, features, backend):
    if hard:
        return "Hard"
    if (
        len(tests) > 1
        or any(x.startswith("src/") or x.endswith((".pyx", ".cpp", ".c", ".rs")) for x in features)
        or backend not in ("", None, "setuptools.build_meta", "setuptools.build_meta:__legacy__")
    ):
        return "Medium"
    return "Easy"


def cached(url, sha):
    folder = CACHE / hashlib.sha256((url + sha).encode()).hexdigest()
    meta = folder / "cache.json"
    if not meta.exists():
        start = time.monotonic()
        snap = RepositoryLoader(folder, timeout=20).load(url, sha)
        meta.write_text(
            json.dumps(
                dict(
                    root=snap.root.name,
                    files=snap.files,
                    exclusions=snap.exclusions,
                    digest=snapshot_digest(snap),
                    sha=snap.commit_sha,
                    elapsed=round(time.monotonic() - start, 3),
                )
            )
        )
    m = json.loads(meta.read_text())
    root = (folder / m["root"]).resolve()
    if root.parent != folder.resolve() or not root.is_relative_to(CACHE.resolve()) or sha != m["sha"]:
        raise ValueError("cache binding")
    files = tuple(m["files"])
    if any(not safe_path(f) or (root / f).resolve() != root / f for f in files):
        raise ValueError("unsafe cache")
    snap = RepositorySnapshot(root, url, url, sha, sha, files, tuple(m["exclusions"]))
    actual = {x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file() or x.is_symlink()}
    if actual != set(files):
        raise ValueError("cache file set")
    if snapshot_digest(snap) != m["digest"]:
        raise ValueError("cache digest")
    return snap, m["elapsed"]


def normalized(name):
    return (
        name.lower()
        .removeprefix("https://")
        .removeprefix("http://")
        .removeprefix("github.com/")
        .rstrip("/")
        .removesuffix(".git")
    )


def select_candidates(rows, failures, seen, *, seed=20261212):
    excluded = {normalized(x) for x in seen}
    hard = {(normalized(r["repository"]), r["revision"]) for r in failures}
    selected = []
    for r in rows:
        name = normalized(r["repository"])
        if r["dm"] != "pip" or name in excluded:
            continue
        sha = r["revision"]
        key = hashlib.sha256(f"{seed}|{name}|{sha}".encode()).hexdigest()
        selected.append(dict(repository=name, commit_sha=sha, order_key=key, hard=(name, sha) in hard))
    return sorted(selected, key=lambda x: x["order_key"])


def main():
    _ensure_git_proxy()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "manifest.jsonl").exists():
        raise FileExistsError("frozen roster")
    seen = {
        r["repository"].lower() for f in DATA.glob("*/manifest.jsonl") for r in rows(f) if r.get("repository")
    }
    seen.update({"pallets/markupsafe", "kjd/idna", "tartley/colorama", "he-yufeng/corecoder"})
    seen.update("/".join(p.name.split("__")[:2]).lower() for p in META.glob("*__*__pyproject.toml"))
    write(OUT / "seen_repos.jsonl", [{"repository": x} for x in sorted(seen)])
    pool = select_candidates(
        rows(META / "splits__python_single_dm_in_root_folder_full.jsonl"),
        rows(META / "splits__python_baseline_failure.jsonl"),
        seen,
    )
    groups = {x: [] for x in ("Easy", "Medium", "Hard")}
    log = []
    journal = OUT / "selection_log.jsonl"
    previous = {r["order_key"]: r for r in rows(journal)} if journal.exists() else {}
    for item in pool:
        key, name, sha, h = item["order_key"], item["repository"], item["commit_sha"], item["hard"]
        if name in seen or (
            len(groups["Hard"]) == 5 if h else len(groups["Medium"]) == len(groups["Easy"]) == 5
        ):
            continue
        if len(log) >= 150:
            break

        url = "https://github.com/" + name
        row = dict(repository=name, commit_sha=sha, url=url, order_key=key, source_revision=sha)
        if key in previous and previous[key].get("reason") in {"RepositoryError", "SCREEN_UNAVAILABLE"}:
            log.append({**previous[key], "reason": "SCREEN_UNAVAILABLE"})
            continue
        try:
            for attempt in range(2):
                try:
                    snap, elapsed = cached(url, sha)
                    break
                except Exception:
                    if attempt:
                        raise
            started = time.monotonic()
            profile = analyze_static(snap)
            workflows = [
                f for f in snap.files if f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml"))
            ]
            workflows += [x for x in snap.files if x == ".travis.yml" or x.endswith("/conftest.py")]
            workflows += [
                x
                for x in snap.files
                if x.startswith("tests/test") and x.endswith(".py") and "/var/lib/libvirt/" in snap.read(x)
            ]
            ci = " ".join(snap.read(x) for x in workflows).lower()
            blockers = [
                x
                for x in (
                    "cloud-datastore-emulator",
                    "firebirdsql-github-action",
                    "firebird3.0-server",
                    "--mariadb-root-password",
                    "docker-compose up",
                    "/var/lib/libvirt/",
                )
                if x in ci
            ]
            if blockers:
                row["reason"] = "requires_external_service"
                row["ci_evidence"] = [
                    x for x in workflows if any(b in snap.read(x).lower() for b in blockers)
                ]
                row["signals"] = blockers
            elif not any(compatible_minor(v, profile.python_requires) for v in PYTHON_VERSIONS):
                row["reason"] = "python_constraint"
            elif not set(snap.files).intersection(
                {"pyproject.toml", "setup.py", "setup.cfg", "requirements.txt"}
            ):
                row["reason"] = "no_root_packaging"
            if "reason" in row:
                log.append(row)
                write(journal, log)
                continue
            tests = profile.test_directories
            license_path = next((x for x in snap.files if x.lower().startswith(("license", "copying"))), None)
            if (
                not license_path
                or not tests
                or not any(
                    (Path(x).match("test_*.py") or x.endswith("_test.py"))
                    and any(x.startswith(t + "/") for t in tests)
                    and ("def test" in snap.read(x) or "TestCase" in snap.read(x))
                    for x in snap.files
                )
            ):
                row["reason"] = "missing_license_or_tests"
            else:
                backend = (
                    tomllib.loads(snap.read("pyproject.toml")).get("build-system", {}).get("build-backend")
                    if "pyproject.toml" in snap.files
                    else None
                )
                features = [
                    x
                    for x in snap.files
                    if not x.startswith(("docs/", "examples/", "tests/"))
                    and (
                        x.startswith("src/")
                        and x.endswith(".py")
                        or x.endswith((".c", ".cpp", ".pyx", ".rs"))
                    )
                ]
                layer = stratum(h, tests, features, backend)
                g = groups[layer]
                row.update(
                    stratum=layer,
                    features=features[:4],
                    backend=backend,
                    license=license_path,
                    test_paths=tests,
                    snapshot_digest=snapshot_digest(snap),
                )
                if len(g) < 5:
                    row.update(
                        rank=len(g) + 1,
                        split="test",
                        sample_id=f"{layer[0]}-{len(g) + 1:02}",
                        inclusion_reason="pip, license and tests present",
                    )
                    seen.add(name)
                    g.append(row)
                else:
                    row["reason"] = "layer_full"
            row.update(fetch_seconds=elapsed, screening_seconds=round(time.monotonic() - started, 4))
        except Exception as exc:
            row["reason"] = (
                "SCREEN_UNAVAILABLE" if type(exc).__name__ == "RepositoryError" else type(exc).__name__
            )
            print(type(exc).__name__)
        log.append(row)
        print(name, row.get("reason", row.get("sample_id")), flush=True)
        write(OUT / "selection_log.jsonl", log)
        if all(len(x) == 5 for x in groups.values()):
            break
    if not all(len(x) == 5 for x in groups.values()):
        raise ValueError("incomplete roster")
    result = [
        dict(list(groups.values())[(i + j) % 3][i], execution_order=i * 3 + j + 1)
        for i in range(5)
        for j in range(3)
    ]
    write(OUT / "manifest.jsonl", result)


if __name__ == "__main__":
    main()
