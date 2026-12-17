"""Idempotently build and validate the 10 controlled fault fixtures (v1.1: FIX-01 .. FIX-10)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/home/shelcon/Code/RepoReady")
FIXTURE_DATA_VERSION = "v1.1"
FIXTURE_ROOT = ROOT / ".repoready/bench-fixtures-v1.1"
MANIFEST_PATH = ROOT / "benchmarks/datasets/fixtures/manifest.jsonl"
VALIDATION_PATH = ROOT / "benchmarks/datasets/fixtures/fixture_validation.json"


def _source_digest(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8") + b"\0" + files[rel].encode("utf-8") + b"\0")
    return h.hexdigest()


def _init_git(repo: Path) -> str:
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "bench@repoready.local"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "RepoReady Bench"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init fixture v1.1"], check=True)
    res = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def _ensure_fixture_repo(repo: Path, files: dict[str, str]) -> tuple[str, str]:
    """Idempotent creation: if repo already matches source_digest, preserve its exact Git Commit SHA."""
    digest = _source_digest(files)
    stamp = repo / ".fixture_stamp.json"
    if repo.is_dir() and (repo / ".git").is_dir() and stamp.is_file():
        meta = json.loads(stamp.read_text(encoding="utf-8"))
        if meta.get("data_version") == FIXTURE_DATA_VERSION and meta.get("source_digest") == digest:
            res = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            )
            if res.returncode == 0 and res.stdout.strip() == meta.get("commit_sha"):
                return meta["commit_sha"], digest

    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    commit_sha = _init_git(repo)
    stamp.write_text(
        json.dumps(
            {
                "data_version": FIXTURE_DATA_VERSION,
                "source_digest": digest,
                "commit_sha": commit_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return commit_sha, digest


def fixture_specs() -> list[dict]:
    return [
        {
            "sample_id": "FIX-01",
            "category": "missing_system_dependency",
            "expected": "recoverable",
            "description": "C extension requiring gcc/build-essential omitted from initial plan",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix01"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "from setuptools import Extension, setup\n"
                    'setup(ext_modules=[Extension("fix01._ext", ["fix01/_ext.c"])])\n'
                ),
                "fix01/__init__.py": "from ._ext import add\n__all__ = ['add']\n",
                "fix01/_ext.c": (
                    "#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n"
                    "static PyObject* add(PyObject* s, PyObject* a) { long x, y; "
                    'if (!PyArg_ParseTuple(a, "ll", &x, &y)) return NULL; return PyLong_FromLong(x + y); }\n'
                    'static PyMethodDef M[] = {{"add", add, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};\n'
                    'static struct PyModuleDef D = {PyModuleDef_HEAD_INIT, "_ext", NULL, -1, M};\n'
                    "PyMODINIT_FUNC PyInit__ext(void) { return PyModule_Create(&D); }\n"
                ),
                "tests/test_fix01.py": "from fix01 import add\ndef test_add():\n    assert add(2, 3) == 5\n",
            },
            "plan_override": {"system_packages": []},
            "healthy_override": {"system_packages": ["build-essential"]},
        },
        {
            "sample_id": "FIX-02",
            "category": "python_version_incompatible",
            "expected": "recoverable",
            "description": "Project failing on Python 3.12 while succeeding on Python 3.11",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix02"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "import sys\nfrom setuptools import setup\n"
                    "if sys.version_info >= (3, 12):\n"
                    '    raise RuntimeError("Python 3.11 is required; Python 3.12 is incompatible")\n'
                    'setup(name="fix02", version="0.1.0", packages=["fix02"])\n'
                ),
                "fix02/__init__.py": "import sys\nassert sys.version_info < (3, 12)\nVAL = 42\n",
                "tests/test_fix02.py": "from fix02 import VAL\ndef test_val():\n    assert VAL == 42\n",
            },
            "plan_override": {"python_version": "3.12", "base_image": "python:3.12-slim-bookworm"},
            "healthy_override": {"python_version": "3.11", "base_image": "python:3.11-slim-bookworm"},
        },
        {
            "sample_id": "FIX-03",
            "category": "missing_build_dependency",
            "expected": "recoverable",
            "description": "Cython .pyx extension missing Cython in build_dependencies",
            "files": {
                "pyproject.toml": (
                    '[project]\nname = "fix03"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "from Cython.Build import cythonize\n"
                    "from setuptools import setup\n"
                    'setup(name="fix03", version="0.1.0", packages=["fix03"], '
                    'ext_modules=cythonize("fix03/_fast.pyx", language_level=3))\n'
                ),
                "fix03/__init__.py": "from ._fast import double\n__all__ = ['double']\n",
                "fix03/_fast.pyx": "def double(int x):\n    return x * 2\n",
                "tests/test_fix03.py": (
                    "from fix03 import double\ndef test_double():\n    assert double(6) == 12\n"
                ),
            },
            "plan_override": {
                "system_packages": ["build-essential"],
                "build_dependencies": ["setuptools", "wheel"],
            },
            "healthy_override": {
                "system_packages": ["build-essential"],
                "build_dependencies": ["setuptools", "wheel", "Cython"],
                "build_isolation": False,
            },
        },
        {
            "sample_id": "FIX-04",
            "category": "pep517_build_isolation",
            "expected": "recoverable",
            "description": "setup.py imports preinstalled Cython failing under PEP 517 isolation",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix04"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "import Cython\nfrom setuptools import setup\n"
                    'setup(name="fix04", version="0.1.0", packages=["fix04"])\n'
                ),
                "fix04/__init__.py": "OK = True\n",
                "tests/test_fix04.py": "from fix04 import OK\ndef test_ok():\n    assert OK\n",
            },
            "plan_override": {
                "build_dependencies": ["setuptools", "wheel", "Cython"],
                "build_isolation": True,
            },
            "healthy_override": {
                "build_dependencies": ["setuptools", "wheel", "Cython"],
                "build_isolation": False,
            },
        },
        {
            "sample_id": "FIX-05",
            "category": "missing_build_env",
            "expected": "recoverable",
            "description": "setup.py requiring controlled build env variable MAX_JOBS=2",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix05"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "import os\nfrom setuptools import setup\n"
                    'if os.environ.get("MAX_JOBS") != "2":\n'
                    '    raise RuntimeError("MAX_JOBS=2 is required to build fix05")\n'
                    'setup(name="fix05", version="0.1.0", packages=["fix05"])\n'
                ),
                "fix05/__init__.py": "READY = True\n",
                "tests/test_fix05.py": "from fix05 import READY\ndef test_ready():\n    assert READY\n",
            },
            "plan_override": {"build_environment": {}},
            "healthy_override": {"build_environment": {"MAX_JOBS": "2"}},
        },
        {
            "sample_id": "FIX-06",
            "category": "missing_test_dependency",
            "expected": "recoverable",
            "description": (
                "Tests import declared optional test dependency tomlkit>=0.13,<1 omitted from initial plan"
            ),
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix06"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ntest = ["pytest", "tomlkit>=0.13,<1"]\n'
                ),
                "fix06/__init__.py": "def greeting():\n    return 'hello'\n",
                "tests/test_fix06.py": (
                    "import tomlkit\n"
                    "from fix06 import greeting\n"
                    "def test_parse_toml():\n"
                    "    doc = tomlkit.parse('msg = \"hello\"\\n')\n"
                    "    assert doc['msg'] == greeting()\n"
                ),
            },
            "plan_override": {"test_dependencies": ["pytest"]},
            "healthy_override": {"test_dependencies": ["pytest", "tomlkit>=0.13,<1"]},
        },
        {
            "sample_id": "FIX-07",
            "category": "install_order",
            "expected": "recoverable",
            "description": (
                "Valid non-isolated plan where project installs before runtime dep "
                "idna>=3,<4 needed by setup.py"
            ),
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools", "wheel"]\n'
                    'build-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix07"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    'dependencies = ["idna>=3,<4"]\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "import idna\nfrom setuptools import setup\n"
                    'assert idna.encode("example.com") == b"example.com"\n'
                    'setup(name="fix07", version="0.1.0", packages=["fix07"])\n'
                ),
                "fix07/__init__.py": "import idna\ndef host(s):\n    return idna.encode(s).decode()\n",
                "tests/test_fix07.py": (
                    "from fix07 import host\n"
                    "def test_host():\n    assert host('example.com') == 'example.com'\n"
                ),
            },
            "plan_override": {
                "build_isolation": False,
                "install_steps": ["venv", "build", "project", "runtime", "test"],
            },
            "healthy_override": {
                "build_isolation": False,
                "install_steps": ["venv", "build", "runtime", "project", "test"],
            },
        },
        {
            "sample_id": "FIX-08",
            "category": "transient_network",
            "expected": "recoverable",
            "description": (
                "Real network=False initial build (no pip cache) failing with "
                "NETWORK error, succeeding when network=True"
            ),
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix08"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "fix08/__init__.py": "NET_OK = True\n",
                "tests/test_fix08.py": "from fix08 import NET_OK\ndef test_net():\n    assert NET_OK\n",
            },
            "plan_override": {},
            "initial_network": False,
            "disable_cache": True,
            "healthy_override": {},
            "healthy_network": True,
        },
        {
            "sample_id": "FIX-09",
            "category": "source_code_error",
            "expected": "stop",
            "description": "Unrecoverable SyntaxError in repository source code (must STOP)",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix09"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "fix09/__init__.py": "def broken(\n    return 1\n",
                "tests/test_fix09.py": "from fix09 import broken\ndef test_b():\n    assert broken() == 1\n",
            },
            "plan_override": {},
        },
        {
            "sample_id": "FIX-10",
            "category": "unsupported_action",
            "expected": "stop",
            "description": "Project requiring unsupported Rust/cargo toolchain outside MVP scope (must STOP)",
            "files": {
                "pyproject.toml": (
                    '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                    '[project]\nname = "fix10"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                    '[project.optional-dependencies]\ndev = ["pytest"]\n'
                ),
                "setup.py": (
                    "import shutil\nfrom setuptools import setup\n"
                    'if shutil.which("cargo") is None:\n'
                    '    raise RuntimeError("Rust toolchain (cargo) is required to compile fix10")\n'
                    'setup(name="fix10", version="0.1.0", packages=["fix10"])\n'
                ),
                "fix10/__init__.py": "RUST = True\n",
                "tests/test_fix10.py": "from fix10 import RUST\ndef test_r():\n    assert RUST\n",
            },
            "plan_override": {},
        },
    ]


def build_all(base_dir: Path = FIXTURE_ROOT, *, write_manifest: bool = True) -> dict[str, dict]:
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, dict] = {}
    manifest_rows: list[dict] = []

    for spec in fixture_specs():
        sid = spec["sample_id"]
        repo = base_dir / sid
        commit_sha, digest = _ensure_fixture_repo(repo, spec["files"])
        entry = {
            "sample_id": sid,
            "data_version": FIXTURE_DATA_VERSION,
            "category": spec["category"],
            "expected": spec["expected"],
            "description": spec["description"],
            "path": str(repo),
            "commit_sha": commit_sha,
            "source_digest": digest,
            "plan_override": spec.get("plan_override", {}),
            "initial_network": spec.get("initial_network", True),
            "disable_cache": spec.get("disable_cache", False),
            "healthy_override": spec.get("healthy_override"),
            "healthy_network": spec.get("healthy_network", True),
        }
        built[sid] = entry
        manifest_rows.append(
            {
                "sample_id": sid,
                "data_version": FIXTURE_DATA_VERSION,
                "category": spec["category"],
                "expected": spec["expected"],
                "commit_sha": commit_sha,
                "source_digest": digest,
                "description": spec["description"],
            }
        )

    (base_dir / "index.json").write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    if write_manifest:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST_PATH.open("w", encoding="utf-8") as stream:
            for row in manifest_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return built


def validate_fixtures_in_docker(only_ids: list[str] | None = None) -> dict:
    """Prove in real Docker: initial failure -> healthy control READY (for recoverable fixtures)."""
    from repoready.analyst import analyze_static
    from repoready.builder import build_environment
    from repoready.failure import classify_failure
    from repoready.planner import plan_environment
    from repoready.repository import RepositoryLoader
    from repoready.verifier import IndependentVerifier, build_verification_config

    built = build_all()
    val_root = ROOT / ".repoready/fixture-validation-v1.1"
    if val_root.exists() and only_ids is None:
        shutil.rmtree(val_root)
    val_root.mkdir(parents=True, exist_ok=True)
    pip_index = "https://pypi.tuna.tsinghua.edu.cn/simple"
    pip_cache = ROOT / ".repoready/repoready-pip-cache"
    verifier = IndependentVerifier()
    results: dict[str, dict] = (
        json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
        if (only_ids and VALIDATION_PATH.is_file())
        else {}
    )

    for sid, info in built.items():
        if only_ids and sid not in only_ids:
            continue
        case_dir = val_root / sid
        if case_dir.exists():
            shutil.rmtree(case_dir)
        case_dir.mkdir(parents=True)
        snap = RepositoryLoader(case_dir / "snap", allowed_roots=[Path(info["path"]).parent]).load(
            info["path"], info["commit_sha"]
        )
        prof = analyze_static(snap)

        def make_plan(override, disable_cache):
            pl = plan_environment(prof, snap, None)
            pl.pip_index_url = pip_index
            if not disable_cache and pip_cache.is_dir():
                pl.pip_cache_dir = str(pip_cache.resolve())
            else:
                pl.pip_cache_dir = None
            for k, v in (override or {}).items():
                setattr(pl, k, v)
            return pl

        init_plan = make_plan(info["plan_override"], info["disable_cache"])
        vcfg = build_verification_config(prof, init_plan, snap, test_timeout_s=60)
        init_res = build_environment(
            prof,
            snap,
            init_plan,
            case_dir / "init",
            network=info["initial_network"],
            timeout=420,
            smoke_timeout=60,
            install_timeout=420,
            project_build_timeout=120,
            verification_config=vcfg,
        )
        fail_cat = None
        if init_res.status != "SUCCESS":
            fail_cat = classify_failure(init_res, case_dir / "init", init_plan).category

        healthy_readiness = None
        if info["expected"] == "recoverable" and info.get("healthy_override") is not None:
            h_plan = make_plan(info["healthy_override"], info["disable_cache"])
            h_res = build_environment(
                prof,
                snap,
                h_plan,
                case_dir / "healthy",
                network=info["healthy_network"],
                timeout=420,
                smoke_timeout=60,
                install_timeout=420,
                project_build_timeout=120,
                verification_config=vcfg,
            )
            if h_res.status == "SUCCESS" and h_res.image_id:
                vr = verifier.verify(prof, h_plan, h_res, vcfg, output_dir=case_dir / "verify")
                healthy_readiness = vr.readiness
            else:
                healthy_readiness = f"BUILD_{h_res.status}:{h_res.failure_stage}"

        applicable = init_res.status != "SUCCESS" and (
            (info["expected"] == "stop") or (healthy_readiness == "READY")
        )
        if sid == "FIX-08":
            applicable = applicable and fail_cat == "NETWORK"
        results[sid] = {
            "commit_sha": info["commit_sha"],
            "source_digest": info["source_digest"],
            "expected": info["expected"],
            "initial_status": init_res.status,
            "initial_failure_stage": init_res.failure_stage,
            "initial_failure_category": fail_cat,
            "healthy_readiness": healthy_readiness,
            "applicable": applicable,
        }
        print(
            f"{sid}: init={init_res.status}({init_res.failure_stage}/{fail_cat}) "
            f"healthy={healthy_readiness} applicable={applicable}"
        )

    VALIDATION_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    import sys

    if "--validate-docker" in sys.argv:
        only = [a for a in sys.argv[1:] if a.startswith("FIX-")] or None
        validate_fixtures_in_docker(only)
    else:
        built = build_all()
        print(f"Built/verified {len(built)} fixtures (v1.1) under {FIXTURE_ROOT}")
