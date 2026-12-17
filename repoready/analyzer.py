"""Deterministic metadata, AST and command-candidate extraction; never imports targets."""

from __future__ import annotations

import ast
import configparser
import posixpath
import re
import tomllib
from pathlib import PurePosixPath

from .repository import RepositoryError, RepositorySnapshot
from .schemas import CandidateCommand, ModuleInfo, RepositoryProfile, SourceReference, validate_sources

_OPTIONAL_REQ_TOKENS = frozenset(
    {
        "ipu",
        "cuda",
        "rocm",
        "tpu",
        "gpu",
        "xpu",
        "mps",
        "doc",
        "docs",
        "lint",
        "style",
        "format",
        "typing",
        "mypy",
        "bench",
        "benchmark",
        "optional",
        "extra",
        "extras",
        "ci",
        "release",
        "deploy",
        "notebook",
        "notebooks",
        "example",
        "examples",
    }
)
_TEST_REQ_TOKENS = frozenset({"dev", "test", "tests", "testing"})


_OPTIONAL_REQ_DIRS = frozenset({"docs", "doc", "examples", "notebooks", "benchmarks", "scripts", "ci"})


def _is_requirements_file(path: str) -> bool:
    posix = PurePosixPath(path)
    name = posix.name.lower()
    if not path.endswith((".txt", ".in")):
        return False
    return name.startswith(("requirements", "constraints")) or posix.parent.name.lower() in {
        "requirements",
        "constraints",
    }


def _classify_requirements_group(path: str) -> str:
    """Classify requirements/constraints files by filename and directory semantics.

    Directory semantics: files under docs/, examples/, notebooks/, benchmarks/, scripts/, ci/
    default to 'optional'. Files inside requirements/ use their filename stem.
    Explicit '-r' references from a runtime file still inherit 'runtime' during traversal.
    """
    posix = PurePosixPath(path)
    name = posix.name.lower()
    if name.startswith("constraints") or posix.parent.name.lower() == "constraints":
        return "constraints"
    dir_parts = {p.lower() for p in posix.parts[:-1]}
    if dir_parts & _OPTIONAL_REQ_DIRS:
        return "optional"
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", posix.stem.lower()) if tok}
    if tokens & _OPTIONAL_REQ_TOKENS:
        return "optional"
    if tokens & _TEST_REQ_TOKENS:
        return "test"
    return "runtime"


def analyze_static(snapshot: RepositorySnapshot) -> RepositoryProfile:
    profile = RepositoryProfile(
        repository_url=snapshot.repository_url,
        repository_source=snapshot.source,
        commit_sha=snapshot.commit_sha,
        requested_ref=snapshot.requested_ref,
        work_dir=snapshot.work_dir,
        project_name=snapshot.source.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git"),
        uncertainties=list(snapshot.exclusions),
    )
    parser = _Analyzer(snapshot, profile)
    parser.run()
    validate_sources(profile, snapshot)
    return profile


class _Analyzer:
    def __init__(self, snapshot, profile):
        self.snapshot, self.profile = snapshot, profile
        self.texts: dict[str, str] = {}
        self.reference_keys: set[tuple[str, int | None]] = set()

    def reference(self, path, line=None):
        ref = SourceReference(path=path, line_start=line)
        if (path, line) not in self.reference_keys:
            self.profile.source_refs.append(ref)
            self.reference_keys.add((path, line))
        return ref

    def fact(self, field, value, path):
        if value is None or value == "" or value == []:
            return
        if not isinstance(value, str):
            self.profile.uncertainties.append(f"Invalid {field} type in {path}; left unknown")
            return
        previous = getattr(self.profile, field)
        if previous and previous != value and field in self.profile.fact_sources:
            self.profile.uncertainties.append(
                f"Conflicting {field} declarations in {path}; retained first value"
            )
            return
        if not previous or field == "project_name" and field not in self.profile.fact_sources:
            setattr(self.profile, field, value)
        self.profile.fact_sources.setdefault(field, []).append(self.reference(path))

    def dependencies(self, values, group, path):
        if isinstance(values, str):
            values = values.splitlines()
        if not isinstance(values, list):
            self.profile.uncertainties.append(f"Dynamic or unsupported dependencies in {path}")
            return
        for raw in values:
            if not isinstance(raw, str):
                continue
            value = re.split(r"\s+#", raw.strip(), 1)[0].strip()
            if not value or value.startswith("#"):
                continue
            # Credential-bearing/direct URLs are not copied into profiles or model context.
            if "://" in value or "${" in value or value.startswith(("-", ".", "/", "~")):
                self.profile.uncertainties.append(f"Unsupported dependency option or URL in {path}")
                continue
            bucket = self.profile.dependency_groups.setdefault(group, [])
            if value not in bucket:
                bucket.append(value)
            if group == "runtime" and value not in self.profile.dependencies:
                self.profile.dependencies.append(value)
        self.profile.fact_sources.setdefault("dependencies", []).append(self.reference(path))

    def run(self):
        for path in self.snapshot.files:
            name = PurePosixPath(path).name.lower()
            relevant = (
                path.endswith(".py")
                or name in {"pyproject.toml", "setup.cfg", "uv.lock", "pytest.ini", ".pytest.ini", "tox.ini"}
                or name.startswith(("readme", "requirements", "constraints"))
                or _is_requirements_file(path)
                or path.startswith(".github/workflows/")
            )
            if relevant:
                try:
                    self.texts[path] = self.snapshot.read(path)
                except RepositoryError:
                    self.profile.uncertainties.append(f"Not analyzed as text: {path}")
        # Root project metadata takes precedence over legacy or nested packaging files.
        if "pyproject.toml" in self.texts:
            self.pyproject("pyproject.toml")
        for path in ("setup.cfg", "pytest.ini", ".pytest.ini", "tox.ini"):
            if path in self.texts:
                self.ini(path)
        if "setup.py" in self.texts:
            self.setup_py("setup.py")
        req_paths = [path for path in sorted(self.texts) if _is_requirements_file(path)]
        req_paths.sort(key=lambda p: (0 if _classify_requirements_group(p) == "runtime" else 1, p))
        # Resolve includes before inferring install targets. A file found through
        # -c must not also become an install root merely because of its name.
        constraints = set()
        roots = {}
        for path in req_paths:
            group = _classify_requirements_group(path)
            seen = set()
            roots[path, group] = list(self.requirements(path, group, seen))
            constraints.update(src for src, role in seen if role == "constraints")
        for (path, group), entries in roots.items():
            if path in constraints and group != "constraints":
                continue
            for src, role, line in entries:
                self.dependencies([line], role, src)
        for path in sorted(self.texts):
            name = PurePosixPath(path).name.lower()
            if path.endswith(".py"):
                self.python(path)
            if name.startswith("readme") or path.startswith(".github/workflows/"):
                self.commands(path)
        if "uv.lock" in self.texts:
            self.profile.package_manager = "uv"
            self.profile.dependency_files.append("uv.lock")
            self.reference("uv.lock")
            try:
                lock = tomllib.loads(self.texts["uv.lock"])
                self.fact("python_requires", lock.get("requires-python"), "uv.lock")
            except (ValueError, TypeError):
                self.profile.uncertainties.append("Cannot parse uv.lock")
        elif self.profile.dependency_files:
            self.profile.package_manager = "pip"
        self.profile.core_directories = sorted({p.split("/")[0] for p in self.snapshot.files if "/" in p})
        self.profile.source_directories = sorted(
            {str(PurePosixPath(m.path).parent) for m in self.profile.module_map if not self.is_test(m.path)}
        )
        dirs = set()
        for path in self.snapshot.files:
            parts = PurePosixPath(path).parts
            for index, part in enumerate(parts[:-1]):
                if part in {"test", "tests", "testing"}:
                    dirs.add("/".join(parts[: index + 1]))
                    break
        self.profile.test_directories = sorted(set(self.profile.test_directories) | dirs)
        if not self.profile.python_requires:
            self.profile.uncertainties.append("Python version constraint is unknown")
        self.profile.uncertainties.append(
            "All extracted commands are candidates; target code has not been executed"
        )

    @staticmethod
    def is_test(path):
        return any(p in {"test", "tests", "testing"} for p in PurePosixPath(path).parts)

    def dependency_file(self, path):
        if path not in self.profile.dependency_files:
            self.profile.dependency_files.append(path)
        self.reference(path)

    def pyproject(self, path):
        self.dependency_file(path)
        try:
            data = tomllib.loads(self.texts[path])
            project = data.get("project", {})
            for field, key in (
                ("project_name", "name"),
                ("project_summary", "description"),
                ("python_requires", "requires-python"),
            ):
                self.fact(field, project.get(key), path)
            self.dependencies(project.get("dependencies", []), "runtime", path)
            self.dependencies(data.get("build-system", {}).get("requires", []), "build", path)
            for group, values in project.get("optional-dependencies", {}).items():
                self.dependencies(values, "optional:" + group, path)
            for group, values in data.get("dependency-groups", {}).items():
                self.dependencies(values, "group:" + group, path)
            for kind in ("scripts", "gui-scripts"):
                self.profile.entry_points.extend(f"{k} = {v}" for k, v in project.get(kind, {}).items())
            if project.get("dynamic"):
                self.profile.uncertainties.append(f"Dynamic project fields are not evaluated: {path}")
            pytest = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
            if pytest:
                self.pytest(path, pytest)
            if "poetry" in data.get("tool", {}):
                self.profile.uncertainties.append("Poetry-specific metadata is outside the pip MVP parser")
        except (ValueError, TypeError, AttributeError) as exc:
            self.profile.uncertainties.append(f"Cannot fully parse {path}: {type(exc).__name__}")

    def ini(self, path):
        config = configparser.ConfigParser(interpolation=None)
        try:
            config.read_string(self.texts[path])
            if path == "setup.cfg":
                self.dependency_file(path)
                if config.has_section("metadata"):
                    self.fact("project_name", config["metadata"].get("name"), path)
                    self.fact("project_summary", config["metadata"].get("description"), path)
                if config.has_section("options"):
                    self.fact("python_requires", config["options"].get("python_requires"), path)
                    values = config["options"].get("install_requires", "")
                    if values.strip().startswith("file:"):
                        self.profile.uncertainties.append(f"Dynamic dependency file directive in {path}")
                    else:
                        self.dependencies(values, "runtime", path)
                if config.has_section("options.extras_require"):
                    for group, values in config["options.extras_require"].items():
                        self.dependencies(values, "optional:" + group, path)
                if config.has_section("options.entry_points"):
                    for values in config["options.entry_points"].values():
                        self.profile.entry_points.extend(v.strip() for v in values.splitlines() if v.strip())
            for section in ("pytest", "tool:pytest"):
                if config.has_section(section):
                    self.pytest(path, dict(config[section]))
        except configparser.Error:
            self.profile.uncertainties.append(f"Cannot parse {path}")

    def pytest(self, path, config):
        self.reference(path)
        self.profile.pytest_config[path] = config
        paths = config.get("testpaths", [])
        if isinstance(paths, str):
            paths = paths.split()
        for test_path in paths:
            if any(p.startswith(test_path.rstrip("/") + "/") for p in self.snapshot.files):
                if test_path not in self.profile.test_directories:
                    self.profile.test_directories.append(test_path)
            else:
                self.profile.uncertainties.append(f"Declared test directory not found: {test_path} ({path})")

    def setup_py(self, path):
        self.dependency_file(path)
        try:
            tree = ast.parse(self.texts[path])
            constants = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            try:
                                value = ast.literal_eval(node.value)
                                constants[target.id] = value
                            except (ValueError, TypeError):
                                constants.pop(target.id, None)
                elif isinstance(node, ast.AugAssign | ast.AnnAssign) and isinstance(node.target, ast.Name):
                    constants.pop(node.target.id, None)
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and (
                        isinstance(call.func, ast.Name)
                        and call.func.id == "setup"
                        or isinstance(call.func, ast.Attribute)
                        and call.func.attr == "setup"
                    ):
                        self.setup_call(call, constants if isinstance(node, ast.Expr) else {}, path)
        except (SyntaxError, ValueError, RecursionError):
            self.profile.uncertainties.append(f"Cannot parse {path}")

    def setup_call(self, call, constants, path):
        for kw in call.keywords:
            try:
                value = (
                    constants[kw.value.id] if isinstance(kw.value, ast.Name) else ast.literal_eval(kw.value)
                )
            except (KeyError, ValueError, TypeError):
                self.profile.uncertainties.append(f"Dynamic setup.py field not evaluated: {kw.arg}")
                continue
            field = {
                "name": "project_name",
                "description": "project_summary",
                "python_requires": "python_requires",
            }.get(kw.arg)
            if field:
                self.fact(field, value, path)
            elif kw.arg in {"install_requires", "setup_requires", "tests_require"}:
                self.dependencies(
                    value,
                    {"install_requires": "runtime", "setup_requires": "build", "tests_require": "test"}[
                        kw.arg
                    ],
                    path,
                )
            elif kw.arg == "entry_points" and isinstance(value, dict):
                for entries in value.values():
                    if isinstance(entries, list):
                        self.profile.entry_points.extend(v for v in entries if isinstance(v, str))

    def requirements(self, path, group, seen):
        if (path, group) in seen:
            return
        seen.add((path, group))
        if path not in self.texts:
            try:
                self.texts[path] = self.snapshot.read(path)
            except RepositoryError:
                self.profile.uncertainties.append(f"Unreadable requirements include: {path}")
                return
        self.dependency_file(path)
        for line in self.texts[path].splitlines():
            match = re.match(r"^\s*(?:-r\s*|--requirement[=\s]+|-c\s*|--constraint[=\s]+)(\S+)", line)
            if match:
                target = posixpath.normpath(str(PurePosixPath(path).parent / match[1]))
                if target not in self.snapshot.files or ".." in PurePosixPath(target).parts:
                    self.profile.uncertainties.append(f"Unresolved or unsafe requirements include in {path}")
                else:
                    yield from self.requirements(
                        target,
                        "constraints" if line.lstrip().startswith(("-c", "--constraint")) else group,
                        seen,
                    )
            else:
                yield path, group, line

    def python(self, path):
        try:
            tree = ast.parse(self.texts[path])
        except (SyntaxError, ValueError, RecursionError):
            self.profile.uncertainties.append(f"Cannot parse Python AST: {path}")
            return
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append("." * node.level + (node.module or ""))
        refs = [
            self.reference(path, node.lineno)
            for node in tree.body
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        self.profile.module_map.append(
            ModuleInfo(
                path=path,
                module_name=(
                    path.removeprefix("src/") if "src/__init__.py" not in self.snapshot.files else path
                )
                .removesuffix(".py")
                .replace("/", ".")
                .removesuffix(".__init__"),
                classes=[n.name for n in tree.body if isinstance(n, ast.ClassDef)],
                functions=[
                    n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
                ],
                imports=sorted(set(imports)),
                source_refs=refs or [self.reference(path)],
            )
        )

    def commands(self, path):
        for number, raw in enumerate(self.texts[path].splitlines(), 1):
            value = raw.strip().removeprefix("$ ").removeprefix("- run: ").removeprefix("run: ")
            if (
                not value
                or "://" in value
                or "${" in value
                or any(x in value for x in ("&&", ";", "|", "`"))
                or value.endswith("\\")
            ):
                continue
            value = re.split(r"\s+#", value, 1)[0].strip()
            if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
                value = value[1:-1]
            install = re.match(
                r"^(?:(?:python\d?(?:\.\d+)?\s+-m\s+)?pip\d?\s+install\b|uv\s+(?:sync|pip install)\b)", value
            )
            test = re.match(
                r"^(?:(?:python\d?(?:\.\d+)?\s+-m\s+)?pytest\b|tox\b|uv run (?:python -m )?pytest\b)", value
            )
            if not (install or test):
                continue
            kind = "install" if install else "test"
            commands = self.profile.install_commands if install else self.profile.test_commands
            if value not in commands:
                commands.append(value)
                self.profile.command_candidates.append(
                    CandidateCommand(command=value, kind=kind, source_refs=[self.reference(path, number)])
                )
