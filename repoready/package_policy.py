"""Static package input checks. Build hooks still execute only in the Docker sandbox."""

from __future__ import annotations

import ast
import configparser
import posixpath
import tomllib

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version


def compatible_minor(minor, constraint):
    spec = SpecifierSet(constraint or "")
    prefix = tuple(map(int, minor.split(".")))
    patches = {0, 999999}
    for item in spec:
        try:
            release = Version(item.version.rstrip(".*")).release
        except InvalidVersion:
            continue
        if release[:2] == prefix:
            patch = release[2] if len(release) > 2 else 0
            patches.update({max(0, patch - 1), patch, patch + 1})
    return any(Version(f"{minor}.{patch}") in spec for patch in patches)


def validate_package_inputs(snapshot, validate_requirement):
    """Reject visible unsupported declarations, including ones omitted by the fact extractor.

    This is not an interpreter for arbitrary setup.py/backend hooks. Those may
    download or execute code under the explicit build network/resource policy.
    """
    seen = set()

    def requirements(path):
        path = posixpath.normpath(path)
        if path in seen:
            return
        seen.add(path)
        for line in snapshot.read(path).replace("\\\n", "").splitlines():
            line = line.split(" #", 1)[0].strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("-r ", "--requirement ", "-c ", "--constraint ")):
                requirements(posixpath.join(posixpath.dirname(path), line.split(maxsplit=1)[1]))
            else:
                validate_requirement(line)

    def values(items):
        if isinstance(items, str):
            items = items.splitlines()
        if not isinstance(items, list):
            raise ValueError("Unsupported dependency declaration structure")
        for item in items:
            validate_requirement(item)

    if "pyproject.toml" in snapshot.files:
        try:
            data = tomllib.loads(snapshot.read("pyproject.toml"))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError("Invalid pyproject.toml cannot be safely planned") from exc
        project = data.get("project", {})
        values(project.get("dependencies", []))
        values(data.get("build-system", {}).get("requires", []))
        for dependencies in project.get("optional-dependencies", {}).values():
            values(dependencies)
        setuptools = data.get("tool", {}).get("setuptools", {})
        for declaration in setuptools.get("dynamic", {}).values():
            if isinstance(declaration, dict) and "file" in declaration:
                paths = declaration["file"]
                for path in [paths] if isinstance(paths, str) else paths:
                    # Only dependency file directives, not README/version files.
                    if declaration is setuptools.get("dynamic", {}).get("dependencies"):
                        requirements(path)
        poetry = data.get("tool", {}).get("poetry", {})
        sections = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
        sections.extend(group.get("dependencies", {}) for group in poetry.get("group", {}).values())
        for section in sections:
            for dependency in section.values():
                if isinstance(dependency, dict) and set(dependency) & {"git", "path", "url"}:
                    raise ValueError("URL, VCS and local Poetry dependencies are unsupported")
    if "setup.cfg" in snapshot.files:
        config = configparser.ConfigParser(interpolation=None)
        config.read_string(snapshot.read("setup.cfg"))
        for section in ("options", "options.extras_require"):
            for key, value in config[section].items() if config.has_section(section) else []:
                if section == "options.extras_require" or key in {
                    "install_requires",
                    "setup_requires",
                    "tests_require",
                }:
                    if value.strip().startswith("file:"):
                        for path in value.split(":", 1)[1].split(","):
                            requirements(path.strip())
                    else:
                        values([line.strip() for line in value.splitlines() if line.strip()])
    if "setup.py" in snapshot.files:
        try:
            tree = ast.parse(snapshot.read("setup.py"))
        except SyntaxError:
            tree = ast.Module(body=[], type_ignores=[])
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and (
                isinstance(call.func, ast.Name)
                and call.func.id == "setup"
                or isinstance(call.func, ast.Attribute)
                and call.func.attr == "setup"
            ):
                for keyword in call.keywords:
                    if keyword.arg in {
                        "install_requires",
                        "setup_requires",
                        "tests_require",
                        "extras_require",
                    }:
                        try:
                            declaration = ast.literal_eval(keyword.value)
                        except (ValueError, TypeError):
                            continue
                        if isinstance(declaration, dict):
                            for dependencies in declaration.values():
                                values(dependencies)
                        else:
                            values(declaration)
