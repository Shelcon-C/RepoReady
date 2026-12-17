"""Dependency evidence catalog, never executes a repository's packaging code."""

from __future__ import annotations

import re
import shlex
import tomllib

from packaging.specifiers import SpecifierSet

from .environment import validate_requirement


def declared_dependencies(profile, snapshot):
    catalog = {}

    def add(requirement, path):
        try:
            value = str(validate_requirement(requirement))
        except ValueError:
            return
        catalog.setdefault(value, [])
        if path not in catalog[value]:
            catalog[value].append(path)

    for values in profile.dependency_groups.values():
        for value in values:
            for path in profile.dependency_files:
                add(value, path)
    if "pyproject.toml" in snapshot.files:
        data = tomllib.loads(snapshot.read("pyproject.toml"))
        poetry = data.get("tool", {}).get("poetry", {})
        sections = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
        sections.extend(g.get("dependencies", {}) for g in poetry.get("group", {}).values())
        for section in sections:
            for name, declaration in section.items():
                if name == "python":
                    continue
                version = declaration.get("version", "") if isinstance(declaration, dict) else declaration
                if isinstance(declaration, dict) and set(declaration) - {
                    "version",
                    "markers",
                    "extras",
                    "optional",
                }:
                    continue
                if not isinstance(version, str):
                    continue
                # Preserve PEP 440 ranges; unsupported Poetry syntax is not silently weakened.
                try:
                    version = "" if version == "*" else version
                    SpecifierSet(version)
                    extras = declaration.get("extras", []) if isinstance(declaration, dict) else []
                    markers = declaration.get("markers", "") if isinstance(declaration, dict) else ""
                    qualified = (
                        name
                        + ("[" + ",".join(extras) + "]" if extras else "")
                        + version
                        + ("; " + markers if markers else "")
                    )
                    add(qualified, "pyproject.toml")
                except ValueError:
                    continue
    for path in snapshot.files:
        if not (path.startswith(".github/workflows/") or path.lower().startswith("readme")):
            continue
        try:
            lines = snapshot.read(path).splitlines()
        except ValueError:
            continue
        for line in lines:
            match = re.search(r"\bpip\s+install\s+(.+)", line)
            if not match:
                continue
            try:
                lexer = shlex.shlex(match[1], posix=True, punctuation_chars=";&|")
                lexer.whitespace_split = True
                args = list(lexer)
            except ValueError:
                continue
            for token in args:
                if token in {"-U", "--upgrade", "--pre", "--user"}:
                    continue
                if token.startswith("-") or token in {"&&", "||", ";", "|", "&"}:
                    break
                add(token, path)
    return catalog
