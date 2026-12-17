import subprocess

import pytest


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    git(path, "init", "-b", "main")
    git(path, "config", "user.name", "Test")
    git(path, "config", "user.email", "test@example.invalid")
    (path / "README.md").write_text("# Sample\n```sh\npip install -e .\npytest tests\n```\n")
    (path / "pyproject.toml").write_text("""[project]
name = "sample"
description = "A sample library"
requires-python = ">=3.11"
dependencies = ["click>=8"]
[project.optional-dependencies]
test = ["pytest>=8"]
[project.scripts]
sample = "sample:main"
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"
[tool.pytest.ini_options]
testpaths = ["tests"]
""")
    (path / "sample.py").write_text("import click\nclass App:\n    pass\ndef main():\n    pass\n")
    (path / "tests").mkdir()
    (path / "tests/test_sample.py").write_text("def test_sample():\n    assert True\n")
    git(path, "add", ".")
    git(path, "commit", "-m", "initial")
    git(path, "tag", "v1")
    return path
