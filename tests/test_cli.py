import json
from pathlib import Path

from click.testing import CliRunner
from conftest import git

from repoready.cli import main


def test_static_cli_writes_profile_and_trace_without_source_changes(repo, tmp_path):
    output = tmp_path / "output"
    before = git(repo, "status", "--porcelain")
    result = CliRunner().invoke(
        main,
        [
            "analyze",
            str(repo),
            "--ref",
            "v1",
            "--static",
            "--output",
            str(output),
            "--allow-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    profile = json.loads((output / "repository_profile.json").read_text())
    assert profile["analysis"]["mode"] == "static"
    assert profile["commit_sha"] == git(repo, "rev-parse", "v1")
    assert Path(profile["work_dir"]).is_dir()
    events = [json.loads(line) for line in (output / "analysis_trace.jsonl").read_text().splitlines()]
    assert events[-1]["status"] == "completed"
    assert events[-1]["commit_sha"] == profile["commit_sha"]
    assert git(repo, "status", "--porcelain") == before


def test_missing_model_config_is_explicit_static_fallback(repo, tmp_path, monkeypatch):
    for key in ("OPENAI_API_KEY", "REPOREADY_MODEL", "CORECODER_MODEL"):
        monkeypatch.delenv(key, raising=False)
    output = tmp_path / "output"
    result = CliRunner().invoke(
        main, ["analyze", str(repo), "--output", str(output), "--allow-root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    profile = json.loads((output / "repository_profile.json").read_text())
    assert profile["analysis"]["mode"] == "static_fallback"
    assert profile["semantic_analysis"] is None
    assert "fallback" in result.output.lower()


def test_bad_input_has_nonzero_exit_and_no_profile(tmp_path):
    output = tmp_path / "output"
    result = CliRunner().invoke(
        main, ["analyze", str(tmp_path / "missing"), "--static", "--output", str(output)]
    )
    assert result.exit_code != 0
    assert not (output / "repository_profile.json").exists()


def test_output_cannot_modify_source_repository(repo, tmp_path):
    result = CliRunner().invoke(
        main,
        ["analyze", str(repo), "--static", "--output", str(repo / "result"), "--allow-root", str(tmp_path)],
    )
    assert result.exit_code != 0
    assert not (repo / "result").exists()


def test_reused_output_with_symlinked_trace_is_rejected_before_source_write(repo, tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "analysis_trace.jsonl").symlink_to(repo / "sample.py")
    before = (repo / "sample.py").read_bytes()
    result = CliRunner().invoke(
        main, ["analyze", str(repo), "--static", "--output", str(output), "--allow-root", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert (repo / "sample.py").read_bytes() == before


def test_cli_accepts_explicit_small_model_context_and_output_budgets(repo, tmp_path):
    output = tmp_path / "small-window"
    result = CliRunner().invoke(
        main,
        [
            "analyze",
            str(repo),
            "--static",
            "--allow-root",
            str(tmp_path),
            "--output",
            str(output),
            "--context-tokens",
            "8192",
            "--max-output-tokens",
            "2048",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (output / "repository_profile.json").exists()


def test_cli_rejects_output_budget_without_context_headroom(tmp_path):
    output = tmp_path / "invalid-budget"
    result = CliRunner().invoke(
        main,
        [
            "analyze",
            str(tmp_path),
            "--static",
            "--output",
            str(output),
            "--context-tokens",
            "4096",
            "--max-output-tokens",
            "4096",
        ],
    )
    assert result.exit_code != 0
    assert "leave room" in result.output
    assert not output.exists()
