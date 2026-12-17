import json

from click.testing import CliRunner

from repoready.cli import main


def test_plan_cli_outputs_real_static_plan_and_profile(repo, tmp_path):
    output = tmp_path / "plan"
    result = CliRunner().invoke(
        main, ["plan", str(repo), "--allow-root", str(tmp_path), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    plan = json.loads((output / "environment_plan.json").read_text())
    assert plan["mode"] == "static"
    assert plan["runtime_dependencies"] == ["click>=8"]
    assert (output / "repository_profile.json").exists()
    assert not (output / "build_result.json").exists()


def test_build_rejects_modified_plan_before_docker(repo, tmp_path):
    output = tmp_path / "plan"
    runner = CliRunner()
    assert (
        runner.invoke(
            main, ["plan", str(repo), "--allow-root", str(tmp_path), "--output", str(output)]
        ).exit_code
        == 0
    )
    planpath = output / "environment_plan.json"
    plan = json.loads(planpath.read_text())
    plan["system_packages"] = ["evil;cmd"]
    planpath.write_text(json.dumps(plan))
    result = runner.invoke(
        main,
        [
            "build",
            str(repo),
            "--allow-root",
            str(tmp_path),
            "--plan",
            str(planpath),
            "--output",
            str(tmp_path / "build"),
        ],
    )
    assert result.exit_code != 0
    assert "Unsupported system package" in result.output


def test_agent_mode_requires_configuration_and_does_not_claim_static_success(repo, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = CliRunner().invoke(
        main,
        [
            "plan",
            str(repo),
            "--allow-root",
            str(tmp_path),
            "--mode",
            "agent",
            "--output",
            str(tmp_path / "agent"),
        ],
    )
    assert result.exit_code != 0
    assert "OPENAI_API_KEY" in result.output


def test_plan_output_cannot_modify_source_or_reuse_existing_directory(repo, tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        main, ["plan", str(repo), "--allow-root", str(tmp_path), "--output", str(repo / "out")]
    )
    assert result.exit_code != 0
    assert "outside the original repository" in result.output
    assert not (repo / "out").exists()
    result = runner.invoke(
        main, ["plan", str(repo), "--allow-root", str(tmp_path), "--output", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "must not already exist" in result.output


def test_recovery_agent_requires_configuration_before_building(repo, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = CliRunner().invoke(
        main,
        [
            "build",
            str(repo),
            "--allow-root",
            str(tmp_path),
            "--recover",
            "agent",
            "--output",
            str(tmp_path / "recover"),
        ],
    )
    assert result.exit_code != 0
    assert "OPENAI_API_KEY" in result.output
    assert not (tmp_path / "recover").exists()
