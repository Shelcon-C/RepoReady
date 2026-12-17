"""Unit tests for Phase 05 ContainerShell and ContainerBashTool."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from repoready.container_shell import ContainerBashTool, ContainerShell
from repoready.schemas import WorkspaceManifest

IMG = "sha256:" + "4" * 64


def test_container_shell_executes_and_writes_trace(tmp_path):
    ws = tmp_path / "workspace"
    (ws / ".repoready").mkdir(parents=True)
    manifest = WorkspaceManifest(
        commit_sha="a" * 40,
        image_id=IMG,
        environment_plan_hash="b" * 64,
        verification_report_hash="c" * 64,
        readiness="READY",
        delivery_status="DELIVERED",
    )
    (ws / ".repoready" / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    fake_container = MagicMock()
    fake_container.exec_run.return_value = MagicMock(exit_code=0, output=(b"2 passed\n", b""))
    fake_client = MagicMock()
    fake_client.containers.run.return_value = fake_container

    trace_file = tmp_path / "downstream_trace.jsonl"
    with ContainerShell.from_workspace(ws, trace_path=trace_file, client=fake_client) as shell:
        tool = ContainerBashTool(shell)
        assert tool.name == "bash"
        assert "command" in tool.schema()["function"]["parameters"]["properties"]
        out = tool.execute(command="pytest tests")
        assert "exit_code: 0" in out
        assert "2 passed" in out

    fake_container.remove.assert_called_once_with(force=True)
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["command"] == "pytest tests"
    assert lines[0]["exit_code"] == 0


def test_container_shell_from_blank_image_uses_network_and_base_image(tmp_path):
    ws = tmp_path / "raw_repo"
    ws.mkdir()
    fake_container = MagicMock()
    fake_client = MagicMock()
    fake_client.containers.run.return_value = fake_container

    with ContainerShell.from_blank_image(ws, base_image="python:3.12-slim-bookworm", client=fake_client):
        pass
    kwargs = fake_client.containers.run.call_args.kwargs
    assert kwargs["image"] == "python:3.12-slim-bookworm"
    assert kwargs["network_mode"] == "bridge"
    fake_container.remove.assert_called_once_with(force=True)


def test_container_shell_requires_manifest_for_workspace_mode(tmp_path):
    ws = tmp_path / "empty_ws"
    ws.mkdir()
    with pytest.raises(ValueError, match="Missing workspace manifest"):
        ContainerShell.from_workspace(ws)
