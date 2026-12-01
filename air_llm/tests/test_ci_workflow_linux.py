"""The Linux CI workflow is parsed here, not run. Its command is run by hand (MXP-06)."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "tests-linux.yml"


def _load():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _test_step(data):
    (job,) = data["jobs"].values()
    steps = [s for s in job["steps"] if "python -m pytest tests" in s.get("run", "")]
    assert len(steps) == 1
    return steps[0]


def test_linux_workflow_parses():
    data = _load()
    assert len(data["jobs"]) == 1
    (job,) = data["jobs"].values()
    assert job["runs-on"] == "ubuntu-latest"
    step = _test_step(data)
    assert step.get("working-directory") == "air_llm" or "cd air_llm" in step["run"]
    env = {**data.get("env", {}), **job.get("env", {}), **step.get("env", {})}
    assert env.get("HF_HUB_OFFLINE") == "1"


def test_linux_install_list_has_mlx_cpu():
    data = _load()
    (job,) = data["jobs"].values()
    assert any("mlx[cpu]" in s.get("run", "") for s in job["steps"])


def test_linux_triggers_permissions_and_offline_variables():
    data = _load()
    triggers = data[True]  # PyYAML reads the key `on` as the boolean True (YAML 1.1)
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert data["permissions"] == {"contents": "read"}
    assert _test_step(data)["env"]["TRANSFORMERS_OFFLINE"] == "1"
