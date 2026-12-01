"""The macOS CI workflow is parsed here, not run. Its first run on GitHub is DAM-08 (MXP-07)."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "tests-macos.yml"


def _load():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(data):
    (job,) = data["jobs"].values()
    return job["steps"]


def _run_texts(data):
    return [s.get("run", "") for s in _steps(data)]


def _test_step(data):
    steps = [s for s in _steps(data) if "python -m pytest tests" in s.get("run", "")]
    assert len(steps) == 1
    return steps[0]


def test_macos_workflow_parses():
    data = _load()
    assert len(data["jobs"]) == 1
    (job,) = data["jobs"].values()
    assert job["runs-on"].startswith("macos-")
    assert any("platform.machine()" in t and "arm64" in t for t in _run_texts(data))
    assert not any("pip install -e" in t for t in _run_texts(data))
    _test_step(data)


def test_declared_dependencies_step():
    data = _load()
    steps = [s for s in _steps(data) if "install ./air_llm" in s.get("run", "")]
    assert len(steps) == 1
    step, text = steps[0], steps[0]["run"]
    assert step["name"] == "declared-dependencies"
    assert 'pip" install ./air_llm' in text or "pip install ./air_llm" in text
    assert "RUNNER_TEMP" in text
    assert "import mlx.core" in text
    install_lines = [line for line in text.splitlines() if "install" in line]
    assert not any("mlx" in line for line in install_lines)


def test_macos_triggers_permissions_and_offline_variables():
    data = _load()
    triggers = data[True]  # PyYAML reads the key `on` as the boolean True (YAML 1.1)
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert data["permissions"] == {"contents": "read"}
    env = _test_step(data)["env"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
