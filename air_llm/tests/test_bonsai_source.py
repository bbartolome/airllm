from pathlib import Path

import huggingface_hub
import pytest

from airllm.bonsai_mlx.model import AirLLMBonsaiMlx
from airllm.bonsai_mlx.source import resolve_pack_dir

REPO = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
SIX = ["config.json", "generation_config.json", "model.safetensors",
       "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def _recorder(monkeypatch, returns):
    calls = []

    def fake(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(returns)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return calls


def _no_hub(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("snapshot_download must not be called")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)


def test_repo_id_downloads_only_pack_files(tiny_pack_dir, monkeypatch):
    calls = _recorder(monkeypatch, tiny_pack_dir)
    assert resolve_pack_dir(REPO, hf_token="t") == Path(tiny_pack_dir)
    assert calls == [(REPO, {"token": "t", "allow_patterns": SIX})]


def test_local_directory_never_calls_the_hub(tiny_pack_dir, monkeypatch):
    _no_hub(monkeypatch)
    assert resolve_pack_dir(tiny_pack_dir) == Path(tiny_pack_dir)


def test_incomplete_local_directory_is_not_a_repo_id(tmp_path, monkeypatch):
    _no_hub(monkeypatch)
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_pack_dir(tmp_path)


def test_incomplete_download_raises(tmp_path, monkeypatch):
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    calls = _recorder(monkeypatch, partial)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        resolve_pack_dir(REPO)
    assert len(calls) == 1


def test_class_accepts_repo_id(tiny_pack_dir, monkeypatch):
    calls = _recorder(monkeypatch, tiny_pack_dir)
    model = AirLLMBonsaiMlx(REPO)
    assert model.config.num_hidden_layers == 8
    assert len(calls) == 1
