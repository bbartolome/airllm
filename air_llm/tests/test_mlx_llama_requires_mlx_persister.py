import pytest

pytest.importorskip("mlx.core")

from airllm import airllm_base as base_module  # noqa: E402
from airllm import airllm_llama_mlx as mlx_module  # noqa: E402
from airllm.persist import model_persister as persist_module  # noqa: E402
from airllm.persist.mlx_model_persister import MlxModelPersister  # noqa: E402
from airllm.persist.model_persister import ModelPersister  # noqa: E402


class _Marker(Exception):
    """Raised by a patched split, so the constructor stops right after the persister check."""


def _raise_marker(*args, **kwargs):
    raise _Marker()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran before the persister was checked")


def test_torch_first_then_mlx_llama_raises(monkeypatch):
    # AC 1: a torch class has created the safetensors persister; the MLX class must refuse
    monkeypatch.setattr(persist_module, "model_persister", None)
    ModelPersister.require("safetensors")
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError) as info:
        mlx_module.AirLLMLlamaMlx("x")
    text = str(info.value)
    assert "mlx" in text and "safetensors" in text and "process" in text


def test_mlx_first_then_torch_raises(monkeypatch):
    # AC 2: the MLX class creates the MLX persister first; the torch base class must refuse before its split
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        mlx_module.AirLLMLlamaMlx("x")
    assert isinstance(persist_module.model_persister, MlxModelPersister)
    monkeypatch.setattr(base_module, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError, match="already uses the mlx persister"):
        base_module.AirLLMBaseModel("x")


def test_constructor_creates_mlx_persister(monkeypatch):
    # AC 3: with no persister, the constructor creates the MLX one before the split
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        mlx_module.AirLLMLlamaMlx("x")
    assert isinstance(persist_module.model_persister, MlxModelPersister)
