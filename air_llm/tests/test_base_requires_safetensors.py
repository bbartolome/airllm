import pytest

from airllm import airllm_base
from airllm.persist import model_persister as persist_module
from airllm.persist.safetensor_model_persister import SafetensorModelPersister


class _Split(Exception):
    """Raised by the patched split, so the constructor stops right after the persister check."""


def _raise_split(*args, **kwargs):
    raise _Split()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran before the persister was checked")


def test_constructor_requires_safetensors(monkeypatch):
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_split)
    with pytest.raises(_Split):
        airllm_base.AirLLMBaseModel("x")
    assert isinstance(persist_module.model_persister, SafetensorModelPersister)


def test_conflict_raises_before_split(monkeypatch):
    pytest.importorskip("mlx.core")
    from airllm.persist.mlx_model_persister import MlxModelPersister

    monkeypatch.setattr(persist_module, "model_persister", MlxModelPersister())
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError):
        airllm_base.AirLLMBaseModel("x")


def test_constructor_does_not_use_the_platform_default(monkeypatch):
    pytest.importorskip("mlx.core")
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(persist_module, "persister_kind_for", lambda platform: "mlx")
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_split)
    with pytest.raises(_Split):
        airllm_base.AirLLMBaseModel("x")
    assert isinstance(persist_module.model_persister, SafetensorModelPersister)
