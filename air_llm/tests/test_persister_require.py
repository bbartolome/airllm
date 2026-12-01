"""Persister kind by request: ModelPersister.require and one backend per process."""
import sys

import pytest

from ..airllm.persist import model_persister as persist_module
from ..airllm.persist.model_persister import ModelPersister, persister_kind_for
from ..airllm.persist.safetensor_model_persister import SafetensorModelPersister


def test_kind_for_platform():
    assert persister_kind_for("darwin") == "mlx"
    assert persister_kind_for("linux") == "safetensors"
    assert persister_kind_for("win32") == "safetensors"


def test_require_creates(monkeypatch):
    monkeypatch.setattr(persist_module, "model_persister", None)
    first = ModelPersister.require("safetensors")
    assert isinstance(first, SafetensorModelPersister)
    assert ModelPersister.require("safetensors") is first


def test_require_conflict_raises(monkeypatch):
    existing = SafetensorModelPersister()
    monkeypatch.setattr(persist_module, "model_persister", existing)
    with pytest.raises(RuntimeError) as excinfo:
        ModelPersister.require("mlx")
    message = str(excinfo.value)
    assert "mlx" in message
    assert "safetensors" in message
    assert "process" in message
    assert persist_module.model_persister is existing


def test_require_mlx(monkeypatch):
    pytest.importorskip("mlx.core")
    from ..airllm.persist.mlx_model_persister import MlxModelPersister

    monkeypatch.setattr(persist_module, "model_persister", None)
    assert isinstance(ModelPersister.require("mlx"), MlxModelPersister)


def test_require_invalid_kind(monkeypatch):
    monkeypatch.setattr(persist_module, "model_persister", None)
    with pytest.raises(ValueError):
        ModelPersister.require("torch")
    assert persist_module.model_persister is None


def test_darwin_branch_of_get_model_persister(monkeypatch):
    pytest.importorskip("mlx.core")
    from ..airllm.persist.mlx_model_persister import MlxModelPersister

    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert isinstance(ModelPersister.get_model_persister(), MlxModelPersister)


def test_unknown_persister_class(monkeypatch):
    class Other:
        pass

    other = Other()
    monkeypatch.setattr(persist_module, "model_persister", other)
    with pytest.raises(RuntimeError) as excinfo:
        ModelPersister.require("safetensors")
    assert "Other" in str(excinfo.value)
    assert persist_module.model_persister is other


def test_get_model_persister_unchanged(monkeypatch):
    monkeypatch.setattr(persist_module, "model_persister", None)
    assert isinstance(ModelPersister.get_model_persister(), SafetensorModelPersister)
