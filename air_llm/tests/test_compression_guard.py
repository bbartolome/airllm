import pytest
import torch

from airllm import airllm_base
from airllm.persist import model_persister as persist_module


class _Marker(Exception):
    """Raised by the patched split: the constructor got past the guard."""


def _raise_marker(*args, **kwargs):
    raise _Marker()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran although compression needs CUDA and CUDA is missing")


def test_no_cuda_raises():
    for compression in ("4bit", "8bit"):
        with pytest.raises(ValueError) as info:
            airllm_base.check_compression_supported(compression, False)
        for word in ("CUDA", "macOS", "compression=None"):
            assert word in str(info.value)


def test_none_and_cuda_pass():
    assert airllm_base.check_compression_supported(None, False) is None
    assert airllm_base.check_compression_supported("4bit", True) is None


def test_constructor_rejects_before_split(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _fail_split)
    for installed in (True, False):
        monkeypatch.setattr(airllm_base, "bitsandbytes_installed", installed)
        with pytest.raises(ValueError, match="CUDA"):
            airllm_base.AirLLMBaseModel("x", compression="4bit")
        # The guard runs before require("safetensors"), so no persister is created.
        assert persist_module.model_persister is None


def test_constructor_passes_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(airllm_base, "bitsandbytes_installed", True)
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        airllm_base.AirLLMBaseModel("x", compression="4bit")
