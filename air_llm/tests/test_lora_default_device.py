"""LoRA classes pass device=None to the base class, which picks the best device (MTC-06, F9)."""

import inspect

import pytest

from airllm.airllm_base import AirLLMBaseModel
from airllm.airllm_lora import AirLLMLoRA, AirLLMLoRAQwen4Exp

LORA_CLASSES = (AirLLMLoRA, AirLLMLoRAQwen4Exp)


class _Stop(Exception):
    """Raised by the recorder, so the constructor stops before any work."""


def test_defaults_are_none():
    for cls in LORA_CLASSES:
        default = inspect.signature(cls.__init__).parameters["device"].default
        assert default is None, cls.__name__


def test_none_reaches_the_base_class(monkeypatch):
    seen = []

    def recorder(self, *args, **kwargs):
        seen.append(kwargs.get("device", "<missing>"))
        raise _Stop()

    monkeypatch.setattr(AirLLMBaseModel, "__init__", recorder)
    for cls in LORA_CLASSES:
        seen.clear()
        with pytest.raises(_Stop):
            cls("x")
        assert seen == [None], cls.__name__
    # an explicit device still reaches the base class unchanged (unit Decisions)
    seen.clear()
    with pytest.raises(_Stop):
        AirLLMLoRA("x", device="cpu")
    assert seen == ["cpu"]
