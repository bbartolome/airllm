import warnings as _warnings


def export_torch_classes(namespace: dict, package: str) -> None:
    # Core entry points. These have no model-specific optional dependencies, so a plain
    # `import airllm` always works as long as torch/transformers are installed.
    from .airllm_base import AirLLMBaseModel
    from .auto_model import AutoModel
    from .utils import split_and_save_layers
    from .utils import NotEnoughSpaceException

    namespace["AirLLMBaseModel"] = AirLLMBaseModel
    namespace["AutoModel"] = AutoModel
    namespace["split_and_save_layers"] = split_and_save_layers
    namespace["NotEnoughSpaceException"] = NotEnoughSpaceException

    # Dedicated subclasses for a handful of custom-architecture models. Import them defensively
    # so a missing optional dependency for one niche family never breaks the whole package.
    for _name, _module in (
        ("AirLLMLlama2", ".airllm"),
        ("AirLLMChatGLM", ".airllm_chatglm"),
        ("AirLLMQWen", ".airllm_qwen"),
        ("AirLLMQWen2", ".airllm_qwen2"),
        ("AirLLMBaichuan", ".airllm_baichuan"),
        ("AirLLMInternLM", ".airllm_internlm"),
        ("AirLLMMistral", ".airllm_mistral"),
        ("AirLLMMixtral", ".airllm_mixtral"),
        ("AirLLMKimiK3", ".airllm_kimi_k3"),
        ("AirLLMQwen3_5", ".airllm_qwen3_5"),
        ("AirLLMQwen4Exp", ".airllm_qwen4_exp"),
        ("AirLLMLoRA", ".airllm_lora"),
        ("AirLLMLoRAQwen4Exp", ".airllm_lora"),
    ):
        try:
            _mod = __import__(package + _module, fromlist=[_name])
            namespace[_name] = getattr(_mod, _name)
        except Exception as _e:  # noqa: BLE001 - optional family, keep package importable
            _warnings.warn(
                f"airllm: optional model class {_name} is unavailable ({_e}). "
                f"This only affects that specific model family; the generic streaming path still works."
            )
