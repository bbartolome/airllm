import importlib
from pathlib import Path
import huggingface_hub
from transformers import AutoConfig
from sys import platform
from .bonsai_mlx.config import is_bonsai_config, read_raw_config

is_on_mac_os = False

if platform == "darwin":
    is_on_mac_os = True

if is_on_mac_os:
    from airllm import AirLLMLlamaMlx

# Architectures that need a dedicated AirLLM subclass because of a non-standard module layout
# (custom remote-code models). Everything else uses the generic AirLLMBaseModel, which streams any
# standard *ForCausalLM (model.model.layers + lm_head / norm) and lets transformers own the
# forward pass, so newly released architectures work without code changes.
ARCH_OVERRIDES = {
    "ChatGLMModel": "AirLLMChatGLM",
    "ChatGLMForConditionalGeneration": "AirLLMChatGLM",
    "QWenLMHeadModel": "AirLLMQWen",
    "BaichuanForCausalLM": "AirLLMBaichuan",
    "BaiChuanForCausalLM": "AirLLMBaichuan",
    "InternLMForCausalLM": "AirLLMInternLM",
    "KimiK3ForConditionalGeneration": "AirLLMKimiK3",
    "Qwen3_5ForConditionalGeneration": "AirLLMQwen3_5",
    "Qwen4ExpForConditionalGeneration": "AirLLMQwen4Exp",
}

# On macOS every model goes through AirLLMLlamaMlx, an MLX port of the Llama decoder block, so only
# checkpoints with that layout can run there. Mistral uses the same block and weight names.
MLX_ARCHITECTURES = {"LlamaForCausalLM", "MistralForCausalLM"}


def _bonsai_class():
    try:
        from .bonsai_mlx.model import AirLLMBonsaiMlx
    except ImportError as exc:
        raise ImportError(
            "the Bonsai pack needs MLX; install mlx on Apple silicon or mlx[cpu] on Linux"
        ) from exc
    return AirLLMBonsaiMlx


def _is_local_bonsai_pack(path) -> bool:
    if not Path(path).is_dir() or not (Path(path) / "config.json").is_file():
        return False
    try:
        return is_bonsai_config(read_raw_config(path))
    except (OSError, ValueError):  # a JSON error is a ValueError; a read error is an OSError
        return False


def _is_bonsai_repo(repo_id, kwargs) -> bool:
    if Path(repo_id).is_dir():  # a local directory is never a repo id
        return False
    try:
        local = huggingface_hub.hf_hub_download(repo_id, "config.json", token=kwargs.get("hf_token"))
        return is_bonsai_config(read_raw_config(Path(local).parent))
    except Exception:  # the caller re-raises the original error
        return False


def _refuse_torch_for_bonsai(backend) -> None:
    if backend == "torch":
        raise ValueError(
            'the Bonsai pack runs only on MLX: pass backend=None or backend="mlx" for this checkpoint'
        )


class AutoModel:
    def __init__(self):
        raise EnvironmentError(
            "AutoModel is designed to be instantiated "
            "using the `AutoModel.from_pretrained(pretrained_model_name_or_path)` method."
        )

    @classmethod
    def get_architecture(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        if 'hf_token' in kwargs:
            config = AutoConfig.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True,
                                                token=kwargs['hf_token'])
        else:
            config = AutoConfig.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True)

        architectures = getattr(config, "architectures", None) or []
        return architectures[0] if architectures else ""

    @classmethod
    def get_module_class(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        arch = AutoModel.get_architecture(pretrained_model_name_or_path, *inputs, **kwargs)

        cls_name = ARCH_OVERRIDES.get(arch)
        if cls_name is None:
            print(f"using generic AirLLM streaming model for architecture: {arch or 'unknown'}")
            cls_name = "AirLLMBaseModel"
        return "airllm", cls_name

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        # The keyword is consumed here, first, so that no model class receives it.
        backend = kwargs.pop("backend", None)
        # Checked before any file is read and before any lookup runs.
        if backend not in (None, "mlx", "torch"):
            raise ValueError(f'backend must be None, "mlx" or "torch", not {backend!r}')

        # The Bonsai pack is routed first, before any architecture lookup.
        if _is_local_bonsai_pack(pretrained_model_name_or_path):
            _refuse_torch_for_bonsai(backend)
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)

        # backend="torch" skips the MLX gate on every system and takes the generic path below.
        if is_on_mac_os and backend != "torch":
            # Check this before AirLLMLlamaMlx downloads and splits the whole checkpoint, otherwise an
            # unsupported model only fails (or gives garbage) after that is done.
            bonsai = False
            try:
                arch = AutoModel.get_architecture(pretrained_model_name_or_path, *inputs, **kwargs)
            except Exception:
                bonsai = _is_bonsai_repo(pretrained_model_name_or_path, kwargs)
                if not bonsai:
                    raise  # the original exception object
            if bonsai:
                return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)
            if arch and arch not in MLX_ARCHITECTURES:
                raise ValueError(
                    f"{arch} is not supported on macOS yet. The macOS backend (MLX) only runs "
                    f"Llama-style models: {', '.join(sorted(MLX_ARCHITECTURES))}. "
                    'To use the PyTorch classes on the MPS device instead, pass backend="torch" '
                    "(experimental)."
                )
            return AirLLMLlamaMlx(pretrained_model_name_or_path, *inputs, **kwargs)

        bonsai = False
        try:
            module, class_name = AutoModel.get_module_class(pretrained_model_name_or_path, *inputs, **kwargs)
        except Exception:
            bonsai = _is_bonsai_repo(pretrained_model_name_or_path, kwargs)
            if not bonsai:
                raise  # the original exception object
        if bonsai:
            _refuse_torch_for_bonsai(backend)
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)
        if backend == "mlx":
            raise ValueError(
                'backend="mlx" needs macOS and a Llama-style model; on this system use '
                'backend=None or backend="torch"'
            )
        module = importlib.import_module(module)
        class_ = getattr(module, class_name)
        return class_(pretrained_model_name_or_path, *inputs, **kwargs)
