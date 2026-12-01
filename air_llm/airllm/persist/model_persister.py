import sys

model_persister = None

_KIND_OF_CLASS = {"MlxModelPersister": "mlx", "SafetensorModelPersister": "safetensors"}


def persister_kind_for(platform: str) -> str:
    return "mlx" if platform == "darwin" else "safetensors"


def _kind_of(persister) -> str:
    name = type(persister).__name__
    if name not in _KIND_OF_CLASS:
        raise RuntimeError(
            f"The active persister is of class {name}, which is not a known persister kind "
            "(MlxModelPersister or SafetensorModelPersister)."
        )
    return _KIND_OF_CLASS[name]


def _new_persister(kind: str):
    global model_persister
    if kind == "mlx":
        from .mlx_model_persister import MlxModelPersister
        model_persister = MlxModelPersister()
    else:
        from .safetensor_model_persister import SafetensorModelPersister
        model_persister = SafetensorModelPersister()
    return model_persister


class ModelPersister:
    def __init__(self):
        pass

    @classmethod
    def get_model_persister(cls):
        if model_persister is not None:
            return model_persister
        return _new_persister(persister_kind_for(sys.platform))

    @classmethod
    def require(cls, kind: str):
        if kind not in ("mlx", "safetensors"):
            raise ValueError(f"unknown persister kind {kind!r}; use 'mlx' or 'safetensors'")
        if model_persister is None:
            return _new_persister(kind)
        active = _kind_of(model_persister)
        if active != kind:
            raise RuntimeError(
                f"This process already uses the {active} persister, and one process can use "
                f"one backend only, so the {kind} persister cannot be used here. Start a new "
                f"process to use the {kind} backend."
            )
        return model_persister

    def model_persist_exist(self, layer_name, saving_path):
        pass

    def persist_model(self, state_dict, layer_name, path):
        pass

    def load_model(self, layer_name, path):
        pass
