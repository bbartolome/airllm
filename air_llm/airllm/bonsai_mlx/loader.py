from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
from safetensors import safe_open

from airllm.bonsai_mlx.keymap import BonsaiKeyIndex

if TYPE_CHECKING:
    from airllm.bonsai_mlx.config import BonsaiConfig


def _check_arrays(arrays, full_keys):  # arrays are evaluated; no file is open here
    for local, a in arrays.items():
        full = full_keys[local]
        if local == "signs" or local.endswith(".signs"):
            if not mx.all((a == 1) | (a == -1)).item():
                raise ValueError(f"{full}: Hadamard signs must contain only -1 and +1")
        elif local in ("scales", "biases") or local.endswith((".scales", ".biases")):
            if a.dtype != mx.float16:
                raise ValueError(f"{full}: scales and biases must be float16, found {a.dtype}")
        elif local == "weight" or local.endswith(".weight"):
            if local[: -len("weight")] + "scales" in arrays and a.dtype != mx.uint32:
                raise ValueError(f"{full}: a packed weight must be uint32, found {a.dtype}")


class BonsaiWeights:
    def __init__(self, path, index):
        self.path = path
        self.index = index

    @classmethod
    def open(cls, pack_dir, config):  # config: BonsaiConfig, only .num_hidden_layers is read
        path = Path(pack_dir) / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"no model.safetensors in {pack_dir}")
        with safe_open(str(path), framework="numpy") as handle:
            keys = list(handle.keys())  # the header only; no tensor is read
        return cls(path, BonsaiKeyIndex.from_keys(keys, config.num_hidden_layers))

    def _read_tensor(self, handle, full_key):  # the single read point, so that tests can count reads
        return handle.get_tensor(full_key)

    def load(self, component):
        full_keys = self.index.keys_for(component)  # KeyError for an unknown component
        arrays = {}
        with safe_open(str(self.path), framework="mlx") as handle:
            for local, full in full_keys.items():
                arrays[local] = self._read_tensor(handle, full)
            mx.eval(*arrays.values())  # materialised before the file is closed
        _check_arrays(arrays, full_keys)
        return arrays
