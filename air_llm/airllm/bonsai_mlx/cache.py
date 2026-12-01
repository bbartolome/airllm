"""Cache of the Bonsai decoder: one state per layer and the position (I6; N3)."""

from dataclasses import dataclass

from airllm.bonsai_mlx.config import BonsaiConfig


@dataclass
class BonsaiCache:
    layers: list
    offset: int = 0


def make_cache(config: BonsaiConfig) -> BonsaiCache:
    return BonsaiCache(layers=[None] * config.num_hidden_layers)
