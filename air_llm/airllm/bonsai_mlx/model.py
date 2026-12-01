import warnings

from transformers import AutoTokenizer

from airllm.bonsai_mlx.config import load_bonsai_config
from airllm.bonsai_mlx.loader import BonsaiWeights
from airllm.bonsai_mlx.source import resolve_pack_dir


class AirLLMBonsaiMlx:
    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=None,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=False, test_nonlayered=False, show_memory_util=False,
                 delete_original=False):
        if compression is not None:
            raise ValueError("the Bonsai pack is already 2-bit; compression is not supported")
        if delete_original:
            raise ValueError("the pack is read in place and is never deleted")
        ignored = {"device": device is not None, "dtype": dtype is not None,
                   "layer_shards_saving_path": layer_shards_saving_path is not None,
                   "prefetching": bool(prefetching), "test_nonlayered": bool(test_nonlayered)}
        for name, is_ignored in ignored.items():
            if is_ignored:
                warnings.warn(f"AirLLMBonsaiMlx ignores {name}: the argument has no effect here",
                              UserWarning, stacklevel=2)
        self.hf_token = hf_token
        self.show_memory_util = show_memory_util
        self.profiling_mode = profiling_mode
        self.max_seq_len = max_seq_len
        self.model_local_path = resolve_pack_dir(model_local_path_or_repo_id, hf_token=hf_token)
        self.config = load_bonsai_config(self.model_local_path)
        self.weights = BonsaiWeights.open(self.model_local_path, self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_local_path), token=hf_token)
