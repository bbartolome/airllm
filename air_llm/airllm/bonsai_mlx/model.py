import numbers
import warnings

import mlx.core as mx
from mlx import nn
from transformers import AutoTokenizer

from airllm.bonsai_mlx.block import BonsaiDecoderLayer
from airllm.bonsai_mlx.cache import BonsaiCache, make_cache
from airllm.bonsai_mlx.config import load_bonsai_config
from airllm.bonsai_mlx.hadamard import HadamardQuantizedEmbedding, make_linear
from airllm.bonsai_mlx.loader import BonsaiWeights
from airllm.bonsai_mlx.sampling import load_generation_defaults, sample_next
from airllm.bonsai_mlx.source import resolve_pack_dir


def _as_mx_ids(input_ids) -> mx.array:
    if hasattr(input_ids, "detach") and hasattr(input_ids, "cpu"):  # a torch tensor; torch is not imported
        input_ids = input_ids.detach().cpu().numpy()
    return mx.array(input_ids)


def _eos_set(eos_token_id, default) -> set:
    if eos_token_id is None:
        return set(default)
    if isinstance(eos_token_id, (list, tuple)):
        return {int(t) for t in eos_token_id}
    return {int(eos_token_id)}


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
        self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)

    def make_cache(self) -> BonsaiCache:
        return make_cache(self.config)  # the module function (D9)

    def _report(self, component: str) -> None:
        if self.show_memory_util:
            import psutil
            rss_mb = psutil.Process().memory_info().rss / 2**20
            print(f"{component}: rss {rss_mb:.0f} MB", flush=True)

    def forward(self, input_ids, cache: BonsaiCache) -> mx.array:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError(f"input_ids must have shape (1, L) with L >= 1, found {tuple(input_ids.shape)}")
        L = input_ids.shape[1]
        if cache.offset > 0 and L != 1:
            raise ValueError(f"a filled cache takes one token per call, found L={L}")
        if cache.offset + L > self.config.max_position_embeddings:
            raise ValueError(f"offset {cache.offset} + L {L} exceeds max_position_embeddings "
                             f"{self.config.max_position_embeddings}")
        cfg, weights = self.config, self.weights
        hidden, vocab = cfg.hidden_size, cfg.vocab_size

        emb = HadamardQuantizedEmbedding(hidden, vocab, cfg.packed_blocks["model.embed_tokens"])
        emb.load_weights(list(weights.load("embed").items()), strict=True)
        h = emb(input_ids)
        mx.eval(h)
        self._report("embed")
        del emb

        for i in range(cfg.num_hidden_layers):
            layer = BonsaiDecoderLayer(cfg, i)
            layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
            h, cache.layers[i] = layer(h, cache.layers[i], cache.offset)
            mx.eval(h, cache.layers[i])
            self._report(f"layers.{i}")
            del layer
            mx.clear_cache()

        norm = nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)
        norm.load_weights(list(weights.load("norm").items()), strict=True)
        h = norm(h[:, -1:, :])
        mx.eval(h)  # evaluated before the module goes, so that no lazy graph keeps its weights (D12)
        self._report("norm")
        del norm

        head = make_linear(cfg.packed_blocks, "lm_head", hidden, vocab)
        head.load_weights(list(weights.load("lm_head").items()), strict=True)
        logits = head(h)[:, -1, :].astype(mx.float32)
        mx.eval(logits)
        self._report("lm_head")
        del head
        mx.clear_cache()

        cache.offset += L
        return logits

    def generate_ids(self, input_ids, max_new_tokens=20, *, do_sample=False, temperature=None,
                     top_k=None, top_p=None, eos_token_id=None, seed=None, **ignored) -> list[int]:
        ids = _as_mx_ids(input_ids)
        if ids.ndim == 1:
            ids = ids.reshape(1, ids.shape[0])
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError(f"input_ids must have shape (L,) or (1, L) with L >= 1, found {tuple(ids.shape)}")
        if not mx.issubdtype(ids.dtype, mx.integer):
            raise ValueError(f"input_ids must hold integer token ids, found {ids.dtype}")
        if (not isinstance(max_new_tokens, numbers.Integral) or isinstance(max_new_tokens, bool)
                or max_new_tokens < 1):
            raise ValueError(f"max_new_tokens must be an int >= 1, found {max_new_tokens!r}")
        unused = list(ignored)
        if not do_sample:  # the sampling arguments do nothing in greedy decoding
            unused += [name for name, value in (("temperature", temperature), ("top_k", top_k),
                                                ("top_p", top_p)) if value is not None]
        if unused:
            warnings.warn(f"AirLLMBonsaiMlx.generate_ids ignores: {', '.join(sorted(unused))}",
                          UserWarning, stacklevel=2)
        eos = _eos_set(eos_token_id, self.generation_defaults.eos_token_ids)
        if seed is not None:
            mx.random.seed(seed)
        if do_sample:
            d = self.generation_defaults
            sampling = dict(temperature=d.temperature if temperature is None else temperature,
                            top_k=d.top_k if top_k is None else top_k,
                            top_p=d.top_p if top_p is None else top_p)
        else:
            sampling = dict(temperature=0.0, top_k=0, top_p=1.0)
        cache = self.make_cache()
        logits = self.forward(ids, cache)
        out = []
        for step in range(max_new_tokens):
            tok = int(sample_next(logits, **sampling).item())
            if tok in eos:
                break
            out.append(tok)
            if step + 1 < max_new_tokens:  # no forward after the last token
                logits = self.forward(mx.array([[tok]]), cache)
        return out

    def generate(self, input_ids, max_new_tokens=20, **kwargs) -> str:
        return self.tokenizer.decode(self.generate_ids(input_ids, max_new_tokens, **kwargs),
                                     skip_special_tokens=True)
