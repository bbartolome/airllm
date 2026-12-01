
import argparse
import json
import time
import gc
import inspect
import math
import numbers
import warnings
from tqdm import tqdm
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from .persist import ModelPersister
import psutil
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, AutoModel, GenerationMixin, GenerationConfig
from .utils import clean_memory, load_layer, \
    find_or_create_local_splitted_path



@dataclass
class ModelArgs:
    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    rope_theta: float
    rope_traditional: bool = True
    rope_scaling: Optional[dict] = None
    attention_bias: bool = False
    mlp_bias: bool = False

def sanitize_config(config, weights=None):
    config.pop("model_type", None)
    n_heads = config["n_heads"] if 'n_heads' in config else config['num_attention_heads']
    if "n_kv_heads" not in config:
        config["n_kv_heads"] = n_heads
    if "head_dim" not in config:
        config["head_dim"] = config["dim"] // n_heads
    #if "hidden_dim" not in config:
    #    config["hidden_dim"] = weights["layers.0.feed_forward.w1.weight"].shape[0]
    #if config.get("vocab_size", -1) < 0:
    #    config["vocab_size"] = weights["output.weight"].shape[-1]
    if "rope_theta" not in config:
        config["rope_theta"] = 10000
    unused = ["multiple_of", "ffn_dim_multiplier"]
    for k in unused:
        config.pop(k, None)
    return config

def llama3_rope_inv_freqs(head_dim, base, rope_scaling):
    """Inverse frequencies (radians per position) of rope_type llama3, one per rotated pair (L12).

    The same rule as transformers' _compute_llama3_parameters; the tests compare the two.
    """
    factor = rope_scaling["factor"]
    low_freq_factor = rope_scaling["low_freq_factor"]
    high_freq_factor = rope_scaling["high_freq_factor"]
    orig = rope_scaling["original_max_position_embeddings"]
    low_wavelen = orig / low_freq_factor
    high_wavelen = orig / high_freq_factor
    out = []
    for i in range(head_dim // 2):
        inv = 1.0 / base ** (2 * i / head_dim)
        wavelen = 2 * math.pi / inv
        if wavelen > low_wavelen:
            out.append(inv / factor)
        elif wavelen < high_wavelen:
            out.append(inv)
        else:
            smooth = (orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out.append((1 - smooth) * inv / factor + smooth * inv)
    return out


def _rope_scaling_from_config(config):
    """The llama3 scaling dict of the config, or None for plain RoPE (L12)."""
    scaling = getattr(config, "rope_scaling", None)
    if not isinstance(scaling, dict):
        scaling = getattr(config, "rope_parameters", None)
    if not isinstance(scaling, dict):
        return None
    rope_type = scaling.get("rope_type", scaling.get("type", "default"))
    if rope_type in (None, "default"):
        return None
    if rope_type != "llama3":
        warnings.warn(f"rope_type {rope_type!r} is not supported; plain RoPE is used",
                      UserWarning, stacklevel=3)
        return None
    scaling = dict(scaling)
    if "original_max_position_embeddings" not in scaling:
        scaling["original_max_position_embeddings"] = getattr(config, "max_position_embeddings", None)
    return scaling

def get_model_args_from_config(config):
    params = {}
    params["dim"] = config.hidden_size
    params["hidden_dim"] = config.intermediate_size
    params["n_heads"] = config.num_attention_heads
    if hasattr(config, "num_key_value_heads"):
        params["n_kv_heads"] = config.num_key_value_heads
    params["n_layers"] = config.num_hidden_layers
    params["vocab_size"] = config.vocab_size
    params["norm_eps"] = config.rms_norm_eps
    params["rope_traditional"] = False
    # FIX #368: respect rope_theta from the HF config instead of always
    # falling back to 10000 in sanitize_config(). Llama 3.x ships
    # rope_theta=500000; ignoring it corrupts all outputs.
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is None:
        # transformers >= 5 keeps rope_theta only in config.rope_parameters (L1)
        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            rope_theta = rope_parameters.get("rope_theta")
    if rope_theta is None:
        warnings.warn(
            "rope_theta was not found in the config (neither the top level nor rope_parameters); using 10000",
            UserWarning,
            stacklevel=2,
        )
        rope_theta = 10000
    params["rope_theta"] = rope_theta
    params["rope_scaling"] = _rope_scaling_from_config(config)
    params["attention_bias"] = getattr(config, "attention_bias", False)
    params["mlp_bias"] = getattr(config, "mlp_bias", False)

    sconfig = sanitize_config(params)

    # quantization = config.pop("quantization", None)
    model_args = ModelArgs(**sconfig)
    return model_args

class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def _norm(self, x):
        return x * mx.rsqrt(x.square().mean(-1, keepdims=True) + self.eps)

    def __call__(self, x):
        output = self._norm(x.astype(mx.float32)).astype(x.dtype)
        return self.weight * output


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.n_heads: int = args.n_heads
        self.n_kv_heads: int = args.n_kv_heads

        self.repeats = self.n_heads // self.n_kv_heads

        self.scale = self.args.head_dim**-0.5

        self.wq = nn.Linear(args.dim, args.n_heads * args.head_dim, bias=args.attention_bias)
        self.wk = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=args.attention_bias)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=args.attention_bias)
        self.wo = nn.Linear(args.n_heads * args.head_dim, args.dim, bias=args.attention_bias)
        scaling = args.rope_scaling
        if scaling is not None and scaling.get("rope_type") == "llama3":
            # nn.RoPE takes wavelengths in freqs, so pass 1 / inv_freq (V18); base is ignored then (P-3)
            if "freqs" not in inspect.signature(nn.RoPE.__init__).parameters:
                raise RuntimeError("llama3 rope_scaling needs an mlx whose nn.RoPE accepts freqs "
                                   "(checked with mlx 0.32.5)")
            inv = llama3_rope_inv_freqs(args.head_dim, args.rope_theta, scaling)
            self.rope = nn.RoPE(args.head_dim, traditional=args.rope_traditional,
                                base=args.rope_theta, freqs=mx.array([1.0 / f for f in inv]))
        else:
            self.rope = nn.RoPE(
                args.head_dim, traditional=args.rope_traditional, base=args.rope_theta
            )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.wq(x), self.wk(x), self.wv(x)

        # Prepare the queries, keys and values for the attention computation
        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        def repeat(a):
            a = mx.concatenate([mx.expand_dims(a, 2)] * self.repeats, axis=2)
            return a.reshape([B, self.n_heads, L, -1])

        keys, values = map(repeat, (keys, values))

        if cache is not None:
            key_cache, value_cache = cache
            queries = self.rope(queries, offset=key_cache.shape[2])
            keys = self.rope(keys, offset=key_cache.shape[2])
            keys = mx.concatenate([key_cache, keys], axis=2)
            values = mx.concatenate([value_cache, values], axis=2)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        scores = (queries * self.scale) @ keys.transpose(0, 1, 3, 2)
        if mask is not None:
            scores += mask
        scores = mx.softmax(scores.astype(mx.float32), axis=-1).astype(scores.dtype)
        output = (scores @ values).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.wo(output), (keys, values)


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.w1 = nn.Linear(args.dim, args.hidden_dim, bias=args.mlp_bias)
        self.w2 = nn.Linear(args.hidden_dim, args.dim, bias=args.mlp_bias)
        self.w3 = nn.Linear(args.dim, args.hidden_dim, bias=args.mlp_bias)

    def __call__(self, x) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args=args)
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.args = args

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        r, cache = self.attention(self.attention_norm(x), mask, cache)
        h = x + r
        r = self.feed_forward(self.ffn_norm(h))
        out = h + r
        return out, cache

def sample(logits, temperature=0):
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    else:
        return mx.random.categorical(logits * (1 / temperature))


def _coerce_to_mlx_array(x):
    """Convert common tokenizer outputs to an MLX array of shape (batch, length) for embedding lookup.

    A one-dimensional prompt gets a leading batch axis (L4). Any other rank than 2 raises ValueError.
    """
    if not isinstance(x, mx.array):
        try:
            import torch
        except ImportError:
            torch = None

        if torch is not None and isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()

        x = mx.array(x)
    if x.ndim == 1:
        x = mx.expand_dims(x, 0)
    elif x.ndim != 2:
        raise ValueError(f"the prompt must have shape (length,) or (1, length), found {x.shape}")
    return x


def _layer_weights(loaded, layer_index):
    """The weights of one decoder layer from what load_model returned for its shard (L10).

    tree_unflatten makes a list padded with {} up to the largest index, so entry layer_index is
    the layer when the shard was written with the global layer index, as the split does. A dict
    keyed by the index as a string is read by key. Otherwise the list's only non-empty entry is used.
    """
    layers = loaded["layers"]
    if isinstance(layers, dict):
        return layers[str(layer_index)]
    if len(layers) > layer_index and layers[layer_index]:
        return layers[layer_index]
    non_empty = [entry for entry in layers if entry]
    if len(non_empty) != 1:
        raise ValueError(f"expected the weights of layer {layer_index}, found {len(non_empty)} non-empty entries")
    return non_empty[0]


class AirLLMLlamaMlx:

    # customize layer names here
    def set_layer_names_dict(self):
        self.layer_names_dict = {'embed': 'model.embed_tokens',
                       'layer_prefix': 'model.layers',
                       'norm': 'model.norm',
                       'lm_head': 'lm_head',}


    def record_memory(self, msg=None):
        if not self.show_memory_util:
            return

        available = psutil.virtual_memory().available / 1024 / 1024
        if self.least_available is None:
            self.least_available = available
        else:
            self.least_available = min(available, self.least_available)

        consumed = self.initial_available - available
        max_consumed = self.initial_available - self.least_available

        print(f"[{msg}] - available mem: {available:.02f}mb, consumed: {consumed:.02f}mb, least available:{available:.02f}mb, max consumed: {max_consumed:.02f}mb")

    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=512,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=True, test_nonlayered=False, show_memory_util=False,
                 delete_original=False):
        # P14: the split calls .cuda() for compression, so refuse before any download or split
        if compression is not None:
            raise ValueError("AirLLMLlamaMlx does not support compression: the split needs CUDA (.cuda()). "
                             "Pass compression=None.")
        # L8: MLX chooses the device and keeps the stored dtype, so these arguments have no effect
        if device is not None:
            warnings.warn("AirLLMLlamaMlx ignores device: MLX chooses the device; the argument has no effect here",
                          UserWarning, stacklevel=2)
        if dtype is not None:
            warnings.warn("AirLLMLlamaMlx ignores dtype: the weights keep the dtype they were stored with; "
                          "the argument has no effect here", UserWarning, stacklevel=2)

        self.hf_token = hf_token
        self.set_layer_names_dict()
        self.test_nonlayered = test_nonlayered
        self.show_memory_util = show_memory_util
        self.least_available = None
        self.initial_available = psutil.virtual_memory().available / 1024 / 1024


        # One backend per process (MTC-OP1): this class splits and loads through the MLX persister.
        ModelPersister.require("mlx")


        self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(model_local_path_or_repo_id,
                                                                                         layer_shards_saving_path,
                                                                                         compression=compression,
                                                                                         layer_names=self.layer_names_dict,
                                                                                         hf_token=hf_token,
                                                                                         delete_original=delete_original)
        if hf_token is not None:
            self.config = AutoConfig.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            self.config = AutoConfig.from_pretrained(self.model_local_path, trust_remote_code=True)


        self.model_args = get_model_args_from_config(self.config)

        self.layer_names = [self.layer_names_dict['embed']] + \
                           [f'{self.layer_names_dict["layer_prefix"]}.{i}' for i in range(self.model_args.n_layers)] + \
                           [self.layer_names_dict['norm'], self.layer_names_dict['lm_head']]

        self.tokenizer = self.get_tokenizer(hf_token=hf_token)


    def load_lm_head_weights(self):
        """Return the weights for the output projection.

        Models with tied input/output embeddings (config.tie_word_embeddings) have no lm_head
        entry in the checkpoint, so the splitter writes no lm_head shard for them. In that case
        the output projection shares the token embedding matrix, so load it from the embed shard.
        """
        persister = ModelPersister.get_model_persister()
        lm_head_shard = Path(self.checkpoint_path) / (self.layer_names_dict['lm_head'] + ".mlx.npz")
        if lm_head_shard.exists():
            return persister.load_model(self.layer_names_dict['lm_head'], self.checkpoint_path)['output']
        if not getattr(self.config, "tie_word_embeddings", False):
            raise FileNotFoundError(f"lm_head shard not found: {lm_head_shard}")
        return persister.load_model(self.layer_names_dict['embed'], self.checkpoint_path)['tok_embeddings']

    def get_tokenizer(self, hf_token=None):
        if hf_token is not None:
            return AutoTokenizer.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            return AutoTokenizer.from_pretrained(self.model_local_path, trust_remote_code=True)


    def generate(self, x, temperature=0, max_new_tokens=20, **kwargs):
        # L11: checked before any shard is read (model_generate reads only when it is iterated)
        if (not isinstance(max_new_tokens, numbers.Integral) or isinstance(max_new_tokens, bool)
                or max_new_tokens < 1):
            raise ValueError(f"max_new_tokens must be an int >= 1, found {max_new_tokens!r}")
        x = _coerce_to_mlx_array(x)
        tokens = []
        for token in self.model_generate(x, temperature=temperature):
            tokens.append(token)


            if len(tokens) >= max_new_tokens:
                break


        s = self.tokenizer.decode([t.item() for t in tokens])
        return s

    def model_generate(self, x, temperature=0, max_new_tokens=None):
        cache = []
        TEST_NO_LAYERED = True

        # Make an additive causal mask. We will need that to process the prompt.
        mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])

        # First we process the prompt x the same was as in __call__ but
        # save the caches in cache

        self.record_memory('before_tok_embeddings')
        self.tok_embeddings = nn.Embedding(self.model_args.vocab_size, self.model_args.dim)
        #w0 = self.tok_embeddings.weight[0][0]

        self.record_memory('before_loading_tok')
        update_weights = ModelPersister.get_model_persister().load_model(self.layer_names_dict['embed'], self.checkpoint_path)

        self.record_memory('after_loading_tok')
        self.tok_embeddings.update(update_weights['tok_embeddings'])
        # L3: the mask takes the dtype of the loaded embedding (float16), so it does not promote the residual stream
        mask = mask.astype(self.tok_embeddings.weight.dtype)
        #w1 = self.tok_embeddings.weight[0][0]

        #assert w0 != w1, f"weight should change after updates, weights: {update_weights}"

        x = self.tok_embeddings(x)
        # force execution
        mx.eval(x)

        if not self.test_nonlayered:

            del self.tok_embeddings
            gc.collect()
        else:
            print(f"self.test_nonlayered:{self.test_nonlayered}, save layers")
            self.layers = []

        self.record_memory('after_tok_embeddings')
        #for l in self.layers:

        for il in tqdm(range(self.model_args.n_layers), desc='running layers'):
            self.record_memory(f'before layer {il}')
            l = TransformerBlock(args=self.model_args)
            l.update(
                _layer_weights(ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{il}',
                                                                     self.checkpoint_path), il)
            )

            x, c = l(x, mask=mask)
            # force execution
            mx.eval(x)
            # We store the per layer cache in a simple python list
            cache.append(c)

            if not self.test_nonlayered:
                del l
                gc.collect()
            else:
                self.layers.append(l)
            self.record_memory(f'after layer {il}')

        self.record_memory('before_norm')
        self.norm = RMSNorm(self.model_args.dim, eps=self.model_args.norm_eps)
        self.norm.update(
            ModelPersister.get_model_persister().load_model(self.layer_names_dict['norm'], self.checkpoint_path)['norm']
        )
        x = self.norm(x)
        # force execution
        mx.eval(x)
        if not self.test_nonlayered:
            del self.norm
            gc.collect()
        self.record_memory('after_norm')

        # We only care about the last logits that generate the next token
        self.record_memory('before_lmhead')
        self.output = nn.Linear(self.model_args.dim, self.model_args.vocab_size, bias=False)
        self.output.update(
            self.load_lm_head_weights()
        )
        y = self.output(x[:, -1])
        # force execution
        mx.eval(y)

        if not self.test_nonlayered:
            del self.output
            gc.collect()
        self.record_memory('after_lmhead')
        y = sample(y)


        # y now has size [1]
        # Since MLX is lazily evaluated nothing is computed yet.
        # Calling y.item() would force the computation to happen at
        # this point but we can also choose not to do that and let the
        # user choose when to start the computation.
        yield y



        # Now we parsed the prompt and generated the first token we
        # need to feed it back into the model and loop to generate the
        # rest.
        while True:
            # Unsqueezing the last dimension to add a sequence length
            # dimension of 1
            x = y[:, None]

            if not self.test_nonlayered:
                self.record_memory('before_tok_embeddings')
                self.tok_embeddings = nn.Embedding(self.model_args.vocab_size, self.model_args.dim)
                #w0 = self.tok_embeddings.weight[0][0]
                self.tok_embeddings.update(
                    ModelPersister.get_model_persister().load_model(self.layer_names_dict['embed'], self.checkpoint_path)['tok_embeddings'])
                #w1 = self.tok_embeddings.weight[0][0]

                #assert w0 != w1, f"weight should change after updates."
            x = self.tok_embeddings(x)

            # force execution
            mx.eval(x)
            if not self.test_nonlayered:
                del self.tok_embeddings
                gc.collect()
            self.record_memory('after_tok_embeddings')

            for i in tqdm(range(len(cache)), desc='running layers'):
                self.record_memory(f'before layer {il}')
                # We are overwriting the arrays in the cache list. When
                # the computation will happen, MLX will be discarding the
                # old cache the moment it is not needed anymore.

                if not self.test_nonlayered:
                    l = TransformerBlock(args=self.model_args)
                    l.update(_layer_weights(ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{i}',
                                                                             self.checkpoint_path), i))
                else:
                    l = self.layers[i]

                x, cache[i] = l(x, mask=None, cache=cache[i])
                # force execution
                mx.eval(x)
                if not self.test_nonlayered:
                    del l
                    gc.collect()
                self.record_memory(f'after layer {il}')

            self.record_memory('before_norm')
            if not self.test_nonlayered:
                self.norm = RMSNorm(self.model_args.dim, eps=self.model_args.norm_eps)
                self.norm.update(ModelPersister.get_model_persister().load_model(self.layer_names_dict['norm'], self.checkpoint_path)['norm'])
            x = self.norm(x)
            # force execution
            mx.eval(x)

            if not self.test_nonlayered:
                del self.norm
                gc.collect()

            self.record_memory('after_norm')

            if not self.test_nonlayered:
                self.output = nn.Linear(self.model_args.dim, self.model_args.vocab_size, bias=False)
                self.output.update(self.load_lm_head_weights())
            y = sample(self.output(x[:, -1]))

            # force execution
            mx.eval(y)
            if not self.test_nonlayered:
                del self.output
                gc.collect()

            self.record_memory('after_lmhead')
            yield y
