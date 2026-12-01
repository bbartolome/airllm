## Bonsai MLX

This module adds one model class, `AirLLMBonsaiMlx`, for the Ternary-Bonsai-2.5-27B MLX pack (`model_type` `prism_hadamard_qwen35`). The class reads the pack's `model.safetensors` in place, one component at a time, keeps every tensor in its stored dtype, builds each layer from packed 2-bit modules with a run-time Hadamard rotation, runs Gated DeltaNet (GDN) layers and gated full-attention layers with one cache, and generates tokens until an end-of-sequence token. `AutoModel` routes the pack to the class before any architecture check.

All code units are complete on Linux with `mlx[cpu]` and a tiny synthetic pack. The real pack on Apple silicon is checked by the `DAM` module and blocks nothing here.

**Reference.** The math is ported from mlx-vlm 0.8.1 at `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/` (read-only). Short names used in the units: `prism.py` = `prism_hadamard_qwen35/prism_hadamard_qwen35.py`, `prism/config.py` = `prism_hadamard_qwen35/config.py`, `language.py` = `qwen3_5/language.py`, `gated_delta.py` = `qwen3_5/gated_delta.py`, `qwen3_5.py` = `qwen3_5/qwen3_5.py`, `rope_utils.py`, `cache.py`, `base.py`. The new code must not import mlx-vlm. Do not use the pack's `runtime/artifact.py`; it rejects schema 2.

**Glossary.** A **component** is one unit of weights that is loaded and freed together: `embed`, `layers.<i>`, `norm` or `lm_head`. A **packed module** is a linear or embedding stored as 2-bit affine codes (`weight` U32, `scales` F16, `biases` F16) plus a `signs` vector. The **tiny pack** is the synthetic checkpoint built by BMX-02.

### Ordering

BMX-23 comes first: it creates the package file with all lazy exports and is the only unit that ever changes it. BMX-01, BMX-03, BMX-05, BMX-07, BMX-09 and BMX-12 start together after BMX-23, and BMX-02 after MXP-01. They share no file and agree only through the interfaces below. BMX-11 is the first unit that joins the two branches (weights and math): it loads every layer of the tiny pack into the layer modules with `strict=True`, so a mismatch between the fixture, the key map, the loader and the module attribute names is found there, not in the demo.

### Dependency graph

```
"MLX platform conftest (MXP-01)"
 └─ BMX-23 package __init__ with lazy exports (single owner of that file); BMX-01, 03, 05, 07, 09, 12 below need it
 ├─ BMX-01 config reader (N9, B3, B5)
 ├─ BMX-02 tiny pack fixture   (needs MXP-01 only)
 ├─ BMX-03 key map and key index (B18, F12, B11, B16)
 │    └─ BMX-04 component loader, stored dtypes (N8, N10, B9)  (needs 02, 03)      ══> phase:foundations (all four)
 ├─ BMX-05 Hadamard transform + packed linear (B10, N1)
 │    └─ BMX-06 packed embedding (N2)                                              ══> phase:packed-modules
 ├─ BMX-07 partial RoPE (B5)
 │    └─ BMX-08 gated full attention + KV state (B3, B4, B6, N3)  (needs 01, 05, 07)
 ├─ BMX-09 gated delta recurrence: step, sequential, chunked (N4, N6)
 │    └─ BMX-10 GDN layer + conv window and recurrent state (B19, N7, N3)  (needs 01, 05, 09)
 │         └─ BMX-11 MLP, decoder layer dispatch, cache (B2, N3)  (needs 04, 08, 10) ══> phase:layers
 └─ BMX-12 sampler, generation defaults, EOS set (B14, B15)
 BMX-13 class constructor, local pack source  (needs 01, 04)
  ├─ BMX-14 streaming forward: prefill and decode step  (needs 06, 11, 13)
  │    ├─ BMX-15 generate loop, EOS stop  (needs 12, 14)
  │    └─ BMX-19 parity with mlx-vlm on the tiny pack
  ├─ BMX-16 AutoModel routing, darwin export (B1, F11)
  └─ BMX-17 Hub repo id source
 BMX-18 demo gate  (needs 15, 16)                                                  ══> phase:generation, M4
 BMX-20 check script  (needs 15)
  └─ BMX-21 opt-in real-pack CPU smoke on Linux
 BMX-22 README section  (needs 18, MXP-08)
```

### Parallelism

The waves are in `units/README.md` and are advisory; only `blocked_by` makes a unit available.

- After BMX-23: BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12 in parallel, with BMX-02.
- Then BMX-04, BMX-06, BMX-08, BMX-10 in parallel; then BMX-11 and BMX-13; then BMX-14 and BMX-17, with BMX-16 once MXP-05 is merged; then BMX-15 and BMX-19; then BMX-18 and BMX-20; then BMX-21 and BMX-22.
- Chains caused by a shared file: BMX-05 → BMX-06 (`hadamard.py`); BMX-13 → BMX-14 → BMX-15 (`model.py`); BMX-13 → BMX-17 (`source.py`).

### Package layout

All new code is in `air_llm/airllm/bonsai_mlx/`. Tests are in `air_llm/tests/` and import with absolute names (`from airllm.bonsai_mlx.config import ...`).

| File | Unit | Content |
|---|---|---|
| `__init__.py` | BMX-23, and no other unit | The docstring and lazy exports (PEP 562 `__getattr__`) of every public name in this table. Importing the package imports no submodule and no `mlx` |
| `config.py` | BMX-01 | `BonsaiConfig`, `read_raw_config`, `is_bonsai_config`, `load_bonsai_config` |
| `keymap.py` | BMX-03 | `component_names`, `component_prefix`, `BonsaiKeyIndex` |
| `loader.py` | BMX-04 | `BonsaiWeights` |
| `hadamard.py` | BMX-05, BMX-06 | `hadamard_transform`, `HadamardQuantizedLinear`, `make_linear`, `HadamardQuantizedEmbedding` |
| `rope.py` | BMX-07 | `rope_inv_freq`, `apply_partial_rope` |
| `attention.py` | BMX-08 | `BonsaiAttention` |
| `gated_delta.py` | BMX-09 | `compute_g_beta`, `gated_delta_step`, `gated_delta_sequential`, `gated_delta_chunked`, `gated_delta_update` |
| `gdn.py` | BMX-10 | `BonsaiGatedRMSNorm`, `BonsaiGatedDeltaNet` |
| `block.py` | BMX-11 | `BonsaiMLP`, `BonsaiDecoderLayer` |
| `cache.py` | BMX-11 | `BonsaiCache`, `make_cache` |
| `sampling.py` | BMX-12 | `GenerationDefaults`, `load_generation_defaults`, `sample_next` |
| `source.py` | BMX-13, BMX-17 | `resolve_pack_dir` |
| `model.py` | BMX-13, BMX-14, BMX-15 | `AirLLMBonsaiMlx` |

`config.py`, `keymap.py` and `source.py` must not import `mlx`. Because `__init__.py` imports nothing eagerly (BMX-23), `airllm.auto_model` can import `airllm.bonsai_mlx.config` on a machine without MLX (BMX-16 relies on this). `tests/bonsai_fixtures.py` must not import `mlx` either.

### Shared interfaces

Each interface is written once here. A unit that implements or uses one must match it exactly.

#### I1 — Pack files and key layout (CHECKED, V15)

The class reads `config.json`, `generation_config.json`, `model.safetensors` and the tokenizer files. It does not read `hadamard.json` (the block size is in `config.json` `modules`, the signs are in `model.safetensors`; `prism.py` lines 92 to 118 and 124 to 134 do the same), `runtime/`, `mtp/` or the preprocessor files.

Keys of `model.safetensors`, with `P` = a packed module (4 keys: `P.weight` U32 `[out, in/16]`, `P.scales` F16 `[out, in/128]`, `P.biases` F16 `[out, in/128]`, `P.signs` F32 `[in]`):

| Component | Key prefix | Local names after the prefix |
|---|---|---|
| `embed` | `language_model.model.embed_tokens.` | `weight`, `scales`, `biases`, `signs` (packed, `[vocab, hidden/16]` and so on) |
| `layers.<i>`, GDN layer | `language_model.model.layers.<i>.` | `input_layernorm.weight` F32 `[hidden]`; `post_attention_layernorm.weight` F32 `[hidden]`; `linear_attn.in_proj_qkv` P (`hidden → conv_dim`); `linear_attn.in_proj_z` P (`hidden → value_dim`); `linear_attn.out_proj` P (`value_dim → hidden`); `linear_attn.in_proj_a.weight` F32 `[Hv, hidden]`; `linear_attn.in_proj_b.weight` F32 `[Hv, hidden]`; `linear_attn.conv1d.weight` F32 `[conv_dim, K, 1]`; `linear_attn.A_log` F32 `[Hv]`; `linear_attn.dt_bias` F32 `[Hv]`; `linear_attn.norm.weight` F32 `[Dv]`; `mlp.gate_proj` P (`hidden → inter`); `mlp.up_proj` P (`hidden → inter`); `mlp.down_proj` P (`inter → hidden`). 32 keys |
| `layers.<i>`, attention layer | `language_model.model.layers.<i>.` | The two layer norms and the three `mlp` modules as above; `self_attn.q_proj` P (`hidden → 2 * n_heads * head_dim`); `self_attn.k_proj` P (`hidden → n_kv * head_dim`); `self_attn.v_proj` P (`hidden → n_kv * head_dim`); `self_attn.o_proj` P (`n_heads * head_dim → hidden`); `self_attn.q_norm.weight` F32 `[head_dim]`; `self_attn.k_norm.weight` F32 `[head_dim]`. 32 keys |
| `norm` | `language_model.model.norm.` | `weight` F32 `[hidden]` |
| `lm_head` | `language_model.lm_head.` | `weight`, `scales`, `biases`, `signs` (packed, `hidden → vocab`) |
| ignored | `vision_tower.` and any key that does not start with `language_model.` | Never loaded (B11, B16) |

Component names are exactly `"embed"`, `"layers.0"` … `"layers.<n-1>"`, `"norm"`, `"lm_head"`, in this order.

The paths in `config.json` `modules` are relative to `language_model.`: `model.embed_tokens`, `model.layers.<i>.mlp.up_proj`, `lm_head`.

#### I2 — `BonsaiConfig` (BMX-01)

```python
BONSAI_MODEL_TYPE = "prism_hadamard_qwen35"

def read_raw_config(pack_dir) -> dict            # json.load(<pack_dir>/config.json); no transformers
def is_bonsai_config(raw: dict) -> bool          # raw.get("model_type") == BONSAI_MODEL_TYPE
def load_bonsai_config(pack_dir) -> "BonsaiConfig"   # BonsaiConfig.from_raw(read_raw_config(pack_dir))

@dataclass(frozen=True)
class BonsaiConfig:
    hidden_size: int                 # text_config.hidden_size           pack: 5120
    intermediate_size: int           # text_config.intermediate_size     pack: 17408
    num_hidden_layers: int           # pack: 64
    vocab_size: int                  # pack: 248320
    rms_norm_eps: float              # pack: 1e-06
    full_attention_interval: int     # pack: 4
    num_attention_heads: int         # pack: 24
    num_key_value_heads: int         # pack: 4
    head_dim: int                    # pack: 256, read, never derived (B3)
    rope_theta: float                # text_config.rope_parameters.rope_theta, pack: 1e7 (B5)
    partial_rotary_factor: float     # text_config.rope_parameters.partial_rotary_factor, pack: 0.25
    max_position_embeddings: int     # pack: 262144
    linear_num_key_heads: int        # Hk, pack: 16
    linear_num_value_heads: int      # Hv, pack: 48
    linear_key_head_dim: int         # Dk, pack: 128
    linear_value_head_dim: int       # Dv, pack: 128
    linear_conv_kernel_dim: int      # K, pack: 4
    quant_bits: int                  # 2
    quant_group_size: int            # 128
    eos_token_id: Optional[int]      # text_config.eos_token_id, pack: 248044
    packed_blocks: Mapping[str, int] # module path (I1) -> Hadamard block size, pack: 402 entries, all 1024
    embedding_paths: frozenset       # paths with "embedding": true, pack: {"model.embed_tokens"}

    @classmethod
    def from_raw(cls, raw: dict) -> "BonsaiConfig"
    def is_linear_layer(self, i: int) -> bool    # (i + 1) % full_attention_interval != 0
    @property
    def rotary_dim(self) -> int                  # int(head_dim * partial_rotary_factor), pack: 64
    @property
    def key_dim(self) -> int                     # Hk * Dk, pack: 2048
    @property
    def value_dim(self) -> int                   # Hv * Dv, pack: 6144
    @property
    def conv_dim(self) -> int                    # 2 * key_dim + value_dim, pack: 10240
```

#### I3 — Tiny pack (BMX-02)

`tests/bonsai_fixtures.py`:

```python
EOS_IDS = (248046, 248044)
TINY_TEXT_CONFIG = {   # the text_config of the tiny pack; CHECKED to run in the reference (V10)
    "model_type": "qwen3_5_text", "hidden_size": 512, "intermediate_size": 1024,
    "num_hidden_layers": 8, "full_attention_interval": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
    "linear_num_key_heads": 2, "linear_num_value_heads": 6,
    "linear_key_head_dim": 64, "linear_value_head_dim": 256, "linear_conv_kernel_dim": 4,
    "vocab_size": 248320, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096,
    "attention_bias": False, "tie_word_embeddings": False, "eos_token_id": 248044,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [6, 5, 5],   # sums to the 16 rotary pairs
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
}
TINY_BLOCK = 512

def build_tiny_pack(dst, *, seed=0, num_hidden_layers=8, with_tokenizer=True, with_vision_decoys=True) -> Path
def swap_lm_head_rows(src_pack, dst_pack, a: int, b: int) -> Path
def dequantize_np(weight_u32, scales, biases, *, group_size=128, bits=2) -> "np.ndarray"   # float32, V3 layout
def real_pack_dir() -> Optional[Path]            # BONSAI_PACK_DIR or <repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit; None when absent
```

The tiny tokenizer has a minimal chat template that renders only the message contents, so `apply_chat_template([{"role": "user", "content": "a b c"}], add_generation_prompt=True, return_tensors="np", return_dict=False)` gives `[[1, 2, 3]]`. Every chat call in this plan passes `return_dict=False`, because transformers 5.24.1 returns a dict by default.

`tests/conftest.py` gets one session fixture, `tiny_pack_dir`, that returns `build_tiny_pack(tmp_path_factory.mktemp("tiny_pack"))`. Tests must treat it as read-only.

Derived sizes of the tiny pack: rotary dim 32, `key_dim` 128, `value_dim` 1536, `conv_dim` 1792; layers 3 and 7 are attention layers; every packed input width (512, 1024, 1536) is a multiple of 128 and of the block 512.

#### I4 — Key index and loader (BMX-03, BMX-04)

```python
# keymap.py
def component_names(num_hidden_layers: int) -> list[str]         # ["embed", "layers.0", ..., "norm", "lm_head"]
def component_prefix(component: str) -> str                      # I1 table, with the trailing dot

class BonsaiKeyIndex:
    @classmethod
    def from_keys(cls, keys, num_hidden_layers: int) -> "BonsaiKeyIndex"
    components: list[str]
    ignored: list[str]                                           # sorted full keys that are never loaded
    def keys_for(self, component: str) -> dict[str, str]         # local name -> full key

# loader.py
class BonsaiWeights:
    @classmethod
    def open(cls, pack_dir, config: BonsaiConfig) -> "BonsaiWeights"   # reads the safetensors header only
    index: BonsaiKeyIndex
    path: Path                                                   # <pack_dir>/model.safetensors
    def load(self, component: str) -> dict[str, mx.array]        # local name -> array in its stored dtype, evaluated
```

#### I5 — Packed modules (BMX-05, BMX-06)

```python
def hadamard_transform(x, block: int, signs, *, inverse: bool = False) -> mx.array    # same shape and dtype as x

class HadamardQuantizedLinear(nn.Module):
    def __init__(self, input_dims: int, output_dims: int, block: int, *, bits: int = 2, group_size: int = 128)
    # parameters, all frozen: weight uint32 (output_dims, input_dims // 16), scales float16 (output_dims, input_dims // 128),
    # biases float16 (same), signs float32 (input_dims,) only when block != 0
    def __call__(self, x) -> mx.array            # (..., input_dims) -> (..., output_dims)

class HadamardQuantizedEmbedding(HadamardQuantizedLinear):
    # input_dims = hidden width, output_dims = vocab rows
    def __call__(self, indices) -> mx.array      # (...,) int -> (..., input_dims) float16
    def as_linear(self, x) -> mx.array

def make_linear(packed_blocks: Mapping[str, int], path: str, input_dims: int, output_dims: int) -> nn.Module
    # HadamardQuantizedLinear(input_dims, output_dims, packed_blocks[path]) when path is in packed_blocks,
    # else nn.Linear(input_dims, output_dims, bias=False).
    # path is the I1 module path, e.g. "model.layers.3.self_attn.q_proj". Callers pass config.packed_blocks.
```

#### I6 — Layer state and cache (BMX-08, BMX-10, BMX-11)

Layers are functional over their state: they take the old state and return the new one. Batch size is 1.

```python
KVState  = tuple[mx.array, mx.array]   # (keys, values), each (1, n_kv, T, head_dim); keys are stored after q/k norm and RoPE
GDNState = tuple[mx.array, mx.array]   # (conv_window (1, K - 1, conv_dim), state (1, Hv, Dv, Dk) float32)

# attention.py
class BonsaiAttention(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int)
    # attributes named as in I1: q_proj, k_proj, v_proj, o_proj, q_norm, k_norm
    def __call__(self, x, state: Optional[KVState], offset: int) -> tuple[mx.array, KVState]

# gdn.py
class BonsaiGatedDeltaNet(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int)
    # attributes named as in I1: in_proj_qkv, in_proj_z, out_proj, in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norm
    def __call__(self, x, state: Optional[GDNState]) -> tuple[mx.array, GDNState]

# block.py
class BonsaiDecoderLayer(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int)
    is_linear: bool
    # attributes named as in I1: input_layernorm, post_attention_layernorm, mlp, and linear_attn or self_attn
    def __call__(self, x, state, offset: int) -> tuple[mx.array, object]

# cache.py
@dataclass
class BonsaiCache:
    layers: list                 # one entry per layer: None (empty), a KVState or a GDNState
    offset: int = 0              # number of tokens already processed
def make_cache(config: BonsaiConfig) -> BonsaiCache
```

`x` is `(1, L, hidden)`. Allowed calls: an empty state with `L >= 1` (prefill), or a filled state with `L == 1` (decode). A filled state with `L > 1` raises `ValueError`. `offset` is the position of the first token of `x`. Every projection of a layer is built with `make_linear` (I5), so the manifest in `config.json` decides which modules are packed.

#### I7 — Sampling and generation defaults (BMX-12)

```python
@dataclass(frozen=True)
class GenerationDefaults:
    eos_token_ids: tuple[int, ...]   # pack: (248046, 248044)
    do_sample: bool                  # pack: True. Informational only: never used as the default of generate (OP1)
    temperature: float               # pack: 1.0
    top_k: int                       # pack: 20
    top_p: float                     # pack: 0.95

def load_generation_defaults(pack_dir, config_eos_token_id=None) -> GenerationDefaults
def sample_next(logits, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0) -> mx.array   # logits (1, V) -> (1,) int
```

#### I8 — The class (BMX-13, BMX-14, BMX-15)

```python
class AirLLMBonsaiMlx:
    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=None,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=False, test_nonlayered=False, show_memory_util=False,
                 delete_original=False)
    model_local_path: Path
    config: BonsaiConfig
    weights: BonsaiWeights
    tokenizer                                   # transformers tokenizer
    generation_defaults: GenerationDefaults     # set by BMX-15
    def make_cache(self) -> BonsaiCache                                    # BMX-14
    def forward(self, input_ids, cache: BonsaiCache) -> mx.array           # BMX-14: (1, L) -> logits (1, vocab) of the last position
    def generate_ids(self, input_ids, max_new_tokens=20, **kwargs) -> list[int]   # BMX-15
    def generate(self, input_ids, max_new_tokens=20, **kwargs) -> str             # BMX-15
```

The constructor signature has the same parameter names as `AirLLMLlamaMlx.__init__` (CHECKED: `air_llm/airllm/airllm_llama_mlx.py` lines 233 to 236), so `AutoModel.from_pretrained(path, **kwargs)` works for both.

### Cross-cutting decisions

- **No split, no persister.** The class reads `model.safetensors` in place with `safetensors.safe_open` and a key filter. It does not call `find_or_create_local_splitted_path`, `split_and_save_layers` or `ModelPersister`, and it writes nothing into the pack directory. Source: N10 ("Use `safe_open` or a key filter"), F12, F13, N8. CHECKED: the global text replacement is in `air_llm/airllm/persist/mlx_model_persister.py` lines 16 to 55 and the float16 cast is at line 79; the whole-file reload is in `air_llm/airllm/utils.py` lines 787 to 803. Decision OP5.
- **Stored dtypes are kept.** U32 stays U32, F16 stays F16, F32 stays F32 (N8, B9, N6). Nothing is cast when it is loaded. Activation dtypes follow from the MLX ops (V3, V4): the embedding returns float16; after the first layer norm the residual stream is float32. Units must not add casts that the reference does not have.
- **No norm offset.** Norm weights are used as stored (B8; `prism.py` lines 121 to 123; `qwen3_5.py` lines 36 to 46).
- **Text only.** No vision tower, no multi-token prediction head, no mRoPE (B7, B11, B16).
- **Greedy by default (OP1).** `generate` and `generate_ids` have a caller argument `do_sample` whose default is False. The pack's `generation_config.json` sets `do_sample` to true; the class does **not** read that value as a default. Only a caller's `do_sample=True` turns sampling on, and then `temperature`, `top_k` and `top_p` default to the file's values.
- **Batch size 1.** A batch above 1 raises `ValueError`. No padding masks (OP10).
- **Streaming per token.** `forward` loads each component, uses it, and drops it; nothing but the cache survives the call (doc section 5.1; OP4).
- **No Metal-only code.** Every op used must run on the CPU backend. The Metal kernels of `gated_delta.py` lines 17 to 252 and 298 to 356 are not ported (OP3).
- **Block sizes** follow the reference: `block in (0, 512, 1024, 2048, 4096)` and `input_dims % block == 0`, `input_dims % 128 == 0` (`prism.py` lines 31 to 34). The pack uses 1024; the tiny pack uses 512.
- **Errors** are plain `ValueError`, `FileNotFoundError` and `ImportError` with a message that names the file, key or field.

### Testing principles

- Each unit has its own test file `air_llm/tests/test_bonsai_<topic>.py`. Math units compare against a NumPy reference written in the test from the formulas in the unit, never against mlx-vlm (only BMX-19 imports mlx-vlm).
- Tests that need weights use the `tiny_pack_dir` fixture. Tests tagged `linux-local (pack)` call `real_pack_dir()` and `pytest.skip` when it returns `None`; each test case reads at most one component of the real pack.
- Tolerances: packed linear against NumPy `<= 2e-2` absolute for float16 inputs and `<= 1e-3` for float32; recurrence chunked against sequential `<= 1e-4` relative; prefill against prefill plus decode `<= 1e-3` relative on the layer output and the same argmax on logits.
- Parity bars, one per comparison. Tiny pack against mlx-vlm on the same CPU backend: `1e-3` of the max absolute logit and equal greedy tokens; owned by BMX-19. Real pack against mlx-vlm on Metal: equal ids and the reported logits within 0.05 absolute (`--logit-tol`); owned by BMX-20 and applied by DAM-02. The second is wider because the two sides then use different code paths (Metal kernels in the reference, ops in this port).
- No test may write inside the repository. Use `tmp_path` or `tmp_path_factory`.
- No test may use the network.

### Out of scope

- Vision input, video input, mRoPE, the MTP head, speculative decoding, batched generation, left padding.
- A Metal kernel for the GDN recurrence, a resident-layers mode, prefetching, chunked prefill across calls.
- Changing `AirLLMLlamaMlx`, `MlxModelPersister`, `utils.py`, `airllm_base.py` or `airllm_lora.py`.
- Converting other Qwen3.5 checkpoints. Only schema 2 `prism_hadamard_qwen35` packs are accepted.
