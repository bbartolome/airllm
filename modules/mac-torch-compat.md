## Mac torch compat

This module handles the four failures of `docs/apple-silicon-limitations.md` that concern the PyTorch classes on a Mac and had no unit: F1 (the PyTorch MPS route cannot be reached), F3 (compression calls `.cuda()`), F9 (the LoRA classes are not exported on macOS and default to `cuda:0`) and F10 (`inference_example.py` fails at import on macOS). The owner decided that they get units; this replaces the earlier choice under OP6.

The module is independent of the Bonsai demo. None of its units is in the blocker closure of BMX-18, and it adds no blocker to any BMX, LMX or MXP unit. It waits for BMX-16, BMX-22 and LMX-06 only because of file order.

### Chosen behaviour

| Failure | Option | Units | Reason |
|---|---|---|---|
| F1 | Fix the route, opt-in | MTC-01, MTC-02, MTC-03, MTC-05, MTC-09 | The torch classes already pick MPS (`default_device`). Three things block them on macOS: the platform-wide MLX persister, the missing exports, and the `AutoModel` gate. The default stays MLX, because the MPS route has never been run |
| F3 | Reject with a clear error | MTC-04 | Compression needs CUDA and `bitsandbytes`; a quantizer without CUDA would be new functionality |
| F9 | Fix | MTC-02 (export), MTC-06 (default device) | Importing the classes needs no CUDA; the base class already has a device default that works |
| F10 | Fix the script | MTC-07 | It is the only example file; `AutoModel` works on both systems |
| all | Document | MTC-08 | The README must say what is experimental |

### Ordering

MTC-01, MTC-06 and MTC-07 have no blockers. MTC-03 and MTC-04 form a chain on `airllm_base.py`. MTC-02 and MTC-05 change files that BMX-16 changes (`airllm/__init__.py`, `auto_model.py`), so they come after it; that is the only link to the Bonsai module, and it is a file order, not a use of Bonsai code. MTC-08 comes after BMX-22 for the same reason (`README.md`), and MTC-09 comes after LMX-06 (`airllm_llama_mlx.py`).

### Dependency graph

```
MTC-01 persister kind and ModelPersister.require (F1)
 └─ MTC-03 torch base class requires the safetensors persister (F1)
      └─ MTC-04 compression without CUDA is rejected early (F3)
MTC-02 torch and LoRA classes exported on macOS (F1, F9, F10)   (after MXP-05 and BMX-16: same file)
 └─ MTC-05 AutoModel backend="torch" on macOS (F1)   (needs 02, 03; after BMX-16: same file)   ══> phase:torch-route
MTC-06 LoRA default device None (F9)
MTC-07 inference_example.py through AutoModel (F10)
MTC-09 MLX Llama class requires the MLX persister (F1)   (needs 01; after LMX-06: same file)
MTC-08 README: PyTorch backend on macOS (needs 04, 05, 06, 07, 09; after BMX-22: same file)    ══> phase:torch-guards
```

### Parallelism

The waves are in `units/README.md` and are advisory. What may run together follows from `blocked_by` and from the rule that two units with a common file are never parallel.

### Shared interfaces

#### K1 — Persister kind (MTC-01)

```python
# air_llm/airllm/persist/model_persister.py
def persister_kind_for(platform: str) -> str          # "mlx" for "darwin", else "safetensors"
class ModelPersister:
    @classmethod
    def get_model_persister(cls)                       # unchanged: the platform's kind when none exists
    @classmethod
    def require(cls, kind: str)                        # "mlx" | "safetensors"; RuntimeError when the other kind is active
```

#### K2 — Exports (MTC-02)

```python
# air_llm/airllm/_exports.py
def export_torch_classes(namespace: dict, package: str) -> None
```

#### K3 — AutoModel keyword (MTC-05)

`AutoModel.from_pretrained(path, backend=None | "mlx" | "torch", **kwargs)`. The keyword is consumed by `AutoModel`; no model class receives it.

### Cross-cutting decisions

- **The macOS default stays MLX.** The torch route is opt-in (`backend="torch"`) and is called experimental until DAM-09 has a result.
- **One backend per process, checked in both directions.** The torch base class requires the safetensors persister (MTC-03) and the MLX Llama class requires the MLX persister (MTC-09). Mixing is refused with `RuntimeError` whichever class comes first.
- **Importable by name, default unchanged.** After MTC-02 the torch and LoRA classes can be imported from `airllm` on darwin. `AutoModel`'s default on a Mac stays MLX; the torch classes are used only with `backend="torch"` or when a user constructs one by name. The Bonsai class uses no persister and is not affected.
- **No change to `utils.py` or any `bonsai_mlx` file.** One file is shared with the LMX module: `airllm_llama_mlx.py`, changed by MTC-09 after LMX-06 (one statement in the constructor). The files shared with BMX units are `auto_model.py`, `airllm/__init__.py` and `README.md`.
- **Platform-dependent code is tested through arguments** (`persister_kind_for(platform)`, `check_compression_supported(compression, cuda_available)`, `main(platform)`), or through `monkeypatch` of `auto_model.is_on_mac_os`. No test re-imports the package in the test process under a patched platform. One test of MTC-01 sets `sys.platform` with `monkeypatch` for a single call of `get_model_persister()`, which reads the platform at call time. One test of MTC-02 imports the package once in a fresh subprocess with the platform patched to darwin.
- **Nothing here is verified on a Mac.** Each fix has a deferred check: DAM-09 (the MPS route) and DAM-10 (exports, compression error, example script, LoRA).

### Open points

All three are decided in `plans/DECISIONS.md` (Navigator decisions, delegated by the owner).

| ID | Question | Decision |
|---|---|---|
| MTC-OP1 | One persister per process, or one per model object? | Decided: one per process, checked in both directions (MTC-03 and MTC-09). Mixing raises whichever class comes first |
| MTC-OP2 | On macOS, should `AutoModel` fall back to the torch classes when the MLX gate rejects an architecture? | Decided: no automatic fallback. The gate error names `backend="torch"`. Revisit after DAM-09, and only with evidence |
| MTC-OP3 | Is rejecting compression on a Mac enough for F3, or is a CUDA-free quantizer wanted? | Decided: rejected with a clear error, not ported |

### Out of scope

- A CUDA-free compression path. LoRA training correctness on MPS. Performance of the torch route on MPS.
- Changing the persisters themselves, or `utils.py`.
