# Review record: AirLLM on Apple silicon

## 1. Purpose

- This record states how the Apple silicon review was done.
- It lists what was verified, what was corrected, and what is still open.
- The current requirements are in `apple-silicon-limitations.md`.

## 2. Scope and limits

- The review ran in a Linux container on an arm64 host.
- The container has no macOS and no Metal GPU.
- Nothing was run on Apple silicon. All runtime results are open.
- The review did not change repository code. The doc and README changes are in the commit history.

## 3. Method

- Four explorer subagents read the code, packaging, tests, README, and model pack. They used Haiku with extra-high effort.
- A reviewer subagent checked each claim against the source. It used Sonnet.
- Verifier subagents re-checked the review in three rounds. They used Haiku with extra-high effort.
- An adjudicator subagent settled the disputes. It used Sonnet. In the last round, the adjudicator and the verifiers agreed on every fact.
- Sources were the repository files, PyPI metadata for wheel tags, Hugging Face configs, the Bonsai pack on disk, and `git ls-remote` for git refs.

## 4. Verified facts

| Fact | Evidence |
|---|---|
| Only Llama and Mistral pass the macOS gate. | `auto_model.py` lines 31, 69 to 73 |
| The config is fetched before the gate, with `trust_remote_code=True`. | `auto_model.py` lines 44 to 47, 68 |
| On macOS, `import airllm` needs mlx. | `__init__.py` lines 8 to 9; `airllm_llama_mlx.py` lines 11 to 12 |
| On macOS, the package exports only `AirLLMLlamaMlx` and `AutoModel`. | `__init__.py` lines 8 to 10 |
| The README quick start fails at lines 109, 133, and 138. | `README.md`; `airllm_llama_mlx.py` lines 290 to 302 |
| Compression calls `.cuda()`. | `utils.py` lines 513, 523, 118, 120, 134 to 136 |
| A batch size above 1 fails at `.item()`. | `airllm_llama_mlx.py` lines 301, 391, 399 |
| `rope_scaling` is never read. Llama 3.1 configs set it to `llama3`. | Search of `air_llm/airllm/`; the Hugging Face config of Llama 3.1 8B |
| The disk check needs 1x, 0.2813x, or 0.5x the files on disk, depending on compression. | `utils.py` lines 473 to 496, 703 to 704 |
| `delete_original` raises `FileNotFoundError` on a plain file. | `utils.py` lines 533 to 538 |
| The Bonsai pack has 22 files. Their sizes match `files.json`. | `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/files.json` |
| The Hadamard transform runs on the inputs at run time. | `runtime/runtime.py` lines 82 to 145 |
| `runtime/artifact.py` rejects schema 2. `runtime/vision_artifact.py` has no schema check. | `artifact.py` lines 81 to 85; `vision_artifact.py` lines 22 to 27 |
| The `accelerate` pin in `requirements.txt` conflicts with `setup.py` on every OS. | `requirements.txt` line 4; `setup.py` line 34 |
| The `bitsandbytes` 0.39.0 wheel holds Linux libraries only. | Wheel contents, read from PyPI |
| `sentencepiece` 0.1.99 and `scikit-learn` 1.2.2 have macOS arm64 wheels for CPython 3.8 to 3.11 only. | PyPI metadata |
| `mlx` 0.32.5 and `torch` 2.15.0 need macOS 14.0 or later. | PyPI wheel tags |
| Intel Macs have no `mlx` wheel for x86_64 macOS. | PyPI wheel tags |
| Five test modules fail at collection on macOS without mlx. | Import lines, read from the source |
| `test_automodel.py` expects class names that the code does not return. | `test_automodel.py` lines 18, 23, 24; `auto_model.py` lines 17 to 27, 57 to 59 |

The last two rows were checked by reading. They were not run.

## 5. Claims corrected during review

| Claim | Source | Result |
|---|---|---|
| `bitsandbytes` 0.39.0 has no wheel. | First explorer | Wrong. A `py3-none-any` wheel exists. |
| `sentencepiece` and `scikit-learn` have wheels for CPython 3.11 only. | Packaging explorer | Wrong. The wheels cover CPython 3.8 to 3.11. |
| The disk check needs twice the model size. | Doc, earlier version | Wrong. It needs 1x, 0.2813x, or 0.5x. It does not enforce 2x. |
| `delete_original` raises `UnboundLocalError`. | First adjudicator | Wrong. `FileNotFoundError` is correct. A string and a `Path` compare unequal, so the second remove runs on a deleted file. |
| The first layer stores float32 keys. | First adjudicator | Wrong. The first layer stores float16. Later layers store float32. |
| The Hadamard transform is undone in the weights at load time. | Doc, earlier version | Wrong. It runs on the inputs at run time. |
| A batch size above 1 "can fail". | Doc, earlier version | Corrected. It fails at line 301. |
| Llama 3.1 uses plain RoPE. | Doc, earlier version | Wrong. Its configs set `rope_scaling`. |
| The architecture check runs before any download. | Doc, earlier version | Wrong. `AutoConfig` fetches the config first. |
| Lines 575 to 577 are CUDA calls. | Doc, earlier version | Wrong. The CUDA calls are at lines 118, 120, 134 to 136, 513, and 523. |

## 6. Open items

These items need an Apple silicon host.

- The exception text for a batch size above 1.
- The KV cache dtypes of the first and later layers.
- The MLX default float dtype.
- Whether the MPS route works after a fix.
- Whether the `bitsandbytes` 0.39.0 library loads on macOS.
- Whether `sentencepiece` and `scikit-learn` build from source on Python 3.12.
- The output difference for Llama 3.1 with plain RoPE.
- The Bonsai output, compared with mlx-vlm.
- The install result on Intel.
- Peak memory and speed for the Bonsai pack and for a 70B split.

## 7. Host requirements

| Item | Requirement | Check |
|---|---|---|
| macOS | 14.0 or later | `sw_vers -productVersion` |
| CPU | Apple silicon | `sysctl -n hw.optional.arm64` prints `1` |
| Python | Native arm64 CPython 3.11 or later, in a virtual environment | `python3 -c "import platform; print(platform.machine())"` prints `arm64` |
| Rosetta | Not used | `sysctl -n sysctl.proc_translated` prints `0` |
| Build tools | Xcode Command Line Tools, for source builds | `xcode-select -p` prints a path |
| Memory | 32 GB or more advised. This is not measured. | `sysctl -n hw.memsize` |
| Disk | About 9 GB for the Bonsai pack, plus working space | `df -h .` |
| Network | Only for model downloads | Not needed for the check script |

Install these packages yourself in the virtual environment. The check script does not install them.

- `mlx`, `torch` 2.4 or later, `transformers` 4.49 to 5.x, `accelerate` 1.0 or later
- `safetensors`, `huggingface_hub`, `sentencepiece`, `tqdm`, `psutil`, `numpy`
- For tests, `pytest`

Install the package from the checkout with `pip install -e air_llm`.

## 8. Check script

`scripts/apple_silicon_check.py` checks the host, the Python environment, the packages, and the repository state.

- It installs nothing. It does not call `pip`, `brew`, or `xcode-select --install`.
- It downloads nothing and loads no model weights.
- It writes no files. Child processes disable bytecode writes, and pytest runs without its cache.

Run it from the repository root on the Mac host:

    python3 scripts/apple_silicon_check.py

Options:

- `--model-dir DIR` reads a local `config.json` and reports whether the macOS gate accepts its architecture.
- `--hash-pack` checks the SHA-256 of each Bonsai pack file. It reads about 8.6 GB.
- `--collect` runs `pytest --collect-only` on `air_llm/tests`. No tests run.

The exit status is 0 when no check fails.
