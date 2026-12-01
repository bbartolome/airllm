"""Check script for the Bonsai MLX class: first-step logits, generated ids, times and peak memory.

Usage, from the repository root:
    python scripts/bonsai_check.py [--pack DIR] [--prompt TEXT] [--raw] [--prompt-tokens N]
        [--max-new-tokens N] [--show-top N] [--json PATH] [--compare-mlx-vlm] [--logit-tol X]

Exit status:
    0  ran (and matched, when compared)
    1  mismatch with the mlx-vlm reference (first-step argmax, ids or logits)
    2  the reference failed (mlx_vlm missing, or it could not load or run the pack); argparse errors
    3  the pack directory or the input is wrong, or the own run failed

The script never samples and never writes a file unless --json is given.
"""
import argparse
import importlib.metadata
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
AIR_LLM = REPO / "air_llm"
sys.path.insert(0, str(AIR_LLM))

from airllm.bonsai_mlx.model import AirLLMBonsaiMlx  # noqa: E402

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_LOGIT_TOL = 0.05


def _default_pack() -> Path:
    env = os.environ.get("BONSAI_PACK_DIR")
    return Path(env) if env else REPO / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit"


def _top(logits_row, n):
    """The n largest logits as [token_id, logit]. A stable sort, so ties go to the lower index."""
    row = np.array(logits_row, dtype=np.float32).reshape(-1)
    order = np.argsort(-row, kind="stable")[:n]
    return [[int(i), float(row[i])] for i in order]


def _greedy(first_logits, feed, max_new_tokens, eos):
    """The stop rule of generate_ids: a token in eos ends the loop and is not returned,
    and there is no forward after the last token. Returns (ids, stopped_at_eos)."""
    ids, logits, stopped = [], first_logits, False
    for step in range(max_new_tokens):
        tok = int(mx.argmax(logits, axis=-1).item())
        if tok in eos:
            stopped = True
            break
        ids.append(tok)
        if step + 1 < max_new_tokens:
            logits = feed(tok)
    return ids, stopped


def _raw_ids(model, text) -> list:
    return np.asarray(model.tokenizer(text, return_tensors="np")["input_ids"]).reshape(-1).tolist()


def _prompt_tokens(model, args) -> list:
    if args.prompt_tokens is not None:  # always the raw tokenization, repeated and cut (D6)
        base = _raw_ids(model, args.prompt)
        if not base:
            raise ValueError("the prompt has no tokens")
        ids = (base * (args.prompt_tokens // len(base) + 1))[:args.prompt_tokens]
    elif args.raw:
        ids = _raw_ids(model, args.prompt)
    else:
        ids = np.asarray(model.tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
            return_tensors="np", return_dict=False)).reshape(-1).tolist()
    if not ids:
        raise ValueError("the prompt has no tokens")
    return [int(t) for t in ids]


def _own_run(model, token_list, max_new_tokens, show_top, eos) -> dict:
    cache = model.make_cache()
    prompt = mx.array(np.asarray([token_list], dtype=np.int64))
    t0 = time.perf_counter()
    logits = model.forward(prompt, cache)  # evaluates the logits (model.py line 104)
    prefill_seconds = time.perf_counter() - t0
    first_top = _top(logits, show_top)

    decode_times = []

    def feed(tok):
        t = time.perf_counter()
        out = model.forward(mx.array([[tok]]), cache)
        decode_times.append(time.perf_counter() - t)
        return out

    ids, stopped = _greedy(logits, feed, max_new_tokens, eos)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 1024  # bytes on macOS, kB on Linux
    return {
        "first_step_top": first_top,
        "generated_ids": ids,
        "generated_text": model.tokenizer.decode(ids, skip_special_tokens=True),
        "stopped_at_eos": stopped,
        "prefill_seconds": prefill_seconds,
        "decode_seconds_per_token": float(np.mean(decode_times)) if decode_times else None,
        "peak_rss_mb": float(peak_rss_mb),
        "mlx_peak_memory_mb": float(mx.get_peak_memory() / 2**20),
    }


def reference_run(pack_dir, token_ids, max_new_tokens, show_top, eos_token_ids) -> dict:
    """The mlx-vlm side: greedy, with the same stop rule as the own run. The only mlx_vlm import."""
    import mlx_vlm

    model, _processor = mlx_vlm.load(str(pack_dir))
    lm = model.language_model
    cache = lm.make_cache()
    prompt = mx.array(np.asarray([token_ids], dtype=np.int64))
    logits = lm(prompt, cache=cache).logits[:, -1, :].astype(mx.float32)
    mx.eval(logits)
    first_top = _top(logits, show_top)

    def feed(tok):
        out = lm(mx.array([[tok]]), cache=cache).logits[:, -1, :].astype(mx.float32)
        mx.eval(out)
        return out

    ids, _ = _greedy(logits, feed, max_new_tokens, set(eos_token_ids))
    return {"ids": ids, "first_step_top": first_top}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", default=None,
                   help="pack directory (default: BONSAI_PACK_DIR, else <repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt text")
    p.add_argument("--raw", action="store_true",
                   help="tokenize the prompt directly, without the chat template")
    p.add_argument("--prompt-tokens", type=int, default=None,
                   help="use N tokens made by repeating the tokenized prompt (overrides the prompt)")
    p.add_argument("--max-new-tokens", type=int, default=20, help="greedy decoding length (default 20)")
    p.add_argument("--show-top", type=int, default=10,
                   help="how many of the largest first-step logits to report (default 10)")
    p.add_argument("--json", default=None, help="also write the report as JSON to this path")
    p.add_argument("--compare-mlx-vlm", action="store_true",
                   help="run the same prompt with mlx_vlm and compare")
    p.add_argument("--logit-tol", type=float, default=DEFAULT_LOGIT_TOL,
                   help="largest allowed absolute difference of the reported logits (default 0.05)")
    return p


def _print_report(report: dict, verdict):
    for key, value in report.items():
        if isinstance(value, list) and key.endswith("top"):
            print(f"{key}:")
            for token_id, logit in value:
                print(f"  {token_id} {logit:.6f}")
        elif isinstance(value, list):
            print(f"{key}:")
            for item in value:
                print(f"  {item}")
        else:
            print(f"{key}: {value}")
    if verdict is not None:
        print(f"verdict: {'MATCH' if verdict else 'MISMATCH'}")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.show_top < 1:
        parser.error("--show-top must be at least 1")
    if args.prompt_tokens is not None and args.prompt_tokens < 1:
        parser.error("--prompt-tokens must be at least 1")

    pack = Path(args.pack) if args.pack else _default_pack()
    if not ((pack / "config.json").is_file() and (pack / "model.safetensors").is_file()):
        print(f"error: {pack} is not a pack directory (config.json and model.safetensors are needed)",
              file=sys.stderr)
        return 3

    try:
        model = AirLLMBonsaiMlx(str(pack))
        eos = tuple(model.generation_defaults.eos_token_ids)
        token_list = _prompt_tokens(model, args)
        own = _own_run(model, token_list, args.max_new_tokens, args.show_top, eos)
    except Exception:
        traceback.print_exc()
        return 3

    report = {
        "mlx_version": importlib.metadata.version("mlx"),
        "device": "cpu" if mx.default_device().type == mx.DeviceType.cpu else "gpu",
        "metal_available": bool(mx.metal.is_available()),
        "pack": str(pack),
        "prompt_token_count": len(token_list),
        "first_step_top": own["first_step_top"],
        "generated_ids": own["generated_ids"],
        "generated_text": own["generated_text"],
        "stopped_at_eos": own["stopped_at_eos"],
        "prefill_seconds": own["prefill_seconds"],
        "decode_seconds_per_token": own["decode_seconds_per_token"],
        "peak_rss_mb": own["peak_rss_mb"],
        "mlx_peak_memory_mb": own["mlx_peak_memory_mb"],
    }

    verdict = None
    if args.compare_mlx_vlm:
        try:
            ref = reference_run(pack_dir=pack, token_ids=token_list, max_new_tokens=args.max_new_tokens,
                                show_top=args.show_top, eos_token_ids=eos)
        except Exception:
            traceback.print_exc()
            return 2
        ref_top = [[int(i), float(v)] for i, v in ref["first_step_top"]]
        ref_ids = [int(t) for t in ref["ids"]]
        own_top = report["first_step_top"]
        if len(ref_top) != len(own_top):
            max_diff = float("inf")
        else:
            max_diff = float(max(abs(a[1] - b[1]) for a, b in zip(own_top, ref_top)))
        ids_match = ref_ids == report["generated_ids"]
        same_argmax = bool(own_top and ref_top and own_top[0][0] == ref_top[0][0])
        verdict = bool(same_argmax and ids_match and max_diff <= args.logit_tol)
        report.update({
            "reference_ids": ref_ids,
            "reference_first_step_top": ref_top,
            "ids_match": ids_match,
            "max_top_logit_diff": max_diff,
        })

    _print_report(report, verdict)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if verdict is False:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
