"""GPU benchmark: cached baseline vs. cached speculative decoding (and optionally the old no-cache baseline).

Example (4 GB GPU):
  PYTHONPATH=. python experiments/bench_gpu.py --draft Qwen/Qwen2.5-0.5B-Instruct \
      --target Qwen/Qwen2.5-1.5B-Instruct --dtype fp16 --k 2,3,4,6 --max_new_tokens 64
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics

import torch

from core.baseline import baseline_greedy_decode
from core.decode_cached import baseline_greedy_decode_cached, speculative_greedy_decode_cached
from core.models import CausalLMWrapper
from core.utils import pick_device, sync

DEFAULT_PROMPTS = [
    "Explain how a CPU cache works.",
    "Write a Python function that checks whether a string is a palindrome.",
    "The main bottleneck in autoregressive LLM decoding is",
    "List three differences between a GPU and a CPU.",
    "Once upon a time in a small village",
]


def _timed(fn, warmup: int, runs: int):
    for _ in range(warmup):
        fn()
    results = [fn() for _ in range(runs)]
    times = [r[2].total_time_sec for r in results]
    return statistics.median(times), results[-1]


def run_bench(draft, target, prompts, ks, modes, max_new_tokens, warmup, runs, include_nocache=False):
    eos = target.tokenizer.eos_token_id
    rows = []
    for pi, prompt in enumerate(prompts):
        def base():
            return baseline_greedy_decode_cached(target, prompt, max_new_tokens, eos)
        base_t, base_res = _timed(base, warmup, runs)
        ref = base_res[1].tolist()
        n_tok = base_res[2].generated_tokens
        rows.append(dict(prompt_idx=pi, config="baseline_cached", k=0, median_sec=base_t,
                         tokens=n_tok, tok_per_sec=n_tok / base_t, speedup_vs_cached=1.0,
                         acceptance=0.0, rounds=n_tok, rollbacks=0, output_match=True, peak_mem_mb=0.0))
        if include_nocache:
            def nocache():
                return baseline_greedy_decode(target, prompt, max_new_tokens, eos)
            t_nc, _ = _timed(nocache, 0, 1)
            rows.append(dict(prompt_idx=pi, config="baseline_NO_cache", k=0, median_sec=t_nc,
                             tokens=n_tok, tok_per_sec=n_tok / t_nc, speedup_vs_cached=base_t / t_nc,
                             acceptance=0.0, rounds=n_tok, rollbacks=0, output_match=True, peak_mem_mb=0.0))
        for mode in modes:
            for k in ks:
                def spec():
                    return speculative_greedy_decode_cached(
                        draft, target, prompt, max_new_tokens, speculation_depth=k, eos_token_id=eos,
                        adaptive=(mode == "adaptive"), hybrid_gated=(mode == "hybrid"))
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t, res = _timed(spec, warmup, runs)
                peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
                m = res[2]
                rows.append(dict(prompt_idx=pi, config=f"spec_{mode}", k=k, median_sec=t,
                                 tokens=m.generated_tokens, tok_per_sec=m.generated_tokens / t,
                                 speedup_vs_cached=base_t / t, acceptance=m.acceptance_rate,
                                 rounds=m.rounds, rollbacks=m.rollback_count,
                                 output_match=(res[1].tolist() == ref), peak_mem_mb=peak))
    return rows


def summarize(rows):
    keys = sorted({(r["config"], r["k"]) for r in rows})
    print(f"{'config':<18}{'k':>3}{'tok/s':>9}{'speedup':>9}{'accept':>8}{'rollbk':>8}{'match':>7}{'peakMB':>8}")
    for cfg, k in keys:
        rs = [r for r in rows if r["config"] == cfg and r["k"] == k]
        f = lambda key: statistics.mean(r[key] for r in rs)
        match = sum(r["output_match"] for r in rs) / len(rs)
        print(f"{cfg:<18}{k:>3}{f('tok_per_sec'):>9.1f}{f('speedup_vs_cached'):>9.2f}"
              f"{f('acceptance'):>8.2f}{f('rollbacks'):>8.1f}{match:>7.0%}{f('peak_mem_mb'):>8.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=[None, "fp32", "fp16", "bf16"])
    ap.add_argument("--k", default="2,3,4,6")
    ap.add_argument("--modes", default="fixed,hybrid")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--include_nocache", action="store_true", help="also time the old no-cache baseline (slow)")
    ap.add_argument("--out", default="outputs/results/gpu_bench.csv")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else '-'}")
    draft = CausalLMWrapper(args.draft, device=device, dtype=args.dtype)
    target = CausalLMWrapper(args.target, device=device, dtype=args.dtype)
    sync()
    rows = run_bench(draft, target, DEFAULT_PROMPTS, [int(x) for x in args.k.split(",")],
                     args.modes.split(","), args.max_new_tokens, args.warmup, args.runs, args.include_nocache)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
