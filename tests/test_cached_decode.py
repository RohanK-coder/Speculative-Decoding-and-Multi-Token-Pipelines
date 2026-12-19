"""Correctness tests for the KV-cached decoders, using tiny random GPT-2 models (no downloads)."""
import os
import sys

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.baseline import baseline_greedy_decode
from core.decode_cached import baseline_greedy_decode_cached, speculative_greedy_decode_cached
from core.models import CausalLMWrapper

V = 120


class FakeTok:
    """Maps a prompt string to token ids so tests need no tokenizer download."""
    eos_token_id = None

    def __call__(self, text, return_tensors=None):
        ids = [(ord(c) * 7) % V for c in text] or [1]
        return {"input_ids": torch.tensor([ids])}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids.tolist()))


def make(seed, layers=2):
    # large init range => peaked, non-degenerate next-token distributions (tiny default-init
    # models collapse to repeating one token, which would never exercise rollback)
    torch.manual_seed(seed)
    cfg = GPT2Config(n_layer=layers, n_head=2, n_embd=64, vocab_size=V, n_positions=256,
                     bos_token_id=0, eos_token_id=0, initializer_range=0.6)
    return GPT2LMHeadModel(cfg).float()


def perturbed(seed, noise):
    """A draft that mostly agrees with the target: same weights + noise (partial acceptance)."""
    m = make(1)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(noise * torch.randn_like(p))
    return m


@pytest.fixture(scope="module")
def models():
    tok = FakeTok()
    target = CausalLMWrapper.from_model(make(1), tok)
    unrelated = CausalLMWrapper.from_model(perturbed(7, 0.03), tok)   # partial acceptance -> rollbacks
    clone = CausalLMWrapper.from_model(make(1), tok)              # identical -> full acceptance + bonus
    return target, unrelated, clone


PROMPTS = ["hello world", "speculative decoding", "x"]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_cached_baseline_matches_uncached(models, prompt):
    target, _, _ = models
    _, ref, _ = baseline_greedy_decode(target, prompt, max_new_tokens=20)
    _, got, _ = baseline_greedy_decode_cached(target, prompt, max_new_tokens=20)
    assert got.tolist() == ref.tolist()


@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("which", ["unrelated", "clone"])
@pytest.mark.parametrize("mode", ["fixed", "adaptive", "hybrid"])
def test_speculative_output_equals_target_greedy(models, prompt, k, which, mode):
    target, unrelated, clone = models
    draft = unrelated if which == "unrelated" else clone
    _, ref, _ = baseline_greedy_decode(target, prompt, max_new_tokens=25)
    _, got, m, _ = speculative_greedy_decode_cached(
        draft, target, prompt, max_new_tokens=25, speculation_depth=k,
        adaptive=(mode == "adaptive"), hybrid_gated=(mode == "hybrid"))
    assert got.tolist() == ref.tolist()
    assert m.generated_tokens == 25


def test_full_acceptance_with_identical_draft(models):
    target, _, clone = models
    _, _, m, _ = speculative_greedy_decode_cached(clone, target, "hello", max_new_tokens=30, speculation_depth=4)
    assert m.acceptance_rate == 1.0 and m.rollback_count == 0
    assert m.rounds < 30 / 4 + 2            # bonus token => ~k+1 tokens per round


def test_rollback_happens_with_unrelated_draft(models):
    target, unrelated, _ = models
    _, _, m, _ = speculative_greedy_decode_cached(unrelated, target, "hello", max_new_tokens=30, speculation_depth=4)
    assert m.rollback_count > 0


def test_eos_stops_and_matches_baseline(models):
    target, unrelated, _ = models
    _, ref, _ = baseline_greedy_decode(target, "hello", max_new_tokens=60)
    eos = int(ref[0, -20])                   # a token the greedy run is known to emit
    _, ref_eos, _ = baseline_greedy_decode(target, "hello", max_new_tokens=60, eos_token_id=eos)
    _, got, _, _ = speculative_greedy_decode_cached(unrelated, target, "hello", max_new_tokens=60,
                                                    speculation_depth=4, eos_token_id=eos)
    assert got.tolist() == ref_eos.tolist()


def test_cache_lengths_after_rollback(models):
    target, unrelated, _ = models
    speculative_greedy_decode_cached(unrelated, target, "hello", max_new_tokens=15, speculation_depth=4)
    n_total = len("hello") + 15
    assert target.cache_len <= n_total and unrelated.cache_len <= n_total


def test_bench_runs_end_to_end(models):
    from experiments.bench_gpu import run_bench
    target, unrelated, _ = models
    target.tokenizer.eos_token_id = None
    rows = run_bench(unrelated, target, ["hello"], [2, 4], ["fixed", "hybrid"], 12, 0, 1, include_nocache=True)
    assert {r["config"] for r in rows} == {"baseline_cached", "baseline_NO_cache", "spec_fixed", "spec_hybrid"}
    assert all(r["output_match"] for r in rows)
