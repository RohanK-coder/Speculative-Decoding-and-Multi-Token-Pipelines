"""Greedy decoding with a REAL KV cache (past_key_values) and cache rollback.

Invariant used by both decoders: every model keeps a KV cache covering a *prefix* of the
committed token sequence. The tokens it has not processed yet ("pending", always >= 1) are
fed on the next call, so a round costs one forward pass of only the new tokens.
"""
from __future__ import annotations

import torch

from core.metrics import DecodeMetrics, StepRecord
from core.utils import Timer

CATEGORY_POLICY = {
    "explanatory": {"start_k": 4, "gate_threshold": 0.35},
    "technical": {"start_k": 2, "gate_threshold": 0.60},
    "algorithmic": {"start_k": 4, "gate_threshold": 0.45},
    "analysis": {"start_k": 3, "gate_threshold": 0.50},
    "open_ended": {"start_k": 2, "gate_threshold": 0.60},
}


def _ids(tokens: list[int], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor([tokens], device=like.device, dtype=like.dtype)


@torch.no_grad()
def baseline_greedy_decode_cached(model, prompt: str, max_new_tokens: int = 50,
                                  eos_token_id: int | None = None):
    """Fair baseline: target-only greedy decoding that reuses its KV cache."""
    prefix = model.encode(prompt)
    model.reset_cache()
    metrics = DecodeMetrics(mode="baseline_cached")
    new_tokens: list[int] = []

    with Timer() as t:
        logits = model.forward_cached(prefix)          # prefill the prompt once
        for _ in range(max_new_tokens):
            tok = int(torch.argmax(logits[0, -1]))
            new_tokens.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                break
            logits = model.forward_cached(_ids([tok], prefix))   # one token per step

    metrics.total_time_sec = t.elapsed
    metrics.generated_tokens = len(new_tokens)
    out = torch.cat([prefix, _ids(new_tokens, prefix)], dim=1) if new_tokens else prefix
    return model.decode(out), out, metrics


@torch.no_grad()
def speculative_greedy_decode_cached(
    draft_model,
    target_model,
    prompt: str,
    max_new_tokens: int = 50,
    speculation_depth: int = 4,
    eos_token_id: int | None = None,
    adaptive: bool = False,
    min_depth: int = 2,
    max_depth: int = 8,
    grow_threshold: float = 0.80,
    shrink_threshold: float = 0.40,
    hybrid_gated: bool = False,
    gate_threshold: float = 0.45,
    kv_layers: int = 12,
    kv_hidden_dim: int = 768,
    prompt_category: str | None = None,
):
    """Speculative greedy decoding with real KV caches on both models.

    Per round: the draft proposes k tokens; the target scores [pending + k drafts] in ONE
    forward pass; the longest matching prefix is accepted and the target's own token after it
    (a correction, or a free bonus token if all k matched) is appended. Both caches are then
    cropped back to the committed length. Greedy output is identical to the target alone.
    """
    prefix = target_model.encode(prompt)
    if prompt_category in CATEGORY_POLICY:
        speculation_depth = CATEGORY_POLICY[prompt_category]["start_k"]
        gate_threshold = CATEGORY_POLICY[prompt_category]["gate_threshold"]

    target_model.reset_cache()
    draft_model.reset_cache()
    tokens: list[int] = prefix[0].tolist()     # committed sequence
    n_prompt = len(tokens)
    generated = 0

    metrics = DecodeMetrics(mode="hybrid_gated" if hybrid_gated else ("adaptive" if adaptive else "fixed"))
    depth = speculation_depth
    recent: list[float] = []
    round_id = 0

    with Timer() as total:
        while generated < max_new_tokens:
            round_id += 1
            n = len(tokens)
            remaining = max_new_tokens - generated
            t_pending = _ids(tokens[target_model.cache_len:], prefix)
            recent_avg = sum(recent[-3:]) / min(len(recent), 3) if recent else 1.0
            k = min(depth, max(remaining - 1, 0))
            target_only = k == 0 or (hybrid_gated and round_id > 1 and recent_avg < gate_threshold)

            if target_only:
                with Timer() as vt:
                    logits = target_model.forward_cached(t_pending)
                    new = [int(torch.argmax(logits[0, -1]))]
                metrics.add_step(StepRecord(
                    round_id=round_id, drafted_tokens=0, accepted_tokens=0, rejected=False,
                    corrective_token_added=False, committed_length_after_round=n + 1,
                    verify_time_sec=vt.elapsed, speculation_depth=0, mode_used="baseline_fallback",
                    pipeline_busy_sec=vt.elapsed, backpressure_event=True))
            else:
                # 1) draft proposes k tokens (feeds any tokens it has not seen, then its own picks)
                drafts: list[int] = []
                with Timer() as dt:
                    logits = draft_model.forward_cached(_ids(tokens[draft_model.cache_len:], prefix))
                    for i in range(k):
                        d = int(torch.argmax(logits[0, -1]))
                        drafts.append(d)
                        if i < k - 1:
                            logits = draft_model.forward_cached(_ids([d], prefix))
                # 2) target verifies everything in a single forward pass
                with Timer() as vt:
                    m = t_pending.shape[1]
                    logits = target_model.forward_cached(torch.cat([t_pending, _ids(drafts, prefix)], dim=1))
                    preds = torch.argmax(logits[0, m - 1:], dim=-1).tolist()   # k+1 target predictions
                # 3) accept the longest matching prefix; preds[a] is the correction / bonus token
                with Timer() as ct:
                    a = 0
                    while a < k and drafts[a] == preds[a]:
                        a += 1
                    new = drafts[:a] + [preds[a]]
                # 4) roll both caches back to the committed length (excluding the newest token)
                with Timer() as rt:
                    target_model.crop_cache(n + a)
                    draft_model.crop_cache(min(draft_model.cache_len, n + a))
                rejected = a < k
                acc = a / k
                recent.append(acc)
                metrics.add_step(StepRecord(
                    round_id=round_id, drafted_tokens=k, accepted_tokens=a, rejected=rejected,
                    corrective_token_added=rejected, committed_length_after_round=n + a + 1,
                    draft_time_sec=dt.elapsed, verify_time_sec=vt.elapsed, commit_time_sec=ct.elapsed,
                    rollback_penalty_sec=rt.elapsed, speculation_depth=depth, round_acceptance=acc,
                    mode_used="speculative", speculative_tokens_peak=k,
                    estimated_kv_overhead_units=2.0 * kv_layers * kv_hidden_dim * k,
                    pipeline_busy_sec=dt.elapsed + vt.elapsed + ct.elapsed,
                    pipeline_bubble_sec=rt.elapsed if rejected else 0.0,
                    backpressure_event=vt.elapsed > dt.elapsed,
                    stall_event=rejected or vt.elapsed > 1.2 * max(dt.elapsed, 1e-9)))
                if adaptive:
                    if acc >= grow_threshold and depth < max_depth:
                        depth += 1
                    elif acc <= shrink_threshold and depth > min_depth:
                        depth -= 1

            # commit (respect max_new_tokens and stop at EOS)
            new = new[:remaining]
            stop = False
            if eos_token_id is not None and eos_token_id in new:
                new = new[: new.index(eos_token_id) + 1]
                stop = True
            tokens.extend(new)
            generated += len(new)
            metrics.generated_tokens = generated
            if stop:
                break

    metrics.total_time_sec = total.elapsed
    metrics.generated_tokens = generated
    out = _ids(tokens, prefix)
    return target_model.decode(out), out, metrics, None
