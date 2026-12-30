# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Pure-PyTorch ordinary LLM sampling for the native MLU ModelRunner V2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsLists


@dataclass
class OrdinaryRequestState:
    """Per-request sampling state owned by MLUModelRunner for ordinary LLM serving."""

    sampling_params: SamplingParams
    prompt_token_ids: tuple[int, ...]
    output_token_ids: list[int] = field(default_factory=list)
    last_token_id: int | None = None
    generator: torch.Generator | None = None


def validate_sampling_params(params: SamplingParams) -> None:
    """Fail fast on ordinary sampling features not implemented by native MLU V2."""
    if getattr(params, "prompt_logprobs", None) is not None:
        raise NotImplementedError("Native MLU ordinary serving does not support prompt_logprobs")
    if getattr(params, "logits_processors", None):
        raise NotImplementedError(
            "Native MLU ordinary serving does not support custom logits_processors"
        )
    if getattr(params, "_bad_words_token_ids", None) or getattr(params, "bad_words", None):
        raise NotImplementedError("Native MLU ordinary serving does not support bad_words")


def make_request_state(
    params: SamplingParams,
    prompt_token_ids: tuple[int, ...],
    prefill_token_ids: tuple[int, ...],
    device: torch.device,
) -> OrdinaryRequestState:
    """Initialize per-request sampling state for initial admission or resume."""
    validate_sampling_params(params)
    generator: torch.Generator | None = None
    if params.seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(params.seed)
    resumed_outputs = list(prefill_token_ids[len(prompt_token_ids) :])
    last_token = resumed_outputs[-1] if resumed_outputs else None
    return OrdinaryRequestState(
        sampling_params=params,
        prompt_token_ids=prompt_token_ids,
        output_token_ids=resumed_outputs,
        last_token_id=last_token,
        generator=generator,
    )


def _apply_penalties(row: torch.Tensor, state: OrdinaryRequestState) -> None:
    params = state.sampling_params
    vocab_size = row.shape[0]

    if params.repetition_penalty != 1.0:
        seen = {
            tok
            for tok in (*state.prompt_token_ids, *state.output_token_ids)
            if 0 <= tok < vocab_size
        }
        if seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long, device=row.device)
            vals = row.index_select(0, idx)
            penalized = torch.where(
                vals > 0,
                vals / params.repetition_penalty,
                vals * params.repetition_penalty,
            )
            row.index_copy_(0, idx, penalized)

    if (params.frequency_penalty != 0.0 or params.presence_penalty != 0.0) and (
        state.output_token_ids
    ):
        counts: dict[int, int] = {}
        for tok in state.output_token_ids:
            if 0 <= tok < vocab_size:
                counts[tok] = counts.get(tok, 0) + 1
        if counts:
            idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=row.device)
            freq = torch.tensor(list(counts.values()), dtype=row.dtype, device=row.device)
            penalty = freq * params.frequency_penalty + params.presence_penalty
            row.index_copy_(0, idx, row.index_select(0, idx) - penalty)


def _apply_masks_and_bias(row: torch.Tensor, state: OrdinaryRequestState) -> None:
    params = state.sampling_params
    vocab_size = row.shape[0]

    logit_bias: dict[int, float] | None = getattr(params, "logit_bias", None)
    if logit_bias:
        for tok, bias in logit_bias.items():
            if 0 <= tok < vocab_size:
                row[tok] = row[tok] + bias

    allowed: list[int] | None = getattr(params, "allowed_token_ids", None)
    if allowed is not None:
        valid = [tok for tok in allowed if 0 <= tok < vocab_size]
        masked = torch.full_like(row, float("-inf"))
        if valid:
            idx = torch.tensor(valid, dtype=torch.long, device=row.device)
            masked.index_copy_(0, idx, row.index_select(0, idx))
        row.copy_(masked)

    min_tokens = getattr(params, "min_tokens", 0)
    if min_tokens > 0 and len(state.output_token_ids) < min_tokens:
        stop_ids = getattr(params, "all_stop_token_ids", None) or getattr(
            params, "stop_token_ids", None
        )
        if stop_ids:
            valid_stops = [tok for tok in stop_ids if 0 <= tok < vocab_size]
            if valid_stops:
                idx = torch.tensor(valid_stops, dtype=torch.long, device=row.device)
                row.index_fill_(0, idx, float("-inf"))


def _sample_row(row: torch.Tensor, state: OrdinaryRequestState) -> int:
    params = state.sampling_params
    if params.temperature < 1e-5:
        return int(torch.argmax(row).item())

    scaled = row / params.temperature
    vocab_size = scaled.shape[0]

    if 0 < params.top_k < vocab_size:
        top_vals = torch.topk(scaled, params.top_k).values
        threshold = top_vals[-1]
        scaled = torch.where(scaled < threshold, float("-inf"), scaled)

    if params.min_p > 0.0:
        probs_raw = torch.softmax(scaled, dim=-1)
        max_prob = probs_raw.max()
        scaled = torch.where(probs_raw < params.min_p * max_prob, float("-inf"), scaled)

    if params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that crosses top_p (always keep rank 0).
        remove = (cum_probs - sorted_probs) > params.top_p
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        picked = int(torch.multinomial(probs, num_samples=1, generator=state.generator).item())
        return int(sorted_indices[picked].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=state.generator).item())


def sample_ordinary_batch(
    logits: torch.Tensor | None,
    req_states: Sequence[OrdinaryRequestState],
    all_req_ids: tuple[str, ...],
    sampled_req_ids: tuple[str, ...],
) -> tuple[list[list[int]], LogprobsLists | None]:
    """Sample one token per completed-prefill or decode request.

    Mid-chunked-prefill requests in ``all_req_ids`` that are absent from
    ``sampled_req_ids`` receive an empty token list ``[]``.
    """
    if not sampled_req_ids:
        return ([[] for _ in all_req_ids], None)
    if logits is None or logits.shape[0] != len(sampled_req_ids):
        raise RuntimeError(
            f"Logits batch size mismatch: expected {len(sampled_req_ids)} rows for sampled requests"
        )

    max_logprobs = max(
        (
            state.sampling_params.logprobs
            for state in req_states
            if state.sampling_params.logprobs is not None
        ),
        default=-1,
    )
    need_logprobs = max_logprobs >= 0
    num_sampled = len(sampled_req_ids)
    lp_token_ids: np.ndarray | None = None
    lp_values: np.ndarray | None = None
    lp_ranks: np.ndarray | None = None
    if need_logprobs:
        lp_token_ids = np.zeros((num_sampled, max_logprobs + 1), dtype=np.int64)
        lp_values = np.zeros((num_sampled, max_logprobs + 1), dtype=np.float32)
        lp_ranks = np.zeros((num_sampled,), dtype=np.int64)

    sampled_by_id: dict[str, int] = {}
    logits_f32 = logits.to(dtype=torch.float32)
    for row_idx, (req_id, state) in enumerate(zip(sampled_req_ids, req_states, strict=True)):
        row = logits_f32[row_idx].clone()
        _apply_penalties(row, state)
        _apply_masks_and_bias(row, state)
        log_probs_row = F.log_softmax(row, dim=-1) if need_logprobs else None
        token_id = _sample_row(row, state)
        state.last_token_id = token_id
        state.output_token_ids.append(token_id)
        sampled_by_id[req_id] = token_id

        if need_logprobs and log_probs_row is not None:
            assert lp_token_ids is not None and lp_values is not None and lp_ranks is not None
            sampled_lp = log_probs_row[token_id]
            lp_token_ids[row_idx, 0] = token_id
            lp_values[row_idx, 0] = float(sampled_lp.item())
            lp_ranks[row_idx] = int((log_probs_row > sampled_lp).sum().item()) + 1
            if max_logprobs > 0:
                k = min(max_logprobs, log_probs_row.shape[0])
                top_vals, top_ids = torch.topk(log_probs_row, k)
                lp_token_ids[row_idx, 1 : 1 + k] = top_ids.cpu().numpy()
                lp_values[row_idx, 1 : 1 + k] = top_vals.cpu().numpy()

    sampled_token_ids: list[list[int]] = []
    cu_generated = [0]
    for req_id in all_req_ids:
        tok = sampled_by_id.get(req_id)
        if tok is None:
            sampled_token_ids.append([])
        else:
            sampled_token_ids.append([tok])
        cu_generated.append(cu_generated[-1] + len(sampled_token_ids[-1]))

    logprobs_out: Any = None
    if need_logprobs:
        from vllm.v1.outputs import LogprobsLists

        assert lp_token_ids is not None and lp_values is not None and lp_ranks is not None
        logprobs_out = LogprobsLists(
            logprob_token_ids=lp_token_ids,
            logprobs=lp_values,
            sampled_token_ranks=lp_ranks,
            cu_num_generated_tokens=cu_generated,
        )
    return sampled_token_ids, logprobs_out
