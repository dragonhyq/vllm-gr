# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU Beam limits checked before allocation or dispatch."""

from __future__ import annotations

from vllm_gr.config import GRConfig, resolve_candidate_width

MLU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 16


def validate_unconstrained_steps(gr: GRConfig, max_tokens: int = 0) -> None:
    if max(gr.beam_max_decode_steps, max_tokens) > MLU_UNCONSTRAINED_MAX_GENERATED_TOKENS:
        raise ValueError(
            "MLU unconstrained beam_search supports "
            f"1..{MLU_UNCONSTRAINED_MAX_GENERATED_TOKENS} generated tokens"
        )


def candidate_capacity(gr: GRConfig) -> int:
    """The number of columns allocated for each Beam row."""
    assert gr.beam_max_width is not None
    return max(gr.beam_max_width, resolve_candidate_width(gr))
