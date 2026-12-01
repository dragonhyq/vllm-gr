# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Preserve vLLM 0.33's selector cache arguments on MLU only."""

from functools import wraps


def install_mlu_attention_selector() -> None:
    from vllm.v1.attention import selector
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.v1.attention.selector_patch import _gr_attention_is_custom

    current = selector._cached_get_attn_backend
    if getattr(current, "_gr_mlu_selector", False):
        return
    # The shared installer wraps the native cached selector once. Keep its
    # GR selection seam and delegate native requests with their complete key.
    if not getattr(current, "_vllm_gr_attention_cache_isolated", False):
        raise RuntimeError("Install the shared GR attention selector before MLU compatibility")
    native = current.__wrapped__

    @wraps(current)
    def select(backend, attn_selector_config, num_heads=None, *, _run_kv_cache_dtype=None):
        if _gr_attention_is_custom() and backend in (None, AttentionBackendEnum.CUSTOM):
            return current(backend, attn_selector_config, num_heads=num_heads)
        return native(
            backend,
            attn_selector_config,
            num_heads=num_heads,
            _run_kv_cache_dtype=_run_kv_cache_dtype,
        )

    setattr(select, "_gr_mlu_selector", True)
    selector._cached_get_attn_backend = select
