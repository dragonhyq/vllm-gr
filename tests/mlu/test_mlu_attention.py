# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real MLU paged attention versus an independent FP32 CPU oracle."""

from __future__ import annotations

import sys

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.mlu_test]


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])  # type: ignore[misc]
def test_paged_attention_matches_causal_oracle(
    dtype_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    import torch
    import torch.nn.functional as F

    if not torch.mlu.is_available():
        pytest.skip("No usable MLU device")

    from vllm_mlu_native.attention.backend import MLUAttentionImpl, MLUMetadataBuilder

    dtype = getattr(torch, dtype_name)
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    rng = torch.Generator().manual_seed(123)
    # Split from a packed QKV tensor on device so q/k/v slices are strided views.
    qkv = torch.randn((258, (16 + 8 + 8) * 128), generator=rng).to(dtype).to(device)
    q_raw, k_raw, v_raw = qkv.split([16 * 128, 8 * 128, 8 * 128], dim=-1)
    q_dev = q_raw.view(258, 16, 128)
    k_dev = k_raw.view(258, 8, 128)
    v_dev = v_raw.view(258, 8, 128)
    assert not q_dev.is_contiguous() and not k_dev.is_contiguous() and not v_dev.is_contiguous()
    q = q_dev.cpu()
    k = k_dev.cpu()
    v = v_dev.cpu()
    # Right-down causal positions over three non-contiguous physical pages.
    pages = (3, 1, 4)
    slots = torch.tensor(
        [pages[i // 128] * 128 + i % 128 for i in range(len(q))], dtype=torch.int32, device=device
    )
    table = torch.tensor([pages], dtype=torch.int32, device=device)
    impl = MLUAttentionImpl(16, 128, 128**-0.5, 8)
    # LBHNC layout: [2, num_blocks, num_kv_heads, block_size, head_size]
    cache = torch.zeros((2, 5, 8, 128, 128), dtype=dtype, device=device)

    def run(start: int, end: int) -> torch.Tensor:
        x = q_dev[start:end]
        metadata = MLUMetadataBuilder.build_native(
            (0, end - start), (end,), table, slots[start:end], device
        )
        out = impl.forward(
            None,
            x,
            k_dev[start:end],
            v_dev[start:end],
            cache,
            metadata,
            torch.empty((end - start, 16, 128), dtype=dtype, device=device),
        )
        allowed = torch.arange(end)[None, :] <= torch.arange(start, end)[:, None]
        expected = (
            F.scaled_dot_product_attention(
                q[start:end].transpose(0, 1).unsqueeze(0).float(),
                k[:end].transpose(0, 1).repeat_interleave(2, 0).unsqueeze(0).float(),
                v[:end].transpose(0, 1).repeat_interleave(2, 0).unsqueeze(0).float(),
                attn_mask=allowed,
                scale=128**-0.5,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        torch.testing.assert_close(out.cpu().float(), expected, atol=0.02, rtol=0.02)
        return out.cpu()

    cold = run(0, 257)
    prefix = cache[:, pages[:2]].clone()
    # Replicate a full-block cache hit and a partial hit with the same Q/K/V.
    torch.testing.assert_close(run(256, 257).float(), cold[-1:].float(), atol=0.02, rtol=0.02)
    torch.testing.assert_close(run(128, 257).float(), cold[128:].float(), atol=0.02, rtol=0.02)
    torch.testing.assert_close(cache[:, pages[:2]], prefix, atol=0, rtol=0)
    # Single-token decode hits single_query_cached_kv_attn.
    run(257, 258)
    for i, page in enumerate(pages):
        start, end = i * 128, min((i + 1) * 128, len(q))
        torch.testing.assert_close(
            cache[0, page, :, : end - start].cpu().transpose(0, 1), k[start:end], atol=0, rtol=0
        )
        torch.testing.assert_close(
            cache[1, page, :, : end - start].cpu().transpose(0, 1), v[start:end], atol=0, rtol=0
        )
    assert "vllm_mlu" not in sys.modules
