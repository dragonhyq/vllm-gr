# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native IR/OOT registration and torch_mlu_ops dense/MoE layer numerical contracts."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_dense_and_moe_layer_registration() -> None:
    # Registration is process-global; keep it out of the other host tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_layer_registration']()",
            __file__,
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=120,
    )


def _check_layer_registration() -> None:
    from vllm import ir
    from vllm.model_executor.custom_op import op_registry_oot

    from vllm_gr.platforms.mlu.native_platform import MLUPlatform
    from vllm_gr.platforms.mlu.ops import register_model_ops

    register_model_ops("qwen3_moe")
    MLUPlatform.import_ir_kernels()
    from vllm_gr.platforms.mlu.ops import layers, moe

    priority = MLUPlatform.get_default_ir_op_priority(None)
    assert priority.rms_norm == priority.fused_add_rms_norm == [layers.IR_PROVIDER, "native"]
    assert ir.ops.rms_norm.impls[layers.IR_PROVIDER].impl_fn is layers.mlu_rms_norm.impl_fn
    assert (
        ir.ops.fused_add_rms_norm.impls[layers.IR_PROVIDER].impl_fn
        is layers.mlu_fused_add_rms_norm.impl_fn
    )
    assert op_registry_oot["SiluAndMul"] is layers.MLUSiluAndMul
    assert op_registry_oot["RotaryEmbedding"] is layers.MLURotaryEmbedding
    assert op_registry_oot["UnquantizedFusedMoEMethod"] is moe.MLUUnquantizedFusedMoEMethod

    x = SimpleNamespace(device=SimpleNamespace(type="mlu"), dtype=torch.bfloat16)
    weight = SimpleNamespace(dtype=torch.bfloat16)
    assert layers._supports_rms_norm(x, weight, 1e-6)
    assert layers._supports_fused_add_rms_norm(x, x, weight, 1e-6)
    assert not layers._supports_rms_norm(x, weight, 1e-6, variance_size=64)
    assert not layers._supports_rms_norm(x, None, 1e-6)

    rope = SimpleNamespace(head_size=128, rotary_dim=64)
    with pytest.raises(NotImplementedError, match="full RoPE"):
        q = torch.zeros(1, 128)
        layers.MLURotaryEmbedding.forward_oot(rope, torch.tensor([0]), q, q)

    assert "vllm_mlu" not in sys.modules


def _rms_reference(x: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    x = x.float()
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (normalized.to(dtype) * weight).to(dtype)


def _rotary_reference(
    x: torch.Tensor, positions: torch.Tensor, cache: torch.Tensor
) -> torch.Tensor:
    rows = x.shape[0]
    x = x.view(rows, -1, 128).float()
    cos, sin = cache[positions].float().chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1)[:, None, :]
    sin = torch.cat((sin, sin), dim=-1)[:, None, :]
    low, high = x.chunk(2, dim=-1)
    rotated = torch.cat((-high, low), dim=-1)
    return (x * cos + rotated * sin).reshape(rows, -1)


def _moe_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    logits: torch.Tensor,
    *,
    renormalize: bool,
    scaling: float,
) -> torch.Tensor:
    result = torch.zeros_like(x, dtype=torch.float32)
    for row in range(x.shape[0]):
        scores = logits[row].float().tolist()
        ranked = sorted(range(len(scores)), key=lambda expert: -scores[expert])[:2]
        masses = [math.exp(score - max(scores)) for score in scores]
        denominator = sum(masses[expert] for expert in ranked) if renormalize else sum(masses)
        for expert in ranked:
            gate, up = F.linear(x[row].float(), w13[expert].float()).chunk(2)
            expert_output = F.linear(F.silu(gate) * up, w2[expert].float())
            result[row] += expert_output * (masses[expert] / denominator) * scaling
    return result


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.mlu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_dense_layers_against_cpu_reference(dtype: torch.dtype) -> None:
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    from vllm import ir

    from vllm_gr.platforms.mlu.ops import layers

    if not torch.mlu.is_available():
        pytest.skip("MLU device is required")
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    random = torch.Generator().manual_seed(23)
    x = (torch.randn(7, 8, 128, generator=random) * 0.4).to(dtype)
    w = (torch.randn(128, generator=random) * 0.1 + 1).to(dtype)
    a = (torch.randn(7, 2048, generator=random) * 0.4).to(dtype)
    residual = (torch.randn(a.shape, generator=random) * 0.4).to(dtype)
    w2 = (torch.randn(2048, generator=random) * 0.1 + 1).to(dtype)
    eps = 1e-6
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (2e-3, 2e-3)

    with ir.ops.rms_norm.set_priority([layers.IR_PROVIDER, "native"]):
        nx, nw = x.to(device), w.to(device)
        assert ir.ops.rms_norm.dispatch(nx, nw, eps).provider == layers.IR_PROVIDER
        actual = ir.ops.rms_norm(nx, nw, eps)
    torch.testing.assert_close(actual.cpu(), _rms_reference(x, w, dtype), rtol=rtol, atol=atol)

    with ir.ops.fused_add_rms_norm.set_priority([layers.IR_PROVIDER, "native"]):
        na, nr, nw2 = a.to(device), residual.to(device), w2.to(device)
        assert ir.ops.fused_add_rms_norm.dispatch(na, nr, nw2, eps).provider == layers.IR_PROVIDER
        actual, actual_residual = ir.ops.fused_add_rms_norm.maybe_inplace(na, nr, nw2, eps)
    summed = a.float() + residual.float()
    torch.testing.assert_close(
        actual.cpu(), _rms_reference(summed, w2, dtype), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(actual_residual.cpu(), summed.to(dtype), rtol=rtol, atol=atol)

    gate_up = (torch.randn(7, 2 * 6144, generator=random) * 0.3).to(dtype)
    gate, up = gate_up.float().chunk(2, dim=-1)
    actual = layers.MLUSiluAndMul.forward_oot(None, gate_up.to(device))
    torch.testing.assert_close(actual.float().cpu(), F.silu(gate) * up, rtol=rtol, atol=atol)

    positions = torch.tensor([0, 1, 31, 257, 64, 256, 17], dtype=torch.long)
    q = torch.randn(7, 16 * 128, generator=random).to(dtype)
    k = torch.randn(7, 8 * 128, generator=random).to(dtype)
    freq = 1000000 ** (-torch.arange(0, 128, 2).float() / 128)
    angles = torch.arange(512).float()[:, None] * freq[None, :]
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    cache_mlu = cache.to(device)
    rope = SimpleNamespace(
        head_size=128,
        rotary_dim=128,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda tensor: cache_mlu,
    )
    actual_q, actual_k = layers.MLURotaryEmbedding.forward_oot(
        rope, positions.to(device), q.to(device), k.to(device)
    )
    torch.testing.assert_close(
        actual_q.float().cpu(), _rotary_reference(q, positions, cache), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        actual_k.float().cpu(), _rotary_reference(k, positions, cache), rtol=rtol, atol=atol
    )
    assert "vllm_mlu" not in sys.modules


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.mlu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("renormalize", [True, False])  # type: ignore[misc]
def test_moe_layer_against_cpu_reference(dtype: torch.dtype, renormalize: bool) -> None:
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    from vllm_gr.platforms.mlu.ops.moe import MLUUnquantizedFusedMoEMethod

    if not torch.mlu.is_available():
        pytest.skip("MLU device is required")
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    rng = torch.Generator().manual_seed(832)
    num_tokens = 6
    x = (torch.randn(num_tokens, 256, generator=rng) * 0.4).to(dtype)
    w13 = (torch.randn(4, 256, 256, generator=rng) * 0.08).to(dtype)
    w2 = (torch.randn(4, 256, 128, generator=rng) * 0.1).to(dtype)
    logits = torch.tensor(
        [
            [0.5, -1.0, 1.5, -0.75] if row % 2 == 0 else [1.75, -1.25, 0.25, -0.5]
            for row in range(num_tokens)
        ],
        dtype=dtype,
    )
    scaling = 1.25

    method = object.__new__(MLUUnquantizedFusedMoEMethod)
    torch.nn.Module.__init__(method)
    method.moe = SimpleNamespace(has_bias=False)

    layer = SimpleNamespace(
        w13_weight=w13.to(device).contiguous(),
        w2_weight=w2.to(device).contiguous(),
        top_k=2,
        global_num_experts=4,
        activation=MoEActivation.SILU,
        renormalize=renormalize,
        scoring_func="softmax",
        routed_scaling_factor=scaling,
        apply_router_weight_on_input=False,
        use_grouped_topk=False,
        e_score_correction_bias=None,
        custom_routing_function=None,
    )
    actual = method.apply_monolithic(layer, x.to(device), logits.to(device))
    expected = _moe_reference(x, w13, w2, logits, renormalize=renormalize, scaling=scaling)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)
    torch.testing.assert_close(actual.float().cpu(), expected, rtol=rtol, atol=atol)
    assert "vllm_mlu" not in sys.modules
