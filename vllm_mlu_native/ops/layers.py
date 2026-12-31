# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TorchMLU / torch_mlu_ops implementations of native dense layer contracts."""

from __future__ import annotations

import torch
from vllm import ir

from ..runtime.runtime import install_mlu_triton_compat

install_mlu_triton_compat()

from vllm.model_executor.layers.activation import SiluAndMul  # noqa: E402
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding  # noqa: E402

IR_PROVIDER = "gr_mlu"


def _supports_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> bool:
    return (
        variance_size is None
        and weight is not None
        and x.device.type == "mlu"
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
    )


def _supports_fused_add_rms_norm(
    x: torch.Tensor,
    x_residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> bool:
    return x_residual.dtype == x.dtype and _supports_rms_norm(x, weight, epsilon, variance_size)


@ir.ops.rms_norm.register_impl(IR_PROVIDER, supports_args=_supports_rms_norm)
def mlu_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> torch.Tensor:
    import torch_mlu_ops as tmo

    orig_shape = x.shape
    result = tmo.fused_rms_norm(
        x.contiguous(),
        None,
        weight,
        None,
        None,
        epsilon,
        False,
    )
    return result.view(orig_shape)


@ir.ops.fused_add_rms_norm.register_impl(IR_PROVIDER, supports_args=_supports_fused_add_rms_norm)
def mlu_fused_add_rms_norm(
    x: torch.Tensor,
    x_residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_mlu_ops as tmo

    orig_shape = x.shape
    normed, residual = tmo.fused_rms_norm(
        x.contiguous(),
        x_residual.contiguous(),
        weight,
        None,
        None,
        epsilon,
        True,
    )
    return normed.view(orig_shape), residual.view(orig_shape)


@SiluAndMul.register_oot
class MLUSiluAndMul(SiluAndMul):
    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        import torch_mlu_ops as tmo

        return tmo.active(x.contiguous(), "silu", True)


@RotaryEmbedding.register_oot
class MLURotaryEmbedding(RotaryEmbedding):
    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.rotary_dim != self.head_size:
            raise NotImplementedError("MLU V2 requires full RoPE")
        num_tokens = positions.numel()
        if num_tokens == 0:
            return query, key

        import torch_mlu_ops as tmo

        cache = self._match_cos_sin_cache_dtype(query)
        cos_cache, sin_cache = cache.chunk(2, dim=-1)
        pos_i32 = positions.flatten().to(torch.int32).contiguous()
        interleaved = not self.is_neox_style

        def _apply(tensor: torch.Tensor) -> torch.Tensor:
            orig_shape = tensor.shape
            view = tensor.contiguous().view(1, num_tokens, -1, self.head_size)
            out = tmo.apply_rotary(
                view,
                sin_cache,
                cos_cache,
                pos_i32,
                None,
                interleaved,
                True,
                False,
                num_tokens,
                compressed_cache=True,
            )
            return out.view(orig_shape)

        q_out = _apply(query)
        k_out = _apply(key) if key is not None else None
        return q_out, k_out
