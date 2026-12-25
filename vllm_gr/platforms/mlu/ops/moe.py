# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-rank eager Qwen3 MoE expert execution on MLU via torch_mlu_ops."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)


@UnquantizedFusedMoEMethod.register_oot
class MLUUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Keep native [E, 2I, H] / [E, H, I] expert weights and use TMO group_gemm."""

    @property
    def is_monolithic(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            layer.activation is not MoEActivation.SILU
            or layer.scoring_func != "softmax"
            or layer.use_grouped_topk
            or layer.e_score_correction_bias is not None
            or layer.custom_routing_function is not None
            or layer.apply_router_weight_on_input
            or self.moe.has_bias
        ):
            raise NotImplementedError(
                "MLU unquantized MoE supports bias-free Qwen3-style "
                "softmax routing and SiLU gated experts"
            )
        super().process_weights_after_loading(layer)
        layer.w13_weight.data = layer.w13_weight.data.contiguous()
        layer.w2_weight.data = layer.w2_weight.data.contiguous()

    def apply_monolithic(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_mlu_ops as tmo

        hidden = x.reshape(-1, x.shape[-1]).contiguous()
        logits = router_logits.reshape(-1, router_logits.shape[-1]).contiguous()
        num_tokens = hidden.shape[0]
        num_experts = layer.global_num_experts

        reduce_weight, expert_id = tmo.moe_softmax_topk(
            logits,
            layer.top_k,
            normalize=layer.renormalize,
            route_scale=layer.routed_scaling_factor,
        )
        expand_idx, combine_idx, token_count, cusum_token_count = tmo.moe_gen_idx(
            expert_id, num_experts
        )
        expanded = tmo.moe_expand_input(
            hidden,
            expand_idx,
            cusum_token_count,
            0,
            num_experts,
        )
        gate_up = tmo.group_gemm(
            expanded,
            layer.w13_weight,
            token_count,
            None,
            None,
            None,
            None,
            num_tokens,
        )
        activated = tmo.moe_active(
            gate_up,
            "silu",
            True,
            cusum_token_count=cusum_token_count,
            start_expert_id=0,
            expert_size=num_experts,
        )
        down = tmo.group_gemm(
            activated,
            layer.w2_weight,
            token_count,
            None,
            None,
            None,
            None,
            num_tokens,
        )
        combined = tmo.moe_combine_result(
            down,
            reduce_weight,
            combine_idx,
            None,
            cusum_token_count,
            0,
            num_experts,
        )
        return combined.reshape(x.shape)
