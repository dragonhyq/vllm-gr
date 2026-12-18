# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eager MLU full decoder attention using public torch_mlu_ops paged operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
)
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionLayer, CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheSpec


@dataclass
class MLUAttentionMetadata(AttentionMetadata):
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    context_lens: torch.Tensor
    max_query_len: int
    max_seq_len: int
    block_table: torch.Tensor | None
    slot_mapping: torch.Tensor | None


@dataclass
class BeamDecodeMetadata(AttentionMetadata):
    block_table: torch.Tensor
    prefix_lens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    max_prefix_len: int
    suffix_caches: dict[str, tuple[torch.Tensor, torch.Tensor]]
    decode_step: int
    slot_mapping: None = None
    step_tensor: torch.Tensor | None = None
    step_mask: torch.Tensor | None = None


class MLUMetadataBuilder(AttentionMetadataBuilder[MLUAttentionMetadata]):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MLUAttentionMetadata:
        raise NotImplementedError(
            "Native MLU attention uses build_native with exact host lengths"
        )

    @staticmethod
    def build_native(
        query_start_loc: tuple[int, ...],
        seq_lens: tuple[int, ...],
        block_table: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
        device: torch.device,
    ) -> MLUAttentionMetadata:
        """Build TMO attention metadata from the native Runner's host lengths."""
        query_lens = [
            query_start_loc[i + 1] - query_start_loc[i] for i in range(len(seq_lens))
        ]
        max_query_len = max(query_lens) if query_lens else 0
        max_seq_len = max(seq_lens) if seq_lens else 0
        cu_kv = [0]
        for length in seq_lens:
            cu_kv.append(cu_kv[-1] + length)
        cu_seqlens_q = torch.tensor(query_start_loc, dtype=torch.int32, device=device)
        cu_seqlens_kv = torch.tensor(cu_kv, dtype=torch.int32, device=device)
        context_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        return MLUAttentionMetadata(
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            context_lens=context_lens,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            block_table=block_table,
            slot_mapping=slot_mapping,
        )


@register_backend("MLU_EAGER")
class MLUAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "MLU_EAGER"

    @staticmethod
    def get_impl_cls() -> type[MLUAttentionImpl]:
        return MLUAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[MLUMetadataBuilder]:
        return MLUMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [64, 128]

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: KVCacheSpec | None = None
    ) -> list[int]:
        return [16, 32, 64, 128]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBHNC,)


class MLUAttentionImpl(AttentionImpl[MLUAttentionMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if (
            attn_type != AttentionType.DECODER
            or alibi_slopes is not None
            or sliding_window is not None
            or logits_soft_cap
            or kv_sharing_target_layer_name is not None
            or kv_cache_dtype not in ("auto", "float16", "bfloat16")
        ):
            raise NotImplementedError("MLU V2 supports unquantized full decoder attention only")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.scale = scale
        self.decode_mode = "mlu_cascade"

    def _forward_beam_decode(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: BeamDecodeMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        import torch_mlu_ops as tmo

        if kv_cache.numel() == 0:
            raise ValueError("Beam Decode attention requires an initialized paged KV cache")
        suffix_k, suffix_v = metadata.suffix_caches[layer.layer_name]
        batch_size, beam_width, _, steps, _ = suffix_k.shape
        q_bw = q.view(batch_size, beam_width, self.num_heads, self.head_size)
        k_bw = k.view(batch_size, beam_width, self.num_kv_heads, self.head_size)
        v_bw = v.view(batch_size, beam_width, self.num_kv_heads, self.head_size)

        if metadata.step_tensor is not None:
            suffix_k.index_copy_(3, metadata.step_tensor, k_bw.unsqueeze(3))
            suffix_v.index_copy_(3, metadata.step_tensor, v_bw.unsqueeze(3))
            active_k = suffix_k
            active_v = suffix_v
        else:
            step = metadata.decode_step
            suffix_k[:, :, :, step, :].copy_(k_bw)
            suffix_v[:, :, :, step, :].copy_(v_bw)
            active_k = suffix_k[:, :, :, : step + 1, :]
            active_v = suffix_v[:, :, :, : step + 1, :]

        # 1. Shared paged prefix attention across all W beams of each request (non-causal).
        key_cache = kv_cache[0]
        value_cache = kv_cache[1]
        out_p = torch.empty_like(q)
        out_p, lse_p = tmo.flash_attention(
            q,
            key_cache,
            value_cache,
            out_p,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_kv,
            None,
            None,
            beam_width,
            metadata.max_prefix_len,
            self.scale,
            False,
            -1,
            -1,
            torch.float32,
            True,
            metadata.block_table,
        )

        # 2. Exact FP32 suffix attention over the short [1..steps] suffix window.
        rep = self.num_heads // self.num_kv_heads
        sk = active_k.repeat_interleave(rep, dim=2).float()
        sv = active_v.repeat_interleave(rep, dim=2).float()
        scores_s = torch.matmul(q_bw.float().unsqueeze(3), sk.transpose(-1, -2)).squeeze(3)
        scores_s = scores_s * self.scale
        if metadata.step_mask is not None:
            scores_s = scores_s.masked_fill(~metadata.step_mask, -float("inf"))
        lse_s = torch.logsumexp(scores_s, dim=-1)
        probs_s = torch.exp(scores_s - lse_s.unsqueeze(-1))
        out_s = torch.matmul(probs_s.unsqueeze(3), sv).squeeze(3)

        # 3. Exact online-softmax LSE merge of prefix and suffix outputs.
        lse_p_bw = lse_p.transpose(0, 1).view(batch_size, beam_width, self.num_heads)
        max_lse = torch.maximum(lse_p_bw, lse_s)
        wp = torch.exp(lse_p_bw - max_lse).unsqueeze(-1)
        ws = torch.exp(lse_s - max_lse).unsqueeze(-1)
        merged = (
            out_p.view(batch_size, beam_width, self.num_heads, self.head_size).float() * wp
            + out_s * ws
        ) / (wp + ws)
        output.copy_(merged.to(output.dtype).view(batch_size * beam_width, self.num_heads, -1))
        return output

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: MLUAttentionMetadata | BeamDecodeMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_mlu_ops as tmo

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("MLU V2 does not support quantized attention output")
        if attn_metadata is None:
            return output.zero_()
        if isinstance(attn_metadata, BeamDecodeMetadata):
            return self._forward_beam_decode(
                layer,
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                kv_cache,
                attn_metadata,
                output,
            )
        if not attn_metadata.seq_lens:
            return output

        # TODO(mlu): value from qkv.split() is strided, so .contiguous() may
        # incur a device copy; check if TMO accepts strided V directly later.
        q = query.contiguous()
        k = key.contiguous()
        v = value.contiguous()
        block_table = attn_metadata.block_table
        slot_mapping = attn_metadata.slot_mapping

        if kv_cache.numel() > 0 and slot_mapping is not None:
            key_cache = kv_cache[0]
            value_cache = kv_cache[1]
            tmo.reshape_paged_cache(k, v, key_cache, value_cache, slot_mapping)
        else:
            key_cache = None
            value_cache = None

        if block_table is None:
            # Unpaged profiling run: query and KV lengths must match.
            for i, seq_len in enumerate(attn_metadata.seq_lens):
                q_len = attn_metadata.query_start_loc[i + 1] - attn_metadata.query_start_loc[i]
                if seq_len != q_len:
                    raise ValueError("Unpaged MLU attention requires equal query and KV lengths")
            tmo.flash_attention(
                q,
                k,
                v,
                output,
                attn_metadata.cu_seqlens_q,
                attn_metadata.cu_seqlens_kv,
                None,
                None,
                attn_metadata.max_query_len,
                attn_metadata.max_seq_len,
                self.scale,
                True,
                -1,
                -1,
                torch.float32,
                False,
                None,
            )
            return output

        if key_cache is None or value_cache is None:
            raise ValueError("Paged MLU attention requires an initialized KV cache")

        if attn_metadata.max_query_len == 1:
            batch_size = len(attn_metadata.seq_lens)
            q_decode = q.view(batch_size, 1, self.num_heads, self.head_size)
            out_decode = output.view(batch_size, 1, self.num_heads, self.head_size)
            tmo.single_query_cached_kv_attn(
                q_decode,
                key_cache,
                value_cache,
                out_decode,
                block_table,
                attn_metadata.context_lens,
                None,
                None,
                None,
                attn_metadata.max_seq_len,
                -1,
                -1,
                self.scale,
                compute_dtype=torch.float32,
            )
            return output

        # Paged prefill, prefix-cached suffix, or mixed prefill + decode.
        tmo.flash_attention(
            q,
            key_cache,
            value_cache,
            output,
            attn_metadata.cu_seqlens_q,
            attn_metadata.cu_seqlens_kv,
            None,
            None,
            attn_metadata.max_query_len,
            attn_metadata.max_seq_len,
            self.scale,
            True,
            -1,
            -1,
            torch.float32,
            False,
            block_table,
        )
        return output
