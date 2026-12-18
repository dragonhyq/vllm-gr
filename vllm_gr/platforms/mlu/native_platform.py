# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM 0.34 platform identity and single-device MLU configuration."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from vllm.platforms.interface import DeviceCapability, Platform, PlatformEnum

from . import require_v2_model_runner

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig


def register() -> str | None:
    """Discover an explicitly selected MLU without binding a device."""
    if "vllm_gr_mlu" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return None
    try:
        import torch_mlu  # noqa: F401 - registers torch.mlu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_mlu":
            return None
        raise

    if torch.mlu.device_count() > 0:
        from .runtime import install_mlu_triton_compat

        install_mlu_triton_compat()
        return "vllm_gr.platforms.mlu.native_platform.MLUPlatform"
    return None


def require_single_rank(config: ParallelConfig) -> None:
    if (
        config.tensor_parallel_size != 1
        or config.pipeline_parallel_size != 1
        or config.data_parallel_size != 1
        or config.prefill_context_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or config.enable_expert_parallel
    ):
        raise ValueError("The independent MLU backend supports single-rank execution only")


_SUPPORTED_BLOCK_SIZES = (16, 32, 64, 128)


class MLUPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "mlu"
    device_type = "mlu"
    dispatch_key = "MLU"
    device_control_env_var = "CN_VISIBLE_DEVICES"
    dist_backend = "cncl"
    simple_compile_backend = "eager"

    @classmethod
    def opaque_attention_op(cls) -> bool:
        # Keep KV and attention metadata outside traced model fragments.
        return True

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def import_kernels(cls) -> None:
        # The native platform uses torch_mlu_ops, not vLLM's CUDA extensions.
        pass

    @classmethod
    def import_ir_kernels(cls) -> None:
        from .ops import register_ir_ops

        register_ir_ops()

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig) -> IrOpPriorityConfig:
        from vllm.config.kernel import IrOpPriorityConfig

        from .ops import register_ir_ops

        provider = register_ir_ops()
        return IrOpPriorityConfig.with_default(
            ["native"],
            rms_norm=[provider, "native"],
            fused_add_rms_norm=[provider, "native"],
        )

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        if not torch.mlu.is_initialized():
            return None
        major, minor = torch.mlu.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.mlu.get_device_name(device_id)

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return str(torch.mlu.get_device_properties(device_id).uuid)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        # Native vLLM may query memory before spawning the Worker. Avoid
        # initializing the MLU runtime in the parent process just to answer it.
        if not torch.mlu.is_initialized():
            raise NotImplementedError("MLU total memory requires an initialized runtime")
        return int(torch.mlu.get_device_properties(device_id).total_memory)

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        torch.mlu.reset_peak_memory_stats(device)
        return float(torch.mlu.max_memory_allocated(device))

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        torch.mlu.set_device(device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.mlu.manual_seed_all(seed)

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype) -> None:
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"MLU supports FP16 and BF16 model execution, not {dtype}")

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        from vllm.config import CompilationMode, CUDAGraphMode

        compilation = vllm_config.compilation_config
        if compilation.mode is None:
            compilation.mode = CompilationMode.NONE
        if compilation.cudagraph_mode is None:
            compilation.cudagraph_mode = CUDAGraphMode.NONE

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        from vllm.config import CompilationMode, CUDAGraphMode

        require_v2_model_runner(vllm_config)
        parallel = vllm_config.parallel_config
        require_single_rank(parallel)
        if parallel.worker_cls == "auto":
            parallel.worker_cls = "vllm_gr.platforms.mlu.worker.MLUWorker"
        elif isinstance(parallel.worker_cls, str) and parallel.worker_cls.startswith(
            ("vllm_mlu.", "vllm_gr.v1.worker.mlu.", "vllm_gr_mlu.")
        ):
            raise ValueError(
                "Legacy MLU worker_cls is incompatible with native MLU. Use auto."
            )
        cache = vllm_config.cache_config
        if cache.user_specified_block_size:
            if cache.block_size not in _SUPPORTED_BLOCK_SIZES:
                raise ValueError(
                    f"MLU V2 requires KV cache block_size in {_SUPPORTED_BLOCK_SIZES}, "
                    f"got {cache.block_size}"
                )
        else:
            cache.block_size = 128
        if vllm_config.scheduler_config.enable_chunked_prefill:
            raise ValueError("MLU V2 requires complete Prefill")
        compilation = vllm_config.compilation_config
        if compilation.mode != CompilationMode.NONE:
            raise ValueError("MLU V2 Stage 1 currently supports CompilationMode.NONE only")
        if compilation.cudagraph_mode != CUDAGraphMode.NONE:
            raise ValueError("MLU V2 Stage 1 currently supports CUDAGraphMode.NONE only")

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        from .attention import MLUAttentionBackend

        if selected_backend is not None and selected_backend.name != "MLU_EAGER":
            raise ValueError(f"Unsupported MLU Attention backend: {selected_backend}")
        if attn_selector_config.use_non_causal:
            raise ValueError("MLU V2 does not support non-causal attention")
        if attn_selector_config.use_mla or attn_selector_config.use_sparse:
            raise NotImplementedError("MLU V2 supports dense full decoder attention only")
        return f"{MLUAttentionBackend.__module__}.{MLUAttentionBackend.__name__}"
