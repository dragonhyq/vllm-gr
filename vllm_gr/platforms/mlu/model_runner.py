# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned eager MLU ModelRunner V2 using native vLLM model and scheduler contracts."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from .input_batch import EagerInputBatch, RequestState, prepare_input_batch
from .kv_cache import PagedKVCache
from .sampler import OrdinaryRequestState, make_request_state, sample_ordinary_batch

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

    from vllm_gr.constraints.backend import ConstraintBackend
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    from .attention import BeamDecodeMetadata, MLUAttentionMetadata
    from .beam_runner import MLUBeamExecution


LogitsProjection = Callable[[torch.Tensor], torch.Tensor]
PrefixTablePreparer = Callable[
    [tuple[str, ...], tuple[tuple[int, ...], ...], torch.Tensor], None
]
_PendingOrdinaryBatch = tuple[tuple[str, ...], tuple[str, ...], torch.Tensor | None]


@dataclass(frozen=True)
class EagerStepOutput:
    req_ids: tuple[str, ...]
    logits: torch.Tensor | None


WeightStorageSignature = tuple[
    tuple[str, int, torch.Size, tuple[int, ...], torch.dtype, torch.device], ...
]


def _weight_storage_signature(model: Module | None) -> WeightStorageSignature | None:
    if not isinstance(model, torch.nn.Module):
        return None
    return tuple(
        (name, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device)
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
    )


class MLUModelRunner:
    """Native MLU model execution; recommendation decisions remain caller-owned."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.model: Module | None = None
        self.model_memory_usage = 0
        self.kv_cache: PagedKVCache | None = None
        self.requests: dict[str, RequestState] = {}
        self._ordinary_reqs: dict[str, OrdinaryRequestState] = {}
        self._pending_ordinary: _PendingOrdinaryBatch | None = None
        self.beam_execution: MLUBeamExecution | None = None
        self.constraint_backend: ConstraintBackend | VersionedConstraintTable | None = None
        self.graph_manager: Any = None
        self._weights_valid = False
        self._registered_layers: dict[str, Any] = {}
        self._gr_ready = False
        self._gr_loaded_config: Any = None
        self._gr_attention_layers: tuple[Any, ...] = ()
        self._gr_pending_stage_sample: bool | Exception = False

    @property
    def model_config(self) -> ModelConfig:
        return self.vllm_config.model_config

    def _validate_model(self) -> None:
        config = self.vllm_config.model_config
        if (
            config.hf_config.model_type not in ("qwen3", "qwen3_moe")
            or config.quantization is not None
        ):
            raise NotImplementedError(
                "MLU V2 currently supports unquantized Qwen3 Dense and MoE models"
            )
        if config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("MLU V2 requires an FP16 or BF16 model")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.utils.mem_utils import DeviceMemoryProfiler
        from vllm.utils.torch_utils import set_default_torch_dtype

        from .ops import register_model_ops

        self._weights_valid = False
        self._validate_model()

        load_config = self.vllm_config.load_config
        if load_dummy_weights:
            load_config = replace(load_config, load_format="dummy")
        model_config = self.vllm_config.model_config
        target_device = self.device
        if load_config.device is not None:
            requested = torch.device(load_config.device)
            if requested.type != target_device.type or requested.index not in (
                None,
                target_device.index,
            ):
                raise ValueError("MLU model loading requires the Worker device")
        register_model_ops(model_config.hf_config.model_type)
        loader = get_model_loader(load_config)
        context = self.vllm_config.compilation_config.static_forward_context
        existing_names = set(context)
        try:
            with (
                DeviceMemoryProfiler(self.device) as profile,
                set_default_torch_dtype(model_config.dtype),
            ):
                with target_device:
                    model = loader.create_model(
                        vllm_config=self.vllm_config, model_config=model_config
                    )
                loader.load_weights(model, model_config)
                gc.collect()
                torch.mlu.empty_cache()
                process_weights_after_loading(model, model_config, target_device)
                gc.collect()
                torch.mlu.empty_cache()
                self.model = model.eval()
        finally:
            # Construction registers layers even if loading fails before self.model is set.
            self._registered_layers.update(
                (name, layer) for name, layer in context.items() if name not in existing_names
            )
        self.model_memory_usage = profile.consumed_memory
        if "vllm_gr" in (self.vllm_config.additional_config or {}):
            from vllm_gr.config import GRConfig

            gr = GRConfig.from_vllm_config(self.vllm_config)
            if gr.beam_max_width is not None:
                self._initialize_gr()
            else:
                from vllm_gr.v1.worker.runner import initialize_gr_attention

                initialize_gr_attention(self)
        self._weights_valid = True

    def _initialize_gr(self) -> None:
        from vllm_gr.config import GRConfig
        from vllm_gr.config.models import runtime_constraint_table
        from vllm_gr.constraints.loader import load_constraint_backend
        from vllm_gr.v1.worker.hot_update import versioned_constraint_table
        from vllm_gr.v1.worker.runner import initialize_gr_attention

        from .beam_runner import (
            MLUBeamExecution,
            beam_capacity,
            prepare_constraint_backend,
        )
        from .gr_platform import resolve_options

        gr = GRConfig.from_vllm_config(self.vllm_config)
        assert gr.beam_max_width is not None
        options = resolve_options(self.vllm_config, model=self.get_model())
        model = self.vllm_config.model_config
        _, rows = beam_capacity(gr, self.vllm_config.scheduler_config)
        table = runtime_constraint_table(gr)
        if table is not None and table.enabled:
            self.constraint_backend = load_constraint_backend(
                table,
                device=self.device,
                vocab_size=model.get_vocab_size(),
                dtype=model.dtype,
                max_rows=rows,
            )
            self.constraint_backend = versioned_constraint_table(
                self,
                self.constraint_backend,
                prepare_backend=lambda runner, backend: prepare_constraint_backend(
                    runner, backend, stage_lm_head=bool(options.get("stage_lm_head"))
                ),
            )
        tokenizer = None
        if gr.beam_sid_stage_vocab:
            from vllm.tokenizers import get_tokenizer

            tokenizer = get_tokenizer(
                model.tokenizer,
                tokenizer_mode=model.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                revision=model.tokenizer_revision,
            )
        self.beam_execution = MLUBeamExecution(
            self, gr, options, self.constraint_backend, tokenizer
        )
        if not model.enforce_eager:
            from .mlu_graph import MLUGraphManager

            self.graph_manager = MLUGraphManager(self, gr, options)
        initialize_gr_attention(self)

    def capture_startup_graphs(self) -> bool:
        if self.graph_manager is None:
            return False
        return self.graph_manager.capture_startup()

    def graph_reserved_bytes(self) -> int:
        if self.graph_manager is None:
            return 0
        return self.graph_manager.reserved_bytes(self.get_kv_cache_layer_configs())

    @torch.inference_mode()
    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload drained model weights and all derived stage projections."""
        from vllm.model_executor.model_loader.reload.inplace import reload_weights

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        if self.beam_execution is not None:
            self.beam_execution.assert_drained()
        self._weights_valid = False
        graphs = self.graph_manager
        signature = None
        if graphs is not None:
            signature = _weight_storage_signature(self.model)
            if signature is None:
                graphs.close()
            else:
                self.synchronize()
        try:
            reload_weights(
                self.vllm_config, self.model, weights_iterator, weights_path, is_checkpoint_format
            )
            if self.beam_execution is not None:
                self.beam_execution.refresh_projection_weights()
            self.synchronize()
            self.requests.clear()
            self._ordinary_reqs.clear()
            self._pending_ordinary = None
            if graphs is not None and (
                signature is None or signature != _weight_storage_signature(self.model)
            ):
                if signature is not None:
                    graphs.close()
                self.capture_startup_graphs()
        except BaseException:
            if graphs is not None and signature is not None:
                graphs.close()
            raise
        self._weights_valid = True

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        if intermediate_tensors is not None:
            raise NotImplementedError("Single-rank MLU V2 does not support pipeline parallelism")
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR

        if self.beam_execution is None:
            if (
                getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None)
                or getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None
            ):
                raise RuntimeError("GR Beam stage dispatched without beam_max_width configured")
            return self._execute_ordinary_model(scheduler_output)
        from vllm_gr.v1.worker.runner import require_gr_runner

        require_gr_runner(self)
        if getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None:
            return self.retire_gr_stage(scheduler_output)
        if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
            if self._gr_pending_stage_sample is not False:
                raise RuntimeError("GR sampling must consume the preceding stage")
            try:
                result = self.execute_gr_stage(scheduler_output)
            except Exception as error:
                self._gr_pending_stage_sample = error
                raise
            if result is None:
                self._gr_pending_stage_sample = True
            return result
        if scheduler_output.total_num_scheduled_tokens:
            raise NotImplementedError(
                "Mixed ordinary LLM requests on an active GR Beam engine are not supported; "
                "start with beam_max_width=None for ordinary serving"
            )
        from vllm.v1.outputs import ModelRunnerOutput

        self.beam_execution.cancel_finished(scheduler_output.finished_req_ids)
        return ModelRunnerOutput(req_ids=[])

    def execute_gr_stage(
        self,
        scheduler_output: SchedulerOutput,
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        assert self.beam_execution is not None
        return self.beam_execution.execute(scheduler_output)

    def retire_gr_stage(self, frame: SchedulerOutput) -> ModelRunnerOutput:
        from .beam_runner import _retire_bound

        return _retire_bound(self, frame)

    def cancel_finished_gr(self, finished: Iterable[str]) -> None:
        assert self.beam_execution is not None
        self.beam_execution.cancel_finished(finished)

    def sample_gr_stage(
        self,
        grammar_output: GrammarOutput | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if grammar_output is not None:
            raise NotImplementedError("MLU GR does not support structured outputs")
        assert self.beam_execution is not None
        return self.beam_execution.sample()

    def sample_tokens(
        self,
        grammar_output: GrammarOutput | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self._pending_ordinary is not None:
            return self._sample_ordinary_tokens(grammar_output)
        pending = self._gr_pending_stage_sample
        if pending is False:
            raise RuntimeError("No pending sampling stage")
        self._gr_pending_stage_sample = False
        if isinstance(pending, Exception):
            raise pending
        return self.sample_gr_stage(grammar_output)

    def graph_status(self) -> dict[str, Any]:
        if self.graph_manager is None:
            return {"mode": "eager"}
        return self.graph_manager.status()

    def gr_graph_status(self) -> dict[str, Any]:
        status = self.graph_status()
        shapes = status.get("decode_shapes", [])
        return {
            "full_dispatches": 0,
            "fallbacks": 0,
            **status,
            "captured": shapes,
            "captured_shapes": shapes,
            "fallback": {},
        }

    def get_model(self) -> Module:
        if self.model is None:
            raise RuntimeError("MLU model has not been loaded")
        return self.model

    def synchronize(self) -> None:
        torch.mlu.synchronize(self.device)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm.v1.worker.utils import customize_layer_config

        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        configs: dict[str, KVCacheLayerConfig] = {}
        for name, layer in layers.items():
            if layer.kv_sharing_target_layer_name:
                continue
            config = layer.get_kv_cache_config(self.vllm_config)
            if config is not None:
                configs[name] = customize_layer_config(layer.get_attn_backend(), config, name)
        if not configs:
            raise RuntimeError("No native MLU attention layers were registered")
        return configs

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        cache = PagedKVCache(kv_cache_config, self.device)
        context = self.vllm_config.compilation_config.static_forward_context
        for name, tensor in cache.caches.items():
            layer = context.get(name)
            if layer is None:
                raise RuntimeError(f"Attention layer {name!r} is missing from forward context")
            layer.bind_kv_cache(tensor)
        self.kv_cache = cache

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        *,
        decode_token_ids: Mapping[str, int],
    ) -> tuple[dict[str, RequestState], EagerInputBatch]:
        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("MLU KV cache has not been initialized")
        return prepare_input_batch(
            self.requests,
            scheduler_output,
            decode_token_ids,
            block_size=cache.block_size,
            num_blocks=cache.num_blocks,
        )

    def _forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        metadata: MLUAttentionMetadata | BeamDecodeMetadata,
    ) -> torch.Tensor:
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context

        names = (
            self.kv_cache.caches
            if self.kv_cache is not None
            else self.get_kv_cache_layer_configs()
        )
        attn_metadata = dict.fromkeys(names, metadata)
        slot_mapping = (
            dict.fromkeys(names, metadata.slot_mapping) if metadata.slot_mapping is not None else {}
        )
        with (
            torch.inference_mode(),
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=len(input_ids),
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                slot_mapping=slot_mapping,
            ),
        ):
            return self.get_model()(
                input_ids=input_ids,
                positions=position_ids,
                intermediate_tensors=None,
                inputs_embeds=None,
            )

    def _forward(
        self,
        token_ids: tuple[int, ...] | torch.Tensor,
        positions: tuple[int, ...] | torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: MLUAttentionMetadata | BeamDecodeMetadata,
        *,
        logits_projection: LogitsProjection | None = None,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        input_ids = (
            token_ids.to(device=self.device, dtype=torch.long)
            if isinstance(token_ids, torch.Tensor)
            else torch.tensor(token_ids, dtype=torch.long, device=self.device)
        )
        position_ids = (
            positions.to(device=self.device, dtype=torch.long)
            if isinstance(positions, torch.Tensor)
            else torch.tensor(positions, dtype=torch.long, device=self.device)
        )
        all_rows = len(logits_indices) == len(input_ids) and all(
            row == i for i, row in enumerate(logits_indices)
        )
        indices = (
            None if all_rows else torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        )
        with torch.inference_mode(), set_current_vllm_config(self.vllm_config):
            hidden = (
                self.graph_manager.replay(input_ids, position_ids, metadata)
                if self.graph_manager is not None
                else None
            )
            if hidden is None:
                hidden = self._forward_hidden(input_ids, position_ids, metadata)
            selected = hidden if indices is None else hidden.index_select(0, indices)
            logits = (
                self.get_model().compute_logits(selected)
                if logits_projection is None
                else logits_projection(selected)
            )
        if logits is None:
            raise RuntimeError("Single-rank MLU model did not produce logits")
        return logits

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        *,
        decode_token_ids: Mapping[str, int],
        logits_projection: LogitsProjection | None = None,
        output_request_ids: tuple[str, ...] | None = None,
        prepare_prefix_table: PrefixTablePreparer | None = None,
    ) -> EagerStepOutput:
        """Execute the full native logical frame and return one logits row/request.

        Prefix Cache accounting and all block reservations remain native
        scheduler responsibilities. No sampling or Beam decision occurs here.
        """
        from .attention import MLUMetadataBuilder

        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("MLU KV cache has not been initialized")
        states, batch = self.prepare_inputs(scheduler_output, decode_token_ids=decode_token_ids)
        if output_request_ids is not None:
            if len(output_request_ids) != len(batch.req_ids) or set(output_request_ids) != set(
                batch.req_ids
            ):
                raise ValueError(
                    "Output request IDs must be a permutation of scheduled request IDs"
                )
        if batch.req_ids and not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        cache.apply_scheduler_updates(scheduler_output)
        if not batch.req_ids:
            self.requests = states
            return EagerStepOutput((), None)
        max_blocks = max(map(len, batch.block_tables))
        block_table = torch.tensor(
            [row + (0,) * (max_blocks - len(row)) for row in batch.block_tables],
            dtype=torch.int32,
            device=self.device,
        )
        if prepare_prefix_table is not None:
            prepare_prefix_table(batch.req_ids, batch.block_tables, block_table)
        slots = torch.tensor(batch.slot_mapping, dtype=torch.int32, device=self.device)
        metadata = MLUMetadataBuilder.build_native(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self.device
        )
        req_ids = batch.req_ids
        logits_indices = batch.logits_indices
        if output_request_ids is not None and output_request_ids != req_ids:
            indices_by_request = dict(zip(req_ids, logits_indices, strict=True))
            logits_indices = tuple(indices_by_request[rid] for rid in output_request_ids)
            req_ids = output_request_ids
        logits = self._forward(
            batch.token_ids,
            batch.positions,
            logits_indices,
            metadata,
            logits_projection=logits_projection,
        )
        self.requests = states
        return EagerStepOutput(req_ids, logits)

    def _execute_ordinary_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        """Execute an ordinary LLM prefill/decode step and defer sampling to sample_tokens()."""
        from vllm.v1.outputs import ModelRunnerOutput

        from .attention import MLUMetadataBuilder

        if self._pending_ordinary is not None:
            raise RuntimeError("sample_tokens() must consume the preceding execute_model() step")

        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("MLU KV cache has not been initialized")

        next_ordinary_reqs = dict(self._ordinary_reqs)
        for req_id in scheduler_output.finished_req_ids:
            next_ordinary_reqs.pop(req_id, None)
        for req_id in getattr(scheduler_output, "preempted_req_ids", None) or ():
            next_ordinary_reqs.pop(req_id, None)

        if scheduler_output.total_num_scheduled_tokens == 0:
            for req_id in scheduler_output.finished_req_ids:
                self.requests.pop(req_id, None)
            for req_id in getattr(scheduler_output, "preempted_req_ids", None) or ():
                self.requests.pop(req_id, None)
            self._ordinary_reqs = next_ordinary_reqs
            cache.apply_scheduler_updates(scheduler_output)
            return ModelRunnerOutput(req_ids=[])

        for req in scheduler_output.scheduled_new_reqs:
            if req.sampling_params is None:
                raise NotImplementedError(
                    "Native MLU ordinary serving requires sampling_params on every new request"
                )
            prompt_ids = tuple(req.prompt_token_ids or ())
            prefill_ids = tuple(req.prefill_token_ids or ())
            next_ordinary_reqs[req.req_id] = make_request_state(
                req.sampling_params, prompt_ids, prefill_ids, self.device
            )

        decode_token_ids = {
            req_id: state.last_token_id
            for req_id, state in next_ordinary_reqs.items()
            if state.last_token_id is not None
        }
        states, batch = self.prepare_inputs(scheduler_output, decode_token_ids=decode_token_ids)
        cache.apply_scheduler_updates(scheduler_output)

        max_blocks = max(map(len, batch.block_tables))
        block_table = torch.tensor(
            [row + (0,) * (max_blocks - len(row)) for row in batch.block_tables],
            dtype=torch.int32,
            device=self.device,
        )
        slots = torch.tensor(batch.slot_mapping, dtype=torch.int32, device=self.device)
        metadata = MLUMetadataBuilder.build_native(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self.device
        )

        logits: torch.Tensor | None
        if batch.sample_logits_indices:
            logits = self._forward(
                batch.token_ids,
                batch.positions,
                batch.sample_logits_indices,
                metadata,
            )
        else:
            # Every request in this step is mid-chunked-prefill; populate KV cache only.
            input_ids = torch.tensor(batch.token_ids, dtype=torch.long, device=self.device)
            position_ids = torch.tensor(batch.positions, dtype=torch.long, device=self.device)
            self._forward_hidden(input_ids, position_ids, metadata)
            logits = None

        self.requests = states
        self._ordinary_reqs = next_ordinary_reqs
        self._pending_ordinary = (batch.req_ids, batch.sample_req_ids, logits)
        return None

    def _sample_ordinary_tokens(
        self,
        grammar_output: GrammarOutput | None = None,
    ) -> ModelRunnerOutput:
        """Sample next tokens for the preceding ordinary execute_model() step."""
        from vllm.v1.outputs import ModelRunnerOutput

        pending = self._pending_ordinary
        if pending is None:
            raise RuntimeError("sample_tokens() called without a preceding execute_model() step")
        self._pending_ordinary = None
        if grammar_output is not None:
            raise NotImplementedError(
                "Native MLU ordinary serving does not support structured outputs"
            )
        all_req_ids, sample_req_ids, logits = pending
        req_states = [self._ordinary_reqs[req_id] for req_id in sample_req_ids]
        sampled_token_ids, logprobs = sample_ordinary_batch(
            logits, req_states, all_req_ids, sample_req_ids
        )
        return ModelRunnerOutput(
            req_ids=list(all_req_ids),
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
        )

    def profile_run(self) -> None:
        """Profile non-KV memory on a maximum-budget synthetic forward pass."""
        config = self.vllm_config
        max_len = config.model_config.max_model_len
        total = min(
            config.scheduler_config.max_num_batched_tokens,
            max_len * config.scheduler_config.max_num_seqs,
        )
        self._profile_tokens(total)

    def _profile_tokens(self, total: int) -> None:
        from .attention import MLUMetadataBuilder

        config = self.vllm_config
        num_reqs = min(config.scheduler_config.max_num_seqs, total)
        uniform, extra = divmod(total, num_reqs)
        lengths = [uniform + (i < extra) for i in range(num_reqs)]
        starts = [0]
        positions: list[int] = []
        for length in lengths:
            positions.extend(range(length))
            starts.append(starts[-1] + length)
        metadata = MLUMetadataBuilder.build_native(
            tuple(starts), tuple(lengths), None, None, self.device
        )
        self._forward(
            (0,) * starts[-1],
            tuple(positions),
            tuple(end - 1 for end in starts[1:]),
            metadata,
        )
        torch.mlu.synchronize(self.device)

    def _release_layer_registrations(self) -> None:
        if not self._registered_layers:
            return
        context = self.vllm_config.compilation_config.static_forward_context
        for name, layer in self._registered_layers.items():
            if context.get(name) is layer:
                del context[name]
        self._registered_layers.clear()

    def shutdown(self) -> None:
        self._weights_valid = False
        self._gr_ready = False
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "model", None)
            cleanup.callback(self.requests.clear)
            cleanup.callback(self._ordinary_reqs.clear)
            cleanup.callback(setattr, self, "_pending_ordinary", None)
            cleanup.callback(self._release_layer_registrations)
            if self.kv_cache is not None:
                cleanup.callback(setattr, self, "kv_cache", None)
                context = self.vllm_config.compilation_config.static_forward_context
                for name in self.kv_cache.caches:
                    if (layer := self._registered_layers.get(name, context.get(name))) is not None:
                        cleanup.callback(layer.bind_kv_cache, torch.empty(0))
            if self.graph_manager is not None:
                cleanup.callback(setattr, self, "graph_manager", None)
                cleanup.callback(self.graph_manager.close)
            if self.constraint_backend is not None:
                cleanup.callback(setattr, self, "constraint_backend", None)
                cleanup.callback(self.constraint_backend.close)
            if self.beam_execution is not None:
                from vllm_gr.v1.worker.runner import close_gr_attention

                cleanup.callback(close_gr_attention, self)
                cleanup.callback(setattr, self, "beam_execution", None)
                cleanup.callback(self.beam_execution.close)
