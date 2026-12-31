# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install the GR adapter before allocating native MLU worker resources."""

from __future__ import annotations

import inspect
from typing import Any

from vllm_gr.v1.worker.readiness import worker_backend_readiness
from vllm_mlu_native.worker.model_runner import MLUModelRunner
from vllm_mlu_native.worker.worker import MLUWorker

from .config import needs_stage_adapter
from .runtime import check_runtime


class MLUGRWorker(MLUWorker):
    get_gr_worker_readiness = worker_backend_readiness

    def _check_runtime(self) -> None:
        check_runtime()

    def __init__(
        self,
        vllm_config: Any,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(vllm_config, local_rank, rank, distributed_init_method, is_driver_worker)
        self._stage_adapter = None
        if needs_stage_adapter(vllm_config):
            from vllm_gr.platforms import (
                get_current_gr_platform,
                install_gr_platform_on_worker,
            )

            # vLLM can return None for missing platform attributes.
            factory = getattr(get_current_gr_platform(), "get_stage_adapter", None)
            adapter = factory() if callable(factory) else None
            if adapter is None:
                raise RuntimeError(
                    "MLU GR platform must provide a stage adapter via get_stage_adapter()"
                )
            if inspect.isabstract(adapter):
                raise RuntimeError("MLU GR stage adapter must implement all abstract methods")
            methods = (
                ("initialize", 1),
                ("execute_model", 2),
                ("sample_tokens", 2),
                ("graph_status", 1),
            )
            for method, arity in methods:
                fn = getattr(adapter, method, None)
                if not callable(fn):
                    raise RuntimeError(f"MLU GR stage adapter must implement {method}()")
                if inspect.isclass(adapter):
                    try:
                        inspect.signature(fn).bind(*([None] * arity))
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Invalid stage adapter signature for {method}()"
                        ) from exc
            install_gr_platform_on_worker(vllm_config)
            self._stage_adapter = adapter

    def _make_model_runner(self) -> MLUModelRunner:
        from vllm_gr.models import model_features

        from .beam import provider

        assert self.device is not None
        model = self.vllm_config.model_config
        features = model_features(model.hf_config.model_type)
        return MLUModelRunner(
            self.vllm_config,
            self.device,
            stage_adapter=self._stage_adapter,
            beam_provider=provider,
            unquantized_moe=features.unquantized_moe,
        )

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        try:
            super().load_model(load_dummy_weights=load_dummy_weights)
        finally:
            from vllm_gr.platforms import fence_attention_selection_cache

            fence_attention_selection_cache()

    def reload_trie(self, path: str, version: str) -> dict[str, Any]:
        from vllm_gr.v1.worker.hot_update import reload_trie

        self._require_runner()
        return reload_trie(self, path, version)

    def get_gr_beam_graph_runtime_stats(self) -> dict[str, Any]:
        return self._require_runner().gr_graph_status()
