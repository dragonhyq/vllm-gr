# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU GR Worker using the vendor's device setup and runner factory seam."""

from vllm_mlu.v1.worker.gpu_worker import MLUWorker

from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie


class MLUGRWorker(MLUWorker):
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms.mlu.config_patch import install_mlu_config_filter

        install_mlu_config_filter()
        super().__init__(*args, **kwargs)

    def init_device(self):
        from vllm_mlu._mlu_utils import VLLM_MLU_DP_AR_OVERLAP

        from .numpy_staging import install_numpy_staging

        if not self.use_v2_model_runner:
            raise ValueError("MLU GR runner integration requires ModelRunner V2")
        if self.vllm_config.is_mm_encoder_only or VLLM_MLU_DP_AR_OVERLAP:
            raise NotImplementedError(
                "MLU GR requires the standard MLUModelRunner; encoder-only and overlap "
                "runners are not supported"
            )
        install_numpy_staging()
        return super().init_device()

    def _make_model_runner(self):
        from .model_runner import MLUGRModelRunner

        return MLUGRModelRunner(self.vllm_config, self.device)
