# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU GR Runner with vendor allocation and eager Beam execution."""

from vllm_mlu.v1.worker.gpu.model_runner import MLUModelRunner

from vllm_gr.v1.worker.runner import load_gr_model

from .beam_stage_runner import close_stage_runner
from .model_runner_patch import _close_on_shutdown, _guard_execute, _guard_sample


class MLUGRModelRunner(MLUModelRunner):
    load_model = load_gr_model(MLUModelRunner.load_model, close_runtime=close_stage_runner)
    execute_model = _guard_execute(MLUModelRunner.execute_model)
    sample_tokens = _guard_sample(MLUModelRunner.sample_tokens)
    shutdown = _close_on_shutdown(MLUModelRunner.shutdown)

    def gr_graph_status(self):
        return {"captured": False, "fallback": True}
