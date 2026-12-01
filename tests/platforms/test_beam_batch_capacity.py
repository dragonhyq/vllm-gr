# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Provider extensions must not widen CUDA/Ascend admission or allocation."""

from collections.abc import Callable
from types import SimpleNamespace

import msgspec
import pytest

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.config.models import SUPPORTED_BEAM_BATCH_SIZES, DeploymentOptions
from vllm_gr.platforms import config as policy
from vllm_gr.platforms.ascend.config import AscendConfigService
from vllm_gr.platforms.cuda.config import CudaConfigService
from vllm_gr.platforms.mlu.config import MLUConfigService
from vllm_gr.v1.beam.batch_contracts import BeamBatchItem
from vllm_gr.v1.beam.dispatch import (
    GR_STAGE_OUTPUT_ATTR,
    GRDeviceStateRef,
    GRStageKind,
    GRStageMetadata,
    validate_dispatch_request,
    validate_dispatch_session,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "service", [CudaConfigService, AscendConfigService, MLUConfigService]
)
@pytest.mark.parametrize("size", [8, 9, 16, 32, 33])  # type: ignore[misc]
def test_backend_batch_admission_and_worker_transport(
    monkeypatch: pytest.MonkeyPatch, service: type[policy.BackendConfigService], size: int
) -> None:
    monkeypatch.setattr(policy, "engine_config_service", service)
    base = make_batch_request()
    items = tuple(
        BeamBatchItem(
            item_index=i,
            request=msgspec.structs.replace(
                base.items[0].request,
                request_id=base.batch_id if i == 0 else f"{base.batch_id}:{i}",
            ),
        )
        for i in range(size)
    )
    request = msgspec.structs.replace(base, items=items)
    metadata = GRStageMetadata(
        session_id=request.batch_id,
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef(request.batch_id, 0),
        beam_params=request.beam_params,
        output_options=request.output_options,
        num_prompt_tokens=3 * size,
        session_init=request,
        request_ids=tuple(item.request.request_id for item in items),
        num_prompt_tokens_by_request=(3,) * size,
    )
    output = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {request.batch_id: metadata}})
    checks: tuple[Callable[[], object], ...] = (
        lambda: DeploymentOptions(beam_batch_sizes=(size,)),
        lambda: validate_dispatch_request(request),
        lambda: validate_dispatch_session(output),
    )
    for check in checks:
        if size <= (32 if service is MLUConfigService else 8):
            check()
        else:
            with pytest.raises(ValueError, match="beam batch sizes"):
                check()


def test_existing_batches_and_allocation_bounds_do_not_resolve_a_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_lookup() -> None:
        pytest.fail("existing batch admission must not activate a provider")

    monkeypatch.setattr(policy, "engine_config_service", unexpected_lookup)
    assert SUPPORTED_BEAM_BATCH_SIZES == tuple(range(1, 9))
    assert DeploymentOptions().beam_batch_sizes == (1, 2, 4)
    for size in SUPPORTED_BEAM_BATCH_SIZES:
        policy.validate_beam_batch_size(size)
        DeploymentOptions(beam_batch_sizes=(size,))
