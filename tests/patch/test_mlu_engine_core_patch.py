# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from unittest.mock import Mock

import pytest
from vllm.config import VllmConfig

from vllm_gr import patch
from vllm_gr.platforms.mlu import scheduler_patch
from vllm_gr.platforms.mlu.engine_core_patch import _initialize_mlu_engine_core_beam_patches

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("beam", [True, False])
def test_mlu_scheduler_in_child_plan(monkeypatch: pytest.MonkeyPatch, beam: bool) -> None:
    config = Mock(spec=VllmConfig)
    widths = {"beam_width": [4], "candidate_width": [4]}
    config.additional_config = {"vllm_gr": {"gr": widths}} if beam else {}

    # The upstream scheduler already passes while the vendor override needs repair.
    base = patch.BeamPatch(name="scheduler", apply=Mock(), verify=lambda: None)
    monkeypatch.setattr(patch, "_engine_core_beam_patches", lambda: (base,))
    monkeypatch.setattr(patch, "_LAST_BEAM_PATCH_REPORT", None)
    install = Mock()
    monkeypatch.setattr(scheduler_patch, "install_mlu_scheduler_patch", install)
    monkeypatch.setattr(
        scheduler_patch,
        "validate_mlu_scheduler_patch",
        lambda _: None if install.called else "missing hook",
    )

    for status in ("applied", "already_applied"):
        _initialize_mlu_engine_core_beam_patches(config)
        report = patch.get_last_beam_patch_report()
        assert report is not None
        expected = {"scheduler": "already_applied"}
        if beam:
            expected["mlu_scheduler"] = status
        assert report.statuses() == expected

    if beam:
        install.assert_called_once_with(config)
    else:
        install.assert_not_called()
