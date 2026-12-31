# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host L1 and MLU L2 tests for MLU GR Beam state, candidates, constraints, and attention."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.table import ConstraintTable
from vllm_gr.platforms.mlu.gr.beam.candidates import (
    MLUConstraintBackend,
    StageProjection,
    select_unconstrained_candidates,
)
from vllm_gr.platforms.mlu.gr.output import attach_stage_receipt, format_terminal
from vllm_gr.platforms.mlu.gr.platform import MLUGRPlatform
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
from vllm_mlu_native.beam.state import BeamState, PackedSuffixKV, advance_beams


class _IntTokenizer:
    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, list):
            return [int(t) for t in tokens]
        return int(tokens)


def _build_small_csr3_table(vocab_size: int = 256) -> ConstraintTable:
    """Two-root 3-stage catalog trie for deterministic constraint tests."""
    roots = [
        [(10, 20, 30), (10, 20, 31), (10, 21, 32), (11, 22, 33)],
        [(12, 23, 34), (12, 23, 35)],
    ]
    return ConstraintTableArtifactCompiler(
        _IntTokenizer(), vocab_size, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [compile_relations_json([[str(tok) for tok in t] for t in root]) for root in roots]
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_advance_beams_and_packed_suffix_kv_cpu() -> None:
    # Prefill stage: B=2, input_width=1, K=3 -> output_width=2
    tokens0 = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    logp0 = torch.tensor([[-0.2, -0.2, -0.9], [-0.5, -0.1, -0.8]], dtype=torch.float32)
    valid0 = torch.tensor([[True, True, True], [True, True, False]])
    state0, parents0 = advance_beams(
        None, tokens0, logp0, valid0, batch_size=2, output_width=2
    )
    assert isinstance(state0, BeamState)
    # Tie on req 0 (-0.2 vs -0.2) preserves lower index (10 before 11).
    assert state0.sequences.squeeze(-1).tolist() == [[10, 11], [21, 20]]
    assert parents0.tolist() == [[0, 0], [0, 0]]

    # Decode stage: B=2, input_width=2, K=2 -> output_width=2
    tokens1 = torch.tensor([[30, 31], [32, 33], [40, 41], [42, 43]], dtype=torch.int32)
    logp1 = torch.tensor([[-0.5, -0.9], [-0.1, -0.8], [-0.9, -0.9], [-0.05, -0.9]])
    valid1 = torch.ones((4, 2), dtype=torch.bool)
    state1, parents1 = advance_beams(
        state0, tokens1, logp1, valid1, batch_size=2, output_width=2
    )
    assert parents1.tolist() == [[1, 0], [1, 0]]
    assert state1.sequences.tolist() == [[[11, 32], [10, 30]], [[20, 42], [21, 40]]]

    # PackedSuffixKV LBHNC from_cache + same-width & width-change reorder
    fake_cache = {"layer.0": torch.zeros((2, 4, 2, 16, 8), dtype=torch.float32)}
    bank = PackedSuffixKV.from_cache(fake_cache, batch_size=2, beam_width=2, steps=3, device="cpu")
    assert bank.storage.shape == (2, 1, 2, 2, 2, 3, 8)
    for b in range(2):
        for w in range(2):
            bank.storage[:, 0, b, w, :, 0, :].fill_(float(b * 10 + w + 1))
    scratch = bank.new_scratch()
    bank.reorder_to(bank, parents1, scratch)
    assert bank.storage[0, 0, 0, 0, 0, 0, 0].item() == 2.0  # parent 1 of req 0
    assert bank.storage[0, 0, 0, 1, 0, 0, 0].item() == 1.0  # parent 0 of req 0
    assert bank.storage[0, 0, 1, 0, 0, 0, 0].item() == 12.0  # parent 1 of req 1


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_and_csr3_constraint_backend_cpu() -> None:
    logits = torch.tensor([[1.0, 3.0, 3.0, -2.0], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    temps = torch.tensor([1.0], dtype=torch.float32)
    out = select_unconstrained_candidates(logits, temps, top_k=2)
    assert out.token_ids[0].tolist() == [1, 2]
    assert out.token_ids[1].tolist() == [0, 1]
    assert out.valid_mask.all()

    table = _build_small_csr3_table(vocab_size=256)
    backend = MLUConstraintBackend(
        table, device=torch.device("cpu"), max_top_k=4, max_rows=4, dtype=torch.float32
    )
    try:
        full_logits = torch.zeros((2, 256), dtype=torch.float32)
        full_logits[0, 11] = 2.0
        full_logits[0, 10] = 1.0
        full_logits[1, 12] = 3.0
        prefixes = torch.zeros((2, 3), dtype=torch.int32)
        res0 = backend.select_for_rows(
            full_logits,
            ConstraintMetadata(prefixes, torch.tensor([1.0]), current_step=0, top_k=2),
            trie_ids=(0, 1),
        )
        assert res0.token_ids[0].tolist() == [11, 10]
        assert res0.valid_mask[0].tolist() == [True, True]
        assert res0.token_ids[1].tolist() == [12, 0]
        assert res0.valid_mask[1].tolist() == [True, False]

        # Test stage_vocab compact logits + StageProjection
        backend.prepare_stage_vocab(True)
        assert backend.stage_vocab is not None
        weight = torch.randn((256, 16), dtype=torch.float32)
        proj = StageProjection(weight, backend.stage_vocab)
        compact = proj.compute_logits(torch.randn((2, 16), dtype=torch.float32), stage_index=0)
        res_compact = backend.select_for_rows(
            compact,
            ConstraintMetadata(prefixes, torch.tensor([1.0]), current_step=0, top_k=2),
            trie_ids=(0, 1),
        )
        assert set(res_compact.token_ids[0].tolist()) == {10, 11}
        assert res_compact.token_ids[1, 0].item() == 12
        proj.close()
    finally:
        backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mlu_gr_platform_and_async_format_contracts() -> None:
    plat = MLUGRPlatform()
    assert plat.backend_id == "mlu"
    assert plat.requires_beam_only is True
    assert plat.requires_custom_beam_attention is True
    assert plat.get_gr_worker_cls() == "vllm_gr.platforms.mlu.gr.worker.MLUGRWorker"

    # Verify format_terminal & attach_stage_receipt
    scores_f32 = torch.tensor([[-0.25, -1.5]], dtype=torch.float32)
    packed = torch.cat(
        [
            torch.tensor([[[10, 20], [11, 21]]], dtype=torch.int32),
            scores_f32.view(torch.int32).unsqueeze(-1),
            torch.ones((1, 2, 1), dtype=torch.int32),
        ],
        dim=-1,
    )
    meta = SimpleNamespace(
        session_id="s1",
        dispatch_id=1,
        stage_index=1,
        output_device_state="released",
        is_last_stage=True,
        owner_generation=1,
        num_prompt_tokens=8,
        num_prompt_tokens_by_request=(8,),
        beam_params=SimpleNamespace(
            stop_token_ids=(), ignore_stop_tokens=True, length_penalty=1.0
        ),
        output_options=SimpleNamespace(
            num_return_sequences=2,
            include_parent_beam_indices=False,
            include_cumulative_logprob=True,
            include_stop_token=True,
        ),
    )
    result = format_terminal(packed, meta, ("r0",), steps=2)
    assert result.failure is None and result.output is not None
    seqs = result.output.items[0].sequences
    assert seqs[0].token_ids == (10, 20)
    assert seqs[0].cumulative_logprob == pytest.approx(-0.25)
    out_obj = SimpleNamespace()
    attach_stage_receipt(out_obj, meta, result, resources_released=True)
    assert hasattr(out_obj, GR_WORKER_RESULT_ATTR)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mlu_gr_worker_and_stage_adapter_wiring() -> None:
    from vllm_gr.platforms.mlu.gr import runner as gr_runner
    from vllm_gr.platforms.mlu.gr.beam import provider as gr_provider
    from vllm_gr.platforms.mlu.gr.worker import MLUGRWorker
    from vllm_mlu_native.platform import WORKER_CLS
    from vllm_mlu_native.worker.model_runner import MLUModelRunner
    from vllm_mlu_native.worker.worker import WorkerBase

    plat = MLUGRPlatform()
    assert plat.get_stage_adapter() is gr_runner

    vllm_config = SimpleNamespace(
        additional_config={
            "vllm_gr": {
                "gr": {
                    "beam_width": [4, 4, 4],
                    "candidate_width": [4, 4, 4],
                    "beam_batch_sizes": [1],
                }
            }
        },
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(worker_cls=WORKER_CLS),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
    )
    plat.check_and_update_gr_config(vllm_config)
    assert vllm_config.parallel_config.worker_cls == "vllm_gr.platforms.mlu.gr.worker.MLUGRWorker"

    installed: list[object] = []
    with (
        patch.object(WorkerBase, "__init__", return_value=None),
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=plat),
        patch("vllm_gr.platforms.install_gr_platform_on_worker", side_effect=installed.append),
    ):
        worker = MLUGRWorker(vllm_config, 0, 0, "local")
    assert installed == [vllm_config]
    assert worker._stage_adapter is gr_runner

    worker.vllm_config = vllm_config
    worker.device = torch.device("cpu")
    runner = worker._make_model_runner()
    assert isinstance(runner, MLUModelRunner)
    assert runner.stage_adapter is gr_runner
    assert runner.beam_provider is gr_provider
    assert runner.unquantized_moe is False

    stats = runner.gr_graph_status()
    assert stats["mode"] == "eager"
    assert stats["captured"] == []
    assert stats["captured_shapes"] == []

    # Without beam_execution initialized, gr_runner rejects ordinary LLM work.
    with pytest.raises(NotImplementedError, match="ordinary LLM"):
        runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0))
    with pytest.raises(RuntimeError, match="No pending GR sampling stage"):
        runner.sample_tokens(None)

    # Pure native runner without StageAdapter rejects execute_model / sample_tokens.
    bare_runner = MLUModelRunner(vllm_config, torch.device("cpu"))
    with pytest.raises(NotImplementedError, match="stage adapter"):
        bare_runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0))
    with pytest.raises(NotImplementedError, match="stage adapter"):
        bare_runner.sample_tokens(None)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.mlu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])  # type: ignore[misc]
def test_mlu_beam_decode_attention_matches_oracle(dtype_name: str) -> None:
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    if not torch.mlu.is_available():
        pytest.skip("MLU device required")

    from vllm_mlu_native.attention.backend import BeamDecodeMetadata, MLUAttentionImpl

    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    dtype = getattr(torch, dtype_name)
    B, W, Hq, Hkv, D, BS, steps = 2, 4, 16, 8, 128, 128, 3
    rng = torch.Generator().manual_seed(77)

    # Paged prefix KV cache in LBHNC: [2, num_blocks, Hkv, BS, D]
    kv_cache = torch.randn((2, 6, Hkv, BS, D), generator=rng).to(dtype).to(device)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    prefix_lens = torch.tensor([180, 140], dtype=torch.int32, device=device)
    cu_q = torch.arange(0, (B + 1) * W, W, dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, 180, 320], dtype=torch.int32, device=device)

    bank = PackedSuffixKV(["layer.0"], B, W, Hkv, steps, D, device=device, dtype=dtype)
    impl = MLUAttentionImpl(Hq, D, D**-0.5, Hkv)
    layer = SimpleNamespace(layer_name="layer.0")
    rep = Hq // Hkv

    # Run 3 sequential decode steps and check against exact FP32 SDPA over [prefix || suffix].
    hist_k = []
    hist_v = []
    for step in range(steps):
        # Split from a packed QKV projection so q, k, v are all strided views.
        qkv = torch.randn((B * W, (Hq + 2 * Hkv) * D), generator=rng).to(dtype).to(device)
        q_raw, k_raw, v_raw = qkv.split([Hq * D, Hkv * D, Hkv * D], dim=-1)
        q = q_raw.view(B * W, Hq, D)
        k = k_raw.view(B * W, Hkv, D)
        v = v_raw.view(B * W, Hkv, D)
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        hist_k.append(k.reshape(B, W, Hkv, 1, D))
        hist_v.append(v.reshape(B, W, Hkv, 1, D))

        # Test both eager mode and static step_tensor/suffix_context_lens mode (MLU Graph ABI).
        if step < 2:
            meta = BeamDecodeMetadata(
                bt, prefix_lens, cu_q, cu_kv, 180, bank.caches, decode_step=step
            )
        else:
            step_t = torch.tensor([step], dtype=torch.long, device=device)
            suffix_bt = torch.arange(B * W, dtype=torch.int32, device=device).unsqueeze(1)
            suffix_lens = torch.full((B * W,), step + 1, dtype=torch.int32, device=device)
            meta = BeamDecodeMetadata(
                bt,
                prefix_lens,
                cu_q,
                cu_kv,
                180,
                bank.caches,
                decode_step=step,
                step_tensor=step_t,
                suffix_block_table=suffix_bt,
                suffix_context_lens=suffix_lens,
            )
        out = impl.forward(
            layer,
            q,
            k,
            v,
            kv_cache,
            meta,
            torch.empty((B * W, Hq, D), dtype=dtype, device=device),
        )
        torch.mlu.synchronize()

        sk_all = torch.cat(hist_k, dim=3)  # [B, W, Hkv, step+1, D]
        sv_all = torch.cat(hist_v, dim=3)
        for b in range(B):
            plen = int(prefix_lens[b].item())
            b0, b1 = bt[b].tolist()
            pk = torch.cat([kv_cache[0, b0], kv_cache[0, b1]], dim=1)[:, :plen].float()
            pv = torch.cat([kv_cache[1, b0], kv_cache[1, b1]], dim=1)[:, :plen].float()
            for w in range(W):
                fk = torch.cat([pk, sk_all[b, w].float()], dim=1).repeat_interleave(rep, dim=0)
                fv = torch.cat([pv, sv_all[b, w].float()], dim=1).repeat_interleave(rep, dim=0)
                ref = F.scaled_dot_product_attention(
                    q.reshape(B, W, Hq, D)[b, w].float().unsqueeze(1), fk, fv, scale=D**-0.5
                ).squeeze(1)
                torch.testing.assert_close(
                    out.view(B, W, Hq, D)[b, w].float().cpu(), ref.cpu(), atol=0.02, rtol=0.02
                )
    assert "vllm_mlu" not in sys.modules


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.mlu_test  # type: ignore[misc]
def test_mlu_constraint_backend_on_mlu() -> None:
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("MLU device required")

    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    table = _build_small_csr3_table(vocab_size=256)
    backend = MLUConstraintBackend(
        table, device=device, max_top_k=4, max_rows=4, dtype=torch.bfloat16
    )
    try:
        backend.prepare_stage_vocab(True)
        assert backend.stage_vocab is not None
        logits = torch.zeros((2, 256), dtype=torch.bfloat16, device=device)
        logits[0, 31] = 3.0
        logits[0, 30] = 1.0
        logits[1, 35] = 4.0
        logits[1, 34] = 2.0
        prefixes = torch.tensor([[10, 20, 0], [12, 23, 0]], dtype=torch.int32, device=device)
        res = backend.select_for_rows(
            logits,
            ConstraintMetadata(
                prefixes, torch.tensor([1.0], device=device), current_step=2, top_k=2
            ),
            trie_ids=(0, 1),
        )
        assert res.token_ids[0].tolist() == [31, 30]
        assert res.token_ids[1].tolist() == [35, 34]
        assert res.valid_mask.all()
    finally:
        backend.close()
    assert "vllm_mlu" not in sys.modules
