# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real OneRec-1.7B end-to-end GR Beam Search (unconstrained & constrained) on MLU."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.l2, pytest.mark.mlu_test, pytest.mark.model_test]


class _IntTokenizer:
    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, list):
            return [int(t) for t in tokens]
        return int(tokens)


def _write_onerec_constraint_artifact(
    path: Path, model_path: str, vocab_size: int
) -> tuple[set[tuple[int, int, int]], str, str]:
    """Build a canonical 3-stage CSR3 catalog trie artifact for OneRec-1.7B."""
    from transformers import AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer_digest = compute_tokenizer_digest(tokenizer)
    items = [
        (100, 200, 300),
        (100, 200, 301),
        (100, 201, 302),
        (100, 201, 303),
        (101, 202, 304),
        (101, 202, 305),
        (102, 203, 306),
        (102, 203, 307),
    ]
    table = ConstraintTableArtifactCompiler(
        _IntTokenizer(), vocab_size, tokenizer_digest=tokenizer_digest
    ).compile_tries([compile_relations_json([[str(tok) for tok in t] for t in items])])
    artifact_digest = save_constraint_table_artifact(table, path)
    return set(items), artifact_digest, tokenizer_digest


def test_onerec_gr_beam_unconstrained_and_constrained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = os.environ.get("ONEREC_MODEL")
    if not model_path or not Path(model_path).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    import torch

    if not torch.mlu.is_available():
        pytest.skip("No usable MLU device")

    from vllm_gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    # 1. Unconstrained 3-step GR Beam Search (B=2, W=4) through public GRLLM API.
    with GRLLM(
        model=model_path,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "beam_batch_sizes": [1, 2],
            "beam_graph_enabled": False,
            "worker_decision": True,
            "constraint_mode": "none",
        },
    ) as llm:
        prompts = [
            {"prompt_token_ids": list(range(1, 33))},
            {"prompt_token_ids": list(range(1, 25))},
        ]
        params = BeamSearchParams(beam_width=4, max_tokens=3, temperature=1.0, ignore_eos=True)
        outputs = llm.beam_search(prompts, params)
        assert len(outputs) == 2
        for prompt, item in zip(prompts, outputs, strict=True):
            prompt_ids = prompt["prompt_token_ids"]
            assert len(item.sequences) == 4
            scores = [seq.cum_logprob for seq in item.sequences]
            assert all(np.isfinite(s) for s in scores)
            assert scores == sorted(scores, reverse=True)
            for seq in item.sequences:
                assert seq.tokens[: len(prompt_ids)] == prompt_ids
                assert len(seq.tokens) == len(prompt_ids) + 3

    # 2. Constrained 3-stage CSR3 Catalog Trie GR Beam Search on OneRec-1.7B.
    artifact = tmp_path / "onerec_catalog.npz"
    legal_items, artifact_digest, tokenizer_digest = _write_onerec_constraint_artifact(
        artifact, model_path, vocab_size=176384
    )
    with GRLLM(
        model=model_path,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "beam_batch_sizes": [1, 2],
            "beam_graph_enabled": False,
            "worker_decision": True,
            "constraint_mode": "table",
            "constraint_table": {
                "path": str(artifact),
                "format": "constraint_table_v2",
                "max_top_k": 4,
                "digests": {
                    "artifact": artifact_digest,
                    "tokenizer": tokenizer_digest,
                },
            },
        },
    ) as llm_c:
        constrained_prompt = list(range(1, 33))
        outputs_c = llm_c.beam_search(
            [{"prompt_token_ids": constrained_prompt}],
            BeamSearchParams(beam_width=4, max_tokens=3, temperature=1.0, ignore_eos=True),
        )
        assert len(outputs_c) == 1
        assert len(outputs_c[0].sequences) == 4
        scores_c = [seq.cum_logprob for seq in outputs_c[0].sequences]
        assert scores_c == sorted(scores_c, reverse=True)
        for seq in outputs_c[0].sequences:
            assert seq.tokens[: len(constrained_prompt)] == constrained_prompt
            generated = tuple(seq.tokens[len(constrained_prompt) :])
            assert generated in legal_items
            assert np.isfinite(seq.cum_logprob)

    assert "vllm_mlu" not in sys.modules
