# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU Beam candidate selection, catalog routing, and stage projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from vllm_gr.config import ConstraintBackendKind
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    Capabilities,
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
    SelectionResult,
    build_constraint_output,
    metadata_from_request,
    result_from_output,
    validate_select_inputs,
)
from vllm_gr.constraints.layout.csr3 import csr3_table_set
from vllm_gr.constraints.readiness import readiness_cases, run_device_readiness
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES, ConstraintTable

_SID_TOKEN = re.compile(r"<s_([abc])_([0-9]+)>")


def _temperature_log_softmax_topk(
    scores_in: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    *,
    legal_mask: torch.Tensor | None = None,
    pad_value: float = -float("inf"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact stable FP32 temperature-scaled log-softmax and Top-K on device or CPU."""
    rows, width = scores_in.shape
    temperature = temperatures.float().reshape(-1, 1)
    divisors = torch.where(temperature == 0, torch.ones_like(temperature), temperature)
    scores = scores_in.float()
    finite = torch.isfinite(scores)
    if legal_mask is not None:
        finite = finite & legal_mask
    scores = scores.masked_fill(~finite, -float("inf"))
    sorted_scores, local_ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    maximum = sorted_scores[:, :1]
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    # Center before scaling small temperatures; scale first for large ones to avoid overflow.
    large = divisors.clamp_min(1.0)
    centered = sorted_scores / large - maximum / large
    scaled = torch.where(
        centered == 0, torch.zeros_like(centered), centered / divisors.clamp_max(1.0)
    )
    normalizer = torch.logsumexp(scaled, dim=-1, keepdim=True)
    normalizer = torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))
    count = min(top_k, width)
    selected = scaled[:, :count]
    valid = torch.isfinite(selected)
    logprobs = (selected - normalizer).masked_fill(~valid, pad_value)

    token_ids = torch.zeros((rows, top_k), dtype=torch.int32, device=scores_in.device)
    output_scores = torch.full(
        (rows, top_k), pad_value, dtype=torch.float32, device=scores_in.device
    )
    valid_mask = torch.zeros((rows, top_k), dtype=torch.bool, device=scores_in.device)
    if count > 0:
        token_ids[:, :count].copy_(torch.where(valid, local_ids[:, :count], 0).to(torch.int32))
        output_scores[:, :count].copy_(logprobs)
        valid_mask[:, :count].copy_(valid)
    return token_ids, output_scores, valid_mask


def select_unconstrained_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
) -> ConstraintOutput:
    """Select from the full finite vocabulary with stable global-ID ties."""
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must be a nonempty [rows, vocab] tensor")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("logits must use float16, bfloat16, or float32")
    rows = logits.shape[0]
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be positive")
    if (
        temperatures.device != logits.device
        or temperatures.ndim != 1
        or temperatures.numel() not in (1, rows)
        or temperatures.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("temperatures must be one or one per row on logits.device")

    token_ids, output_scores, valid_mask = _temperature_log_softmax_topk(
        logits, temperatures, top_k
    )
    return ConstraintOutput(token_ids, output_scores, valid_mask)


@dataclass(frozen=True, slots=True)
class StageVocabulary:
    """Ascending global token IDs and common stage projection width."""

    full_vocab_size: int
    vocab_size: int
    stage_token_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def parse_sid_vocab(
    vocabulary: Mapping[str, Any], vocab_size: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Parse and validate SA, SB, SC token IDs from a tokenizer vocabulary."""
    if not isinstance(vocabulary, Mapping):
        raise TypeError("tokenizer.get_vocab() must return a mapping")
    stages: dict[str, list[int]] = {family: [] for family in "abc"}
    seen_ids: set[int] = set()
    seen_names: set[tuple[str, int]] = set()
    for token, token_id in vocabulary.items():
        match = _SID_TOKEN.fullmatch(token)
        if match is None:
            continue
        family, number = match.group(1), int(match.group(2))
        if type(token_id) is not int or not 0 <= token_id < vocab_size:
            raise ValueError(f"SID token {token!r} has an invalid token ID")
        if token_id in seen_ids or (family, number) in seen_names:
            raise ValueError(f"duplicate SID token ID or numeric name: {token!r}")
        seen_ids.add(token_id)
        seen_names.add((family, number))
        stages[family].append(token_id)
    if any(not ids for ids in stages.values()):
        raise ValueError("SID stage vocabulary requires all three families")
    return (
        tuple(sorted(stages["a"])),
        tuple(sorted(stages["b"])),
        tuple(sorted(stages["c"])),
    )


def build_sid_stage_vocab_from_ids(
    stage_ids: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    vocab_size: int,
    device: torch.device | str,
) -> StageVocabulary:
    maps = tuple(torch.tensor(ids, dtype=torch.int64, device=device) for ids in stage_ids)
    return StageVocabulary(vocab_size, max(map(len, stage_ids)), (maps[0], maps[1], maps[2]))


def build_sid_stage_vocab(
    tokenizer: Any, vocab_size: int, device: torch.device | str
) -> StageVocabulary:
    """Build independent SA, SB, SC maps from the model tokenizer."""
    stage_ids = parse_sid_vocab(tokenizer.get_vocab(), vocab_size)
    return build_sid_stage_vocab_from_ids(stage_ids, vocab_size, device)


def select_sid_stage_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    stage_index: int,
    stage_vocab: StageVocabulary,
    *,
    compact_logits: bool = False,
) -> ConstraintOutput:
    """Normalize over the entire current SID family, excluding projection padding."""
    if stage_index not in (0, 1, 2):
        raise ValueError("SID stage index must be 0, 1, or 2")
    ids = stage_vocab.stage_token_ids[stage_index]
    width = stage_vocab.vocab_size if compact_logits else stage_vocab.full_vocab_size
    if logits.ndim != 2 or logits.shape[1] != width or ids.device != logits.device:
        raise ValueError("SID logits do not match the stage vocabulary")
    selected = logits[:, : ids.numel()] if compact_logits else logits.index_select(1, ids)
    local = select_unconstrained_candidates(selected, temperatures, top_k)
    mapped = ids.index_select(0, local.token_ids.flatten().to(torch.int64))
    mapped = mapped.reshape_as(local.token_ids).to(torch.int32)
    return ConstraintOutput(
        torch.where(local.valid_mask, mapped, 0), local.logprobs, local.valid_mask
    )


class StageProjection:
    """Own indexed unquantized LM-head rows without patching the native model."""

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        """Direct projection must preserve the loaded model's logits implementation."""
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        from vllm_gr.models import projection_capabilities
        from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

        processor = getattr(model, "logits_processor", None)
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        return (
            projection_capabilities(model).indexed_stage
            and type(processor) is LogitsProcessor
            and not processor.logits_as_input
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.is_floating_point()
            and is_supported_unquantized_lm_head(head)
        )

    def __init__(
        self,
        weight: torch.Tensor,
        stage_vocab: StageVocabulary,
        *,
        bias: torch.Tensor | None = None,
        head_dtype: torch.dtype | None = None,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ) -> None:
        self.vocab_size = stage_vocab.vocab_size
        self.dtype = head_dtype or weight.dtype
        self.scale = scale
        self.soft_cap = soft_cap
        with torch.no_grad():
            self.weights = tuple(
                weight.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
            self.biases = tuple(
                None if bias is None else bias.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
        self.device_memory_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.weights, *self.biases)
            if tensor is not None
        )

    @classmethod
    def from_model(cls, model: torch.nn.Module, stage_vocab: StageVocabulary) -> StageProjection:
        head = model.lm_head
        processor = model.logits_processor
        return cls(
            head.weight,
            stage_vocab,
            bias=getattr(head, "bias", None),
            head_dtype=getattr(processor, "head_dtype", None),
            scale=processor.scale,
            soft_cap=processor.soft_cap,
        )

    def compute_logits(self, hidden_states: torch.Tensor, stage_index: int) -> torch.Tensor:
        if stage_index not in (0, 1, 2):
            raise ValueError("projection stage index must be 0, 1, or 2")
        logits = F.linear(
            hidden_states.to(dtype=self.dtype), self.weights[stage_index], self.biases[stage_index]
        )
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits *= self.scale
        return F.pad(logits, (0, self.vocab_size - logits.shape[-1]), value=-float("inf"))

    def close(self) -> None:
        self.weights = ()
        self.biases = ()


def mlu_trie_arrays(table: ConstraintTable, trie_id: int) -> tuple[NDArray[Any], ...]:
    """Rebase one root's CSR arrays without changing the canonical artifact."""
    tables = csr3_table_set(table, trie_id)
    return tuple(tables[name] for name in CONSTRAINT_TABLE_TENSOR_NAMES)


@dataclass(frozen=True, slots=True)
class ConstraintStageVocabulary(StageVocabulary):
    """Shared global stage maps and isolated root-local compact CSR tables."""

    prefix_token_maps: tuple[torch.Tensor, torch.Tensor]
    trie_tables: tuple[tuple[torch.Tensor, ...], ...]

    def local_prefixes(self, prefixes: torch.Tensor, step: int) -> torch.Tensor:
        local = torch.zeros_like(prefixes)
        padding = self.vocab_size - 1
        for index in range(step):
            ids = prefixes[:, index].to(torch.int64)
            mapping = self.prefix_token_maps[index]
            in_range = ids.ge(0) & ids.lt(mapping.numel())
            mapped = mapping[ids.clamp(0, mapping.numel() - 1)]
            local[:, index] = torch.where(in_range, mapped, padding)
        return local

    def global_tokens(
        self, token_ids: torch.Tensor, valid_mask: torch.Tensor, step: int
    ) -> torch.Tensor:
        ids = self.stage_token_ids[step]
        mapped = ids[token_ids.to(torch.int64).clamp(0, ids.numel() - 1)].to(torch.int32)
        return torch.where(valid_mask, mapped, 0).contiguous()


def _build_constraint_stage_vocab(
    table: ConstraintTable, upload: Callable[[NDArray[Any]], torch.Tensor]
) -> ConstraintStageVocabulary | None:
    first, second, third = (
        np.unique(table.first_token_ids),
        np.unique(table.prefix1_values),
        np.unique(table.prefix2_values),
    )
    max_stage_size = max(first.size, second.size, third.size)
    vocab_size = ((max_stage_size + 1 + 127) // 128) * 128
    if vocab_size >= table.metadata.vocab_size:
        return None
    trie_tables = []
    for root in range(table.metadata.trie_count):
        root_first, offsets1, values1, _, offsets2, values2 = mlu_trie_arrays(table, root)
        local_first = np.searchsorted(first, root_first).astype(np.int32)
        degrees = offsets1[root_first + 1] - offsets1[root_first]
        offsets = np.zeros(vocab_size + 1, dtype=np.int32)
        offsets[local_first + 1] = degrees
        offsets = np.cumsum(offsets, dtype=np.int64).astype(np.int32)
        second_values = np.searchsorted(second, values1).astype(np.int32)
        arrays = (
            local_first,
            offsets,
            second_values,
            np.repeat(local_first.astype(np.int64), degrees) * vocab_size
            + second_values.astype(np.int64),
            offsets2,
            np.searchsorted(third, values2).astype(np.int32),
        )
        trie_tables.append(tuple(upload(array) for array in arrays))
    prefix_maps = []
    for ids in (first, second):
        mapping = np.full(table.metadata.vocab_size, vocab_size - 1, dtype=np.int32)
        mapping[ids] = np.arange(ids.size, dtype=np.int32)
        prefix_maps.append(upload(mapping))
    stage_token_ids = (
        upload(first.astype(np.int64)),
        upload(second.astype(np.int64)),
        upload(third.astype(np.int64)),
    )
    return ConstraintStageVocabulary(
        full_vocab_size=table.metadata.vocab_size,
        vocab_size=vocab_size,
        stage_token_ids=stage_token_ids,
        prefix_token_maps=(prefix_maps[0], prefix_maps[1]),
        trie_tables=tuple(trie_tables),
    )


def _select_csr3_legal_topk(
    logits: torch.Tensor,
    prefixes: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    temperatures: torch.Tensor,
    step: int,
    top_k: int,
    vocab_size: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized device-side CSR3 legal-set lookup, log-softmax, and Top-K."""
    rows = logits.shape[0]
    device = logits.device
    first_ids, offsets1, values1, pair_keys, offsets2, values2 = tables

    if step == 0:
        if first_ids.numel() == 0:
            return (
                torch.zeros((rows, top_k), dtype=torch.int32, device=device),
                torch.full((rows, top_k), INVALID_LOGIT, dtype=torch.float32, device=device),
                torch.zeros((rows, top_k), dtype=torch.bool, device=device),
            )
        cand_ids = first_ids.to(torch.long)
        cand_logits = logits.index_select(1, cand_ids)
        local_idx, logprobs, valid_mask = _temperature_log_softmax_topk(
            cand_logits, temperatures, top_k, pad_value=INVALID_LOGIT
        )
        mapped = cand_ids[local_idx.to(torch.long).clamp(0, cand_ids.numel() - 1)].to(torch.int32)
        token_ids = torch.where(valid_mask, mapped, 0)
        return token_ids, logprobs, valid_mask

    first = prefixes[:, 0].to(torch.int64)
    first_valid = (first >= 0) & (first < vocab_size)
    safe_first = first.clamp(0, vocab_size - 1)

    if step == 1:
        starts = offsets1[safe_first].to(torch.int64)
        counts = torch.where(first_valid, offsets1[safe_first + 1] - offsets1[safe_first], 0).to(
            torch.int64
        )
        values = values1
        max_deg = max_prefix1_degree
    else:
        second = prefixes[:, 1].to(torch.int64)
        valid_pair = first_valid & (second >= 0) & (second < vocab_size)
        if pair_keys.numel() == 0:
            starts = torch.zeros(rows, dtype=torch.int64, device=device)
            counts = torch.zeros(rows, dtype=torch.int64, device=device)
        else:
            queries = safe_first * vocab_size + second.clamp(0, vocab_size - 1)
            positions = torch.searchsorted(pair_keys, queries)
            safe_pos = positions.clamp(0, pair_keys.numel() - 1)
            found = valid_pair & (positions < pair_keys.numel()) & (pair_keys[safe_pos] == queries)
            starts = offsets2[safe_pos].to(torch.int64)
            counts = torch.where(found, offsets2[safe_pos + 1] - offsets2[safe_pos], 0).to(
                torch.int64
            )
        values = values2
        max_deg = max_prefix2_degree

    if max_deg <= 0 or values.numel() == 0:
        return (
            torch.zeros((rows, top_k), dtype=torch.int32, device=device),
            torch.full((rows, top_k), INVALID_LOGIT, dtype=torch.float32, device=device),
            torch.zeros((rows, top_k), dtype=torch.bool, device=device),
        )

    cols = torch.arange(max_deg, dtype=torch.int64, device=device)[None, :]
    in_bounds = cols < counts[:, None]
    flat_pos = (starts[:, None] + cols).clamp(0, values.numel() - 1)
    cand_tokens = values[flat_pos].to(torch.int64)
    cand_logits = logits.gather(1, cand_tokens.clamp(0, logits.shape[1] - 1))
    local_idx, logprobs, valid_mask = _temperature_log_softmax_topk(
        cand_logits, temperatures, top_k, legal_mask=in_bounds, pad_value=INVALID_LOGIT
    )
    gathered_tokens = cand_tokens.gather(1, local_idx.to(torch.int64)).to(torch.int32)
    token_ids = torch.where(valid_mask, gathered_tokens, 0)
    return token_ids, logprobs, valid_mask


class MLUConstraintBackend:
    """Own canonical CSR3 root tables and run native MLU legal-set Top-K."""

    def __init__(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        max_top_k: int,
        max_rows: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if max_top_k < 1 or max_rows < 1:
            raise ValueError("unsupported MLU constraint capacity")
        device_bytes = 0

        def upload(array: NDArray[Any]) -> torch.Tensor:
            nonlocal device_bytes
            tensor = torch.from_numpy(np.array(array, copy=True)).to(device=device)
            device_bytes += tensor.numel() * tensor.element_size()
            return tensor

        self._root_tables = tuple(
            tuple(upload(array) for array in mlu_trie_arrays(table, root))
            for root in range(table.metadata.trie_count)
        )

        def build_stage_vocab() -> tuple[ConstraintStageVocabulary | None, int]:
            return _build_constraint_stage_vocab(table, upload), device_bytes

        self._build_stage_vocab: (
            Callable[[], tuple[ConstraintStageVocabulary | None, int]] | None
        ) = build_stage_vocab
        self._stage_vocab: ConstraintStageVocabulary | None = None
        self._stage_projection: StageProjection | None = None
        self._info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=device_bytes,
            capabilities=Capabilities(fixed_output=True, host_routing=True),
        )
        self._state = BackendState.INITIALIZING
        self._device = device
        self._dtype = dtype
        self._readiness_cases = tuple(
            case
            for root in range(table.metadata.trie_count)
            for case in readiness_cases(table, max_top_k, root)
        )
        try:
            self._verify()
        except BaseException:
            self.close()
            raise
        self._state = BackendState.READY

    def prepare_stage_vocab(self, enabled: bool) -> None:
        if self.state is not BackendState.READY:
            raise RuntimeError("MLU constraint backend is not ready")
        build, self._build_stage_vocab = self._build_stage_vocab, None
        if enabled and build is not None:
            self._state = BackendState.INITIALIZING
            try:
                self._stage_vocab, device_bytes = build()
                self._info = replace(
                    self._info,
                    device_memory_bytes=device_bytes,
                    capabilities=replace(
                        self._info.capabilities, sliced_logits=self._stage_vocab is not None
                    ),
                )
                if self._stage_vocab is not None:
                    self._verify()
            except BaseException:
                self.close()
                raise
            self._state = BackendState.READY
        self._readiness_cases = ()

    def _verify(self) -> None:
        run_device_readiness(
            self,
            cases=self._readiness_cases,
            device=self._device,
            dtype=self._dtype,
            max_rows=self.info.max_rows,
            normalize_over_candidates=True,
            stage_vocab=self._stage_vocab,
        )

    @property
    def state(self) -> BackendState:
        return self._state

    @property
    def info(self) -> ConstraintBackendInfo:
        return self._info

    @property
    def stage_vocab(self) -> ConstraintStageVocabulary | None:
        return self._stage_vocab

    @property
    def stage_projection(self) -> StageProjection | None:
        return self._stage_projection

    def refresh_stage_projection(self, model: torch.nn.Module) -> None:
        if self.stage_vocab is None:
            raise ValueError("Stage LM Head needs an available stage vocabulary")
        projection = StageProjection.from_model(model, self.stage_vocab)
        if self._stage_projection is not None:
            self._stage_projection.close()
        self._stage_projection = projection

    def _active_stage_vocab(self, logits: torch.Tensor) -> ConstraintStageVocabulary | None:
        vocab = self._stage_vocab
        if vocab is not None and logits.ndim == 2 and logits.shape[1] == vocab.vocab_size:
            return vocab
        return None

    def _invoke(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, root: int
    ) -> ConstraintOutput:
        tables = self._root_tables[root]
        stage_vocab = self._active_stage_vocab(logits)
        prefix = metadata.prefix_token_ids
        op_tables = tables
        vocab_size = self.info.table_metadata.vocab_size
        if stage_vocab is not None:
            prefix = stage_vocab.local_prefixes(prefix, metadata.current_step)
            op_tables = stage_vocab.trie_tables[root]
            vocab_size = stage_vocab.vocab_size

        token_ids, logprobs, mask = _select_csr3_legal_topk(
            logits,
            prefix,
            op_tables,
            metadata.temperatures,
            metadata.current_step,
            metadata.top_k,
            vocab_size,
            self.info.table_metadata.max_prefix1_degree,
            self.info.table_metadata.max_prefix2_degree,
        )
        output = build_constraint_output(
            token_ids, logprobs, mask, logits=logits, top_k=metadata.top_k
        )
        if stage_vocab is not None:
            return ConstraintOutput(
                stage_vocab.global_tokens(output.token_ids, mask, metadata.current_step),
                output.logprobs,
                mask,
            )
        return output

    def _select_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, roots: tuple[int, ...]
    ) -> ConstraintOutput:
        parts = []
        start = 0
        while start < len(roots):
            stop = start + 1
            while stop < len(roots) and roots[stop] == roots[start]:
                stop += 1
            temperatures = metadata.temperatures
            part = replace(
                metadata,
                prefix_token_ids=metadata.prefix_token_ids[start:stop],
                temperatures=(
                    temperatures if temperatures.numel() == 1 else temperatures[start:stop]
                ),
                trie_ids=None,
            )
            parts.append(self._invoke(logits[start:stop], part, roots[start]))
            start = stop
        if len(parts) == 1:
            return parts[0]
        return ConstraintOutput(
            torch.cat([part.token_ids for part in parts], dim=0),
            torch.cat([part.logprobs for part in parts], dim=0),
            torch.cat([part.valid_mask for part in parts], dim=0),
        )

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        """Route immutable host root IDs in request-major physical row order."""
        if self.state is not BackendState.READY:
            raise RuntimeError("MLU constraint backend is not ready or is closed")
        if not isinstance(trie_ids, tuple) or len(trie_ids) != logits.shape[0]:
            raise ValueError("trie_ids must be a tuple with one ID per logits row")
        if any(
            type(root) is not int or not 0 <= root < self.info.table_metadata.trie_count
            for root in trie_ids
        ):
            raise ValueError("trie_id is outside the constraint table")
        unrooted = replace(metadata, trie_ids=None)
        info = replace(self.info, table_metadata=replace(self.info.table_metadata, trie_count=1))
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            unrooted,
            info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        return self._select_rows(logits, unrooted, trie_ids)

    def _select_checked(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            metadata,
            self.info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        if self.info.table_metadata.trie_count == 1:
            return self._invoke(logits, metadata, 0)
        assert metadata.trie_ids is not None
        roots = tuple(metadata.trie_ids.to(device="cpu").tolist())
        return self._select_rows(logits, metadata, roots)

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        if self.state is not BackendState.READY:
            raise RuntimeError("MLU constraint backend is not ready or is closed")
        return self._select_checked(logits, metadata)

    def select_for_readiness(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        if self.state is not BackendState.INITIALIZING:
            raise RuntimeError("MLU readiness requires an initializing backend")
        return self._select_checked(logits, metadata)

    def select_request(self, logits: torch.Tensor, request: SelectionRequest) -> SelectionResult:
        if isinstance(request.routing, HostRoots):
            metadata = ConstraintMetadata(
                request.prefixes, request.temperatures, request.step, request.top_k
            )
            output = self.select_for_rows(logits, metadata, request.routing.roots)
        else:
            output = self.select(logits, metadata_from_request(request))
        return result_from_output(output)

    def close(self) -> None:
        if self._stage_projection is not None:
            self._stage_projection.close()
            self._stage_projection = None
        self._root_tables = ()
        self._build_stage_vocab = None
        self._stage_vocab = None
        self._readiness_cases = ()
        self._state = BackendState.CLOSED
