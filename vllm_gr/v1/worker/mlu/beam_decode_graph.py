# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static inputs and output for one reusable MLU Beam decode graph."""

from __future__ import annotations

from typing import Any

import torch


class MLUBeamDecodeGraph:
    def __init__(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        blocks: torch.Tensor,
        prompts: tuple[int, ...],
        width: int,
        capacity: int,
    ) -> None:
        self.ids = torch.empty_like(ids)
        self.positions = torch.empty_like(positions)
        self.blocks = torch.empty_like(blocks)
        self.prompts = prompts
        self.width = width
        self.capacity = capacity
        device = ids.device
        self.step = torch.empty(1, device=device, dtype=torch.int64)
        self.q_range = torch.tensor([0, width], device=device, dtype=torch.int32)
        self.prefix_lengths = [
            torch.tensor([0, length], device=device, dtype=torch.int32) for length in prompts
        ]
        rows = ids.numel()
        self.q_offsets = torch.arange(rows + 1, device=device, dtype=torch.int32)
        self.kv_offsets = torch.empty_like(self.q_offsets)
        self.flat = torch.arange(rows * capacity, device=device, dtype=torch.int64)
        self.beams = torch.empty_like(self.flat)
        self.steps = torch.empty_like(self.flat)
        self.metadata: dict[str, Any] = {}
        self.graph: Any = None
        self.logits: torch.Tensor | None = None
        self.replays = 0

    def update(
        self, ids: torch.Tensor, positions: torch.Tensor, blocks: torch.Tensor, step: int
    ) -> None:
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        self.blocks.copy_(blocks)
        self.step.fill_(step)
        length = step + 1
        torch.mul(self.q_offsets, length, out=self.kv_offsets)
        # TMO reads only the packed prefix ending at kv_offsets[-1]. Keep
        # addresses and launch geometry fixed while the live suffix grows.
        torch.div(self.flat, length, rounding_mode="floor", out=self.beams)
        self.beams.clamp_max_(ids.numel() - 1)
        torch.remainder(self.flat, length, out=self.steps)

    def replay(self) -> torch.Tensor:
        assert self.logits is not None
        self.graph.replay()
        self.replays += 1
        return self.logits
