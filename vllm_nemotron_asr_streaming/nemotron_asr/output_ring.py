# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The output ring of an input-driven stream step (registration design,
Input-driven streams, Output ring).

Each real step writes its rows' outputs (labels, per-label values, label
count, failure flag and row status) into one slot of the ring on the device,
and the model's sampler returns views of that slot to core. A slot is kept
until core has processed its step: core copies the sampler's outputs on its
copy stream and masks the counts in place, so a buffer the next step's
forward wrote would race the earlier step's copy. With
``B = max_concurrent_batches`` slots and steps processed in launch order, no
two steps in flight share a slot.

Every real step takes the next slot at ``prepare_inputs``; a dummy step takes
none, and core's sampler warm-up (``dummy_sampler_run``) neither advances the
counter nor writes a slot. Each slot holds ``P_max`` request rows and one
scratch row at index ``P_max`` that no view includes.

The ring also owns the two buffers every step shares: the forward return,
one ``float32`` element per token position, which every forward path slices
(core indexes it by ``logits_indices`` and the result reaches only
``compute_sample_logits``), and the logits buffer ``[P_max, vocab]``, whose
rows ``compute_sample_logits`` returns without computing anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.label_values import TOKEN_VALUE_NAMES

__all__ = [
    "TOKEN_VALUE_NAMES",
    "OutputRing",
    "RingSampler",
    "RingSlot",
    "core_carries_token_values",
]


def core_carries_token_values() -> bool:
    """Whether the running core's ``SamplerOutput`` has a ``token_values``
    field. ``SamplerOutput`` uses slots, so an unknown keyword raises; the
    model fills the field, and declares ``token_value_names``, only when the
    field exists."""
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    return "token_values" in getattr(SamplerOutput, "__dataclass_fields__", {})


@dataclass(frozen=True)
class RingSlot:
    """One slot's device tensors, each with ``P_max + 1`` rows (the last is
    the scratch row). ``index`` is the slot's position in the ring, or
    ``-1`` for the dummy slot."""

    index: int
    labels: torch.Tensor
    values: torch.Tensor
    num_sampled: torch.Tensor
    failed: torch.Tensor
    status: torch.Tensor

    @property
    def rows(self) -> int:
        """``P_max``: the slot's request rows, without the scratch row."""
        return int(self.labels.shape[0]) - 1


class OutputRing:
    """``B`` output slots plus one dummy slot, and the shared forward-return
    and logits buffers, allocated once on ``device``.

    ``max_rows`` is ``P_max``, ``row_bound`` the label width of a row (the
    class's ``persistent_state_max_row_output_tokens``), ``max_tokens`` the
    step's token-position capacity (``max_num_batched_tokens``) and
    ``vocab_size`` the logits width core expects."""

    def __init__(
        self,
        *,
        slots: int,
        max_rows: int,
        row_bound: int,
        max_tokens: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        if slots < 1 or max_rows < 1 or row_bound < 1 or max_tokens < 1:
            raise ValueError(
                "the output ring needs at least one slot, row, label and token "
                f"position (slots={slots}, rows={max_rows}, bound={row_bound}, "
                f"tokens={max_tokens})"
            )
        self.num_slots = int(slots)
        self.max_rows = int(max_rows)
        self.row_bound = int(row_bound)
        self.device = torch.device(device)
        # One more slot than the ring: the dummy slot, which only a sampler
        # call after a dummy step reads and nothing writes.
        total = self.num_slots + 1
        rows = self.max_rows + 1
        self.labels = torch.zeros(
            (total, rows, self.row_bound), dtype=torch.int64, device=self.device
        )
        self.values = torch.zeros(
            (total, rows, self.row_bound, len(TOKEN_VALUE_NAMES)),
            dtype=torch.float32,
            device=self.device,
        )
        self.num_sampled = torch.zeros(
            (total, rows), dtype=torch.int32, device=self.device
        )
        self.failed = torch.zeros((total, rows), dtype=torch.bool, device=self.device)
        self.status = torch.zeros((total, rows), dtype=torch.int32, device=self.device)
        #: ``SamplerOutput.num_rejected``: no draft tokens are ever rejected.
        self.num_rejected = torch.zeros(
            self.max_rows, dtype=torch.int32, device=self.device
        )
        self.forward_return = torch.zeros(
            (int(max_tokens), 1), dtype=torch.float32, device=self.device
        )
        self.logits = torch.zeros(
            (self.max_rows, int(vocab_size)), dtype=torch.float32, device=self.device
        )
        #: The host slot counter: the number of real steps taken.
        self.steps_taken = 0
        #: The slot of the latest prepared step, or ``None`` after a dummy
        #: step (and before any step).
        self.current: RingSlot | None = None

    def _slot(self, index: int) -> RingSlot:
        position = self.num_slots if index < 0 else index
        return RingSlot(
            index=index,
            labels=self.labels[position],
            values=self.values[position],
            num_sampled=self.num_sampled[position],
            failed=self.failed[position],
            status=self.status[position],
        )

    def take(self) -> RingSlot:
        """The next slot, round-robin, for a real step; advances the counter
        once."""
        slot = self._slot(self.steps_taken % self.num_slots)
        self.steps_taken += 1
        self.current = slot
        return slot

    def take_none(self) -> None:
        """A dummy step: the counter stays, and a sampler call reads the
        dummy slot."""
        self.current = None

    def sampled_slot(self) -> RingSlot:
        """The slot the sampler reports: the latest real step's, or the dummy
        slot after a dummy step."""
        return self.current if self.current is not None else self._slot(-1)

    def forward_output(self, num_tokens: int) -> torch.Tensor:
        """The forward's return for a step of ``num_tokens`` token positions:
        a slice of the shared forward-return buffer."""
        if num_tokens > int(self.forward_return.shape[0]):
            raise ValueError(
                f"a step of {num_tokens} token positions exceeds the forward "
                f"return's {int(self.forward_return.shape[0])} positions"
            )
        return self.forward_return[:num_tokens]

    def sample_logits(self, num_rows: int) -> torch.Tensor:
        """Rows ``0..num_rows-1`` of the logits buffer (nothing is computed)."""
        if num_rows > self.max_rows:
            raise ValueError(
                f"a step samples {num_rows} rows, more than P_max {self.max_rows}"
            )
        return self.logits[:num_rows]


class RingSampler:
    """The model's sampler: reports each row's labels, count, failure and
    values from the output ring slot of the step core samples, and delegates
    every other attribute to core's sampler (``add_request``,
    ``apply_staged_writes`` and the rest)."""

    def __init__(self, base: Any, ring: Any) -> None:
        self._base = base
        #: The ring, or a callable returning it (the ring is allocated in
        #: ``prepare_execution_memory``, after core installs the sampler).
        self._ring = ring

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _resolve_ring(self) -> OutputRing:
        ring = self._ring() if callable(self._ring) else self._ring
        if ring is None:
            raise RuntimeError(
                "the output ring is not allocated: core sampled before "
                "prepare_execution_memory"
            )
        return ring

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> Any:
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        del logits
        ring = self._resolve_ring()
        rows = int(getattr(input_batch, "num_reqs", len(input_batch.req_ids)))
        if rows > ring.max_rows:
            raise ValueError(
                f"core sampled {rows} rows, more than P_max {ring.max_rows}"
            )
        slot = ring.sampled_slot()
        fields: dict[str, Any] = {
            "sampled_token_ids": slot.labels[:rows],
            "logprobs_tensors": None,
            "num_nans": None,
            "num_sampled": slot.num_sampled[:rows],
            "num_rejected": ring.num_rejected[:rows],
            "failed": slot.failed[:rows],
        }
        if core_carries_token_values():
            fields["token_values"] = slot.values[:rows]
        return SamplerOutput(**fields)
