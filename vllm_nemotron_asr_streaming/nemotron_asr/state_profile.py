# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint-manifest projection onto the model's one state page.

The page layout is the plugin's own record (``StateLayout``): core allocates
the page as a ``MambaSpec`` whose states are the layout's descriptors in
manifest order (``state_layer.NemotronStateLayer``), and the plugin keeps the
offsets and initializers that ``MambaSpec`` does not carry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from typing import Any

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    ENDPOINT_BOOK_FIELDS,
)
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
    author_state_manifest,
)

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def _zeros(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype, device=device)


def _filled(value: int) -> Callable[..., torch.Tensor]:
    def initialize(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.full(shape, value, dtype=dtype, device=device)

    return initialize


@dataclass(frozen=True)
class StateDescriptor:
    """One state of the page: its name, shape, dtype, byte offset in the page
    and initializer. ``zero_initialized`` is false only for an initializer
    that writes a non-zero value (the book's blank label)."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset_bytes: int
    initializer: Callable[..., torch.Tensor]
    zero_initialized: bool = True

    @property
    def element_size_bytes(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @property
    def size_bytes(self) -> int:
        return prod(self.shape) * self.element_size_bytes


@dataclass(frozen=True)
class StateLayout:
    """The page: its descriptors in manifest order, with no implicit padding,
    and its size in bytes."""

    descriptors: tuple[StateDescriptor, ...]
    page_size_bytes: int

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(d.shape for d in self.descriptors)

    @property
    def dtypes(self) -> tuple[torch.dtype, ...]:
        return tuple(d.dtype for d in self.descriptors)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.descriptors)


# @spec REG-STATE-001
def build_nemotron_state_layout(config: Any) -> StateLayout:
    """Build the one page directly from the published manifest.

    ``admitted_prompt`` and ``admitted_geometry`` start at zero in raw
    storage; the first transaction stamps both fields from the scheduler's
    admitted authority before any gather can observe them.  The checkpoint
    blank id is stable at construction and can therefore use a concrete
    initializer.
    """
    manifest = author_state_manifest(config)
    descriptors: list[StateDescriptor] = []
    offset = 0
    blank_label = int(config.num_asr_labels)
    for entry in manifest["entries"]:
        dtype = _DTYPES[entry["dtype"]]
        alignment = torch.empty((), dtype=dtype).element_size()
        aligned = (offset + alignment - 1) // alignment * alignment
        if aligned != offset:
            raise ValueError(
                f"state manifest requires implicit padding before {entry['name']!r}; "
                "publish the padding explicitly"
            )
        blank = entry["init"] == "blank_label"
        descriptor = StateDescriptor(
            name=entry["name"],
            shape=tuple(int(value) for value in entry["shape"]),
            dtype=dtype,
            offset_bytes=offset,
            initializer=_filled(blank_label) if blank else _zeros,
            zero_initialized=not blank or blank_label == 0,
        )
        descriptors.append(descriptor)
        offset += descriptor.size_bytes

    if offset != manifest["total_page_bytes"]:
        raise ValueError("state manifest byte total disagrees with its entries")
    return StateLayout(descriptors=tuple(descriptors), page_size_bytes=offset)


#: Earlier name of :func:`build_nemotron_state_layout`.
build_nemotron_persistent_state_spec = build_nemotron_state_layout


def manifest_page_bytes(config: Any) -> int:
    """The manifest's ``total_page_bytes``."""
    return int(author_state_manifest(config)["total_page_bytes"])


def memory_contributors(config: Any) -> tuple[str, ...]:
    """The configured options that enlarge the model's execution memory or
    graphs (diagnostic only; core reads none of them): ``max_num_seqs``, the
    two segment arms and ``encoder_capture_sizes`` when graphed execution is
    configured, and
    ``transaction_graph_populations`` while transaction graphs are on."""
    from vllm_nemotron_asr_streaming.engine_flags import (
        graphed_execution_configured,
    )
    from vllm_nemotron_asr_streaming.transaction_graph_config import (
        KEY as TRANSACTION_GRAPH_KEY,
    )
    from vllm_nemotron_asr_streaming.transaction_graph_config import (
        transaction_graphs_on,
    )

    names: list[str] = []
    if graphed_execution_configured(config):
        names += [
            "max_num_seqs",
            "encoder_execution_arm",
            "encoder_capture_sizes",
            "decode_dispatch_arm",
        ]
    if transaction_graphs_on(config):
        names.append(TRANSACTION_GRAPH_KEY)
    return tuple(names)


def _adjacent_matrix(
    views: Mapping[str, torch.Tensor],
    spec: StateLayout,
    names: tuple[str, ...],
) -> torch.Tensor:
    """Project adjacent scalar descriptors as one write-through matrix."""
    if not names:
        raise ValueError("adjacent view requires at least one descriptor")
    descriptors = {item.name: item for item in spec.descriptors}
    selected = [descriptors[name] for name in names]
    dtype = selected[0].dtype
    if any(item.dtype != dtype or item.shape != (1,) for item in selected):
        raise ValueError("adjacent matrix fields must be same-dtype scalars")
    offset = selected[0].offset_bytes
    expected = offset
    for item in selected:
        if item.offset_bytes != expected:
            raise ValueError("adjacent matrix fields are not contiguous")
        expected += item.size_bytes
    element_size = selected[0].element_size_bytes
    first = views[names[0]]
    return torch.as_strided(
        first,
        size=(first.shape[0], len(selected)),
        stride=(spec.page_size_bytes // element_size, 1),
    )


@dataclass(frozen=True)
class NemotronStatePools:
    """Zero-copy tensor vocabulary consumed by ``advance_model_rows``.

    The window families follow ``experimental_encoder_window_state``:
    ``channel`` holds one pool per layer under ``"inputs"`` and none under
    ``"projections"``, where ``key``, ``value`` and ``head`` hold one pool
    per layer instead (each empty under ``"inputs"``). Under
    ``experimental_encoder_window_layout`` ``"shift"`` the page names its
    head entry ``window.spare``, and ``head`` is empty: the key and value
    pools are planes in logical order, committed by the page scatter.
    """

    channel: tuple[torch.Tensor, ...]
    convolution: tuple[torch.Tensor, ...]
    valid_length: tuple[torch.Tensor, ...]
    predictor_h: torch.Tensor
    predictor_c: torch.Tensor
    replay_queue: torch.Tensor
    replay_book: torch.Tensor
    frontend_raw: torch.Tensor
    frontend_mel: torch.Tensor
    frontend_counters: torch.Tensor
    endpoint_book: torch.Tensor
    key: tuple[torch.Tensor, ...] = ()
    value: tuple[torch.Tensor, ...] = ()
    head: tuple[torch.Tensor, ...] = ()

    def pool_kwargs(self) -> dict[str, Any]:
        """The resident-pool arguments of ``advance_model_rows``."""
        return {
            "channel_pools": list(self.channel),
            "time_pools": list(self.convolution),
            "len_pools": list(self.valid_length),
            "h_pool": self.predictor_h,
            "c_pool": self.predictor_c,
            "book_pool": self.replay_book,
            "frontend_raw_pool": self.frontend_raw,
            "frontend_mel_pool": self.frontend_mel,
            "frontend_counter_pool": self.frontend_counters,
            "endpoint_book_pool": self.endpoint_book,
            "key_pools": list(self.key),
            "value_pools": list(self.value),
            "head_pools": list(self.head),
        }


# @spec REG-STATE-005
def project_nemotron_state_pools(
    views: Mapping[str, torch.Tensor],
    spec: StateLayout,
    *,
    n_layers: int,
) -> NemotronStatePools:
    """Return named zero-copy views over the one aggregate allocation.

    ``views`` is the component pools (one tensor per descriptor, one row per
    slot) and ``spec`` the layout they follow; nothing else of the state rows
    is used.
    """
    def family(name: str) -> tuple[torch.Tensor, ...]:
        # A window family is present for every layer or for none
        # (``experimental_encoder_window_state``).
        names = [f"encoder.layers.{index}.window.{name}" for index in range(n_layers)]
        return tuple(views[item] for item in names) if names[0] in views else ()

    channels = family("channel")
    keys, values, heads = family("key"), family("value"), family("head")
    spares = family("spare")
    # The ring has a head family and the shift layout a spare family in its
    # place; a projected page with neither (or both) is not a page of either.
    if not (bool(channels) ^ bool(keys)) or not (
        len(keys) == len(values)
        and (
            (len(heads) == len(keys) and not spares)
            if heads
            else (len(spares) == len(keys))
        )
        or not keys
    ):
        raise ValueError(
            "the state views hold neither one window.channel family nor one "
            "window.key and window.value family with a window.head family (the "
            "ring layout) or a window.spare family (the shift layout)"
        )
    convolutions = tuple(
        views[f"encoder.layers.{index}.conv.time"] for index in range(n_layers)
    )
    valid_lengths = tuple(
        views[f"encoder.layers.{index}.window.valid"] for index in range(n_layers)
    )
    replay_book = _adjacent_matrix(
        views,
        spec,
        (
            "decode.layers.0.replay.book.queue_head",
            "decode.layers.0.replay.book.queue_length",
            "decode.layers.0.replay.book.last_label",
            "decode.layers.0.replay.book.prompt",
            "decode.layers.0.replay.book.geometry",
            "decode.layers.0.replay.book.pending_echo",
            "decode.layers.0.replay.book.expected_label",
        ),
    )
    frontend_counters = _adjacent_matrix(
        views,
        spec,
        (
            "frontend.counters.total_valid_samples",
            "frontend.counters.committed_mel_frames",
            "frontend.counters.encoded_mel_frames",
            "frontend.counters.raw_tail_origin",
            "frontend.counters.raw_tail_length",
            "frontend.counters.mel_tail_length",
            "frontend.counters.expected_chunk_sequence",
            "frontend.counters.finalized",
        ),
    )
    endpoint_book = _adjacent_matrix(
        views,
        spec,
        tuple(f"endpoint.book.{name}" for name in ENDPOINT_BOOK_FIELDS),
    )
    return NemotronStatePools(
        channel=channels,
        convolution=convolutions,
        valid_length=valid_lengths,
        predictor_h=views["predictor.layers.0.lstm_state.h"],
        predictor_c=views["predictor.layers.0.lstm_state.c"],
        replay_queue=views["decode.layers.0.replay.queue"],
        replay_book=replay_book,
        frontend_raw=views["frontend.raw_tail"],
        frontend_mel=views["frontend.mel_tail"],
        frontend_counters=frontend_counters,
        endpoint_book=endpoint_book,
        key=keys,
        value=values,
        head=heads,
    )


@dataclass
class StateScratch:
    """Ephemeral batch workspace, never resident slot ownership."""

    spec: StateLayout
    raw: torch.Tensor
    views: dict[str, torch.Tensor]

    def initialize(self, index: int) -> None:
        start = index * self.spec.page_size_bytes
        self.raw[start : start + self.spec.page_size_bytes].zero_()
        for descriptor in self.spec.descriptors:
            self.views[descriptor.name][index].copy_(
                descriptor.initializer(
                    descriptor.shape, dtype=descriptor.dtype, device=self.raw.device
                )
            )


def allocate_state_scratch(
    spec: StateLayout, rows: int, device: torch.device
) -> StateScratch:
    """Allocate the transaction's bounded scratch, including its null row."""
    raw = torch.zeros(rows * spec.page_size_bytes, dtype=torch.uint8, device=device)
    views = {}
    for descriptor in spec.descriptors:
        stride = 1
        strides = []
        for dimension in reversed(descriptor.shape):
            strides.append(stride)
            stride *= dimension
        views[descriptor.name] = torch.as_strided(
            raw[descriptor.offset_bytes :].view(descriptor.dtype),
            size=(rows, *descriptor.shape),
            stride=(
                spec.page_size_bytes // descriptor.element_size_bytes,
                *reversed(strides),
            ),
        )
    scratch = StateScratch(spec, raw, views)
    for index in range(rows):
        scratch.initialize(index)
    return scratch
