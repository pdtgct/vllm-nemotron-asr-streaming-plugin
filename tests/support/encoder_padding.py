# SPDX-License-Identifier: Apache-2.0
"""Served encoder buckets and the padded-replay oracle (REG-MEM-031,
REG-MEM-032, REG-MEM-034), shared by the CPU tests in
``tests/registration/test_execution_memory.py`` and the GPU tests in
``tests/registration/test_encoder_padding_gpu.py``.

A bucket is the keyword arguments of one encoder transition call, in the
gathered-cache adapter's layout that serving uses. The oracle runs the eager
transition at a padded size on the bucket's rows followed by masked rows, as
REG-MEM-031 states them, so it is built from the spec, not from the replay
path. Model-internal seams read here: the encoder binding's graph entries
(``_graph_entries``, ``graph_key``), its history length and its core.
"""

from __future__ import annotations

from typing import Any

import torch

#: Floating-point poison for REG-MEM-032.
POISONS = ("nan", "inf", "-inf", "bits")


def encoder_entry(execution: Any, size: int) -> Any:
    """The encoder binding's graph entry at capture size ``size``."""
    geometry = execution.warmup_geometries[0]
    return execution._graph_entries[execution.graph_key("cuda", (geometry, size))]


def float_caches(storage: Any) -> tuple[torch.Tensor, ...]:
    return (*storage.channel, *storage.time)


def _rows(tensor: torch.Tensor, n: int) -> torch.Tensor:
    return torch.empty((n, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)


def make_bucket(
    execution: Any, n: int, *, seed: int = 0, partial: bool = False
) -> dict[str, Any]:
    """A served CHUNK bucket of ``n`` rows (any ``n``; the layout comes from
    the largest captured entry), with random floating-point inputs and caches
    and valid controls."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import _GatheredCaches

    top = encoder_entry(execution, max(execution.warmup_populations))
    device = top.mel.device
    generator = torch.Generator().manual_seed(seed)
    storage = top.cache_storage()
    caches = _GatheredCaches._from_tensors(
        channel=tuple(_rows(t, n) for t in storage.channel),
        time=tuple(_rows(t, n) for t in storage.time),
        valid=tuple(_rows(t, n) for t in storage.valid),
        left_context=top.caches.left_context,
    )
    bucket_storage = caches.graph_storage()
    for tensor in float_caches(bucket_storage):
        tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)
    for tensor in bucket_storage.valid:
        tensor.copy_(
            torch.randint(
                0, execution._history_frames + 1, tensor.shape, generator=generator
            )
        )
    width = int(top.mel.shape[-1])
    mel = torch.randn((n, *top.mel.shape[1:]), generator=generator)
    prompt = torch.randint(
        0,
        execution._core.lid.num_prompts,
        (n, *top.prompt_index.shape[1:]),
        generator=generator,
    )
    mel_lengths = None
    if top.mel_lengths is not None:
        mel_lengths = torch.full((n, *top.mel_lengths.shape[1:]), width)
        if partial:
            mel_lengths[::2] = max(1, width // 2)
        mel_lengths = mel_lengths.to(top.mel_lengths.dtype).to(device)
    return {
        "mel": mel.to(top.mel.dtype).to(device),
        "caches": caches,
        "out_offsets": torch.zeros_like(_rows(top.out_offsets, n)),
        "out_lengths": torch.full_like(_rows(top.out_lengths, n), top.out_width),
        "out_width": top.out_width,
        "prompt_index": prompt.to(top.prompt_index.dtype).to(device),
        "mel_lengths": mel_lengths,
    }


def clone_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    caches = bucket["caches"].empty_like()
    for destination, source in zip(
        (t for family in caches.graph_storage() for t in family),
        (t for family in bucket["caches"].graph_storage() for t in family),
        strict=True,
    ):
        destination.copy_(source)
    return {
        key: caches
        if key == "caches"
        else value.clone()
        if isinstance(value, torch.Tensor)
        else value
        for key, value in bucket.items()
    }


def cache_rows(caches: Any) -> list[torch.Tensor]:
    return [t.clone() for family in caches.graph_storage() for t in family]


def padded_bucket(bucket: dict[str, Any], size: int) -> dict[str, Any]:
    """The bucket's rows followed by ``size - n`` masked rows (REG-MEM-031):
    zero mel, caches, output offsets and prompt index, ``valid`` 0,
    ``out_lengths`` 0 and ``mel_lengths`` the full mel width."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import _GatheredCaches

    n = int(bucket["mel"].shape[0])

    def pad(tensor: torch.Tensor, fill: int = 0) -> torch.Tensor:
        out = torch.full(
            (size, *tensor.shape[1:]), fill, dtype=tensor.dtype, device=tensor.device
        )
        out[:n].copy_(tensor)
        return out

    storage = bucket["caches"].graph_storage()
    caches = _GatheredCaches._from_tensors(
        channel=tuple(pad(t) for t in storage.channel),
        time=tuple(pad(t) for t in storage.time),
        valid=tuple(pad(t) for t in storage.valid),
        left_context=bucket["caches"].left_context,
    )
    mel_lengths = bucket["mel_lengths"]
    if mel_lengths is not None:
        mel_lengths = pad(mel_lengths, int(bucket["mel"].shape[-1]))
    return {
        "mel": pad(bucket["mel"]),
        "caches": caches,
        "out_offsets": pad(bucket["out_offsets"]),
        "out_lengths": pad(bucket["out_lengths"]),
        "out_width": bucket["out_width"],
        "prompt_index": pad(bucket["prompt_index"]),
        "mel_lengths": mel_lengths,
    }


def eager(core: Any, bucket: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """The eager transition on ``bucket``: ``raw``, ``conditioned`` and every
    cache tensor after the call."""
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
        execute_encoder_transition,
    )

    raw, conditioned = execute_encoder_transition(
        core,
        bucket["mel"],
        bucket["caches"],
        bucket["out_offsets"],
        bucket["out_lengths"],
        bucket["out_width"],
        bucket["prompt_index"],
        bucket["mel_lengths"],
    )
    return (raw, conditioned, *cache_rows(bucket["caches"]))


def padded_reference(core: Any, bucket: dict[str, Any], size: int) -> tuple:
    """The oracle: the eager transition at ``size`` rows on the bucket's rows
    and masked rows, every result sliced to the bucket's rows."""
    n = int(bucket["mel"].shape[0])
    return tuple(t[:n] for t in eager(core, padded_bucket(clone_bucket(bucket), size)))


def served(execution: Any, bucket: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """The served transition on ``bucket``: its outputs and the caller's caches
    after the call."""
    raw, conditioned = execution.transition(**bucket)
    return (raw, conditioned, *cache_rows(bucket["caches"]))


def uncaptured(
    execution: Any, geometry: int, bucket: dict[str, Any]
) -> tuple[torch.Tensor, ...]:
    """The arm's own transition on ``bucket`` with no graph replay, at the
    size a served bucket replays: its outputs and the caller's caches."""
    n = int(bucket["mel"].shape[0])
    raw, conditioned = execution.uncaptured_transition(geometry=geometry, count=n)(
        **bucket
    )
    return (raw, conditioned, *cache_rows(bucket["caches"]))


def poison_(tensor: torch.Tensor, kind: str, generator: torch.Generator) -> None:
    """Overwrite ``tensor`` with NaN, +Inf, -Inf or random bits."""
    if kind == "bits":
        if tensor.dtype == torch.float32:
            bits = torch.randint(
                -(2**31),
                2**31 - 1,
                tensor.shape,
                dtype=torch.int32,
                generator=generator,
            )
            tensor.view(torch.int32).copy_(bits.to(tensor.device))
        else:
            tensor.fill_(float("nan"))
    else:
        tensor.fill_(float(kind))


def poisoning_call(execution: Any, state: dict[str, Any], seed: int = 7) -> Any:
    """A replacement for the binding's ``_call_graph_entry`` that, while
    ``state["kind"]`` is set, poisons rows ``state["n"]`` onward of the
    entry's mel and floating-point caches after stage-in and before the
    replay, leaving the controls masked (REG-MEM-032). Every call appends the
    replayed entry's capture size to ``state["replayed"]`` when that list is
    present."""
    original = execution._call_graph_entry
    generator = torch.Generator().manual_seed(seed)

    def call(entry: Any, *, mode: Any) -> Any:
        if "replayed" in state:
            state["replayed"].append(int(entry.key[1]))
        kind, n = state.get("kind"), state.get("n", 0)
        if kind is not None and entry.key[1] > n:
            for tensor in (entry.mel, *float_caches(entry.cache_storage())):
                poison_(tensor[n:], kind, generator)
        return original(entry, mode=mode)

    return call


def assert_equal(left: tuple, right: tuple, context: Any) -> None:
    assert len(left) == len(right), context
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        assert torch.equal(a, b), (context, index)


def max_relative_difference(left: tuple, right: tuple) -> float:
    """The largest absolute difference of each tensor pair over the largest
    magnitude in the right one, and the maximum over the pairs. NaN or an
    infinity on either side gives infinity."""
    worst = 0.0
    for a, b in zip(left, right, strict=True):
        a, b = a.double(), b.double()
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            return float("inf")
        if a.numel() and not torch.equal(a, b):
            scale = float(b.abs().max())
            difference = float((a - b).abs().max())
            worst = max(worst, difference / scale if scale else float("inf"))
    return worst


def max_abs_difference(left: tuple, right: tuple) -> float:
    return max(
        float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
        for a, b in zip(left, right, strict=True)
    )
