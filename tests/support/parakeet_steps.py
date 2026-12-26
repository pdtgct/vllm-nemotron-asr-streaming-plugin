# SPDX-License-Identifier: Apache-2.0
"""Step membership, memory peaks and numerics settings of the Parakeet
Unified model, read on the worker: :class:`ParakeetSteps` is the engine's
worker extension (core's ``worker_extension_cls``), and
``support.engine_child``'s ``reads`` and ``after_reads`` call its methods by
name through ``collective_rpc`` (core's message serializer sends a method
name but refuses a function unless insecure serialization is on).

:func:`install` runs the profile call once more on scratch pages and records
its incremental peak, then records, for every real step after it, the
geometry of each group the step stages, its row count, how many rows hold a
full window after it and its incremental peak. OR-16: the profile call's
peak covers every step's; a step's peak covers its staged groups and commit
(``_run_step``), not the row lookup or output buffers around it.
:func:`read`
returns those records, the profile step's shape and the worker's TF32
settings."""

from __future__ import annotations

import os
from typing import Any

#: Each real step: its staged geometries in staging order, rows, peak bytes.
STEPS: list[dict[str, Any]] = []
PROFILE: dict[str, Any] = {}


def _model(worker: Any) -> Any:
    pending, seen = [worker], set()
    while pending:
        candidate = pending.pop(0)
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, "profile_shape") and hasattr(candidate, "_run_step"):
            return candidate
        for name in ("model", "model_runner", "worker", "driver_worker"):
            pending.append(getattr(candidate, name, None))
    raise RuntimeError("cannot reach the Parakeet Unified model")


def _peak(device: Any, run: Any) -> tuple[Any, int]:
    """``run()``'s result and the allocator's peak above what was allocated
    when it started (0 off CUDA)."""
    import torch

    if device.type != "cuda":
        return run(), 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    try:
        return run(), 0
    finally:
        torch.cuda.synchronize(device)
        PROFILE["_last"] = torch.cuda.max_memory_allocated(device) - base


def install(worker: Any) -> bool:
    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    model = _model(worker)
    if getattr(model, "_steps_recorded", False):
        return True
    device = next(model.core.parameters()).device
    _peak(device, lambda: model._run_profile_call(device))
    PROFILE["peak_bytes"] = int(PROFILE.pop("_last", 0))
    stage, run_step = batched.stage, model._run_step
    current: dict[str, Any] = {"step": None}

    def recording_stage(core: Any, geometry: Any, *args: Any, **kwargs: Any) -> Any:
        from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
            RING_SAMPLES,
        )

        staged = stage(core, geometry, *args, **kwargs)
        step = current["step"]
        if step is not None:
            step["geometries"].append(list(geometry.as_context()))
            step["rows"] += int(args[1].shape[0])
            # rows whose window is full after this call (a host read, here
            # only)
            full = staged.counters[:, RING_SAMPLES] == geometry.window_samples
            step["full_rows"] += int(full.sum())
        return staged

    def recording_run_step(*args: Any, **kwargs: Any) -> Any:
        current["step"] = {"geometries": [], "rows": 0, "full_rows": 0}
        try:
            return _peak(device, lambda: run_step(*args, **kwargs))[0]
        finally:
            current["step"]["peak_bytes"] = int(PROFILE.pop("_last", 0))
            STEPS.append(current["step"])
            current["step"] = None

    batched.stage = recording_stage
    model._run_step = recording_run_step
    model._steps_recorded = True
    return True


def read(worker: Any) -> dict[str, Any]:
    import torch

    model = _model(worker)
    shape = getattr(model, "profile_shape", None)
    return {
        "steps": list(STEPS),
        "profile_shape": None if shape is None else dict(shape),
        "profile_peak_bytes": PROFILE.get("peak_bytes"),
        "tf32": {
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        },
    }


#: Block 0 (the null page) of each serving pool, as the worker saw it.
_BLOCK_ZERO: dict[str, Any] = {}


def _block_zero(worker: Any) -> dict[str, Any]:
    pools = _model(worker)._persistent_state_layer.component_pools
    return {name: view[:1].to("cpu", copy=True) for name, view in pools.items()}


def graph_report(worker: Any) -> dict[str, Any]:
    """What the graphed runner did, read without touching its recordings: the
    arm, the cells, the dispatch records (one per real step: its groups'
    geometry, rows, capture size and whether each replayed) and the
    counters. Nothing here runs on the device."""
    model = _model(worker)
    graphs = model._graphs
    return {
        "arm": graphs.arm,
        "cells": sorted(repr(key) for key in graphs._cells),
        "expected_cells": sorted(repr(key) for key in graphs.expected_cells()),
        "counters": dict(graphs.counters),
        "replays": {repr(key): int(n) for key, n in graphs.replays.items()},
        "dispatch": [dict(record) for record in graphs.dispatch],
        "sizes": graphs.sizes_report(),
        "capture_sizes": list(graphs.sizes),
        "captured": list(graphs.captured),
        "memory": graphs.memory_report(),
        "tf32": {
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "matmul_allow_tf32": bool(
                __import__("torch").backends.cuda.matmul.allow_tf32
            ),
        },
    }


class ParakeetSteps:
    """The worker methods OR-15 and OR-9c call by name."""

    def parakeet_graph_report(self) -> dict[str, Any]:
        return graph_report(self)

    def parakeet_estimate(self) -> dict[str, int]:
        """Core's graph-memory and activation figures on this worker, as plain
        integers (a named method: core refuses to send a function)."""
        return {
            name: int(getattr(self, name, 0) or 0)
            for name in (
                "cudagraph_memory_estimate",
                "available_kv_cache_memory_bytes",
                "peak_activation_memory",
                "total_consumed",
                "requested_memory",
            )
        }

    def parakeet_record_graph_history(self) -> bool:
        """OR-9c: record each step's rows and device statuses from now on."""
        from support import parakeet_graph_checks

        return parakeet_graph_checks.install_history(_model(self))

    def parakeet_block_zero_snapshot(self) -> bool:
        """OR-9c: keep block 0 of every serving pool, in host memory."""
        _BLOCK_ZERO.clear()
        _BLOCK_ZERO.update(_block_zero(self))
        return bool(_BLOCK_ZERO)

    def parakeet_block_zero_check(self) -> dict[str, Any]:
        """Block 0 of every serving pool now against the snapshot."""
        import torch

        now = _block_zero(self)
        changed = sorted(
            name
            for name, value in now.items()
            if name not in _BLOCK_ZERO
            or not torch.equal(
                value.contiguous().view(torch.uint8),
                _BLOCK_ZERO[name].contiguous().view(torch.uint8),
            )
        )
        return {"pools": sorted(now), "changed": changed, "snapshot": bool(_BLOCK_ZERO)}

    def parakeet_graph_history(self) -> dict[str, Any]:
        from support import parakeet_graph_checks

        return parakeet_graph_checks.read_history(_model(self))

    def parakeet_graph_replay_check(self) -> dict[str, Any]:
        """OR-9d: test-only cells over scratch pools, eager against replay."""
        from support import parakeet_graph_checks

        return parakeet_graph_checks.replay_check(
            _model(self), speech=parakeet_graph_checks.speech_from_env()
        )

    def parakeet_record_steps(self) -> bool:
        return install(self)

    def parakeet_steps(self) -> dict[str, Any]:
        return read(self)
