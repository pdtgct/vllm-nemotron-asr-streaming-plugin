# SPDX-License-Identifier: Apache-2.0
"""Step membership of the Parakeet Unified model, read on the worker through
``collective_rpc`` (``support.engine_child``'s ``reads`` and ``after_reads``):
:func:`install` records, for every real step after it, the geometry of each
group the step stages; :func:`read` returns those records and the profile
step's shape."""

from __future__ import annotations

from typing import Any

#: Each real step's staged geometries, in staging order.
STEPS: list[list[list[int]]] = []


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


def install(worker: Any) -> bool:
    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    model = _model(worker)
    if getattr(model, "_steps_recorded", False):
        return True
    stage, run_step = batched.stage, model._run_step
    current: dict[str, Any] = {"step": None}

    def recording_stage(core: Any, geometry: Any, *args: Any, **kwargs: Any) -> Any:
        if current["step"] is not None:
            current["step"].append([int(v) for v in geometry])
        return stage(core, geometry, *args, **kwargs)

    def recording_run_step(*args: Any, **kwargs: Any) -> Any:
        current["step"] = []
        try:
            return run_step(*args, **kwargs)
        finally:
            STEPS.append(current["step"])
            current["step"] = None

    batched.stage = recording_stage
    model._run_step = recording_run_step
    model._steps_recorded = True
    return True


def read(worker: Any) -> dict[str, Any]:
    model = _model(worker)
    shape = getattr(model, "profile_shape", None)
    return {
        "steps": list(STEPS),
        "profile_shape": None if shape is None else dict(shape),
    }
