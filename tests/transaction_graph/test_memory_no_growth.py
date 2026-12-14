# SPDX-License-Identifier: Apache-2.0
"""No growth after capture (TXG-MEM-014, TXG-MEM-015), on CUDA.

The measured span is ``execute`` from entry to return
(``support.txgcap_harness.wrap_execute``). A covered step writes its output
ring slot and returns nothing, so the span allocates no device memory at all."""

from __future__ import annotations

import gc

import pytest
import torch
from support import txgcap_harness as t

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

STEPS = 24


def drive(env, steps=STEPS):
    """``steps`` units of one stream, each delivered as a new request with
    the stream's ID: each covered."""
    core = env.core
    for sequence in range(steps):
        core.step(t.stream_unit(env, "s1", sequence=sequence), handles={"s1": 1})


# @spec TXG-MEM-014
def test_covered_steps_allocate_nothing(on_cuda, monkeypatch):
    env = on_cuda(n=2)
    env.core.startup()
    spans = []

    def around(call):
        torch.cuda.synchronize()
        allocated, reserved = (
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
        )
        result = call()
        torch.cuda.synchronize()
        spans.append(
            (
                torch.cuda.memory_allocated() - allocated,
                torch.cuda.memory_reserved() - reserved,
                result,
            )
        )
        return result

    t.wrap_execute(monkeypatch, env.model, around)
    drive(env)
    assert len(spans) == STEPS, f"{len(spans)} execute calls for {STEPS} steps"
    for index, (allocated, reserved, result) in enumerate(spans[2:], start=2):
        assert result is True, f"step {index}: execute returned {result!r}"
        assert reserved == 0, f"step {index}: reserved bytes grew by {reserved}"
        assert allocated == 0, f"step {index}: {allocated} bytes allocated"


# @spec TXG-MEM-015
def test_execute_reads_no_memory_statistics_and_never_synchronizes(
    on_cuda, monkeypatch
):
    env = on_cuda(n=2)
    env.core.startup()
    inside = {"execute": False}
    violations = []
    events = []

    def guard(name, original):
        def spy(*args, **kwargs):
            if inside["execute"]:
                violations.append(name)
            return original(*args, **kwargs)

        return spy

    for name in (
        "synchronize",
        "mem_get_info",
        "memory_stats",
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
        "reset_peak_memory_stats",
        "empty_cache",
    ):
        monkeypatch.setattr(torch.cuda, name, guard(name, getattr(torch.cuda, name)))
    monkeypatch.setattr(
        torch.cuda.Stream,
        "synchronize",
        guard("Stream.synchronize", torch.cuda.Stream.synchronize),
    )
    original_event_sync = torch.cuda.Event.synchronize

    def event_sync(self):
        if inside["execute"]:
            events.append(self)
        return original_event_sync(self)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", event_sync)
    monkeypatch.setattr(gc, "collect", guard("gc.collect", gc.collect))

    def around(call):
        inside["execute"] = True
        before = len(events)
        try:
            return call()
        finally:
            inside["execute"] = False
            assert len(events) - before <= 1, "more than the pinned-arena fence waited"

    t.wrap_execute(monkeypatch, env.model, around)
    drive(env)
    assert violations == [], sorted(set(violations))
