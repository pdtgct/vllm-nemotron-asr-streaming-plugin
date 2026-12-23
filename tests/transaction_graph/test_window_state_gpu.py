# SPDX-License-Identifier: Apache-2.0
"""The projected attention window through captured cells, on CUDA.

``gpu`` tier (an A40 suffices). The model and model state are built on CUDA
with transaction graphs on and ``experimental_encoder_window_state``
``"projections"`` (``on_cuda``, ``support.txg_gpu``); core's startup order
captures every cell, whose capture rows all name block 0 with a rejected
status. Steps then run through the cells' replays:

* every covered step equals the graphs-off transaction of the same row plan
  on a copy of the same pools, outputs and every page of every pool, the
  projected planes, heads and valid counts included (``GpuEnv.compare``);
* over more than 100 replays the null page of every pool stays zero;
* no slot-scatter specialization first compiles inside a capture: every
  launch made while a stream is capturing is a specialization warmed before
  it, and leaves the kernel's compile cache as it found it.
"""

from __future__ import annotations

import pytest
import torch
from support import txg_gpu as g

from vllm_nemotron_asr_streaming.nemotron_asr import state_scatter

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

N = 8
PROJECTIONS = {"experimental_encoder_window_state": "projections"}
NULL_PAGE_POOLS = (
    "key_pools",
    "value_pools",
    "head_pools",
    "len_pools",
    "time_pools",
    "channel_pools",
)


def _cache_size(kernel) -> int | None:
    """The number of binaries the Triton kernel has compiled, ``None`` when
    this Triton version does not expose its cache."""
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        return None
    return sum(len(entry[0]) for entry in caches.values())


class _KernelSpy:
    """Stands in for the slot-scatter kernel: records, for every launch, whether
    a stream is capturing, whether its specialization had been warmed, and
    whether the launch grew the kernel's compile cache."""

    def __init__(self, real, log: list) -> None:
        self.real = real
        self.log = log

    def __getitem__(self, grid):
        launcher = self.real[grid]

        def launch(pool, scratch, *args, **kwargs):
            capturing = torch.cuda.is_current_stream_capturing()
            warmed = (
                state_scatter._cuda_slot_specialization(pool, scratch)
                in state_scatter._WARMED_SLOT_SPECIALIZATIONS
            )
            before = _cache_size(self.real)
            result = launcher(pool, scratch, *args, **kwargs)
            after = _cache_size(self.real)
            self.log.append((capturing, warmed, before, after))
            return result

        return launch


@pytest.mark.parametrize("lookahead", [0, 1, 3], ids=["80ms", "160ms", "320ms"])
def test_captured_cells_equal_the_graphs_off_transaction_and_keep_the_null_page(
    on_cuda, monkeypatch, lookahead
):
    log: list = []
    monkeypatch.setattr(
        state_scatter,
        "_masked_slot_scatter_kernel",
        _KernelSpy(state_scatter._masked_slot_scatter_kernel, log),
    )
    env = on_cuda(startup=True, lookahead=lookahead, n=N, overrides=PROJECTIONS)
    events: list = []
    records = env.compare()
    env.spy_replays(events)
    driver = g.Driver(env)
    driver.add_stream("a", [{} for _ in range(130)])
    driver.add_stream("b", [{} for _ in range(60)] + [{"samples": 600, "final": True}])
    driver.add_stream("c", [{}, {}, {"samples": 0, "final": True}])
    driver.step()
    for i in range(1, 110):
        # Every few steps a planning-failed row rides beside the CHUNK rows.
        extra = [g.foreign_unit(env, f"x{i}")] if i % 17 == 0 else []
        driver.step(extra_new=extra)
    assert records, "no step reached execute"
    bad = [(i, r.problems) for i, r in enumerate(records) if r.problems]
    assert not bad, bad[:5]
    declined = [i for i, r in enumerate(records) if not r.covered]
    assert not declined, f"steps {declined} fell back"
    replays = [e for e in events if e[0] == "replay"]
    assert len(replays) > 100, len(replays)
    pools = env.pools()
    checked = 0
    for name in NULL_PAGE_POOLS:
        for pool in pools.tensors.get(name, []):
            assert not pool[0].any(), f"{name}: the null page was written"
            checked += 1
    assert checked
    assert pools.tensors["key_pools"], "the option-on page has no projected planes"
    # Launches inside a capture (the cells' capture rows name block 0).
    captured = [entry for entry in log if entry[0]]
    assert captured, "no slot-scatter launch was captured"
    for _, warmed, before, after in captured:
        assert warmed, "a slot-scatter specialization first launched in a capture"
        assert before == after, "a slot-scatter kernel compiled inside a capture"
