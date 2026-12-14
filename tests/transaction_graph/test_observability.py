# SPDX-License-Identifier: Apache-2.0
"""The counter reader with transaction graphs off, and its reach
(TXG-OBS-002, TXG-OBS-009, TXG-OBS-010), on CPU with the real model.

The counters themselves, the capture record, the log lines, the per-engine
reset and the multiprocess reader (TXG-OBS-001, TXG-OBS-003 to TXG-OBS-008)
need transaction graphs on and are in ``test_observability_gpu.py``; one CPU
check here, through the fake-capture seam, keeps the capture call's INFO line
(TXG-OBS-004) distinguishable from the serving call's measured INFO line
(TXG-MEM-018) by the needles the GPU test counts.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace

import pytest
from support import txg_api as api
from support.txg_api import Sizing

pytestmark = pytest.mark.engine


@pytest.fixture
def off_model(tmp_path):
    from support import model_harness as h

    card = h.write_runnable_card(tmp_path / "card")
    config = h.build_vllm_config(card, right_context=0)
    return h.build_model(config)


def holders(model):
    """The model as core's in-process objects hold it: runner, worker and
    engine core (``EngineCore.model_executor.driver_worker.worker``)."""
    runner = SimpleNamespace(model=model)
    worker = SimpleNamespace(model_runner=runner)
    wrapper = SimpleNamespace(worker=worker)
    engine_core = SimpleNamespace(model_executor=SimpleNamespace(driver_worker=wrapper))
    return {
        "model": model,
        "runner": runner,
        "worker": worker,
        "engine_core": engine_core,
    }


# @spec TXG-OBS-009
def test_counters_are_empty_while_off(off_model):
    assert not api.transaction_graphs_on(off_model.config)
    assert dict(api.counters(off_model)) == {}


# @spec TXG-OBS-002, TXG-OBS-009
@pytest.mark.parametrize("holder", ["model", "runner", "worker", "engine_core"])
def test_reader_reaches_the_model_through_each_holder(off_model, holder):
    assert dict(api.counters(holders(off_model)[holder])) == {}


# @spec TXG-OBS-010
@pytest.mark.parametrize(
    "unreachable",
    [
        object(),
        SimpleNamespace(),
        SimpleNamespace(model_runner=SimpleNamespace()),
        SimpleNamespace(model_executor=SimpleNamespace(driver_worker=None)),
        SimpleNamespace(model=object()),
    ],
    ids=[
        "object",
        "empty",
        "runner-without-model",
        "executor-without-worker",
        "foreign-model",
    ],
)
def test_an_unreachable_model_raises(unreachable):
    with pytest.raises(Exception) as caught:
        api.counters(unreachable)
    assert not isinstance(caught.value, (AssertionError, ImportError))


def _info_lines(caplog, *needles):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.INFO
        and r.name.startswith("vllm_nemotron_asr_streaming")
        and all(n.lower() in r.getMessage().lower() for n in needles)
    ]


# @spec TXG-OBS-004, TXG-MEM-018
def test_the_capture_line_is_distinguishable_from_the_measured_line(on_cpu, caplog):
    """Under the extensible KV cache the serving call logs two INFO lines,
    both naming the serving capture and the setting: the capture call's
    (TXG-OBS-004) and the measured one (TXG-MEM-018). The OBS-004 needles of
    ``test_observability_gpu.py`` (the cell count, the transient peak and the
    capture time) match the first alone."""
    n = 2
    run = on_cpu(n=n, sizing=Sizing.EXTENSIBLE)
    run.core.prepare()
    run.core.bind_serving()
    with caplog.at_level(logging.INFO):
        run.core.serving_capture()
    serving = _info_lines(caplog, "serving", api.KEY)
    measured = [m for m in serving if re.search(r"(?i)after the captures", m)]
    assert len(measured) == 1, serving
    needles = ("serving", f"{n} cells", "transient peak", "capture time")
    captured = _info_lines(caplog, *needles, api.KEY)
    assert len(captured) == 1, serving
    assert captured[0] not in measured, captured


# @spec TXG-OBS-003
def test_without_core_rebinding_the_final_count_is_the_bound_views_page_count(
    on_cpu,
):
    """Under the extensible KV cache with a layout that is not block-compact
    core's extension binds nothing, so the views the serving capture read
    stay bound: the final bound count is their page count, the reservation
    capacity, not an unset field."""
    from support import txgcap_harness as t

    run = on_cpu(n=2, sizing=Sizing.EXTENSIBLE)
    run.core.startup(extend=False)
    rec = t.record(run.env)
    assert rec[api.Record.FINAL_BOUND_COUNT] == t.CAPACITY, rec


# @spec TXG-OBS-003
@pytest.mark.parametrize("value, expected", [(None, "vllm"), ("exact", "exact")])
def test_the_capture_record_names_the_encoder_capture_sizes(on_cpu, value, expected):
    """The capture record's configuration identity names the resolved
    ``encoder_capture_sizes``: ``"vllm"`` with the key absent, the value when
    it is set."""
    from support import txgcap_harness as t

    overrides = {} if value is None else {"encoder_capture_sizes": value}
    run = on_cpu(n=2, overrides=overrides)
    identity = t.record(run.env)[api.Record.IDENTITY]
    assert identity["encoder_capture_sizes"] == expected, identity


# @spec TXG-OBS-003
def test_configurations_differing_only_in_b_have_different_identities(
    monkeypatch, tmp_path
):
    """Two configurations that differ only in ``B``, the in-flight batch
    count (``max_concurrent_batches``), give configuration identities that
    differ exactly in ``B``."""
    from support import txgcap_harness as t

    def identity(name):
        (tmp_path / name).mkdir()
        env = t.build_on_cpu(monkeypatch, tmp_path / name)
        return t.record(env)[api.Record.IDENTITY], env.vllm_config

    one, vllm_config = identity("one")
    monkeypatch.setattr(
        type(vllm_config),
        "max_concurrent_batches",
        property(lambda self: 3),
    )
    three, _ = identity("three")
    assert one["B"] != three["B"] and three["B"] == 3, (one, three)
    # Each environment writes its checkpoint under its own directory, so the
    # model path differs too; every other field is equal.
    differing = {k for k in one if one[k] != three[k]} - {"model"}
    assert differing == {"B"}, (one, three)


# @spec TXG-OBS-001, TXG-OBS-002
def test_the_served_reader_returns_json_safe_counters(on_cpu, monkeypatch, off_model):
    """After two covered steps and three declined ones, the served counters
    reader (the worker method ``served_counters`` of the qualification
    driver's ``UApiReader``) returns a reply that ``json.dumps`` accepts and
    that equals, exactly, the replays per chunk count, the fallbacks summed
    per reason (two ``uncaptured`` keys of different counts and one
    ``memory-profile`` key), the ``K`` histogram and the captured cell
    count; reading changes no counter; with transaction graphs off the reply
    is empty; a reading that names two geometries raises."""
    import copy
    import json

    from support import txg_eager as eager
    from support import txg_transaction as tx
    from support.txg_qual_driver import UApiReader

    run = on_cpu(n=2)
    steps = eager.build_covered(monkeypatch, run)
    geometry = run.env.geometry
    binding = api.binding_of(run.env.model)
    chunk_steps = {
        count: tx.replay_set(steps.env, count, seed=count)[1][1] for count in (1, 2)
    }
    for count, step in chunk_steps.items():
        assert steps.compare(step) == [], count
    # Declined steps: each chunk count with its cell's graph withheld, then a
    # memory-profile step of one row.
    with monkeypatch.context() as patch:
        for count in chunk_steps:
            patch.setattr(binding.cells[(geometry, "chunk", count)], "graph", None)
        for count, step in chunk_steps.items():
            assert steps.run(step) is None, count
    assert steps.run(chunk_steps[1], memory_profile=True) is None
    runner = run.env.runner
    counters = api.counters(runner)["counters"]
    assert dict(counters["fallbacks"]) == {
        ("uncaptured", "chunk", 1): 1,
        ("uncaptured", "chunk", 2): 1,
        ("memory-profile", None, None): 1,
    }, counters["fallbacks"]
    before = copy.deepcopy(dict(counters))
    reply = UApiReader.served_counters(runner)
    assert json.loads(json.dumps(reply)) == reply
    assert reply == {
        "replays": {"chunk:1": 1, "chunk:2": 1},
        "fallbacks": {"uncaptured": 2, "memory-profile": 1},
        "histogram": {"1": 3, "2": 2},
        "captured_cells": 2,
    }, reply
    # Reading resets nothing: a second reply and the counters are unchanged.
    assert UApiReader.served_counters(runner) == reply
    assert dict(api.counters(runner)["counters"]) == before
    assert UApiReader.served_counters(holders(off_model)["runner"]) == {}
    two_geometries = {
        "counters": {
            **before,
            "replays": {(0, "chunk", 1): 1, (1, "chunk", 1): 1},
        }
    }
    monkeypatch.setattr(api, "counters", lambda worker: two_geometries)
    with pytest.raises(AssertionError, match="more than one geometry"):
        UApiReader.served_counters(runner)


# @spec TXG-OBS-003
def test_the_capture_record_crosses_core_s_message_serializer(on_cpu):
    """The capture record holds plain values only, so a worker can return it
    through core's ``collective_rpc``: core's msgpack encoder, which refuses
    a ``str`` subclass such as ``torch.__version__``'s type, encodes it."""
    from support import txgcap_harness as t
    from vllm.v1.serial_utils import MsgpackEncoder

    run = on_cpu(n=2, sizing=Sizing.EXTENSIBLE)
    run.core.startup()
    rec = t.record(run.env)
    MsgpackEncoder().encode(dict(rec))
    plain = (type(None), bool, int, float, str, list, dict)
    stack = [rec]
    while stack:
        value = stack.pop()
        assert type(value) in plain or isinstance(value, tuple), (type(value), value)
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
