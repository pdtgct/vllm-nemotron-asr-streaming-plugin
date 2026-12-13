# SPDX-License-Identifier: Apache-2.0
"""Engine binding (SESS-ENG-*): how a session drives core's persistent-state
stream through ``generate(input_generator, sampling_params, caller_id)``.

The tests run the factory against ``support.fake_engine``, the repository's
double of the target core's persistent-state stream.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time

import numpy as np
import pytest
from support.fake_engine import (
    Die,
    Fail,
    FakeEngine,
    Finish,
    Park,
    RequestError,
    Silent,
    Text,
    TurnEnd,
    run,
    unit_of,
    wait_until,
)
from support.vocab import ids

pytestmark = pytest.mark.engine

LOCALE = "en-US"
UNIT = 1280


def audio(n: int, start: int = 0) -> np.ndarray:
    return ((np.arange(start, start + n, dtype=np.float32) + 1.0) / 1e6).astype(
        np.float32
    )


async def opened(build, engine=None, **kw):
    engine, factory = build(engine, **kw)
    return engine, factory, await factory.open(locale=LOCALE)


async def feed(lease, samples):
    return await lease.feed(samples, on_accepted=lambda n: None)


async def raised(awaitable):
    try:
        await awaitable
    except Exception as error:  # noqa: BLE001
        return error
    return None


def events(engine, kind):
    return [e for e in engine.events if e[0] == kind]


# @spec SESS-ENG-001, REG-CARD-016
def test_sampling_parameters(build):
    from vllm.sampling_params import RequestOutputKind

    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        REALTIME_MAX_TOKENS,
    )

    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT))
        return engine

    engine = run(scenario())
    (params,) = engine.sampling_params
    assert params.n == 1
    assert params.temperature == 0
    assert params.max_tokens == REALTIME_MAX_TOKENS == 142
    assert params.output_kind == RequestOutputKind.DELTA
    assert params.skip_special_tokens is True
    assert not params.stop, "no stop strings"
    assert not params.stop_token_ids, "no stop token IDs: one would end the stream"


# @spec SESS-ENG-002
def test_next_unit_is_yielded_only_after_the_previous_outcome(build):
    """Core reads ahead (eight credits): it awaits the next input as soon as
    it has one; the session's generator still holds each read until the
    previous unit's turn end has arrived."""

    async def scenario():
        engine = FakeEngine(default=Park(delay=0.03))
        engine, _, lease = await opened(build, engine)
        await feed(lease, audio(UNIT * 3))
        return engine

    engine = run(scenario())
    from vllm.engine.protocol import StreamingInput

    assert len(engine.inputs) == 3
    ends = {e[2]: i for i, e in enumerate(engine.events) if e[0] == "turn_end"}
    reads = {e[2]: i for i, e in enumerate(engine.events) if e[0] == "read"}
    waits = {e[2]: i for i, e in enumerate(engine.events) if e[0] == "read_wait"}
    for position in (1, 2):
        assert waits[position] < ends[position - 1], "core read ahead"
        assert ends[position - 1] < reads[position], "but got no unit early"
    for item in engine.inputs:
        assert isinstance(item, StreamingInput)
        assert item.sampling_params is None, "no per-input sampling parameters"


# @spec SESS-ENG-002
def test_nothing_is_yielded_while_no_unit_is_complete(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT - 1))
        await asyncio.sleep(0.02)
        return engine

    engine = run(scenario())
    assert engine.inputs == []
    assert events(engine, "read_wait"), "core is waiting on the generator"


# @spec SESS-ENG-003
def test_the_outcome_is_the_turn_end_not_an_output_ending_with_the_park_token(
    build,
):
    """An output without a finish reason does not end the unit even if its
    last token is the park token; the turn end does even without it."""

    async def scenario():
        engine = FakeEngine(default=Silent())
        engine, _, lease = await opened(build, engine)
        engine.outcomes = [Text((engine.park_id,), "x")]
        call = asyncio.ensure_future(feed(lease, audio(UNIT)))
        await wait_until(lambda: events(engine, "emit"))
        await asyncio.sleep(0.05)
        pending = not call.done()
        engine.end_stream(Finish("abort"))
        error = await asyncio.wait_for(raised(call), 1)
        return pending, error

    pending, error = run(scenario())
    assert pending, "the unit ended on the park token, without a turn end"
    assert (error.session_error, error.reason) == ("failed", "abnormal_end")


# @spec SESS-ENG-003
def test_outcome_split_across_outputs_ends_at_the_turn_end(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[Park(ids("▁good", "▁day"), "xy", split=True, park_token=False)],
            default=Park(),
        )
        _, _, lease = await opened(build, engine)
        result = await asyncio.wait_for(feed(lease, audio(UNIT * 2)), 2)
        return engine, result

    engine, result = run(scenario())
    assert [r.text for r in result] == ["good day"]
    assert len(engine.inputs) == 2


# @spec SESS-ENG-003
@pytest.mark.parametrize("reason", ["length", "abort", "error"])
def test_a_turn_end_other_than_stop_fails_the_lease(build, reason):
    async def scenario():
        engine = FakeEngine(outcomes=[TurnEnd(reason)])
        _, _, lease = await opened(build, engine)
        error = await asyncio.wait_for(raised(feed(lease, audio(UNIT * 2))), 2)
        await asyncio.wait_for(lease.finish(), 1)
        return engine, error

    engine, error = run(scenario())
    assert (error.session_error, error.reason) == ("failed", "abnormal_end")
    assert len(engine.inputs) == 1, "no unit after the failed one"
    assert engine.held == set(), "the session ended its stream"


# @spec SESS-ENG-008
def test_session_never_resends_and_closes_only_by_exhausting_its_generator(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT * 2 + 7))
        await lease.flush()
        return engine

    engine = run(scenario())
    from vllm.engine.protocol import StreamingInput

    units = [unit_of(i) for i in engine.inputs]
    assert [u.chunk_sequence for u in units] == [0, 1, 2]
    assert [u.final_tail for u in units] == [0, 0, 1]
    for item in engine.inputs:
        assert type(item) is StreamingInput
        fields = dataclasses.asdict(item)
        assert set(k for k, v in fields.items() if v is not None) == {"prompt"}
    assert engine.only().input_exhausted, "exhausting the generator is the close"
    assert engine.unexpected == [], "no other engine entry point was used"
    assert engine.aborted == []


# @spec SESS-ENG-008
def test_a_refused_unit_is_not_resent(build):
    async def scenario():
        from vllm.exceptions import RetryableRequestError

        engine = FakeEngine(outcomes=[RequestError(RetryableRequestError())])
        _, _, lease = await opened(build, engine)
        error = await raised(feed(lease, audio(UNIT * 2)))
        await asyncio.sleep(0.02)
        return engine, error

    engine, error = run(scenario())
    assert error.reason == "rejected_input"
    assert len(engine.inputs) == 1


# @spec SESS-ENG-008
def test_there_is_no_flush_control_token_only_a_final_tail_unit(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await lease.flush()
        return engine

    engine = run(scenario())
    assert len(engine.inputs) == 1
    assert unit_of(engine.inputs[0]).final_tail == 1


def ends_while_outstanding():
    from vllm.exceptions import (
        GenerationError,
        PromptUpdateMismatchError,
        RetryableRequestError,
        VLLMValidationError,
    )

    return {
        "error-finish": (Finish("error"), "abnormal_end"),
        "abort-finish": (Finish("abort"), "abnormal_end"),
        "length-finish": (Finish("length"), "abnormal_end"),
        "stop-finish-before-close": (Finish("stop"), "abnormal_end"),
        "engine-dead": (Die(), "engine_dead"),
        "propagated-exception": (Fail(RuntimeError("x")), "abnormal_end"),
        "validation-error": (RequestError(VLLMValidationError("x")), "rejected_input"),
        "validation-subclass": (
            RequestError(PromptUpdateMismatchError("x")),
            "rejected_input",
        ),
        "generation-error": (RequestError(GenerationError()), "rejected_input"),
        "retryable": (RequestError(RetryableRequestError()), "rejected_input"),
    }


# @spec SESS-ENG-009
@pytest.mark.parametrize("kind", list(ends_while_outstanding()))
@pytest.mark.parametrize("call", ["feed", "flush"])
def test_stream_end_while_a_call_awaits_a_unit(build, kind, call):
    async def scenario():
        ending, reason = ends_while_outstanding()[kind]
        engine = FakeEngine(outcomes=[ending])
        _, _, lease = await opened(build, engine)
        if call == "feed":
            error = await asyncio.wait_for(raised(feed(lease, audio(UNIT))), 2)
        else:
            error = await asyncio.wait_for(raised(lease.flush()), 2)
        return reason, error

    reason, error = run(scenario())
    assert (error.session_error, error.reason) == ("failed", reason)


# @spec SESS-ENG-009
def test_an_input_cores_frontend_refuses_is_rejected_input(build):
    async def scenario():
        engine = FakeEngine(refuse_input_at=1)
        _, _, lease = await opened(build, engine)
        error = await asyncio.wait_for(raised(feed(lease, audio(UNIT * 2))), 2)
        return engine, error

    engine, error = run(scenario())
    assert (error.session_error, error.reason) == ("failed", "rejected_input")
    assert engine.held == set()


# @spec SESS-ENG-009
def test_external_end_while_a_unit_is_outstanding(build):
    async def scenario():
        engine = FakeEngine(default=Silent())
        _, _, lease = await opened(build, engine)
        call = asyncio.ensure_future(raised(feed(lease, audio(UNIT))))
        await wait_until(lambda: engine.inputs)
        engine.abort_idle()  # an abort, but a unit is outstanding
        return await asyncio.wait_for(call, 2)

    error = run(scenario())
    assert error.reason == "abnormal_end", "not expired: a unit was outstanding"


# @spec SESS-ENG-010
@pytest.mark.parametrize(
    "ending",
    ["flush", "abort", "teardown", "turn-end-failure", "idle-abort", "dead"],
)
def test_the_task_ends_only_after_generate_has_finished_or_been_closed(build, ending):
    """When the session's ``generate()`` task has ended, the async generator
    ``generate()`` returned has exited (its handlers and ``finally`` ran)."""

    async def scenario():
        outcomes = [TurnEnd("length")] if ending == "turn-end-failure" else []
        engine, factory, lease = await opened(build, FakeEngine(outcomes=outcomes))
        observed = []
        lease.task.add_done_callback(
            lambda _t: observed.append(engine.only().generator_exited)
        )
        if ending == "flush":
            await lease.flush()
        elif ending == "abort":
            await lease.abort()
        elif ending == "teardown":
            lease.teardown()
        elif ending == "turn-end-failure":
            await raised(feed(lease, audio(UNIT)))
        elif ending == "idle-abort":
            engine.abort_idle()
        else:
            engine.kill()
        await wait_until(lambda: lease.task.done())
        await asyncio.sleep(0)
        return engine, observed

    engine, observed = run(scenario())
    assert observed == [True]
    assert [e for e in engine.events if e[0] == "gen_exit"], "generate() exited"


# @spec SESS-ENG-010
def test_a_cancellation_lands_inside_generate_while_outputs_arrive(build):
    """Outputs are handled without awaiting, so a cancellation delivered while
    a burst of outputs arrives still reaches ``generate()``, whose handler
    sends the abort."""

    async def scenario():
        engine = FakeEngine(
            outcomes=[[Text((1,), "a"), Text((2,), "b"), Silent()]],
            default=Silent(),
        )
        _, factory, lease = await opened(build, engine)
        call = asyncio.ensure_future(raised(feed(lease, audio(UNIT))))
        await wait_until(lambda: len(events(engine, "emit")) >= 1)
        lease.teardown()
        await asyncio.wait_for(call, 1)
        await wait_until(lambda: lease.task.done())
        return engine, lease, await factory.drain(time.monotonic() + 1)

    engine, lease, faults = run(scenario())
    assert engine.aborted == [lease.caller_id]
    assert engine.held == set()
    assert faults == []


# @spec SESS-ENG-002, SESS-PACK-001
def test_units_use_the_carrier_id_of_the_served_configuration(build, layout):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT))
        return engine

    engine = run(scenario())
    assert engine.blank == layout
    assert unit_of(engine.inputs[0]).token_ids == [layout + 2]
