# SPDX-License-Identifier: Apache-2.0
"""Lease behaviour (SESS-IN, SESS-LEASE, SESS-LOC, SESS-FLUSH, SESS-FIN,
SESS-ABORT, SESS-REL, SESS-TEAR, SESS-EXP, SESS-ERR, SESS-TXT, SESS-EP).

Every test here drives a lease through ``support.fake_engine.FakeEngine``, the
repository's double of the target core's persistent-state stream, which
imports vLLM, so all of them are ``engine`` tier.
"""

from __future__ import annotations

import asyncio
import inspect
import time

import numpy as np
import pytest
from support.card import LOCALES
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
    contains_key,
    run,
    unit_of,
    wait_until,
)
from support.vocab import LONG, ids

pytestmark = pytest.mark.engine

LOCALE = "en-US"
UNIT = 1280


def audio(n: int, start: int = 0) -> np.ndarray:
    return ((np.arange(start, start + n, dtype=np.float32) + 1.0) / 1e6).astype(
        np.float32
    )


def validation_error(message: str = "the engine refused the input"):
    from vllm.exceptions import VLLMValidationError

    return VLLMValidationError(message)


async def opened(build, engine=None, *, locale=LOCALE, **kw):
    engine, factory = build(engine, **kw)
    lease = await factory.open(locale=locale)
    return engine, factory, lease


async def feed(lease, samples):
    accepted: list[int] = []
    result = await lease.feed(samples, on_accepted=accepted.append)
    return result, accepted


async def raised(awaitable):
    try:
        await awaitable
    except Exception as error:  # noqa: BLE001
        return error
    return None


def failure(error, reason):
    assert error is not None, f"expected SessionFailed({reason!r})"
    assert getattr(error, "session_error", None) == "failed", repr(error)
    assert error.reason == reason, repr(error)


async def drained(factory) -> list:
    return await factory.drain(time.monotonic() + 1)


async def broken_by_cancelled_feed(build, *, hold=True):
    """A lease whose ``feed`` was cancelled with its unit outstanding; the
    abort send of its ``generate()`` task is held when ``hold``."""
    engine, factory, lease = await opened(build, FakeEngine(default=Silent()))
    gate = engine.hold_abort(lease.caller_id) if hold else None
    call = asyncio.ensure_future(feed(lease, audio(UNIT)))
    await wait_until(lambda: engine.inputs)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    return engine, factory, lease, gate


CALLS = {
    "feed": lambda lease: lease.feed(audio(0), on_accepted=lambda n: None),
    "update_locale": lambda lease: lease.update_locale(LOCALE),
    "flush": lambda lease: lease.flush(),
    "finish": lambda lease: lease.finish(),
    "abort": lambda lease: lease.abort(),
    "release": lambda lease: lease.release(),
}


# ------------------------------------------------------------- feed input

BAD_AUDIO = [
    pytest.param(np.zeros((2, 3), np.float32), id="2d"),
    pytest.param(np.zeros((), np.float32), id="0d"),
    pytest.param(np.zeros(10, np.int16), id="int16"),
    pytest.param(np.zeros(10, np.float64), id="float64"),
    pytest.param(np.array([0.1, np.nan], np.float32), id="nan"),
    pytest.param(np.array([np.inf, 0.1], np.float32), id="inf"),
    pytest.param(np.array([0.1, -np.inf], np.float32), id="neg-inf"),
    pytest.param([0.1, 0.2], id="list"),
]


# @spec SESS-IN-001
@pytest.mark.parametrize("bad", BAD_AUDIO)
def test_invalid_audio_raises_value_error_and_changes_nothing(build, bad):
    async def scenario():
        engine, _, lease = await opened(build)
        first, _ = await feed(lease, audio(500))
        accepted: list[int] = []
        error = await raised(lease.feed(bad, on_accepted=accepted.append))
        # State and buffered audio unchanged: 500 + 780 completes one unit
        # of exactly the good samples, in order.
        result, _ = await feed(lease, audio(780, 500))
        return engine, first, error, accepted, result

    engine, first, error, accepted, result = run(scenario())
    assert isinstance(error, ValueError)
    assert accepted == [] and first == []
    assert len(engine.inputs) == 1 and result == []
    unit = unit_of(engine.inputs[0])
    assert unit.chunk_sequence == 0 and unit.valid_samples == UNIT
    np.testing.assert_array_equal(unit.samples, audio(UNIT))


# @spec SESS-IN-001
def test_invalid_audio_error_leaves_lease_open(build):
    async def scenario():
        engine, _, lease = await opened(build)
        error = await raised(
            lease.feed(np.zeros((2, 2), np.float32), on_accepted=lambda n: None)
        )
        # Still open: flush is accepted.
        transcript = await lease.flush()
        return error, transcript

    error, transcript = run(scenario())
    assert isinstance(error, ValueError)
    assert transcript.text == "" and transcript.reason == "terminal"


# @spec SESS-IN-002
def test_empty_feed_is_accepted_and_sends_nothing(build):
    async def scenario():
        engine, _, lease = await opened(build)
        result, accepted = await feed(lease, np.zeros(0, np.float32))
        return engine, result, accepted

    engine, result, accepted = run(scenario())
    assert result == [] and accepted == [0]
    assert engine.inputs == []


# @spec SESS-IN-003
def test_feed_accepts_then_sends_every_completed_unit_in_order(build):
    async def scenario():
        engine = FakeEngine(default=Park(delay=0.01))
        engine, _, lease = await opened(build, engine)
        accepted: list[int] = []

        def on_accepted(count):
            engine.events.append(("accepted", count))
            accepted.append(count)

        samples = audio(UNIT * 2 + 10)
        await lease.feed(samples, on_accepted=on_accepted)
        return engine, accepted, samples

    engine, accepted, samples = run(scenario())
    assert accepted == [UNIT * 2 + 10], "exactly once, with the sample count"
    kinds = [e[0] for e in engine.events]
    assert kinds.index("accepted") < kinds.index("read")
    assert len(engine.inputs) == 2
    units = [unit_of(i) for i in engine.inputs]
    assert [u.chunk_sequence for u in units] == [0, 1]
    np.testing.assert_array_equal(
        np.concatenate([u.samples for u in units]), samples[: UNIT * 2]
    )
    assert sum(1 for e in engine.events if e[0] == "turn_end") == 2, (
        "feed returned only after both outcomes"
    )


# @spec SESS-IN-003
def test_remaining_samples_stay_buffered_across_feeds(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT - 1))
        assert engine.inputs == []
        await feed(lease, audio(1, UNIT - 1))
        return engine

    engine = run(scenario())
    assert len(engine.inputs) == 1


# @spec SESS-IN-004, SESS-SEG-002
def test_feed_returns_a_report_after_each_unit_that_changes_the_text(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[
                Park(ids("▁hel")),
                Park(()),
                Park(ids("lo", "▁wor")),
                Park(ids("ld")),
            ]
        )
        _, _, lease = await opened(build, engine)
        result, _ = await feed(lease, audio(UNIT * 4))
        return result

    reports = run(scenario())
    assert [r.text for r in reports] == ["hel", "hello wor", "hello world"]
    assert {r.reason for r in reports} == {None}
    assert {r.generation for r in reports} == {0}
    assert [r.processed_samples for r in reports] == [UNIT, UNIT * 3, UNIT * 4]


# @spec SESS-IN-004
def test_feed_with_no_complete_unit_returns_at_once(build):
    async def scenario():
        engine = FakeEngine(default=Silent())
        _, _, lease = await opened(build, engine)
        return await asyncio.wait_for(feed(lease, audio(UNIT - 1)), 0.5)

    result, accepted = run(scenario())
    assert result == [] and accepted == [UNIT - 1]


# --------------------------------------------------- state table, ordering


async def lease_in_state(build, state):
    if state == "failed":
        engine = FakeEngine(outcomes=[Finish("error")])
        engine, factory, lease = await opened(build, engine)
        error = await raised(feed(lease, audio(UNIT)))
        failure(error, "abnormal_end")
        return engine, factory, lease
    engine, factory, lease = await opened(build)
    if state == "flushed":
        await lease.flush()
    elif state == "aborted":
        await lease.abort()
    elif state == "released":
        await lease.flush()
        await lease.release()
    return engine, factory, lease


ALLOWED = {
    "open": {"feed", "update_locale", "flush", "abort"},
    "flushed": {"finish", "release"},
    "failed": {"abort", "finish", "release"},
    "aborted": {"finish", "release"},
    "released": set(),
}
#: Calls that return without effect rather than raising (SESS-LEASE-002).
NO_EFFECT = {("released", "finish"), ("released", "release")}
STATE_CASES = [
    (state, call)
    for state in ALLOWED
    for call in CALLS
    if (state, call) not in NO_EFFECT
]


# @spec SESS-LEASE-001, SESS-LEASE-002
@pytest.mark.parametrize("state,call", STATE_CASES)
def test_call_allowed_exactly_in_its_states(build, state, call):
    async def scenario():
        _, _, lease = await lease_in_state(build, state)
        return await raised(CALLS[call](lease))

    error = run(scenario())
    if call in ALLOWED[state]:
        assert error is None, repr(error)
    else:
        expected = "abnormal_end" if state == "failed" else "state"
        failure(error, expected)


# @spec SESS-LEASE-001
@pytest.mark.parametrize("state", list(ALLOWED))
def test_teardown_is_allowed_in_every_state(build, state):
    async def scenario():
        _, _, lease = await lease_in_state(build, state)
        assert not inspect.iscoroutinefunction(lease.teardown)
        return lease.teardown()

    assert run(scenario()) is None


# @spec SESS-LEASE-002
@pytest.mark.parametrize("from_state", ["flushed", "aborted"])
def test_finish_and_release_in_released_return_without_effect(build, from_state):
    async def scenario():
        engine, factory, lease = await lease_in_state(build, from_state)
        await lease.release()
        events = list(engine.events)
        results = [
            await raised(lease.finish()),
            await raised(lease.release()),
            await raised(lease.finish()),
        ]
        return engine, factory, lease, events, results

    engine, factory, lease, events, results = run(scenario())
    assert results == [None, None, None]
    assert lease.state == "released"
    assert engine.events == events, "no engine effect"
    assert lease.caller_id not in factory.sessions


# @spec SESS-LEASE-002
def test_a_failed_lease_raises_its_failure_reason_for_disallowed_calls(build):
    async def scenario():
        engine, _, lease = await opened(build)
        engine.abort_idle()
        await asyncio.sleep(0.01)
        return [await raised(CALLS[name](lease)) for name in ("feed", "flush")]

    for error in run(scenario()):
        failure(error, "expired")


# @spec SESS-LEASE-003
@pytest.mark.parametrize("second", ["feed", "update_locale", "flush", "abort"])
def test_concurrent_call_raises_runtime_error_without_effect(build, second):
    async def scenario():
        engine = FakeEngine(outcomes=[Park(ids("▁good"), delay=0.15)])
        _, _, lease = await opened(build, engine)
        first = asyncio.ensure_future(feed(lease, audio(UNIT)))
        await wait_until(lambda: engine.inputs)
        error = await raised(CALLS[second](lease))
        result, _ = await first
        # Unchanged state: the first call completed normally and the lease
        # is still open.
        transcript = await lease.flush()
        return error, result, transcript

    error, result, transcript = run(scenario())
    assert isinstance(error, RuntimeError)
    assert not hasattr(error, "session_error")
    assert [r.text for r in result] == ["good"] and transcript.text == "good"


# @spec SESS-LEASE-003
def test_teardown_is_accepted_during_another_call(build):
    async def scenario():
        engine = FakeEngine(outcomes=[Silent()])
        _, _, lease = await opened(build, engine)
        first = asyncio.ensure_future(feed(lease, audio(UNIT)))
        await wait_until(lambda: engine.inputs)
        lease.teardown()  # must not raise
        outcome = await asyncio.wait_for(
            asyncio.gather(first, return_exceptions=True), 2
        )
        return outcome[0]

    outcome = run(scenario())
    assert isinstance(outcome, BaseException), "the cancelled stream fails the feed"


# @spec SESS-LEASE-004
@pytest.mark.parametrize("which", ["feed", "flush"])
def test_cancelled_call_breaks_the_lease(build, which):
    async def scenario():
        engine = FakeEngine(outcomes=[Silent()])
        _, _, lease = await opened(build, engine)
        if which == "feed":
            call = asyncio.ensure_future(feed(lease, audio(UNIT)))
        else:
            call = asyncio.ensure_future(lease.flush())
        await wait_until(lambda: engine.inputs)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        errors = {
            name: await raised(CALLS[name](lease))
            for name in ("feed", "update_locale", "flush")
        }
        cleanup = [await raised(lease.abort()), await raised(lease.finish())]
        cleanup.append(await raised(lease.release()))
        lease.teardown()
        return errors, cleanup

    errors, cleanup = run(scenario())
    for error in errors.values():
        failure(error, "cancelled")
    assert cleanup == [None, None, None]


async def trigger_input_capacity(build, monkeypatch, engine=None):
    from vllm_nemotron_asr_streaming.session import PackerCapacityError
    from vllm_nemotron_asr_streaming.session.packer import Packer

    def exhausted(self, samples):
        raise PackerCapacityError("sequence space exhausted")

    monkeypatch.setattr(Packer, "append", exhausted)
    engine, factory, lease = await opened(build, engine)
    return engine, factory, lease, await raised(feed(lease, audio(UNIT)))


def failures():
    """A unit failure of each lease reason: (engine, the reason)."""
    from vllm.exceptions import GenerationError, RetryableRequestError

    return {
        "rejected_input": FakeEngine(outcomes=[RequestError(validation_error())]),
        "rejected_input-generation": FakeEngine(
            outcomes=[RequestError(GenerationError())]
        ),
        "rejected_input-retryable": FakeEngine(
            outcomes=[RequestError(RetryableRequestError())]
        ),
        "rejected_input-frontend": FakeEngine(refuse_input_at=0),
        "abnormal_end": FakeEngine(outcomes=[Finish("error")]),
        "abnormal_end-turn": FakeEngine(outcomes=[TurnEnd("length")]),
        "engine_dead": FakeEngine(outcomes=[Die()]),
        "output_capacity": FakeEngine(outcomes=[Park((LONG,) * 17)]),
    }


FAILURE_KINDS = list(failures())


def reason_of_kind(kind: str) -> str:
    return kind.split("-")[0]


# @spec SESS-LEASE-005
@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_failure_fails_the_lease_with_its_reason(build, kind):
    async def scenario():
        _, _, lease = await opened(build, failures()[kind])
        observed = await raised(feed(lease, audio(UNIT)))
        again = await raised(CALLS["feed"](lease))
        flush = await raised(lease.flush())
        update = await raised(lease.update_locale(LOCALE))
        return lease, observed, again, flush, update

    lease, *errors = run(scenario())
    assert lease.state == "failed"
    for error in errors:
        failure(error, reason_of_kind(kind))


# @spec SESS-LEASE-005
def test_input_capacity_fails_the_lease(build, monkeypatch):
    async def scenario():
        _, _, lease, observed = await trigger_input_capacity(build, monkeypatch)
        return observed, await raised(CALLS["feed"](lease))

    for error in run(scenario()):
        failure(error, "input_capacity")


# @spec SESS-LEASE-005
def test_idle_failure_is_raised_by_the_next_call(build):
    async def scenario():
        engine, _, lease = await opened(build)
        engine.abort_idle()
        await asyncio.sleep(0.01)
        return [await raised(CALLS[name](lease)) for name in ("feed", "flush")]

    for error in run(scenario()):
        failure(error, "expired")


# @spec SESS-LEASE-006
def test_serialization_is_checked_before_the_closed_factory(build):
    async def scenario():
        engine = FakeEngine(outcomes=[Silent()])
        _, factory, lease = await opened(build, engine)
        first = asyncio.ensure_future(feed(lease, audio(UNIT)))
        await wait_until(lambda: engine.inputs)
        factory.teardown_all()
        # No await since the close: the first call is still running.
        error = await raised(lease.update_locale(LOCALE))
        await asyncio.gather(first, return_exceptions=True)
        return error

    error = run(scenario())
    assert isinstance(error, RuntimeError) and not hasattr(error, "session_error")


# @spec SESS-LEASE-006
def test_closed_factory_is_checked_before_state(build):
    async def scenario():
        _, factory, lease = await opened(build)  # state open: release not allowed
        factory.teardown_all()
        return await raised(lease.release())

    failure(run(scenario()), "cancelled")


# @spec SESS-LEASE-007
@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_cleanup_calls_do_not_raise_the_failure_raised_to_a_caller(build, kind):
    async def scenario():
        _, factory, lease = await opened(build, failures()[kind])
        reported = await raised(feed(lease, audio(UNIT)))
        results = [
            await raised(lease.abort()),
            await raised(lease.finish()),
            await raised(lease.release()),
        ]
        lease.teardown()
        return reported, results, await drained(factory)

    reported, results, faults = run(scenario())
    failure(reported, reason_of_kind(kind))
    assert results == [None, None, None]
    assert faults == [], "a failure raised to a caller is no cleanup fault"


# @spec SESS-LEASE-007
@pytest.mark.parametrize("kind", ["abnormal_end", "engine_dead", "rejected_input"])
def test_finish_and_release_alone_do_not_raise_a_reported_failure(build, kind):
    async def scenario():
        _, _, lease = await opened(build, failures()[kind])
        reported = await raised(feed(lease, audio(UNIT)))
        return reported, await raised(lease.finish()), await raised(lease.release())

    reported, finish, release = run(scenario())
    failure(reported, kind)
    assert finish is None and release is None


# @spec SESS-LEASE-008
@pytest.mark.parametrize(
    "kind,reason",
    [
        ("output_capacity", "output_capacity"),
        ("abnormal_end-turn", "abnormal_end"),
    ],
)
def test_a_failure_while_the_task_runs_requests_its_cancellation_once(
    build, kind, reason
):
    """The stream is still held when the lease fails (an over-long transcript,
    a turn end other than a park): the session cancels its task, whose handler
    sends the abort, and the lease keeps the failure's reason."""

    async def scenario():
        engine, factory, lease = await opened(build, failures()[kind])
        reported = await raised(feed(lease, audio(UNIT)))
        await asyncio.wait_for(lease.finish(), 1)
        again = await raised(CALLS["feed"](lease))
        return engine, factory, lease, reported, again

    engine, factory, lease, reported, again = run(scenario())
    failure(reported, reason)
    failure(again, reason)
    assert engine.aborted == [lease.caller_id], "one cancellation, one abort"
    assert engine.held == set()
    assert engine.interrupted_aborts == []


# @spec SESS-LEASE-008, SESS-LEASE-004
def test_a_cancelled_feed_requests_the_tasks_cancellation(build):
    async def scenario():
        engine, factory, lease, gate = await broken_by_cancelled_feed(build)
        await wait_until(gate.entered.is_set)
        sent = list(engine.aborted)
        running = not lease.task.done()
        gate.release()
        await asyncio.wait_for(lease.finish(), 1)
        return engine, lease, sent, running, await raised(CALLS["feed"](lease))

    engine, lease, sent, running, again = run(scenario())
    assert sent == [lease.caller_id], "the cancellation landed in generate()"
    assert running, "the task was still ending in its handler"
    failure(again, "cancelled")
    assert engine.held == set()


# @spec SESS-LEASE-008
def test_input_capacity_requests_the_tasks_cancellation(build, monkeypatch):
    async def scenario():
        engine, factory, lease, error = await trigger_input_capacity(build, monkeypatch)
        await asyncio.wait_for(lease.finish(), 1)
        return engine, lease, error

    engine, lease, error = run(scenario())
    failure(error, "input_capacity")
    assert engine.aborted == [lease.caller_id]
    assert engine.held == set()


# @spec SESS-LEASE-008
def test_no_cancellation_is_requested_for_a_task_that_already_ended(build):
    async def scenario():
        engine, factory, lease = await opened(build, failures()["abnormal_end"])
        reported = await raised(feed(lease, audio(UNIT)))
        await lease.abort()
        return engine, reported

    engine, reported = run(scenario())
    failure(reported, "abnormal_end")
    assert engine.aborted == [], "the terminal output ended the stream"


# @spec SESS-LEASE-009, SESS-ABORT-001
@pytest.mark.parametrize("failed_by", ["cancelled-feed", "output_capacity"])
def test_abort_after_a_requested_cancellation_does_not_cancel_again(build, failed_by):
    """A second cancellation would interrupt the abort the task's handler is
    sending, which leaves retirement unestablished; ``abort`` only awaits."""

    async def scenario():
        if failed_by == "cancelled-feed":
            engine, factory, lease, gate = await broken_by_cancelled_feed(build)
        else:
            engine, factory = build(failures()["output_capacity"])
            gate = engine.hold_abort()
            lease = await factory.open(locale=LOCALE)
            failure(await raised(feed(lease, audio(UNIT))), "output_capacity")
        await wait_until(gate.entered.is_set)
        aborting = asyncio.ensure_future(lease.abort())
        await asyncio.sleep(0.05)
        waited = not aborting.done()
        running = not lease.task.done()
        gate.release()
        result = await asyncio.wait_for(aborting, 1)
        faults = await drained(factory)
        sent = list(engine.aborted)
        after = await factory.open(locale=LOCALE)
        return engine, lease, waited, running, result, faults, after, sent

    engine, lease, waited, running, result, faults, after, sent = run(scenario())
    assert waited and running and result is None
    assert lease.state == "aborted"
    assert engine.interrupted_aborts == []
    assert sent == [lease.caller_id]
    assert faults == [] and after is not None


# @spec SESS-LEASE-010, SESS-ABORT-002
@pytest.mark.parametrize("call", ["abort", "finish", "release"])
def test_cancelling_a_wait_on_the_task_does_not_cancel_the_task(build, call):
    async def scenario():
        engine, factory, lease = await opened(build)
        gate = engine.hold_abort(lease.caller_id)
        if call == "abort":
            waiting = asyncio.ensure_future(lease.abort())
        else:
            first = asyncio.ensure_future(lease.abort())
            await wait_until(gate.entered.is_set)
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            waiting = asyncio.ensure_future(getattr(lease, call)())
        await wait_until(gate.entered.is_set)
        await asyncio.sleep(0.02)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await asyncio.sleep(0.02)
        running = not lease.task.done()
        gate.release()
        await asyncio.wait_for(
            lease.finish() if call != "release" else _ended(lease), 1
        )
        faults = await drained(factory)
        return engine, running, faults, await raised(factory.open(locale=LOCALE))

    engine, running, faults, reopened = run(scenario())
    assert running, "the generate() task was not cancelled again"
    assert engine.interrupted_aborts == []
    assert faults == [] and reopened is None


async def _ended(lease) -> None:
    await wait_until(lambda: lease.task.done())


# ----------------------------------------------------------------- locale


# @spec SESS-LOC-001
def test_update_locale_refuses_an_unknown_locale_and_keeps_the_old(build):
    async def scenario():
        engine, _, lease = await opened(build, locale="en-GB")
        error = await raised(lease.update_locale("xx-XX"))
        await feed(lease, audio(UNIT))
        return engine, error

    engine, error = run(scenario())
    assert (error.session_error, error.reason) == ("refused", "locale")
    assert unit_of(engine.inputs[0]).prompt_index == LOCALES["en-GB"]


# @spec SESS-LOC-002
def test_new_locale_applies_to_buffered_samples_later_units_and_the_tail(build):
    async def scenario():
        engine, _, lease = await opened(build, locale="en-US")
        await feed(lease, audio(700))
        await lease.update_locale("es-ES")
        await feed(lease, audio(580, 700))  # completes the buffered unit
        await lease.update_locale("de-DE")
        await feed(lease, audio(UNIT + 40, 1280))
        await lease.update_locale("en-GB")
        await lease.flush()
        return engine

    engine = run(scenario())
    rows = [unit_of(i).prompt_index for i in engine.inputs]
    assert rows == [
        LOCALES["es-ES"],
        LOCALES["de-DE"],
        LOCALES["en-GB"],
    ], "buffered unit and tail use the locale in force when packed"
    assert unit_of(engine.inputs[-1]).final_tail == 1


# @spec SESS-LOC-003
def test_update_locale_returns_none(build):
    async def scenario():
        _, _, lease = await opened(build)
        return await lease.update_locale("de-DE")

    assert run(scenario()) is None


# ------------------------------------------------------ flush and the rest


# @spec SESS-FLUSH-001
def test_flush_sends_the_final_tail_then_closes_the_input(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT + 100))
        transcript = await lease.flush()
        return engine, transcript

    engine, _ = run(scenario())
    units = [unit_of(i) for i in engine.inputs]
    assert [u.final_tail for u in units] == [0, 1]
    assert units[1].valid_samples == 100
    tail_end = next(
        i for i, e in enumerate(engine.events) if e[0] == "turn_end" and e[2] == 1
    )
    close = [e[0] for e in engine.events].index("close")
    assert tail_end < close, "the tail's outcome is awaited before closing"
    assert engine.only().input_exhausted
    assert engine.held == set() and engine.aborted == []


# @spec SESS-FLUSH-001
def test_flush_with_no_remainder_still_sends_an_empty_final_tail(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await feed(lease, audio(UNIT))
        await lease.flush()
        return engine

    engine = run(scenario())
    tail = unit_of(engine.inputs[-1])
    assert tail.final_tail == 1 and tail.valid_samples == 0


# @spec SESS-FLUSH-002
def test_flush_returns_the_final_transcript_and_flushes_the_lease(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[Park(ids("▁good")), Park(ids("▁day"))],
        )
        _, _, lease = await opened(build, engine)
        await feed(lease, audio(UNIT * 2))
        transcript = await lease.flush()
        after = await raised(CALLS["feed"](lease))
        return lease, transcript, after, await lease.finish(), await lease.release()

    lease, transcript, after, finish, release = run(scenario())
    assert transcript.text == "good day" and transcript.reason == "terminal"
    assert transcript.processed_samples == UNIT * 2
    failure(after, "state")
    assert finish is None and release is None
    assert lease.state == "released"


def flush_failures():
    from vllm.exceptions import GenerationError, RetryableRequestError

    return {
        "close-error": (dict(close_outcome=Finish("error")), "abnormal_end"),
        "close-abort": (dict(close_outcome=Finish("abort")), "abnormal_end"),
        "close-length": (dict(close_outcome=Finish("length")), "abnormal_end"),
        "close-dead": (dict(close_outcome=Die()), "engine_dead"),
        "close-exception": (
            dict(close_outcome=Fail(RuntimeError("x"))),
            "abnormal_end",
        ),
        "close-silent-then-idle-abort": (
            dict(close_outcome=Silent()),
            "abnormal_end",
        ),
        "tail-refused": (
            dict(outcomes=[RequestError(validation_error())]),
            "rejected_input",
        ),
        "tail-generation-error": (
            dict(outcomes=[RequestError(GenerationError())]),
            "rejected_input",
        ),
        "tail-retryable": (
            dict(outcomes=[RequestError(RetryableRequestError())]),
            "rejected_input",
        ),
        "tail-refused-by-frontend": (dict(refuse_input_at=0), "rejected_input"),
        "tail-abort-finish": (dict(outcomes=[Finish("abort")]), "abnormal_end"),
        "tail-error-finish": (dict(outcomes=[Finish("error")]), "abnormal_end"),
        "tail-length-finish": (dict(outcomes=[Finish("length")]), "abnormal_end"),
        "tail-length-turn": (dict(outcomes=[TurnEnd("length")]), "abnormal_end"),
        "tail-dead": (dict(outcomes=[Die()]), "engine_dead"),
    }


# @spec SESS-FLUSH-003
@pytest.mark.parametrize("kind", list(flush_failures()))
def test_flush_fails_unless_the_close_is_a_normal_stop(build, kind):
    async def scenario():
        kw, reason = flush_failures()[kind]
        engine, _, lease = await opened(build, FakeEngine(**kw))
        flushing = asyncio.ensure_future(raised(lease.flush()))
        if kind == "close-silent-then-idle-abort":
            await wait_until(lambda: engine.only().input_exhausted)
            engine.abort_idle()
        flush = await asyncio.wait_for(flushing, 2)
        later = await raised(CALLS["feed"](lease))
        return reason, flush, later

    reason, flush, later = run(scenario())
    failure(flush, reason)
    failure(later, reason)


# @spec SESS-FIN-001
def test_finish_awaits_the_task_and_returns_none(build):
    async def scenario():
        engine, factory, lease, gate = await broken_by_cancelled_feed(build)
        task = asyncio.ensure_future(lease.finish())
        await asyncio.sleep(0.03)
        waiting = not task.done()
        gate.release()
        return waiting, await asyncio.wait_for(task, 1), lease.task.done()

    waiting, result, ended = run(scenario())
    assert waiting is True and result is None and ended


# @spec SESS-FIN-001
@pytest.mark.parametrize(
    "close", [Fail(RuntimeError("task failed")), Die()], ids=["exception", "dead"]
)
def test_finish_does_not_reraise_the_tasks_exception(build, close):
    async def scenario():
        engine = FakeEngine(close_outcome=close)
        _, _, lease = await opened(build, engine)
        flush = await raised(lease.flush())
        return flush, await raised(lease.finish())

    flush, finish = run(scenario())
    assert getattr(flush, "session_error", None) == "failed"
    assert finish is None


# @spec SESS-ABORT-001
def test_abort_cancels_the_task_awaits_it_and_aborts_the_lease(build):
    async def scenario():
        engine, factory, lease = await opened(build)
        result = await asyncio.wait_for(lease.abort(), 1)
        ended = lease.task.done()
        after = await raised(CALLS["feed"](lease))
        release = await raised(lease.release())
        return engine, factory, lease, result, ended, after, release

    engine, factory, lease, result, ended, after, release = run(scenario())
    assert result is None and ended
    assert engine.aborted == [lease.caller_id]
    assert engine.held == set()
    failure(after, "state")
    assert release is None
    assert lease.caller_id not in factory.sessions


# @spec SESS-ABORT-001, SESS-REL-002
def test_abort_returns_none_and_release_raises_an_unreported_engine_death(build):
    async def scenario():
        engine, factory, lease = await opened(build)
        engine.kill()
        await asyncio.sleep(0.01)
        aborted = await raised(lease.abort())
        state = lease.state
        released = await raised(lease.release())
        return factory, lease, aborted, state, released, await drained(factory)

    factory, lease, aborted, state, released, faults = run(scenario())
    assert aborted is None
    failure(released, "engine_dead")
    assert lease.state == "released"
    assert lease.caller_id not in factory.sessions
    assert faults == [], "raised to a caller, so no cleanup fault"


# @spec SESS-ABORT-002
def test_cancelled_abort_still_aborts_the_lease_and_allows_release(build):
    async def scenario():
        engine, factory, lease = await opened(build)
        gate = engine.hold_abort(lease.caller_id)
        call = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        call.cancel()
        try:
            await call
        except asyncio.CancelledError as error:
            cancelled = error
        else:
            cancelled = None
        state = lease.state
        release = asyncio.ensure_future(raised(lease.release()))
        await asyncio.sleep(0.03)
        waited = not release.done()
        owned = lease.caller_id in factory.sessions
        gate.release()
        released = await asyncio.wait_for(release, 1)
        return engine, factory, lease, cancelled, state, waited, owned, released

    engine, factory, lease, cancelled, state, waited, owned, released = run(scenario())
    assert isinstance(cancelled, asyncio.CancelledError)
    assert state == "aborted"
    assert waited and owned, "release awaits the task; the factory owns it"
    assert released is None and lease.state == "released"
    assert lease.caller_id not in factory.sessions
    assert engine.aborted == [lease.caller_id]
    assert engine.interrupted_aborts == []


# @spec SESS-ABORT-002, SESS-FIN-001
def test_finish_after_a_cancelled_abort_awaits_the_task(build):
    async def scenario():
        engine, _, lease = await opened(build)
        gate = engine.hold_abort(lease.caller_id)
        call = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        finish = asyncio.ensure_future(lease.finish())
        await asyncio.sleep(0.05)
        waited = not finish.done()
        gate.release()
        await asyncio.wait_for(finish, 1)
        return waited, lease

    waited, lease = run(scenario())
    assert waited
    assert lease.task.done()
    assert lease.state == "aborted"


# @spec SESS-REL-001
def test_release_after_the_task_ended_returns_without_suspending(build):
    async def scenario():
        engine, factory, lease = await opened(build)
        await lease.flush()
        await asyncio.sleep(0.01)
        assert lease.task.done()
        coro = lease.release()
        with pytest.raises(StopIteration):
            coro.send(None)
        return engine, factory, lease, await raised(CALLS["feed"](lease))

    engine, factory, lease, after = run(scenario())
    assert lease.state == "released"
    assert lease.caller_id not in factory.sessions
    failure(after, "state")


# @spec SESS-REL-001
def test_release_awaits_the_end_of_the_task_then_removes_the_record(build):
    async def scenario():
        engine, factory, lease, gate = await broken_by_cancelled_feed(build)
        release = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.03)
        waiting = not release.done()
        kept = lease.caller_id in factory.sessions
        gate.release()
        result = await asyncio.wait_for(release, 1)
        return factory, lease, waiting, kept, result

    factory, lease, waiting, kept, result = run(scenario())
    assert waiting and kept
    assert result is None and lease.state == "released"
    assert lease.caller_id not in factory.sessions


# @spec SESS-REL-002
@pytest.mark.parametrize("first", ["release", "finish"])
def test_release_raises_an_idle_engine_death_no_caller_received(build, first):
    async def scenario():
        engine, factory, lease = await opened(build)
        engine.kill()
        await asyncio.sleep(0.01)
        early = await raised(lease.finish()) if first == "finish" else None
        released = await raised(lease.release())
        state = lease.state
        again = await raised(lease.release())
        return factory, lease, early, released, state, again, await drained(factory)

    factory, lease, early, released, state, again, faults = run(scenario())
    assert early is None
    failure(released, "engine_dead")
    assert state == "released" and again is None
    assert lease.caller_id not in factory.sessions
    assert faults == []


# @spec SESS-REL-002, SESS-LEASE-007
def test_release_does_not_raise_an_engine_death_already_raised(build):
    async def scenario():
        engine, factory, lease = await opened(build, FakeEngine(outcomes=[Die()]))
        reported = await raised(feed(lease, audio(UNIT)))
        return factory, reported, await raised(lease.release()), await drained(factory)

    factory, reported, release, faults = run(scenario())
    failure(reported, "engine_dead")
    assert release is None and faults == []
    assert factory.sessions == {}


# @spec SESS-REL-002
def test_release_after_a_normal_close_raises_nothing_even_if_the_engine_dies(build):
    async def scenario():
        engine, factory, lease = await opened(build)
        await lease.flush()
        engine.kill()
        return factory, await raised(lease.release())

    factory, error = run(scenario())
    assert error is None and factory.sessions == {}


# @spec SESS-REL-003
def test_cancelled_release_leaves_the_session_with_the_factory(build):
    async def scenario():
        engine, factory, lease, gate = await broken_by_cancelled_feed(build)
        release = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.02)
        release.cancel()
        with pytest.raises(asyncio.CancelledError):
            await release
        owned = lease.caller_id in factory.sessions
        gate.release()
        faults = await drained(factory)
        return engine, factory, lease, owned, faults

    engine, factory, lease, owned, faults = run(scenario())
    assert owned, "the factory's cleanup owns the session until its task ends"
    assert lease.caller_id not in factory.sessions
    assert faults == [] and engine.interrupted_aborts == []


# @spec SESS-TEAR-001
def test_teardown_cancels_the_task_without_awaiting_or_engine_calls(build):
    async def scenario():
        engine, _, lease = await opened(build)
        assert not inspect.iscoroutinefunction(lease.teardown)
        events_before = list(engine.events)
        result = lease.teardown()
        # No engine call happened synchronously.
        assert engine.events == events_before
        await wait_until(lambda: lease.task.done())
        return engine, lease, result

    engine, lease, result = run(scenario())
    assert result is None
    assert engine.aborted == [lease.caller_id], "generate()'s handler sent it"
    assert engine.unexpected == []
    assert engine.held == set()


IDLE_ABORTS = ["pause", "shutdown", "operator"]


def end_idle(engine, how: str) -> None:
    if how == "pause":
        engine.pause_generation(mode="abort")
    elif how == "shutdown":
        engine.shutdown()
    else:
        engine.operator_abort()


# @spec SESS-EXP-001
@pytest.mark.parametrize("how", IDLE_ABORTS)
@pytest.mark.parametrize("fed", [False, True], ids=["never-fed", "parked"])
def test_an_engine_abort_of_an_idle_stream_expires_the_lease(build, how, fed):
    async def scenario():
        engine, factory, lease = await opened(build)
        if fed:
            await feed(lease, audio(UNIT))
        end_idle(engine, how)
        await asyncio.sleep(0.01)
        expired = await raised(CALLS["feed"](lease))
        return (
            engine,
            factory,
            expired,
            await raised(lease.finish()),
            await drained(factory),
        )

    engine, factory, expired, finish, faults = run(scenario())
    failure(expired, "expired")
    assert finish is None and faults == []
    assert engine.aborted == [], "the session sent no abort of its own"


def idle_ends():
    from vllm.v1.engine.exceptions import EngineDeadError

    return {
        "engine-dead": ("kill", "engine_dead"),
        "engine-dead-one-stream": (EngineDeadError(), "engine_dead"),
        "error-finish": (Finish("error"), "abnormal_end"),
        "length-finish": (Finish("length"), "abnormal_end"),
        "stop-finish": (Finish("stop"), "abnormal_end"),
        "propagated-exception": (Fail(RuntimeError("x")), "abnormal_end"),
        "request-error": (RequestError(validation_error()), "abnormal_end"),
    }


# @spec SESS-EXP-001
@pytest.mark.parametrize("kind", list(idle_ends()))
def test_other_idle_ends_are_not_expired(build, kind):
    async def scenario():
        ending, reason = idle_ends()[kind]
        engine, _, lease = await opened(build)
        if ending == "kill":
            engine.kill()
        else:
            engine.end_stream(ending)
        await asyncio.sleep(0.01)
        return reason, await raised(CALLS["feed"](lease))

    reason, error = run(scenario())
    failure(error, reason)


# @spec SESS-EXP-001
def test_an_end_after_the_session_requested_cancellation_is_not_expired(build):
    async def scenario():
        engine, _, lease = await opened(build)
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        engine.abort_idle()  # dropped: the output processor no longer has it
        gate.release()
        await aborting
        return lease, await raised(CALLS["feed"](lease))

    lease, error = run(scenario())
    assert lease.state == "aborted"
    failure(error, "state")


# @spec SESS-EXP-001
def test_end_after_the_input_closed_is_not_an_idle_failure(build):
    async def scenario():
        engine, _, lease = await opened(build)
        await lease.flush()
        await asyncio.sleep(0.01)
        return await raised(lease.finish()), await raised(lease.release())

    assert run(scenario()) == (None, None)


# --------------------------------------------------------------- errors


# @spec SESS-ERR-001
def test_session_refused_carries_attribute_and_each_reason(build):
    from vllm.exceptions import QueueOverflowError

    from vllm_nemotron_asr_streaming.session import SessionRefused

    async def scenario():
        got = {}
        for reason in ("engine_paused", "active_limit"):
            _, factory = build(FakeEngine(admission=reason))
            got[reason] = await raised(factory.open(locale=LOCALE))
        _, factory = build(FakeEngine(admission=QueueOverflowError()))
        got["capacity"] = await raised(factory.open(locale=LOCALE))
        _, factory = build()
        got["locale"] = await raised(factory.open(locale="xx-XX"))
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        engine.fail_abort(RuntimeError("abort send failed"), lease.caller_id)
        await lease.abort()
        await drained(factory)
        got["retirement_failed"] = await raised(factory.open(locale=LOCALE))
        return got

    got = run(scenario())
    assert set(got) == {
        "engine_paused",
        "active_limit",
        "capacity",
        "locale",
        "retirement_failed",
    }
    for reason, error in got.items():
        assert isinstance(error, SessionRefused), (reason, error)
        assert getattr(error, "session_error", None) == "refused"
        assert getattr(error, "reason", None) == reason


# @spec SESS-ERR-002
def test_session_failed_carries_attribute_and_each_reason(build, monkeypatch):
    from vllm_nemotron_asr_streaming.session import SessionFailed

    async def scenario():
        got = {}
        for kind in (
            "rejected_input",
            "abnormal_end",
            "engine_dead",
            "output_capacity",
        ):
            _, _, lease = await opened(build, failures()[kind])
            got[kind] = await raised(feed(lease, audio(UNIT)))
        engine, _, lease = await opened(build)
        engine.abort_idle()
        await asyncio.sleep(0.01)
        got["expired"] = await raised(CALLS["feed"](lease))
        _, _, lease = await opened(build)
        await lease.abort()
        got["state"] = await raised(CALLS["feed"](lease))
        engine, factory, lease = await opened(build)
        factory.teardown_all()
        got["cancelled"] = await raised(CALLS["feed"](lease))
        return got

    got = run(scenario())

    async def capacity():
        *_, error = await trigger_input_capacity(build, monkeypatch)
        return error

    got["input_capacity"] = run(capacity())
    assert set(got) == {
        "rejected_input",
        "abnormal_end",
        "expired",
        "engine_dead",
        "cancelled",
        "output_capacity",
        "input_capacity",
        "state",
    }
    for reason, error in got.items():
        assert isinstance(error, SessionFailed), (reason, error)
        assert getattr(error, "session_error", None) == "failed"
        assert getattr(error, "reason", None) == reason


# @spec SESS-ERR-003
def test_caller_bug_exceptions_carry_neither_attribute(build):
    async def scenario():
        engine = FakeEngine(outcomes=[Park((), "x", delay=0.1)])
        _, _, lease = await opened(build, engine)
        bad = await raised(
            lease.feed(np.zeros(3, np.int16), on_accepted=lambda n: None)
        )
        running = asyncio.ensure_future(feed(lease, audio(UNIT)))
        await wait_until(lambda: engine.inputs)
        concurrent = await raised(CALLS["flush"](lease))
        await running
        return bad, concurrent

    bad, concurrent = run(scenario())
    assert isinstance(bad, ValueError) and isinstance(concurrent, RuntimeError)
    for error in (bad, concurrent):
        assert not hasattr(error, "session_error")
        assert not hasattr(error, "reason")


# ------------------------------------------------------------ transcript


# @spec SESS-TXT-001
def test_text_is_the_decoding_of_the_labels_and_core_text_is_ignored(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[
                Park(ids("▁hel"), "core text", split=True),
                [Text(ids("lo"), "ignored"), Park(ids("▁wor"), "too")],
                Park(ids("ld"), "x"),
            ]
        )
        _, _, lease = await opened(build, engine)
        result, _ = await feed(lease, audio(UNIT * 3))
        return result, await lease.flush()

    result, final = run(scenario())
    assert result[-1].text == "hello world" and final.text == "hello world"
    assert result[0].text == "hel"


# @spec SESS-TXT-003
def test_the_park_adds_no_text_and_each_turn_end_ends_its_unit(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[
                Park(ids("▁good")),
                Park(()),
                Park(ids("▁day"), park_token=False),
            ]
        )
        _, _, lease = await opened(build, engine)
        result, _ = await feed(lease, audio(UNIT * 3))
        return engine, result

    engine, result = run(scenario())
    assert [r.text for r in result] == ["good", "good day"], (
        "a park-only unit adds nothing"
    )
    assert len(engine.inputs) == 3, "each turn end ended its unit"


# @spec SESS-TXT-003
def test_unit_text_split_across_outputs_completes_at_the_turn_end(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[
                Park(ids("▁good"), split=True),
                Park(ids("▁day"), split=True),
            ],
            default=Park(),
        )
        _, _, lease = await opened(build, engine)
        result, _ = await feed(lease, audio(UNIT * 2))
        return result

    assert run(scenario())[-1].text == "good day"


# @spec SESS-TXT-004
def test_segment_text_over_one_mebibyte_of_utf8_fails_the_lease(build):
    async def scenario():
        # 16 long pieces decode to 1 MiB − 1 bytes (the first drops its
        # space); "é" adds two bytes.
        engine = FakeEngine(outcomes=[Park((LONG,) * 16 + ids("é"))])
        _, _, lease = await opened(build, engine)
        error = await raised(feed(lease, audio(UNIT)))
        return error, await raised(CALLS["feed"](lease))

    first, second = run(scenario())
    failure(first, "output_capacity")
    failure(second, "output_capacity")


# @spec SESS-TXT-004
def test_segment_text_of_exactly_one_mebibyte_is_accepted(build):
    async def scenario():
        engine = FakeEngine(outcomes=[Park((LONG,) * 16 + ids("."))])
        _, _, lease = await opened(build, engine)
        result, _ = await feed(lease, audio(UNIT))
        return result

    (report,) = run(scenario())
    assert len(report.text.encode()) == 1 << 20


# @spec SESS-TXT-004
def test_text_limit_counts_the_whole_open_segment(build):
    async def scenario():
        half = (LONG,) * 8
        engine = FakeEngine(outcomes=[Park(half), Park(half), Park(ids("é"))])
        _, _, lease = await opened(build, engine)
        return await raised(feed(lease, audio(UNIT * 3)))

    failure(run(scenario()), "output_capacity")


# -------------------------------------------------------------- endpointing


# @spec SESS-EP-002, SESS-ENG-013
def test_a_session_with_endpointing_disabled_and_no_words_sets_no_extra_args(build):
    async def scenario():
        engine, factory = build(default_stop_history_ms="disabled")
        lease = await factory.open(locale=LOCALE)
        await feed(lease, audio(UNIT + 5))
        await lease.flush()
        return engine

    engine = run(scenario())
    (call,) = engine.generate_calls
    assert call.sampling_params.extra_args is None
    assert call.sampling_params.detokenize is False
    assert not [k for k in call.kwargs if "endpoint" in k.lower()]
    for streaming_input in engine.inputs:
        assert not contains_key(streaming_input.prompt, "endpoint")
        params = getattr(streaming_input, "sampling_params", None)
        assert params is None or not getattr(params, "extra_args", None)


# @spec SESS-EP-002
def test_the_server_default_binds_an_800_ms_policy_on_the_stream_only(build):
    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        await feed(lease, audio(UNIT + 5))
        await lease.flush()
        return engine

    engine = run(scenario())
    (call,) = engine.generate_calls
    assert call.sampling_params.extra_args == {
        "endpoint_policy": {
            "mode": "greedy_blank",
            "threshold_frames": 10,
            "residue_frames": 2,
        }
    }
    for streaming_input in engine.inputs:
        assert not contains_key(streaming_input.prompt, "endpoint")
        assert getattr(streaming_input, "sampling_params", None) is None
