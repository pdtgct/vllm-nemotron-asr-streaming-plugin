# SPDX-License-Identifier: Apache-2.0
"""Regressions from the code gate: terminal output before the close, and
ownership of the generate task until it ends.

The tests run the factory against ``support.fake_engine``, the repository's
double of the target core's persistent-state stream.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from support.fake_engine import (
    FakeEngine,
    Finish,
    Park,
    PluginTasks,
    Silent,
    run,
    wait_until,
)

pytestmark = pytest.mark.engine


# @spec SESS-FLUSH-002, SESS-FLUSH-003
def test_terminal_stop_before_the_input_closed_is_an_abnormal_end(build):
    async def scenario():
        engine = FakeEngine(outcomes=[[Park((), "x"), Finish("stop")]])
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        # A unit's report then the stream's end, while the input is open.
        try:
            await lease.feed(np.zeros(UNIT, np.float32), on_accepted=lambda n: None)
            await asyncio.sleep(0.02)
            await lease.flush()
        except Exception as error:  # noqa: BLE001
            return error
        return None

    error = run(scenario())
    assert error is not None and error.reason == "abnormal_end"


# @spec SESS-FLUSH-002
def test_ordinary_close_still_flushes(build):
    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        return engine, await lease.flush()

    engine, transcript = run(scenario())
    assert transcript.text == "" and transcript.reason == "terminal"
    assert engine.held == set()


# @spec SESS-OWN-002, SESS-OWN-004, SESS-OWN-005
def test_cleanup_keeps_the_generate_task_owned_until_it_ends(build):
    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        gate = engine.hold_abort()
        task = asyncio.ensure_future(factory.open(locale="en-US"))
        await wait_until(lambda: engine.generate_calls)
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await wait_until(gate.entered.is_set)
        await factory.drain(time.monotonic() + 0.1)
        owned = list(factory.sessions)
        gen_task = next(iter(factory.sessions.values())).task
        returned = factory.teardown_all()
        still_pending = gen_task in returned and not gen_task.done()
        await asyncio.gather(*returned, return_exceptions=True)
        return owned, still_pending

    owned, still_pending = run(scenario())
    assert len(owned) == 1, "record kept while the generate task is suspended"
    assert still_pending


# @spec SESS-OWN-002, SESS-OWN-005, SESS-ABORT-002
def test_teardown_all_returns_the_task_of_an_aborted_ending_session(build):
    """``abort`` was cancelled while the task's handler sends the abort; the
    factory still owns the task, and ``teardown_all`` returns it."""

    async def scenario():
        tasks = PluginTasks()
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        aborting.cancel()
        await asyncio.gather(aborting, return_exceptions=True)
        owned = lease.caller_id in factory.sessions
        returned = factory.teardown_all()
        await asyncio.gather(*returned, return_exceptions=True)
        return tasks, lease, owned, returned

    tasks, lease, owned, returned = run(scenario())
    assert owned
    assert lease.task in returned
    assert all(t.done() for t in returned)


# ------------------------------------------------ the code gate, round 1
#
# The order of events at a task's end matters: the factory decides a
# session's retirement in the generate task's own last step, before any
# other coroutine or done-callback runs. ``EndHookEngine`` calls
# ``on_end(loop)`` in that last step, after the engine's own handlers have
# finished and before the task's done-callbacks are scheduled, so work it
# queues runs ahead of them.

UNIT = 1280


def audio(n: int) -> np.ndarray:
    return np.full(n, 0.01, dtype=np.float32)


async def raised(awaitable):
    try:
        await awaitable
    except BaseException as error:  # noqa: BLE001
        return error
    return None


def reason_of(error) -> tuple:
    return (getattr(error, "session_error", None), getattr(error, "reason", None))


class EndHookEngine(FakeEngine):
    """``FakeEngine`` whose ``generate()`` runs ``on_end`` as its last act, and
    optionally ends a cancellation with ``end_cancel_with`` instead."""

    def __init__(self, *args, on_end=None, end_cancel_with=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.on_end = on_end
        self.end_cancel_with = end_cancel_with

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        try:
            async for output in super().generate(
                prompt, sampling_params, request_id, **kwargs
            ):
                yield output
        except asyncio.CancelledError:
            if self.end_cancel_with is not None:
                raise self.end_cancel_with from None
            raise
        finally:
            hook, self.on_end = self.on_end, None
            if hook is not None:
                hook(asyncio.get_running_loop())


class RaisingEngine(FakeEngine):
    """``generate()`` raises ``error`` as soon as its task first runs."""

    def __init__(self, error, on_end, **kwargs):
        super().__init__(**kwargs)
        self.error = error
        self.on_end = on_end

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        try:
            raise self.error
            yield  # pragma: no cover
        finally:
            self.on_end(asyncio.get_running_loop())


# @spec SESS-OWN-012, SESS-OPEN-001
def test_an_open_scheduled_before_the_done_callback_meets_the_latch(build):
    """The task ends with a failed abort send; an ``open`` whose first step is
    already queued when the task ends runs before the task's done-callbacks.
    It is refused without an engine call."""
    error = RuntimeError("abort send failed")
    scheduled = []

    async def scenario():
        engine = EndHookEngine()
        _, factory = build(engine)
        engine.on_end = lambda loop: scheduled.append(
            asyncio.ensure_future(factory.open(locale="en-US"))
        )
        lease = await factory.open(locale="en-US")
        engine.fail_abort(error, lease.caller_id)
        await lease.abort()
        refusal = await raised(scheduled[0])
        faults = await factory.drain(time.monotonic() + 1)
        return engine, refusal, faults

    engine, refusal, faults = run(scenario())
    assert reason_of(refusal) == ("refused", "retirement_failed")
    assert len(engine.generate_calls) == 1, "the refused open called the engine"
    assert faults == [error]


# @spec SESS-OWN-009
def test_a_feed_cancelled_before_it_reports_the_end_leaves_the_exception_a_fault(
    build,
):
    """``teardown`` during a ``feed``; the task ends with a ``GenerationError``
    (which establishes retirement) and ``feed`` is cancelled before it resumes,
    so no caller receives the exception: ``drain`` returns it once."""
    from vllm.exceptions import GenerationError

    ended = GenerationError()

    async def scenario():
        engine = EndHookEngine(outcomes=[Silent()], end_cancel_with=ended)
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        feeding = asyncio.ensure_future(
            lease.feed(audio(UNIT), on_accepted=lambda n: None)
        )
        engine.on_end = lambda loop: loop.call_soon(feeding.cancel)
        await wait_until(lambda: engine.inputs)
        lease.teardown()
        result = await raised(feeding)
        await lease.release()
        first = await factory.drain(time.monotonic() + 1)
        second = await factory.drain(time.monotonic() + 1)
        return result, first, second

    result, first, second = run(scenario())
    assert isinstance(result, asyncio.CancelledError)
    assert len(first) == 1 and first[0] is ended
    assert second == []


# @spec SESS-OWN-009
def test_an_open_cancelled_before_it_reports_the_end_leaves_the_exception_a_fault(
    build,
):
    """The task ends with a ``GenerationError`` before its first read while
    ``open`` waits; ``open`` is cancelled before it resumes."""
    from vllm.exceptions import GenerationError

    ended = GenerationError()

    async def scenario():
        holder = []
        engine = RaisingEngine(ended, lambda loop: loop.call_soon(holder[0].cancel))
        _, factory = build(engine)
        opening = asyncio.ensure_future(factory.open(locale="en-US"))
        holder.append(opening)
        result = await raised(opening)
        first = await factory.drain(time.monotonic() + 1)
        second = await factory.drain(time.monotonic() + 1)
        return factory, result, first, second

    factory, result, first, second = run(scenario())
    assert isinstance(result, asyncio.CancelledError)
    assert len(first) == 1 and first[0] is ended
    assert second == []
    assert factory.sessions == {}


# @spec SESS-OWN-009
def test_a_feed_that_raises_the_end_leaves_no_second_fault(build):
    """The same end, with ``feed`` left to resume: it raises the failure, so
    the exception is received and ``drain`` returns nothing."""
    from vllm.exceptions import GenerationError

    async def scenario():
        engine = EndHookEngine(outcomes=[Silent()], end_cancel_with=GenerationError())
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        feeding = asyncio.ensure_future(
            lease.feed(audio(UNIT), on_accepted=lambda n: None)
        )
        await wait_until(lambda: engine.inputs)
        lease.teardown()
        result = await raised(feeding)
        await lease.release()
        return result, await factory.drain(time.monotonic() + 1)

    result, faults = run(scenario())
    assert reason_of(result) == ("failed", "rejected_input")
    assert faults == []


# @spec SESS-OWN-012, SESS-OWN-011
def test_an_end_before_teardown_all_keeps_its_fault(build):
    """The task ended with a failed abort send; ``teardown_all`` runs before
    the task's done-callbacks. The end was not caused by the shutdown."""
    error = RuntimeError("abort send failed")

    async def scenario():
        engine = EndHookEngine()
        _, factory = build(engine)
        engine.on_end = lambda loop: loop.call_soon(factory.teardown_all)
        lease = await factory.open(locale="en-US")
        engine.fail_abort(error, lease.caller_id)
        await raised(lease.abort())
        first = await factory.drain(time.monotonic() + 1)
        second = await factory.drain(time.monotonic() + 1)
        return factory, first, second

    factory, first, second = run(scenario())
    assert factory.closed
    assert first == [error]
    assert second == []


# @spec SESS-OWN-009, SESS-OWN-006
def test_a_generation_error_then_teardown_all_before_open_resumes_is_one_fault(
    build,
):
    """The task ends with a ``GenerationError`` (retirement established)
    before its first read, and ``teardown_all`` runs before the waiting
    ``open`` resumes. ``open`` raises ``cancelled`` and does not deliver the
    exception, which the factory records: ``drain`` returns it once."""
    from vllm.exceptions import GenerationError

    ended = GenerationError()

    async def scenario():
        holder = []
        engine = RaisingEngine(ended, lambda loop: loop.call_soon(holder[0]))
        _, factory = build(engine)
        holder.append(factory.teardown_all)
        error = await raised(factory.open(locale="en-US"))
        first = await factory.drain(time.monotonic() + 1)
        second = await factory.drain(time.monotonic() + 1)
        return factory, error, first, second

    factory, error, first, second = run(scenario())
    assert factory.closed
    assert reason_of(error) == ("failed", "cancelled")
    assert factory.sessions == {}
    assert len(first) == 1 and first[0] is ended
    assert second == []


# @spec SESS-OWN-011, SESS-OPEN-004
@pytest.mark.parametrize("race", ["close", "cancel"])
@pytest.mark.parametrize("refusal", ["admission", "queue", "tokens"])
def test_a_refusal_open_does_not_raise_is_no_fault(build, race, refusal):
    """An admission refusal that ends the task before its first read is never
    a cleanup fault, even when ``open`` does not raise it because
    ``teardown_all`` closed the factory, or its caller cancelled it, before it
    resumed."""
    from vllm.exceptions import MaxQueuedTokensError, QueueOverflowError
    from vllm.v1.engine.exceptions import StreamAdmissionError

    ended = {
        "admission": lambda: StreamAdmissionError("engine_paused"),
        "queue": lambda: QueueOverflowError(),
        "tokens": lambda: MaxQueuedTokensError(),
    }[refusal]()

    async def scenario():
        holder = []
        if race == "close":
            hook = lambda loop: loop.call_soon(holder[1].teardown_all)  # noqa: E731
        else:
            hook = lambda loop: loop.call_soon(holder[0].cancel)  # noqa: E731
        engine = RaisingEngine(ended, hook)
        _, factory = build(engine)
        holder.append(None)
        holder.append(factory)
        opening = asyncio.ensure_future(factory.open(locale="en-US"))
        holder[0] = opening
        error = await raised(opening)
        faults = await factory.drain(time.monotonic() + 1)
        return factory, error, faults

    factory, error, faults = run(scenario())
    if race == "close":
        assert reason_of(error) == ("failed", "cancelled")
    else:
        assert isinstance(error, asyncio.CancelledError)
    assert factory.sessions == {}
    assert faults == []
    assert not factory._admission_closed


# @spec SESS-OWN-006
@pytest.mark.parametrize("order", ["cancel-first", "close-first"])
def test_a_pending_open_cancelled_in_the_tick_the_factory_closes_is_cancelled(
    build, order
):
    """The caller's cancellation takes precedence over ``cancelled``: the open
    propagates ``CancelledError``, removes its record and starts no cleanup."""

    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        opening = asyncio.ensure_future(factory.open(locale="en-US"))
        await wait_until(engine.admitting)
        lease = next(iter(factory.sessions.values()))
        if order == "cancel-first":
            opening.cancel()
            returned = factory.teardown_all()
        else:
            returned = factory.teardown_all()
            opening.cancel()
        error = await raised(opening)
        await asyncio.gather(*returned, return_exceptions=True)
        return factory, lease, error, await factory.drain(time.monotonic() + 1)

    factory, lease, error, faults = run(scenario())
    assert isinstance(error, asyncio.CancelledError)
    assert factory.sessions == {}
    assert lease.cleanup_task is None, "no cleanup started"
    assert lease.task.done()
    assert faults == []


# @spec SESS-OWN-006, SESS-LEASE-004
@pytest.mark.parametrize("order", ["cancel-first", "close-first"])
def test_a_running_feed_cancelled_in_the_tick_the_factory_closes_is_cancelled(
    build, order
):
    async def scenario():
        engine = FakeEngine(outcomes=[Silent()])
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        feeding = asyncio.ensure_future(_feed(lease))
        await wait_until(lambda: engine.inputs)
        if order == "cancel-first":
            feeding.cancel()
            returned = factory.teardown_all()
        else:
            returned = factory.teardown_all()
            feeding.cancel()
        error = await raised(feeding)
        await asyncio.gather(*returned, return_exceptions=True)
        return error, await factory.drain(time.monotonic() + 1)

    error, faults = run(scenario())
    assert isinstance(error, asyncio.CancelledError)
    assert faults == []


# @spec SESS-OWN-006, SESS-REL-001
def test_a_release_waiting_when_the_factory_closes_releases_then_raises_cancelled(
    build,
):
    """The ``cancelled`` result takes precedence, but the waiting ``release``
    still removes the record and moves the lease to ``released``."""

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        # The cancelled abort leaves the lease ``aborted`` and the task ending.
        aborting.cancel()
        await raised(aborting)
        releasing = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.01)
        assert not releasing.done() and lease.caller_id in factory.sessions
        returned = factory.teardown_all()
        error = await raised(releasing)
        gate.release()
        await asyncio.gather(*returned, return_exceptions=True)
        return factory, lease, error

    factory, lease, error = run(scenario())
    assert reason_of(error) == ("failed", "cancelled")
    assert lease.state == "released"
    assert factory.sessions == {}


# @spec SESS-OWN-006, SESS-REL-003
@pytest.mark.parametrize("close_first", [False, True])
def test_a_release_cancelled_after_the_factory_closes_starts_no_cleanup(
    build, close_first
):
    """A caller-cancelled ``release`` on a closed factory propagates
    ``CancelledError`` and starts no cleanup task and leaves its record in place, in
    either order."""

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        aborting.cancel()
        await raised(aborting)
        releasing = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.01)
        assert not releasing.done()
        if close_first:
            returned = factory.teardown_all()
            releasing.cancel()
        else:
            releasing.cancel()
            returned = factory.teardown_all()
        error = await raised(releasing)
        gate.release()
        await asyncio.gather(*returned, return_exceptions=True)
        faults = await factory.drain(time.monotonic() + 1)
        return factory, lease, error, faults

    factory, lease, error, faults = run(scenario())
    assert isinstance(error, asyncio.CancelledError)
    assert lease.cleanup_task is None
    assert faults == []
    # The record stays in place, whether or not the task has ended.
    assert lease.caller_id in factory.sessions


# @spec SESS-FLUSH-002, SESS-FLUSH-003, SESS-TXT-004, SESS-LEASE-005
def test_a_final_tail_over_the_text_limit_fails_flush(build):
    """The final tail's labels take the segment past 1 MiB; a terminal
    output's own text is never read (SESS-TXT-001)."""
    from support.vocab import LONG, ids

    async def scenario():
        engine = FakeEngine(
            outcomes=[Park((LONG,) * 16), Park(ids("é"))],
            close_outcome=Finish("stop", "x" * ((1 << 20) + 1)),
        )
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        # One unit and a remainder whose final tail commits an encoder frame.
        await lease.feed(np.zeros(1280 * 2 - 1, np.float32), on_accepted=lambda n: None)
        error = await raised(lease.flush())
        faults = await factory.drain(time.monotonic() + 1)
        released = await raised(lease.release())
        reopened = await raised(factory.open(locale="en-US"))
        return lease, error, faults, released, reopened

    lease, error, faults, released, reopened = run(scenario())
    assert reason_of(error) == ("failed", "output_capacity")
    assert lease.state == "released"
    assert lease.failure == "output_capacity"
    assert faults == []
    assert released is None
    assert reopened is None, "admission stays open"


# @spec SESS-OWN-006, SESS-OPEN-005
def test_an_open_waiting_for_admission_when_the_factory_closes_raises_cancelled(
    build,
):
    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        opening = asyncio.ensure_future(factory.open(locale="en-US"))
        await wait_until(engine.admitting)
        before = dict(factory.sessions)
        returned = factory.teardown_all()
        error = await raised(opening)
        await asyncio.gather(*returned, return_exceptions=True)
        return (
            before,
            error,
            dict(factory.sessions),
            await factory.drain(time.monotonic() + 1),
        )

    before, error, after, faults = run(scenario())
    assert len(before) == 1
    assert reason_of(error) == ("failed", "cancelled")
    assert after == {}, "the open removed its record"
    assert faults == []


def _flush(lease):
    return lease.flush()


def _feed(lease):
    return lease.feed(audio(UNIT), on_accepted=lambda n: None)


# @spec SESS-OWN-006
@pytest.mark.parametrize("call", [_feed, _flush], ids=["feed", "flush"])
def test_a_running_lease_call_raises_cancelled_when_the_factory_closes(build, call):
    async def scenario():
        engine = FakeEngine(outcomes=[Silent()])
        _, factory = build(engine)
        lease = await factory.open(locale="en-US")
        running = asyncio.ensure_future(call(lease))
        await wait_until(lambda: engine.inputs)
        returned = factory.teardown_all()
        error = await raised(running)
        await asyncio.gather(*returned, return_exceptions=True)
        return error, await factory.drain(time.monotonic() + 1)

    error, faults = run(scenario())
    assert reason_of(error) == ("failed", "cancelled")
    assert faults == []


# @spec SESS-OWN-006
def test_an_abort_waiting_when_the_factory_closes_raises_cancelled(build):
    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        returned = factory.teardown_all()
        error = await raised(aborting)
        await asyncio.gather(*returned, return_exceptions=True)
        return error

    assert reason_of(run(scenario())) == ("failed", "cancelled")


# @spec SESS-IN-003
def test_feed_leaves_the_lease_unchanged_when_on_accepted_raises(build):
    from support.fake_engine import unit_of

    refused = RuntimeError("the caller refused the audio")

    def on_accepted(count):
        raise refused

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale="en-US")
        error = await raised(lease.feed(audio(UNIT * 2), on_accepted=on_accepted))
        sent_after_error = len(engine.inputs)
        state = lease.state
        texts = await lease.feed(audio(UNIT), on_accepted=lambda n: None)
        return engine, error, sent_after_error, state, texts

    engine, error, sent_after_error, state, texts = run(scenario())
    assert error is refused
    assert sent_after_error == 0 and state == "open"
    units = [unit_of(i) for i in engine.inputs]
    assert len(units) == 1, "no gap, nothing packed twice"
    assert units[0].valid_samples == UNIT
