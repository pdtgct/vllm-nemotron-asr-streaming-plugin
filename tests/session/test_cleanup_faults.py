# SPDX-License-Identifier: Apache-2.0
"""Retirement and cleanup faults (SESS-OWN-009 to SESS-OWN-012).

The factory takes a session's retirement as established only on the evidence
SESS-OWN-012 lists, read from how the session's ``generate()`` task ended. Any
other end records exactly one cleanup fault and closes the factory's
admission (``retirement_failed``) until ``teardown_all``. A task end's
exception reaches exactly one destination: a caller (an ``open`` or lease call
raises it, or the lease takes it as its failure reason) or the cleanup faults
``drain`` returns, never both.

Faults are checked by identity where the test holds the exception: recorded
once, logged once, retained after the session record is removed until one
``drain`` returns it, and absent from the next ``drain``. The tests run the
factory against ``support.fake_engine``, the repository's double of the target
core's persistent-state stream.
"""

from __future__ import annotations

import asyncio
import logging
import time

import numpy as np
import pytest
from support.fake_engine import (
    Fail,
    FakeEngine,
    Gate,
    PluginTasks,
    RequestError,
    Silent,
    run,
    wait_until,
)

pytestmark = pytest.mark.engine

LOCALE = "en-US"
UNIT = 1280


class Escaping(BaseException):
    """Not an ``Exception``: a handler for ``Exception`` lets it end the task."""


def audio(n: int) -> np.ndarray:
    return np.full(n, 0.01, dtype=np.float32)


async def raised(awaitable):
    try:
        await awaitable
    except Exception as error:  # noqa: BLE001
        return error
    return None


def reason_of(error) -> tuple:
    return (getattr(error, "session_error", None), getattr(error, "reason", None))


def logged(caplog, error: BaseException) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and (
            (record.exc_info is not None and record.exc_info[1] is error)
            or (str(error) and str(error) in record.getMessage())
        )
    ]


async def drains(factory) -> tuple[list, list]:
    first = await factory.drain(time.monotonic() + 1)
    second = await factory.drain(time.monotonic() + 1)
    return first, second


def assert_one_fault(caplog, first, second, error=None) -> BaseException:
    assert len(first) == 1, first
    if error is not None:
        assert first[0] is error, first
    assert second == [], "a drained fault was returned again"
    assert len(logged(caplog, first[0])) == 1, [r.getMessage() for r in caplog.records]
    return first[0]


def assert_retirement_error(fault, task_exception_type=None) -> None:
    """The separate error SESS-OWN-012 records when a caller received the
    task's end or the task ended with a ``CancelledError``."""
    assert isinstance(fault, Exception)
    assert not isinstance(fault, asyncio.CancelledError)
    if task_exception_type is not None:
        assert not isinstance(fault, task_exception_type)
    assert "abort" in str(fault).lower(), str(fault)


async def latched(factory) -> bool:
    error = await raised(factory.open(locale=LOCALE))
    return reason_of(error) == ("refused", "retirement_failed")


async def suppressed(awaitable) -> None:
    try:
        await awaitable
    except BaseException:  # noqa: BLE001
        pass


# ------------------------------------------------- established retirement


async def established_finished_output(build):
    engine, factory = build()
    lease = await factory.open(locale=LOCALE)
    await lease.flush()
    await lease.release()
    return engine, factory


async def established_never_started(build):
    tasks = PluginTasks()
    engine, factory = build()
    tasks.hold_next(Gate())
    opening = asyncio.ensure_future(factory.open(locale=LOCALE))
    await wait_until(lambda: tasks.tasks)
    opening.cancel()
    await suppressed(opening)
    await tasks.settled()
    return engine, factory


def _refused_by(admission):
    async def scenario(build):
        engine, factory = build(FakeEngine(admission=admission()))
        await raised(factory.open(locale=LOCALE))
        engine.admission = None
        return engine, factory

    return scenario


def _exc(module: str, name: str, *args):
    def make():
        import importlib

        return getattr(importlib.import_module(module), name)(*args)

    return make


async def established_engine_dead(build):
    engine, factory = build()
    lease = await factory.open(locale=LOCALE)
    engine.kill()
    await raised(lease.release())
    return engine, factory


def _unit_failure(error):
    async def scenario(build):
        engine, factory = build(FakeEngine(outcomes=[error()]))
        lease = await factory.open(locale=LOCALE)
        await raised(lease.feed(audio(UNIT), on_accepted=lambda n: None))
        await lease.release()
        return engine, factory

    return scenario


async def established_plain_cancellation(build):
    engine, factory = build()
    lease = await factory.open(locale=LOCALE)
    await lease.abort()
    await lease.release()
    return engine, factory


async def established_cancelled_admission(build):
    engine, factory = build(FakeEngine(admission="hang"))
    opening = asyncio.ensure_future(factory.open(locale=LOCALE))
    await wait_until(engine.admitting)
    opening.cancel()
    await suppressed(opening)
    await factory.drain(time.monotonic() + 1)
    engine.admission = None
    return engine, factory


ESTABLISHED = {
    "finished-output": established_finished_output,
    "never-started": established_never_started,
    "stream-admission-refusal": _refused_by(lambda: "active_limit"),
    "queue-overflow": _refused_by(_exc("vllm.exceptions", "QueueOverflowError")),
    "max-queued-tokens": _refused_by(_exc("vllm.exceptions", "MaxQueuedTokensError")),
    "engine-faulted": _refused_by(_exc("vllm.exceptions", "EngineFaultedError")),
    "validation-before-admission": _refused_by(
        _exc("vllm.exceptions", "VLLMValidationError", "refused parameters")
    ),
    "engine-dead": established_engine_dead,
    "validation-error-after-read": _unit_failure(
        lambda: RequestError(_exc("vllm.exceptions", "VLLMValidationError", "x")())
    ),
    "validation-subclass": _unit_failure(
        lambda: RequestError(
            _exc("vllm.exceptions", "PromptUpdateMismatchError", "x")()
        )
    ),
    "generation-error": _unit_failure(
        lambda: RequestError(_exc("vllm.exceptions", "GenerationError")())
    ),
    "retryable-request-error": _unit_failure(
        lambda: RequestError(_exc("vllm.exceptions", "RetryableRequestError")())
    ),
    "engine-generate-error-after-read": _unit_failure(
        lambda: Fail(RuntimeError("propagated by the output handler"))
    ),
    "plain-cancellation": established_plain_cancellation,
    "cancelled-admission": established_cancelled_admission,
}


# @spec SESS-OWN-012
@pytest.mark.parametrize("kind", list(ESTABLISHED))
def test_an_end_on_the_evidence_list_records_no_fault_and_keeps_admission_open(
    build, kind
):
    async def scenario():
        engine, factory = await ESTABLISHED[kind](build)
        faults = await factory.drain(time.monotonic() + 1)
        error = await raised(factory.open(locale=LOCALE))
        return faults, error

    faults, error = run(scenario())
    assert faults == []
    assert reason_of(error) != ("refused", "retirement_failed"), error


# ----------------------------------------------- unestablished retirement


# @spec SESS-OWN-012, SESS-ABORT-001, SESS-FIN-001, SESS-REL-002
@pytest.mark.parametrize(
    "exc_type", [RuntimeError, Escaping], ids=["exception", "base-exception"]
)
def test_an_abort_send_that_raises_is_one_fault_and_closes_admission(
    build, caplog, exc_type
):
    """``abort`` cancels the task; its handler's abort send raises. The task
    ends with that exception, which no caller receives: it is the fault. The
    stream may still be held, so every later ``open`` is refused. ``abort``,
    ``finish`` and ``release`` return as they otherwise would."""
    error = exc_type("abort send failed")

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        engine.fail_abort(error, lease.caller_id)
        results = [
            await raised(lease.abort()),
            await raised(lease.finish()),
            await raised(lease.release()),
        ]
        held = set(engine.held)
        first, second = await drains(factory)
        refusals = [await raised(factory.open(locale=LOCALE)) for _ in range(2)]
        calls = len(engine.generate_calls)
        factory.teardown_all()
        closed = await raised(factory.open(locale=LOCALE))
        return lease, results, held, first, second, refusals, calls, closed

    with caplog.at_level(logging.DEBUG):
        lease, results, held, first, second, refusals, calls, closed = run(scenario())
    assert results == [None, None, None]
    assert held == {lease.caller_id}, "the double's core still holds the stream"
    assert_one_fault(caplog, first, second, error)
    for refusal in refusals:
        assert reason_of(refusal) == ("refused", "retirement_failed")
    assert calls == 1, "a refused open calls no engine"
    assert reason_of(closed) == ("failed", "cancelled"), "until teardown_all"


# @spec SESS-OWN-012, SESS-LEASE-009
def test_a_cancellation_that_interrupts_the_abort_is_one_separate_fault(build, caplog):
    """``teardown`` cancels again while the handler sends the abort: the task
    ends with a ``CancelledError`` whose context is another exception. That is
    not the evidence of a plain cancellation, so the factory records the
    separate retirement error and closes admission. The task's coroutine reads
    its own exception's context: asyncio does not hand it to an awaiter."""

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        lease.teardown()
        result = await asyncio.wait_for(raised(aborting), 1)
        first, second = await drains(factory)
        return engine, lease, result, first, second, await latched(factory)

    with caplog.at_level(logging.DEBUG):
        engine, lease, result, first, second, is_latched = run(scenario())
    assert engine.interrupted_aborts == [lease.caller_id]
    assert result is None, "abort returns normally"
    fault = assert_one_fault(caplog, first, second)
    assert_retirement_error(fault)
    assert is_latched


# @spec SESS-OWN-012, SESS-OWN-009
def test_a_failed_admission_abort_after_a_cancelled_open_is_the_tasks_fault(
    build, caplog
):
    """Admission's compensating abort raises after ``open`` was cancelled:
    ``generate()`` raises ``EngineGenerateError`` before the first read, which
    no caller receives, so it is the one fault (recorded once although the
    cleanup task owns the session)."""
    from vllm.v1.engine.exceptions import EngineGenerateError

    cause = RuntimeError("admission abort failed")

    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        engine.fail_abort(cause)
        opening = asyncio.ensure_future(factory.open(locale=LOCALE))
        await wait_until(engine.admitting)
        opening.cancel()
        await suppressed(opening)
        caller_id = engine.last_id()
        await wait_until(lambda: caller_id not in factory.sessions)
        first, second = await drains(factory)
        return first, second, await latched(factory)

    with caplog.at_level(logging.DEBUG):
        first, second, is_latched = run(scenario())
    fault = assert_one_fault(caplog, first, second)
    assert isinstance(fault, EngineGenerateError) and fault.__cause__ is cause
    assert is_latched


# @spec SESS-OWN-012, SESS-OPEN-005, SESS-OWN-011
def test_an_end_open_reports_that_lacks_evidence_is_one_separate_fault(build, caplog):
    """Core's admission call raises; ``generate()`` raises
    ``EngineGenerateError`` before the first read. ``open`` reports it as
    ``abnormal_end`` (unchanged by the fault), so the fault is the separate
    retirement error, not the task's exception."""
    from vllm.v1.engine.exceptions import EngineGenerateError

    async def scenario():
        engine, factory = build(FakeEngine(admission=RuntimeError("admit failed")))
        error = await raised(factory.open(locale=LOCALE))
        sessions = dict(factory.sessions)
        first, second = await drains(factory)
        engine.admission = None
        return error, sessions, first, second, await latched(factory)

    with caplog.at_level(logging.DEBUG):
        error, sessions, first, second, is_latched = run(scenario())
    assert reason_of(error) == ("failed", "abnormal_end")
    assert sessions == {}
    fault = assert_one_fault(caplog, first, second)
    assert_retirement_error(fault, EngineGenerateError)
    assert is_latched


# @spec SESS-OWN-012, SESS-ENG-009, SESS-FLUSH-003
@pytest.mark.parametrize("call", ["feed", "flush"])
def test_a_failed_abort_after_a_refused_input_keeps_the_calls_result(
    build, caplog, call
):
    """Core refuses an input; ``generate()``'s handler sends the abort, which
    raises. The task ends with the abort's exception: the running call reports
    ``abnormal_end`` as SESS-ENG-009 prescribes for it, and the fault is the
    separate retirement error."""
    from vllm.exceptions import VLLMValidationError

    async def scenario():
        engine, factory = build(
            FakeEngine(outcomes=[RequestError(VLLMValidationError("refused"))])
        )
        lease = await factory.open(locale=LOCALE)
        engine.fail_abort(RuntimeError("abort send failed"), lease.caller_id)
        if call == "feed":
            error = await raised(lease.feed(audio(UNIT), on_accepted=lambda n: None))
        else:
            error = await raised(lease.flush())
        cleanup = [await raised(lease.abort()), await raised(lease.release())]
        first, second = await drains(factory)
        return error, cleanup, first, second, await latched(factory)

    with caplog.at_level(logging.DEBUG):
        error, cleanup, first, second, is_latched = run(scenario())
    assert reason_of(error) == ("failed", "abnormal_end")
    assert cleanup == [None, None]
    fault = assert_one_fault(caplog, first, second)
    assert_retirement_error(fault, RuntimeError)
    assert is_latched


# @spec SESS-OWN-012, SESS-OWN-011, SESS-OWN-005
def test_ends_teardown_all_causes_record_no_fault(build):
    """A ``teardown_all`` cancellation whose abort send raises, and one that
    interrupts a held abort send: the factory is closed, so neither end is a
    fault."""

    async def scenario():
        engine, factory = build()
        failing = await factory.open(locale=LOCALE)
        engine.fail_abort(RuntimeError("abort send failed"), failing.caller_id)
        held = await factory.open(locale=LOCALE)
        gate = engine.hold_abort(held.caller_id)
        aborting = asyncio.ensure_future(held.abort())
        await wait_until(gate.entered.is_set)
        returned = factory.teardown_all()
        await asyncio.wait(returned, timeout=2)
        await suppressed(aborting)
        return (
            engine,
            held,
            await factory.drain(time.monotonic() + 1),
            await raised(factory.open(locale=LOCALE)),
        )

    engine, held, faults, error = run(scenario())
    assert engine.interrupted_aborts == [held.caller_id]
    assert faults == []
    assert reason_of(error) == ("failed", "cancelled")


# ------------------------------------------------------ OWN-009 / OWN-010


# @spec SESS-OWN-009, SESS-ABORT-001, SESS-REL-002
def test_an_engine_death_during_abort_is_one_fault_and_abort_returns(build, caplog):
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        gate = engine.hold_abort(lease.caller_id)
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        engine.kill()
        result = await asyncio.wait_for(raised(aborting), 1)
        released = await raised(lease.release())
        removed = lease.caller_id not in factory.sessions
        first, second = await drains(factory)
        return result, released, removed, first, second

    with caplog.at_level(logging.DEBUG):
        result, released, removed, first, second = run(scenario())
    assert result is None, "abort returns normally"
    assert released is None, "recorded as a fault, so release does not raise it"
    assert removed
    fault = assert_one_fault(caplog, first, second)
    assert isinstance(fault, EngineDeadError)


# @spec SESS-OWN-009, SESS-LEASE-008
def test_an_engine_death_after_a_failure_requested_cancellation_is_one_fault(
    build, caplog
):
    """The lease failed with ``output_capacity`` (the caller received that),
    so the ``EngineDeadError`` the cancelled task then ends with reaches no
    caller: it is a fault, and ``release`` does not raise it."""
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        from support.fake_engine import Park
        from support.vocab import LONG

        engine, factory = build(FakeEngine(outcomes=[Park((LONG,) * 17)]))
        gate = engine.hold_abort()
        lease = await factory.open(locale=LOCALE)
        error = await raised(lease.feed(audio(UNIT), on_accepted=lambda n: None))
        await wait_until(gate.entered.is_set)
        engine.kill()
        released = await raised(lease.release())
        first, second = await drains(factory)
        return error, released, first, second

    with caplog.at_level(logging.DEBUG):
        error, released, first, second = run(scenario())
    assert reason_of(error) == ("failed", "output_capacity")
    assert released is None
    fault = assert_one_fault(caplog, first, second)
    assert isinstance(fault, EngineDeadError)


# @spec SESS-OWN-009, SESS-OWN-010, SESS-REL-003
def test_a_generation_exception_after_the_hand_over_is_one_retained_fault(
    build, caplog
):
    """A broken lease whose ``release`` was cancelled: the cleanup task owns
    the session, then its task ends with ``EngineDeadError``. Nobody received
    it; the factory records it once (not again when the cleanup task re-raises
    it) and keeps it past the record's removal until one ``drain``."""
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(default=Silent()))
        lease = await factory.open(locale=LOCALE)
        gate = engine.hold_abort(lease.caller_id)
        feeding = asyncio.ensure_future(
            lease.feed(audio(UNIT), on_accepted=lambda n: None)
        )
        await wait_until(lambda: engine.inputs)
        feeding.cancel()
        await suppressed(feeding)
        await wait_until(gate.entered.is_set)
        release = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.02)
        release.cancel()
        await suppressed(release)
        engine.kill()
        await wait_until(lambda: lease.caller_id not in factory.sessions)
        await tasks.settled()
        return await drains(factory)

    with caplog.at_level(logging.DEBUG):
        first, second = run(scenario())
    fault = assert_one_fault(caplog, first, second)
    assert isinstance(fault, EngineDeadError)


# @spec SESS-OWN-010
def test_a_cleanup_task_ending_with_an_exception_is_one_retained_fault(build, caplog):
    error = Escaping("cleanup task ended with an exception")

    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(admission="hang"))
        gate = engine.hold_abort()
        opening = asyncio.ensure_future(factory.open(locale=LOCALE))
        await wait_until(engine.admitting)
        caller_id = engine.last_id()
        tasks.raise_after_next(error)
        opening.cancel()
        await suppressed(opening)
        await wait_until(lambda: len(tasks.tasks) == 2)
        gate.release()
        await tasks.settled()
        removed = caller_id not in factory.sessions
        first, second = await drains(factory)
        engine.admission = None
        return removed, first, second, await latched(factory)

    with caplog.at_level(logging.DEBUG):
        removed, first, second, is_latched = run(scenario())
    assert removed, "the fault is retained after the record is removed"
    assert_one_fault(caplog, first, second, error)
    assert not is_latched, "the session's retirement was established"


# -------------------------------------------------------- not recorded


# @spec SESS-OWN-011
def test_a_refusal_open_raises_is_no_fault(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build()
        engine.refusals.append("active_limit")
        error = await raised(factory.open(locale=LOCALE))
        await tasks.settled()
        return error, await factory.drain(time.monotonic() + 0.5)

    error, faults = run(scenario())
    assert reason_of(error) == ("refused", "active_limit")
    assert faults == []


# @spec SESS-OWN-011
def test_a_unit_failure_a_lease_call_raises_is_no_fault(build):
    async def scenario():
        engine = FakeEngine(outcomes=[Fail(RuntimeError("unit failed"))])
        engine, factory = build(engine)
        lease = await factory.open(locale=LOCALE)
        error = await raised(lease.feed(audio(UNIT), on_accepted=lambda n: None))
        await lease.abort()
        await lease.release()
        return error, await factory.drain(time.monotonic() + 0.5)

    error, faults = run(scenario())
    assert reason_of(error) == ("failed", "abnormal_end")
    assert faults == []


# @spec SESS-OWN-011, SESS-EXP-001
@pytest.mark.parametrize("reported", [True, False], ids=["raised", "only-taken"])
def test_an_idle_generation_failure_the_lease_takes_is_no_fault(build, reported):
    """A failure the lease takes as its reason is the caller's, whether a call
    raised it yet or not."""

    async def scenario():
        tasks = PluginTasks()
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        engine.end_stream(Fail(RuntimeError("idle")))
        await tasks.settled()
        error = (
            await raised(lease.feed(audio(UNIT), on_accepted=lambda n: None))
            if reported
            else None
        )
        cleanup = [await raised(lease.abort()), await raised(lease.release())]
        return error, cleanup, await factory.drain(time.monotonic() + 0.5)

    error, cleanup, faults = run(scenario())
    if reported:
        assert reason_of(error) == ("failed", "abnormal_end")
    assert cleanup == [None, None]
    assert faults == []


# @spec SESS-OWN-011
def test_tasks_teardown_all_cancels_are_no_fault(build):
    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        engine.hold_abort()
        opening = asyncio.ensure_future(factory.open(locale=LOCALE))
        await wait_until(lambda: engine.generate_calls)
        opening.cancel()
        await suppressed(opening)
        engine.admission = None
        live = await factory.open(locale=LOCALE)
        returned = factory.teardown_all()
        await asyncio.wait(returned, timeout=2)
        return live, returned, await factory.drain(time.monotonic() + 0.5)

    _, returned, faults = run(scenario())
    assert len(returned) >= 2 and all(t.done() for t in returned)
    assert faults == []
