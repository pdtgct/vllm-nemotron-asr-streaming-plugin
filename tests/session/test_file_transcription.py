# SPDX-License-Identifier: Apache-2.0
"""File transcription through the session (SESS-FILE-*): a complete file sent
as one input-driven stream, its units and then the final tail, through the
same lease calls as a realtime stream.

The tests run the factory against ``support.fake_engine``.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from support.fake_engine import (
    Die,
    FakeEngine,
    Park,
    Silent,
    Text,
    run,
    unit_of,
    wait_until,
)
from support.vocab import ids

from vllm_nemotron_asr_streaming.session import FileTranscript, SessionRefused
from vllm_nemotron_asr_streaming.session.errors import SessionFailed

pytestmark = pytest.mark.engine

LOCALE = "en-US"
UNIT = 1280
#: The shortest final tail that yields an encoder frame at 80 ms: two hops,
#: ``g(8 + 2) − 2 = 1``.
TAIL = 320


def audio(n: int) -> np.ndarray:
    return ((np.arange(n, dtype=np.float32) + 1.0) / 1e6).astype(np.float32)


def eou(engine) -> int:
    return engine.blank + 3


def labelled(pieces, frames, *, eou_id=None):
    label_ids = ids(*pieces) + ((eou_id,) if eou_id is not None else ())
    return Park(label_ids, values=tuple((0.5, float(f)) for f in frames))


def transcribe(build, engine, samples, **options):
    async def scenario():
        _, factory = build(engine)
        return await factory.transcribe_file(samples, locale=LOCALE, **options)

    return run(scenario())


# @spec SESS-FILE-001
def test_the_factory_declares_file_transcription(build):
    _, factory = build()
    assert factory.supports_transcribe_file is True


# @spec SESS-FILE-002
@pytest.mark.parametrize(
    "length,tail", [(UNIT * 3 + 100, 100), (UNIT * 2, 0), (0, 0)], ids=str
)
def test_a_file_is_its_units_then_a_final_tail_in_one_stream(build, length, tail):
    engine = FakeEngine()
    result = transcribe(build, engine, audio(length))
    units = [unit_of(i) for i in engine.inputs]
    assert len(engine.generate_calls) == 1, "one stream"
    assert [u.final_tail for u in units] == [0] * (length // UNIT) + [1]
    assert units[-1].valid_samples == tail, "the final tail is always sent"
    assert result.processed_samples == length
    assert engine.held == set(), "the call released its stream"


# @spec SESS-FILE-002
def test_a_long_file_is_fed_a_window_at_a_time(build):
    from vllm_nemotron_asr_streaming.session.factory import FILE_FEED_UNITS

    engine = FakeEngine()
    count = FILE_FEED_UNITS * 2 + 5
    transcribe(build, engine, audio(UNIT * count))
    units = [unit_of(i) for i in engine.inputs]
    assert len(units) == count + 1
    samples = np.concatenate([u.samples for u in units])
    np.testing.assert_array_equal(samples, audio(UNIT * count))


# @spec SESS-FILE-002
def test_a_file_queues_at_most_one_piece_of_units(build):
    from vllm_nemotron_asr_streaming.session.factory import FILE_FEED_UNITS

    async def scenario():
        engine, factory = build(FakeEngine(default=Silent()))
        call = asyncio.ensure_future(
            factory.transcribe_file(audio(UNIT * FILE_FEED_UNITS * 3), locale=LOCALE)
        )
        await wait_until(lambda: factory.sessions and engine.inputs)
        await asyncio.sleep(0.05)
        (lease,) = factory.sessions.values()
        sent = len(engine.inputs) + lease._units.qsize()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        await factory.drain(time.monotonic() + 1)
        return sent

    assert run(scenario()) == FILE_FEED_UNITS, "one piece, not the whole file"


# @spec SESS-FILE-003
def test_the_transcript_joins_the_finals_in_order(build):
    engine = FakeEngine()
    engine.outcomes = [
        Park(ids("▁hello") + (eou(engine),)),
        Park(),
        Park(ids("▁wor") + (eou(engine),)),
        Park(ids("ld")),
    ]
    result = transcribe(build, engine, audio(UNIT * 3 + TAIL))
    assert isinstance(result, FileTranscript)
    assert [r.reason for r in result.finals] == ["model", "model", "terminal"]
    assert [r.text for r in result.finals] == ["hello", " wor", "ld"]
    assert result.text == "hello world", "the finals concatenate"
    assert result.words is None


# @spec SESS-FILE-003
def test_open_reports_are_not_finals(build):
    engine = FakeEngine()
    engine.outcomes = [
        Park(ids("▁hello")),
        Park(ids("▁world") + (eou(engine),)),
        Park(),
    ]
    result = transcribe(build, engine, audio(UNIT * 2))
    assert [r.text for r in result.finals] == ["hello world"]
    assert result.text == "hello world"


# @spec SESS-FILE-003, SESS-SEG-016
def test_the_transcript_is_the_decoding_of_every_label(build):
    """SEG-TRANSPARENT: a final that ends with a bare ``▁`` keeps it, so the
    transcript holds the tokenizer's two spaces, as an unsegmented stream's
    decoding does."""
    engine = FakeEngine()
    engine.outcomes = [
        Park(ids("▁hello", "▁") + (eou(engine),)),
        Park(ids("▁world")),
    ]
    result = transcribe(build, engine, audio(UNIT + TAIL))
    assert [r.text for r in result.finals] == ["hello ", " world"]
    assert result.text == "hello  world"


# @spec SESS-FILE-001, SESS-SEG-015
def test_transcribe_file_passes_strip_punctuation(build):
    engine = FakeEngine()
    engine.outcomes = [labelled(("▁ΟΣ", "Α", "."), (0, 0, 0))]
    result = transcribe(
        build, engine, audio(UNIT), strip_punctuation=True, word_time_offsets=True
    )
    assert result.text == "οσα"
    assert [w.word for w in result.words] == ["οσα"]


# @spec SESS-FILE-003
def test_an_empty_segment_is_not_a_final(build):
    engine = FakeEngine()
    engine.outcomes = [Park(ids("▁hello") + (eou(engine),)), Park()]
    result = transcribe(build, engine, audio(UNIT))
    assert [r.text for r in result.finals] == ["hello"]
    assert result.text == "hello"


# @spec SESS-FILE-003
def test_words_are_the_finals_words_in_stream_time(build):
    engine = FakeEngine()
    engine.outcomes = [
        labelled(("▁hello",), (0,), eou_id=eou(engine)),
        labelled(("▁world",), (0,)),
    ]
    result = transcribe(build, engine, audio(UNIT + TAIL), word_time_offsets=True)
    assert [w.word for w in result.words] == ["hello", "world"]
    assert result.words[1].start_ms > result.words[0].start_ms
    assert result.words == tuple(w for r in result.finals for w in r.words)


# @spec SESS-FILE-001
def test_bad_samples_are_refused_before_a_stream_opens(build):
    engine = FakeEngine()
    with pytest.raises(ValueError):
        transcribe(build, engine, np.zeros(10, dtype=np.float64))
    assert engine.generate_calls == []


# @spec SESS-FILE-001
def test_an_unserved_locale_is_refused_as_open_refuses_it(build):
    engine = FakeEngine()

    async def scenario():
        _, factory = build(engine)
        return await factory.transcribe_file(audio(UNIT), locale="xx-XX")

    with pytest.raises(SessionRefused) as refused:
        run(scenario())
    assert refused.value.reason == "locale"
    assert engine.generate_calls == []


# @spec SESS-FILE-004
def test_a_failure_in_a_later_piece_raises_and_leaves_nothing_owned(build):
    from vllm_nemotron_asr_streaming.session.factory import FILE_FEED_UNITS

    async def scenario():
        failing = FILE_FEED_UNITS + 3
        engine, factory = build(
            FakeEngine(outcomes=[Park()] * failing + [Die()], default=Silent())
        )
        error = None
        try:
            await factory.transcribe_file(
                audio(UNIT * FILE_FEED_UNITS * 2), locale=LOCALE
            )
        except SessionFailed as failed:
            error = failed
        faults = await factory.drain(time.monotonic() + 1)
        return engine, factory, error, faults

    engine, factory, error, faults = run(scenario())
    assert error is not None and error.reason == "engine_dead"
    assert faults == [] and factory.sessions == {} and engine.held == set()


# @spec SESS-FILE-004, SESS-LEASE-009
def test_a_rejected_report_cancels_once_and_the_held_abort_completes(build):
    """A report that breaks the contract fails the lease, which requests the
    task's cancellation; ``generate()`` is sending its abort when the call
    hands the session over, and the call must not cancel it again."""

    async def scenario():
        engine, factory = build(FakeEngine(outcomes=[Text(ids("▁good"), "x")]))
        gate = engine.hold_abort()
        call = asyncio.ensure_future(
            factory.transcribe_file(audio(UNIT * 2), locale=LOCALE)
        )
        await wait_until(gate.entered.is_set)
        await wait_until(call.done)
        assert len(factory.sessions) == 1, "the factory still owns the stream"
        (lease,) = factory.sessions.values()
        owned = lease.cleanup_task is not None and not lease.task.done()
        gate.release()
        faults = await factory.drain(time.monotonic() + 1)
        return engine, factory, call.exception(), owned, faults

    engine, factory, error, owned, faults = run(scenario())
    assert isinstance(error, SessionFailed) and error.reason == "abnormal_end"
    assert owned, "the factory's cleanup owns the stream while its abort runs"
    assert faults == [] and factory.sessions == {} and engine.held == set()


# @spec SESS-FILE-004
def test_a_cancelled_call_raises_at_once_and_the_factory_frees_the_stream(build):
    async def scenario():
        engine, factory = build(FakeEngine(default=Silent()))
        gate = engine.hold_abort()
        call = asyncio.ensure_future(
            factory.transcribe_file(audio(UNIT * 3), locale=LOCALE)
        )
        await wait_until(lambda: len(engine.inputs) == 3)
        call.cancel()
        result = await asyncio.wait_for(asyncio.gather(call, return_exceptions=True), 1)
        # The call has raised while generate() is still sending its abort.
        (lease,) = factory.sessions.values()
        owned = (
            not lease.task.done()
            and lease.cleanup_task is not None
            and len(factory._cleanup_tasks) == 1
        )
        gate.release()
        faults = await factory.drain(time.monotonic() + 1)
        return result[0], owned, faults, factory, engine

    error, owned, faults, factory, engine = run(scenario())
    assert isinstance(error, asyncio.CancelledError)
    assert owned, "the factory's cleanup owns the stream until its task ends"
    assert faults == [] and factory.sessions == {} and engine.held == set()


# @spec SESS-FILE-001
def test_transcribe_file_takes_samples_then_opens_keyword_only_options(build):
    import inspect

    _, factory = build()
    assert inspect.iscoroutinefunction(factory.transcribe_file)
    K = inspect.Parameter
    assert [
        (p.name, p.kind, p.default)
        for p in inspect.signature(factory.transcribe_file).parameters.values()
    ] == [
        ("samples", K.POSITIONAL_OR_KEYWORD, K.empty),
        ("locale", K.KEYWORD_ONLY, K.empty),
        ("endpointing", K.KEYWORD_ONLY, None),
        ("word_time_offsets", K.KEYWORD_ONLY, False),
        ("punctuation_cleanup", K.KEYWORD_ONLY, False),
        ("strip_punctuation", K.KEYWORD_ONLY, False),
    ]
