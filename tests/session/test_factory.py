# SPDX-License-Identifier: Apache-2.0
"""Factory construction, opening and ownership (SESS-FAC, SESS-OPEN, SESS-OWN).

The factory runs against ``support.fake_engine``, the repository's double of
the target core's persistent-state stream; SESS-FAC-003 also checks the target
core's own ``AsyncLLM`` class.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import re
import sys
import time
import tomllib
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from support.card import LOCALES
from support.fake_engine import (
    FakeEngine,
    Finish,
    Gate,
    PluginTasks,
    make_hf_config,
    make_model_config,
    run,
    wait_until,
)

PKG = Path(__file__).resolve().parents[2]
LOCALE = "en-US"
UNIT = 1280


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


async def latch_admission(factory, engine) -> list:
    """Close the factory's admission (SESS-OWN-012): a session whose abort send
    raises ends without established retirement. Returns the drained faults."""
    lease = await factory.open(locale=LOCALE)
    engine.fail_abort(RuntimeError("abort send failed"), lease.caller_id)
    await lease.abort()
    return await factory.drain(time.monotonic() + 1)


async def orphan(factory, engine) -> str:
    """Cancel an ``open`` whose admission is still in flight (its task has
    started); returns the caller ID."""
    task = asyncio.ensure_future(factory.open(locale=LOCALE))
    await wait_until(lambda: engine.generate_calls)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return engine.last_id()


# ------------------------------------------------------------ discovery


# @spec SESS-FAC-001
def test_entry_point_declared():
    meta = tomllib.loads((PKG / "pyproject.toml").read_text())
    group = meta["project"]["entry-points"]["vllm_riva_frontend.session_factories"]
    assert group == {
        "nemotron_asr_streaming": (
            "vllm_nemotron_asr_streaming.session:create_session_factory"
        )
    }


# @spec SESS-FAC-001
@pytest.mark.engine
def test_entry_point_target_resolves():
    import importlib

    module, _, attr = (
        "vllm_nemotron_asr_streaming.session:create_session_factory".partition(":")
    )
    assert callable(getattr(importlib.import_module(module), attr))


# @spec SESS-FAC-002
@pytest.mark.engine
def test_other_architecture_gets_no_factory():
    from vllm_nemotron_asr_streaming.session import create_session_factory

    for arch in ("Nemotron3_5AsrForRNNT", "LlamaForCausalLM"):
        model_config = make_model_config(make_hf_config(architecture=arch))
        assert create_session_factory(FakeEngine(), model_config) is None


# @spec SESS-FAC-002, SESS-FAC-010
@pytest.mark.engine
def test_another_architecture_is_declined_before_any_check():
    """No engine or model check runs for another architecture: an engine
    without ``generate`` and a model without value columns still get ``None``."""
    from vllm_nemotron_asr_streaming.session import create_session_factory

    model_config = make_model_config(make_hf_config(architecture="AnotherForRNNT"))
    model_config.token_value_names = None
    assert create_session_factory(object(), model_config) is None


# @spec SESS-FAC-002
@pytest.mark.parametrize("architecture", [None, ""])
@pytest.mark.parametrize("architectures", [None, []])
def test_a_model_that_names_no_architecture_gets_no_factory(
    architecture, architectures
):
    """The frontend calls every installed factory, so a model that names no
    architecture gets ``None`` rather than an error."""
    from vllm_nemotron_asr_streaming.session import create_session_factory

    model_config = SimpleNamespace(
        architecture=architecture, architectures=architectures
    )
    assert create_session_factory(object(), model_config) is None


# @spec SESS-FAC-010
@pytest.mark.engine
def test_build_session_factory_constructs_the_given_class_after_the_checks():
    from vllm_nemotron_asr_streaming.session.factory import (
        StreamingSessionFactory,
        build_session_factory,
    )

    given = {}

    class Another(StreamingSessionFactory):
        def __init__(self, engine_client, hf_config, **kwargs):
            given.update(kwargs, engine=engine_client, hf_config=hf_config)
            super().__init__(engine_client, hf_config, **kwargs)

    model_config = make_model_config(make_hf_config(architecture="AnotherForRNNT"))
    engine = FakeEngine()
    factory = build_session_factory(Another, engine, model_config)
    assert type(factory) is Another
    assert set(given) == {"engine", "hf_config", "vocabulary", "value_columns"}
    assert given["engine"] is engine
    assert given["hf_config"] is model_config.hf_config
    assert given["vocabulary"].blank == model_config.hf_config.blank_token_id
    assert given["value_columns"] == tuple(model_config.token_value_names)

    class NoGenerate:
        persistent_state = True

    with pytest.raises(TypeError, match="generate"):
        build_session_factory(Another, NoGenerate(), model_config)
    client = FakeEngine()
    client.persistent_state = False
    with pytest.raises(TypeError, match="persistent_state"):
        build_session_factory(Another, client, model_config)
    model_config.token_value_names = ()
    with pytest.raises(TypeError, match="token_values"):
        build_session_factory(Another, FakeEngine(), model_config)


# @spec SESS-FAC-003
@pytest.mark.engine
def test_served_architecture_gets_a_factory_and_starts_no_task():
    from vllm_nemotron_asr_streaming.session import create_session_factory

    async def scenario():
        before = set(asyncio.all_tasks())
        engine = FakeEngine()
        factory = create_session_factory(engine, make_model_config())
        await asyncio.sleep(0.01)
        return engine, factory, set(asyncio.all_tasks()) - before

    engine, factory, new_tasks = run(scenario())
    assert factory is not None
    assert hasattr(factory, "open") and hasattr(factory, "teardown_all")
    assert new_tasks == set()
    assert engine.generate_calls == [] and engine.events == []


# @spec SESS-FAC-003
@pytest.mark.engine
def test_engine_without_generate_is_refused_naming_it():
    from vllm_nemotron_asr_streaming.session import create_session_factory

    class NoGenerate:
        persistent_state = True

    class NotCallable:
        persistent_state = True
        generate = None

    for client in (NoGenerate(), NotCallable()):
        with pytest.raises(Exception, match="generate"):
            create_session_factory(client, make_model_config())


# @spec SESS-FAC-003
@pytest.mark.engine
@pytest.mark.parametrize(
    "value", [False, None, "yes", 1, "missing"], ids=lambda v: f"persistent_state={v}"
)
def test_engine_without_persistent_state_true_is_refused_naming_it(value):
    from vllm_nemotron_asr_streaming.session import create_session_factory

    class Client:
        async def generate(self, prompt, sampling_params, request_id):
            yield None

    client = Client()
    if value != "missing":
        client.persistent_state = value
    with pytest.raises(Exception, match="persistent_state"):
        create_session_factory(client, make_model_config())


# @spec SESS-FAC-003
@pytest.mark.engine
def test_the_target_cores_engine_client_is_accepted_when_it_admits_streams():
    """The target core's ``AsyncLLM`` has a callable ``generate`` and the
    ``persistent_state`` attribute, set from the model configuration: refused
    while it is ``False`` (the class default), accepted once ``True``."""
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_nemotron_asr_streaming.session import create_session_factory

    assert AsyncLLM.persistent_state is False
    client = AsyncLLM.__new__(AsyncLLM)  # the class's calls, not an engine
    with pytest.raises(Exception, match="persistent_state"):
        create_session_factory(client, make_model_config())
    client.persistent_state = True
    assert create_session_factory(client, make_model_config()) is not None


# @spec SESS-FAC-004
@pytest.mark.engine
def test_locales_are_the_table_keys(build):
    _, factory = build()
    assert isinstance(factory.locales, frozenset)
    assert factory.locales == frozenset(LOCALES)


# @spec SESS-FAC-004
@pytest.mark.engine
@pytest.mark.parametrize(
    "table,expected",
    [
        ({"auto": 9, "en-US": 0, "de-DE": 4}, "auto"),
        ({"en-US": 0}, "en-US"),
        ({"en-US": 0, "en": 0, "de-DE": 4}, None),
    ],
    ids=["auto", "only-locale", "must-name-one"],
)
def test_default_locale_rule(build, table, expected):
    _, factory = build(hf=make_hf_config(locales=table))
    assert factory.default_locale == expected


# @spec SESS-FAC-005
def test_plugin_does_not_import_the_frontend_package():
    pattern = re.compile(r"^\s*(import|from)\s+vllm_riva_frontend\b", re.M)
    offenders = [
        str(path)
        for path in (PKG / "vllm_nemotron_asr_streaming").rglob("*.py")
        if pattern.search(path.read_text())
    ]
    assert offenders == []


# @spec SESS-FAC-005
@pytest.mark.engine
def test_importing_the_session_does_not_load_the_frontend():
    import vllm_nemotron_asr_streaming.session  # noqa: F401

    assert "vllm_riva_frontend" not in sys.modules


def _params(fn):
    return [
        (p.name, p.kind, p.default is inspect.Parameter.empty)
        for p in inspect.signature(fn).parameters.values()
        if p.name != "self"
    ]


# @spec SESS-FAC-005
@pytest.mark.engine
def test_factory_satisfies_the_protocol_structurally(build):
    _, factory = build()
    K = inspect.Parameter
    assert isinstance(factory.locales, frozenset)
    assert factory.default_locale is None or isinstance(factory.default_locale, str)
    assert inspect.iscoroutinefunction(factory.open)
    assert _params(factory.open) == [
        ("locale", K.KEYWORD_ONLY, True),
        ("endpointing", K.KEYWORD_ONLY, False),
        ("word_time_offsets", K.KEYWORD_ONLY, False),
        ("punctuation_cleanup", K.KEYWORD_ONLY, False),
        ("strip_punctuation", K.KEYWORD_ONLY, False),
        ("leading_space", K.KEYWORD_ONLY, False),
    ]
    assert factory.supports_endpointing is True
    assert factory.supports_word_time_offsets is True
    assert factory.supports_punctuation_cleanup is True
    assert factory.supports_strip_punctuation is True
    assert inspect.iscoroutinefunction(factory.drain)
    assert [p[0] for p in _params(factory.drain)] == ["deadline"]
    assert not inspect.iscoroutinefunction(factory.teardown_all)
    assert _params(factory.teardown_all) == []


# @spec SESS-FAC-005
@pytest.mark.engine
def test_lease_satisfies_the_protocol_structurally(build):
    async def scenario():
        _, factory = build()
        return await factory.open(locale=LOCALE)

    lease = run(scenario())
    K = inspect.Parameter
    for name in ("feed", "update_locale", "flush", "finish", "abort", "release"):
        assert inspect.iscoroutinefunction(getattr(lease, name)), name
    assert not inspect.iscoroutinefunction(lease.teardown)
    assert _params(lease.teardown) == []
    assert _params(lease.feed) == [
        ("samples", K.POSITIONAL_OR_KEYWORD, True),
        ("on_accepted", K.KEYWORD_ONLY, True),
        ("force_segment", K.KEYWORD_ONLY, False),
    ]
    assert [p[0] for p in _params(lease.update_locale)] == ["locale"]
    for name in ("flush", "finish", "abort", "release"):
        assert _params(getattr(lease, name)) == [], name


# @spec SESS-FAC-006
@pytest.mark.engine
def test_open_takes_keyword_only_locale_and_the_stream_options():
    from vllm_nemotron_asr_streaming.session import create_session_factory

    factory = create_session_factory(FakeEngine(), make_model_config())
    assert inspect.iscoroutinefunction(factory.open)
    K = inspect.Parameter
    assert [
        (p.name, p.kind, p.default)
        for p in inspect.signature(factory.open).parameters.values()
    ] == [
        ("locale", K.KEYWORD_ONLY, K.empty),
        ("endpointing", K.KEYWORD_ONLY, None),
        ("word_time_offsets", K.KEYWORD_ONLY, False),
        ("punctuation_cleanup", K.KEYWORD_ONLY, False),
        ("strip_punctuation", K.KEYWORD_ONLY, False),
        ("leading_space", K.KEYWORD_ONLY, True),
    ]


# @spec SESS-FAC-006
@pytest.mark.engine
@pytest.mark.parametrize("name", ["served_cadences", "default_cadence"])
def test_factory_exposes_no_cadence_attribute(name):
    from vllm_nemotron_asr_streaming.session import create_session_factory

    factory = create_session_factory(FakeEngine(), make_model_config())
    assert not hasattr(factory, name)
    assert not hasattr(type(factory), name)


# ---------------------------------------------------------------- open

BAD_OPEN_CALLS = [
    pytest.param((), {"cadence": "80ms", "locale": LOCALE}, id="cadence-and-locale"),
    pytest.param((), {"cadence": "80ms"}, id="cadence-only"),
    pytest.param((), {}, id="no-locale"),
    pytest.param((LOCALE,), {}, id="positional-locale"),
    pytest.param((), {"locale": LOCALE, "geometry_id": 0}, id="another-keyword"),
]


# @spec SESS-OPEN-008, SESS-ERR-003
@pytest.mark.engine
@pytest.mark.parametrize("closed", [False, True], ids=["unclosed", "closed"])
@pytest.mark.parametrize("args,kwargs", BAD_OPEN_CALLS)
def test_open_with_another_argument_raises_type_error_from_binding(
    build, closed, args, kwargs
):
    """The call itself raises (argument binding, before the body runs): no
    engine call, no session record, no task; and the error is a plain
    ``TypeError``, carrying no seam attribute."""

    async def scenario():
        engine, factory = build()
        if closed:
            factory.teardown_all()
        before = set(asyncio.all_tasks())
        try:
            pending = factory.open(*args, **kwargs)
        except TypeError as error:
            raised_error = error
        else:
            pending.close()
            raised_error = None
        await asyncio.sleep(0.01)
        return engine, factory, raised_error, set(asyncio.all_tasks()) - before

    engine, factory, error, new_tasks = run(scenario())
    assert type(error) is TypeError, "the call did not fail at argument binding"
    assert not hasattr(error, "session_error") and not hasattr(error, "reason")
    assert engine.generate_calls == [] and engine.events == []
    assert engine.unexpected == []
    assert factory.sessions == {}
    assert new_tasks == set()


# @spec SESS-OPEN-001
@pytest.mark.engine
@pytest.mark.parametrize("locale", ["xx-XX", "", "EN-US"])
def test_open_refuses_a_locale_not_in_locales_before_the_engine(build, locale):
    async def scenario():
        engine, factory = build()
        assert locale not in factory.locales
        before = set(asyncio.all_tasks())
        error = await raised(factory.open(locale=locale))
        await asyncio.sleep(0.01)
        assert engine.generate_calls == [] and engine.events == []
        assert engine.unexpected == []
        assert factory.sessions == {}
        assert set(asyncio.all_tasks()) - before == set()
        return error

    assert reason_of(run(scenario())) == ("refused", "locale")


# @spec SESS-OPEN-001, SESS-OWN-006, SESS-OWN-012
@pytest.mark.engine
@pytest.mark.parametrize(
    "closed,latched,locale,expected",
    [
        (True, True, "xx-XX", ("failed", "cancelled")),
        (True, False, "xx-XX", ("failed", "cancelled")),
        (False, True, "xx-XX", ("refused", "retirement_failed")),
        (False, True, LOCALE, ("refused", "retirement_failed")),
        (False, False, "xx-XX", ("refused", "locale")),
    ],
    ids=[
        "closed-before-latch",
        "closed-before-locale",
        "latch-before-locale",
        "latch",
        "locale",
    ],
)
def test_open_checks_closed_then_admission_then_locale_without_engine_calls(
    build, closed, latched, locale, expected
):
    async def scenario():
        engine, factory = build()
        if latched:
            faults = await latch_admission(factory, engine)
            assert len(faults) == 1, faults
        if closed:
            factory.teardown_all()
            await asyncio.sleep(0.01)
        calls = len(engine.generate_calls)
        sessions = dict(factory.sessions)
        before = set(asyncio.all_tasks())
        error = await raised(factory.open(locale=locale))
        await asyncio.sleep(0.01)
        assert len(engine.generate_calls) == calls, "open called the engine"
        assert dict(factory.sessions) == sessions, "open inserted a record"
        assert set(asyncio.all_tasks()) - before == set(), "open started a task"
        return error

    assert reason_of(run(scenario())) == expected


# @spec SESS-OPEN-002
@pytest.mark.engine
def test_open_mints_a_fresh_uuid4_and_records_before_generate(build):
    async def scenario():
        engine, factory = build()
        seen = []

        def started(call):
            # The record exists before generate()'s body runs.
            seen.append(call.request_id in factory.sessions)

        engine.on_generate_started = started
        first = await factory.open(locale=LOCALE)
        second = await factory.open(locale=LOCALE)
        return engine, seen, (first, second)

    engine, seen, _ = run(scenario())
    from vllm.sampling_params import SamplingParams

    ids = [c.request_id for c in engine.generate_calls]
    assert len(ids) == 2 and ids[0] != ids[1]
    for caller_id in ids:
        assert uuid.UUID(caller_id).version == 4
        assert str(uuid.UUID(caller_id)) == caller_id
    assert seen == [True, True]
    for call in engine.generate_calls:
        assert inspect.isasyncgen(call.prompt), "the prompt is an input generator"
        assert isinstance(call.sampling_params, SamplingParams)
        assert call.kwargs == {}, "generate(input_generator, params, caller_id)"


# @spec SESS-OPEN-003
@pytest.mark.engine
def test_open_returns_on_the_input_generators_first_read(build):
    async def scenario():
        engine = FakeEngine(admission_delay=0.05, first_read_delay=0.05)
        _, factory = build(engine)
        task = asyncio.ensure_future(factory.open(locale=LOCALE))
        await asyncio.sleep(0.03)
        assert not task.done(), "admission has not happened yet"
        await wait_until(
            lambda: (
                engine.generate_calls
                and ("admitted", engine.last_id()) in engine.events
            )
        )
        await asyncio.sleep(0.02)
        assert not task.done(), "admitted, but the input generator is unread"
        lease = await task
        assert engine.only().first_read
        # Returned in state open: an empty feed is accepted.
        accepted = []
        assert await lease.feed(audio(0), on_accepted=accepted.append) == []
        assert accepted == [0]
        return engine

    engine = run(scenario())
    assert engine.inputs == [], "open sends no unit"


# @spec SESS-OPEN-003, SESS-EXP-001, SESS-OWN-012
@pytest.mark.engine
@pytest.mark.parametrize(
    "ending,reason",
    [
        pytest.param(Finish("abort"), "expired", id="abort-finish"),
        pytest.param(Finish("error"), "abnormal_end", id="error-finish"),
        pytest.param("dead", "engine_dead", id="engine-dead"),
    ],
)
def test_open_raises_the_idle_failure_when_the_task_ended_before_it_resumed(
    build, ending, reason
):
    """Core admitted the stream and ended it as the input generator was first
    read: the task has ended by the time ``open`` resumes, so ``open`` removes
    the record and raises SESS-EXP-001's failure for that end. Each end
    observed a finished output or a dead engine, so retirement is established:
    no fault, and the next ``open`` is not refused."""
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        end = EngineDeadError() if ending == "dead" else ending
        engine, factory = build(FakeEngine(end_at_first_read=end))
        error = await raised(factory.open(locale=LOCALE))
        caller_id = engine.last_id()
        assert engine.only().first_read, "the input generator was read"
        engine.end_at_first_read = None
        after = await factory.open(locale=LOCALE)
        return (
            engine,
            factory,
            caller_id,
            error,
            after,
            await factory.drain(time.monotonic() + 1),
        )

    engine, factory, caller_id, error, after, faults = run(scenario())
    assert reason_of(error) == ("failed", reason)
    assert caller_id not in factory.sessions
    assert faults == []
    assert after is not None


# @spec SESS-OPEN-004, SESS-OWN-002, SESS-ERR-001
@pytest.mark.engine
@pytest.mark.parametrize(
    "reason", ["engine_paused", "active_limit", "a_reason_a_later_core_adds"]
)
def test_open_passes_the_stream_admission_reason_through(build, reason):
    async def scenario():
        engine, factory = build(FakeEngine(admission=reason))
        error = await raised(factory.open(locale=LOCALE))
        sessions = dict(factory.sessions)
        return engine, error, sessions, await factory.drain(time.monotonic() + 1)

    engine, error, sessions, faults = run(scenario())
    from vllm_nemotron_asr_streaming.session import SessionRefused

    assert isinstance(error, SessionRefused)
    assert reason_of(error) == ("refused", reason)
    assert sessions == {}, "a refused record is removed at once"
    assert faults == [] and engine.held == set() and engine.aborted == []


# @spec SESS-OPEN-004
@pytest.mark.engine
def test_open_reports_core_refusals_it_meets(build):
    """A paused engine and core's active limit, as the double's core refuses
    them."""

    async def scenario():
        engine, factory = build(FakeEngine(max_active=1))
        first = await factory.open(locale=LOCALE)
        limited = await raised(factory.open(locale=LOCALE))
        await first.abort()
        await first.release()
        engine.pause_generation(mode="keep")
        paused = await raised(factory.open(locale=LOCALE))
        engine.resume_generation()
        again = await factory.open(locale=LOCALE)
        return limited, paused, again

    limited, paused, again = run(scenario())
    assert reason_of(limited) == ("refused", "active_limit")
    assert reason_of(paused) == ("refused", "engine_paused")
    assert again is not None


# @spec SESS-OPEN-004, SESS-ERR-001
@pytest.mark.engine
@pytest.mark.parametrize("kind", ["QueueOverflowError", "MaxQueuedTokensError"])
def test_open_maps_request_queue_limits_to_capacity(build, kind):
    import vllm.exceptions as ve

    async def scenario():
        engine, factory = build(FakeEngine(admission=getattr(ve, kind)()))
        error = await raised(factory.open(locale=LOCALE))
        return engine, factory, error, await factory.drain(time.monotonic() + 1)

    engine, factory, error, faults = run(scenario())
    assert reason_of(error) == ("refused", "capacity")
    assert factory.sessions == {} and faults == []


# @spec SESS-OPEN-004, SESS-ERR-001
@pytest.mark.engine
@pytest.mark.parametrize("signal", ["check-admission", "admission-call"])
def test_open_maps_a_shutdown_refusal_to_engine_shutting_down(build, signal):
    """Both ways core refuses a new stream while the server shuts down: its
    admission check raises, or the engine rejects the admission call."""
    from vllm.exceptions import RetryableRequestError

    admission = {
        "check-admission": RetryableRequestError("Server is shutting down."),
        "admission-call": Exception("Server shutting down"),
    }[signal]

    async def scenario():
        engine, factory = build(FakeEngine(admission=admission))
        error = await raised(factory.open(locale=LOCALE))
        sessions = dict(factory.sessions)
        faults = await factory.drain(time.monotonic() + 1)
        engine.admission = None
        return error, sessions, faults, await factory.open(locale=LOCALE)

    error, sessions, faults, again = run(scenario())
    assert reason_of(error) == ("refused", "engine_shutting_down")
    assert sessions == {} and faults == []
    assert again is not None, "the refusal does not close admission"


class _Unprintable(Exception):
    def __str__(self):
        raise ValueError("this exception has no text")


# @spec SESS-OPEN-004, SESS-OPEN-005, SESS-OWN-012
@pytest.mark.engine
@pytest.mark.parametrize(
    "cause",
    [
        _Unprintable("Server shutting down"),
        RuntimeError("Server shutting down"),
        Exception("Server shutting down", "and more"),
        Exception("Server shutting down."),
        Exception(np.array(["a", "b"])),
        Exception(np.array(["Server shutting down"])),
    ],
    ids=[
        "unprintable",
        "other-type",
        "other-arguments",
        "other-text",
        "no-truth-value",
        "equal-but-no-string",
    ],
)
def test_only_cores_shutdown_answer_is_a_refusal(build, cause):
    """Any other failure of the admission call leaves retirement unestablished:
    one fault, and the factory admits no later stream. An exception whose text
    cannot be read, or whose argument cannot be compared, does not escape that
    accounting."""

    async def scenario():
        engine, factory = build(FakeEngine(admission=cause))
        error = await raised(factory.open(locale=LOCALE))
        engine.admission = None
        later = await raised(factory.open(locale=LOCALE))
        return error, later, await factory.drain(time.monotonic() + 1)

    error, later, faults = run(scenario())
    assert reason_of(error) == ("failed", "abnormal_end")
    assert reason_of(later) == ("refused", "retirement_failed")
    assert len(faults) == 1


# @spec SESS-OPEN-004
@pytest.mark.engine
def test_the_shutdown_message_is_cores_own():
    """Core's engine rejects the admission call with the message the factory
    matches, its client raises it as the exception's only argument, and
    ``generate()`` keeps that exception as its error's cause."""
    import queue
    from concurrent.futures import Future

    from vllm.v1.engine import core, core_client

    from vllm_nemotron_asr_streaming.session.factory import ENGINE_SHUTDOWN_MESSAGE

    outputs: queue.Queue = queue.Queue()
    engine = SimpleNamespace(
        shutdown_state=core.EngineShutdownState.SHUTTING_DOWN, output_queue=outputs
    )
    assert core.EngineCoreProc._reject_utility_in_shutdown(engine, 0, 7, "admit_stream")
    _, sent = outputs.get_nowait()
    reply: Future = Future()
    core_client._process_utility_output(sent.utility_output, {7: reply})
    answer = reply.exception()
    assert type(answer) is Exception and answer.args == (ENGINE_SHUTDOWN_MESSAGE,)

    # ``generate()`` raises it as the cause of its own error, which the factory
    # reads as the refusal.
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_nemotron_asr_streaming.session.factory import _refusal_reason

    async def add_request(*args, **kwargs):
        raise answer

    client = SimpleNamespace(add_request=add_request, log_requests=False)

    async def generate():
        async for _ in AsyncLLM.generate(client, None, None, "a-request"):
            pass

    assert _refusal_reason(run(raised(generate()))) == "engine_shutting_down"


# @spec SESS-OPEN-005, SESS-OWN-002
@pytest.mark.engine
@pytest.mark.parametrize("where", ["before-admission", "during-admission"])
def test_open_maps_engine_death_before_the_first_read(build, where):
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        if where == "before-admission":
            engine, factory = build(FakeEngine(admission=EngineDeadError()))
            error = await raised(factory.open(locale=LOCALE))
        else:
            engine, factory = build(FakeEngine(admission="hang"))
            task = asyncio.ensure_future(raised(factory.open(locale=LOCALE)))
            await wait_until(engine.admitting)
            engine.kill()
            error = await task
        return factory, error, await factory.drain(time.monotonic() + 1)

    factory, error, faults = run(scenario())
    assert reason_of(error) == ("failed", "engine_dead")
    assert factory.sessions == {}
    assert faults == [], "engine death establishes retirement"


# @spec SESS-OPEN-005, SESS-OWN-002
@pytest.mark.engine
@pytest.mark.parametrize("kind", ["engine-faulted", "normal-end", "validation"])
def test_open_maps_other_ends_before_the_first_read_to_abnormal_end(build, kind):
    """``EngineFaultedError`` (core's admission check during fault-tolerance
    recovery), a normal end (core admitted the stream and ended it before the
    first read) and a validation error all end the task before the first read:
    ``open`` removes the record and raises ``abnormal_end``."""
    import vllm.exceptions as ve

    admission = {
        "engine-faulted": ve.EngineFaultedError(),
        "normal-end": "end",
        "validation": ve.VLLMValidationError("refused parameters"),
    }[kind]

    async def scenario():
        engine, factory = build(FakeEngine(admission=admission))
        error = await raised(factory.open(locale=LOCALE))
        return engine, factory, error

    engine, factory, error = run(scenario())
    assert reason_of(error) == ("failed", "abnormal_end")
    assert factory.sessions == {}
    assert engine.inputs == []


# @spec SESS-OPEN-006, SESS-OWN-002
@pytest.mark.engine
def test_cancelled_open_whose_task_never_started_drops_the_record(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build()
        gate = Gate()
        tasks.hold_next(gate)
        opening = asyncio.ensure_future(factory.open(locale=LOCALE))
        await wait_until(lambda: tasks.tasks)
        assert len(factory.sessions) == 1, "the record precedes the task"
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        sessions = dict(factory.sessions)
        await tasks.settled()
        return engine, factory, tasks, sessions

    engine, factory, tasks, sessions = run(scenario())
    assert sessions == {}, "removed at once"
    assert engine.generate_calls == [], "the generate() task never ran"
    assert len(tasks.tasks) == 1, "no cleanup task was started"


# @spec SESS-OPEN-006, SESS-OWN-003
@pytest.mark.engine
def test_cancelled_open_hands_a_started_task_to_one_cleanup(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(admission="hang"))
        caller_id = await orphan(factory, engine)
        await factory.drain(time.monotonic() + 1)
        await tasks.settled()
        return engine, factory, tasks, caller_id

    engine, factory, tasks, caller_id = run(scenario())
    assert engine.aborted == [caller_id], "the task's cancellation sent the abort"
    assert engine.held == set()
    assert caller_id not in factory.sessions
    assert len(tasks.tasks) == 2, "the generate() task and exactly one cleanup task"


# ----------------------------------------------------------- ownership


# @spec SESS-OWN-001
@pytest.mark.engine
def test_record_is_accepted_after_the_first_read(build):
    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        return factory.sessions[engine.last_id()].admission, lease

    state, _ = run(scenario())
    assert state == "accepted"


# @spec SESS-OWN-001
@pytest.mark.engine
def test_record_is_refused_after_an_admission_refusal(build):
    async def scenario():
        engine, factory = build(FakeEngine(admission="active_limit"))
        records = []
        engine.on_generate_started = lambda call: records.append(
            factory.sessions[call.request_id]
        )
        await raised(factory.open(locale=LOCALE))
        return records

    (record,) = run(scenario())
    assert record.admission == "refused"


# @spec SESS-OWN-001, SESS-OWN-002
@pytest.mark.engine
def test_record_stays_pending_when_cancelled_before_either_signal(build):
    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        gate = engine.hold_abort()
        caller_id = await orphan(factory, engine)
        await wait_until(lambda: gate.entered.is_set())
        state = factory.sessions[caller_id].admission
        kept = caller_id in factory.sessions
        gate.release()
        await factory.drain(time.monotonic() + 1)
        return state, kept, caller_id in factory.sessions

    state, kept, after = run(scenario())
    assert state == "pending"
    assert kept, "the record stays while the task is ending"
    assert not after, "removed once the task ended"


# @spec SESS-OWN-001
@pytest.mark.engine
def test_record_stays_pending_when_the_task_fails_before_either_signal(build):
    from vllm.v1.engine.exceptions import EngineDeadError

    async def scenario():
        engine, factory = build(FakeEngine(admission=EngineDeadError()))
        records = []
        engine.on_generate_started = lambda call: records.append(
            factory.sessions[call.request_id]
        )
        await raised(factory.open(locale=LOCALE))
        return records

    (record,) = run(scenario())
    assert record.admission == "pending"


# @spec SESS-OWN-003
@pytest.mark.engine
def test_cleanup_awaits_the_task_without_a_deadline_and_cancels_nothing(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(admission="hang"))
        gate = engine.hold_abort()
        caller_id = await orphan(factory, engine)
        await wait_until(lambda: gate.entered.is_set())
        await asyncio.sleep(0.2)
        early = await factory.drain(time.monotonic() + 0.05)
        still_owned = caller_id in factory.sessions
        gate.release()
        late = await factory.drain(time.monotonic() + 2)
        await tasks.settled()
        return engine, factory, tasks, caller_id, early, still_owned, late

    engine, factory, tasks, caller_id, early, still_owned, late = run(scenario())
    assert early == [] and still_owned, "the wait outlives any short bound"
    assert late == [] and caller_id not in factory.sessions
    assert engine.interrupted_aborts == [], "the cleanup cancelled the task"
    assert engine.aborted == [caller_id]
    assert len(tasks.tasks) == 2


# @spec SESS-OWN-003, SESS-REL-003
@pytest.mark.engine
def test_cancelled_release_starts_exactly_one_cleanup(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine())
        lease = await factory.open(locale=LOCALE)
        gate = engine.hold_abort(lease.caller_id)
        # The cancellation is requested; the abort send is held, and the
        # caller's bound cancels ``abort`` (the lease stays ``aborted``).
        aborting = asyncio.ensure_future(lease.abort())
        await wait_until(gate.entered.is_set)
        aborting.cancel()
        await asyncio.gather(aborting, return_exceptions=True)
        release = asyncio.ensure_future(lease.release())
        await asyncio.sleep(0.02)
        assert not release.done()
        release.cancel()
        with pytest.raises(asyncio.CancelledError):
            await release
        owned = lease.caller_id in factory.sessions
        gate.release()
        await factory.drain(time.monotonic() + 1)
        await tasks.settled()
        return engine, factory, tasks, lease, owned

    engine, factory, tasks, lease, owned = run(scenario())
    assert owned
    assert lease.caller_id not in factory.sessions
    assert len(tasks.tasks) == 2, "the generate() task and exactly one cleanup task"
    assert engine.interrupted_aborts == []


# @spec SESS-OWN-004
@pytest.mark.engine
def test_drain_waits_to_the_deadline_keeps_tasks_and_clears_faults(build):
    async def scenario():
        engine, factory = build(FakeEngine(admission="hang"))
        engine.hold_abort()
        caller_id = await orphan(factory, engine)
        started = time.monotonic()
        early = await factory.drain(started + 0.05)
        waited = time.monotonic() - started
        owned_after_early = caller_id in factory.sessions
        # The engine dies while the orphan's abort send is held: its task ends
        # with EngineDeadError that no caller receives (SESS-OWN-009).
        engine.kill()
        first = await factory.drain(time.monotonic() + 2)
        second = await factory.drain(time.monotonic() + 2)
        return early, waited, owned_after_early, first, second, dict(factory.sessions)

    early, waited, owned, first, second, remaining = run(scenario())
    from vllm.v1.engine.exceptions import EngineDeadError

    assert early == [] and 0.04 <= waited < 0.5, "returns at the deadline"
    assert owned, "a still-running cleanup stays owned"
    assert len(first) == 1 and isinstance(first[0], EngineDeadError)
    assert second == [], "faults are cleared by drain"
    assert remaining == {}


# @spec SESS-OWN-005
@pytest.mark.engine
def test_teardown_all_closes_synchronously_and_returns_cancelled_tasks(build):
    async def scenario():
        engine, factory = build()
        leases = [await factory.open(locale=LOCALE) for _ in range(2)]
        tasks = factory.teardown_all()
        # Closed before returning: no await has happened since the call.
        error = await raised(factory.open(locale=LOCALE))
        assert isinstance(tasks, set) and len(tasks) >= 2
        assert all(isinstance(t, asyncio.Task) for t in tasks)
        await asyncio.gather(*tasks, return_exceptions=True)
        assert all(t.done() for t in tasks)
        return engine, error, leases

    engine, error, _ = run(scenario())
    assert reason_of(error) == ("failed", "cancelled")
    assert engine.held == set()


# @spec SESS-OWN-005
@pytest.mark.engine
def test_teardown_all_returns_cleanup_tasks_too(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(admission="hang"))
        engine.hold_abort()
        await orphan(factory, engine)
        await wait_until(lambda: len(tasks.tasks) == 2)
        returned = factory.teardown_all()
        await asyncio.gather(*returned, return_exceptions=True)
        return tasks, returned

    tasks, returned = run(scenario())
    assert set(tasks.tasks) <= returned
    assert all(t.done() for t in returned)


# @spec SESS-OWN-006
@pytest.mark.engine
def test_closed_factory_refuses_open_and_lease_calls(build):
    async def scenario():
        _, factory = build()
        lease = await factory.open(locale=LOCALE)
        factory.teardown_all()
        outcomes = {}
        for name, call in {
            "open": lambda: factory.open(locale=LOCALE),
            "open-bad-locale": lambda: factory.open(locale="xx-XX"),
            "feed": lambda: lease.feed(audio(10), on_accepted=lambda n: None),
            "update_locale": lambda: lease.update_locale(LOCALE),
            "flush": lambda: lease.flush(),
            "abort": lambda: lease.abort(),
            "finish": lambda: lease.finish(),
            "release": lambda: lease.release(),
        }.items():
            outcomes[name] = await raised(call())
        assert lease.teardown() is None  # exempt
        return outcomes

    for name, error in run(scenario()).items():
        assert reason_of(error) == ("failed", "cancelled"), name


# @spec SESS-OWN-006
@pytest.mark.engine
def test_cancelled_pending_open_after_close_starts_no_cleanup(build):
    async def scenario():
        tasks = PluginTasks()
        engine, factory = build(FakeEngine(admission="hang"))
        opening = asyncio.ensure_future(factory.open(locale=LOCALE))
        await wait_until(lambda: engine.generate_calls)
        returned = factory.teardown_all()
        opening.cancel()
        try:
            await opening
        except BaseException:  # noqa: BLE001 - cancelled or SessionFailed
            pass
        await asyncio.gather(*returned, return_exceptions=True)
        await asyncio.sleep(0.02)
        return tasks

    tasks = run(scenario())
    assert len(tasks.tasks) == 1, "only the generate() task; no cleanup task"


# @spec SESS-OWN-007
@pytest.mark.engine
def test_cancelled_tasks_have_their_exceptions_retrieved(build):
    async def scenario():
        engine, factory = build()
        lease = await factory.open(locale=LOCALE)
        engine.fail_abort(RuntimeError("late"), lease.caller_id)
        tasks = factory.teardown_all()
        await asyncio.wait(tasks, timeout=1)
        assert all(t.done() for t in tasks)
        # Failed with the RuntimeError instead of cancelling: if nothing
        # retrieved it, the loop reports "never retrieved" when it is freed.
        del tasks, lease
        gc.collect()
        await asyncio.sleep(0.01)
        gc.collect()

    reports = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, ctx: reports.append(ctx.get("message", ""))
        )
        await scenario()

    run(main())
    assert not [r for r in reports if "never retrieved" in r], reports
