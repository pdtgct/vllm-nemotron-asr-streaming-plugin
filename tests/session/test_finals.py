# SPDX-License-Identifier: Apache-2.0
"""Utterance finals through a lease (oracle T4 of the utterance finals design:
the forced EOU, the time base, the stream options and the report contract).

Every test drives a lease through ``support.fake_engine.FakeEngine`` with
scripted ``token_ids`` and ``token_values`` rows over the synthetic vocabulary
(``support.vocab``), so all of them are ``engine`` tier. The segment rules
themselves are in ``test_segments``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from support.fake_engine import (
    FakeEngine,
    Park,
    make_hf_config,
    make_model_config,
    run,
    unit_of,
)
from support.vocab import ids

from vllm_nemotron_asr_streaming.session import EndpointingOptions
from vllm_nemotron_asr_streaming.session.options import (
    ENDPOINT_POLICY_KEY,
    LABEL_CONFIDENCE_KEY,
)

pytestmark = pytest.mark.engine

LOCALE = "en-US"
FRAME = 1280
D = 80


def audio(n: int, start: int = 0) -> np.ndarray:
    return ((np.arange(start, start + n, dtype=np.float32) + 1.0) / 1e6).astype(
        np.float32
    )


async def opened(build, engine, *, lookahead=0, **options):
    _, factory = build(engine, make_hf_config(lookahead=lookahead))
    lease = await factory.open(locale=LOCALE, **options)
    return factory, lease


async def feed(lease, samples, **kw):
    return await lease.feed(samples, on_accepted=lambda n: None, **kw)


def eou(engine) -> int:
    return engine.blank + 3


def labelled(pieces, frames, *, conf=0.5, eou_id=None):
    """A ``Park`` of ``pieces`` on ``frames``, with an EOU when ``eou_id``."""
    label_ids = ids(*pieces) + ((eou_id,) if eou_id is not None else ())
    values = tuple((conf, float(f)) for f in frames)
    return Park(label_ids, values=values)


# ------------------------------------------------------------- forced EOU


@pytest.fixture
def forced(build):
    """Lookahead 3 (320 ms, U = 5,120): one regular unit, then a forced EOU
    with m = 1,500 buffered samples. The padded unit's labels on frames 0, 1
    and 2 meet b = 2."""

    async def scenario():
        engine = FakeEngine(
            outcomes=[
                labelled(("▁hello",), (3,)),
                labelled(("▁good", "▁day", "▁world"), (0, 1, 2)),
            ]
        )
        _, lease = await opened(build, engine, lookahead=3, word_time_offsets=True)
        sent = audio(5120 + 1500)
        reports = await feed(lease, sent, force_segment=True)
        return engine, lease, sent, reports

    return run(scenario())


# @spec SESS-SEG-007, SESS-IN-002
def test_forced_padding_header_and_samples(forced):
    engine, _, sent, _ = forced
    assert len(engine.inputs) == 2
    regular, padded = (unit_of(i) for i in engine.inputs)
    assert padded.final_tail == 0
    assert padded.valid_samples == regular.valid_samples == 5120
    assert np.array_equal(padded.samples[:1500], sent[5120:])
    assert not padded.samples[1500:].any(), "U − m zeros"
    assert padded.samples.shape[0] - 1500 == 5120 - 1500
    assert (padded.version, padded.reserved) == (3, 0)


# @spec SESS-SEG-007, SESS-SEG-004
def test_forced_final_keeps_labels_before_b(forced):
    _, lease, _, reports = forced
    assert [(r.text, r.reason) for r in reports] == [
        ("hello", None),
        ("hello good day", None),
        ("hello good day", "forced"),
    ]
    final = reports[-1]
    assert final.processed_samples == 5120 + 1500, "padding is not counted"
    assert lease._segmenter.processed_samples == 5120 + 1500, "O = m, not b"
    assert [(w.word, w.start_ms) for w in final.words] == [
        ("hello", 3 * D),
        ("good", 4 * D),
        ("day", 5 * D),
    ]


# @spec SESS-SEG-007
def test_a_forced_eou_with_nothing_buffered_sends_no_padded_unit(build):
    async def scenario():
        engine = FakeEngine(outcomes=[labelled(("▁hello",), (0,))])
        _, lease = await opened(build, engine)
        reports = await feed(lease, audio(FRAME), force_segment=True)
        return engine, reports

    engine, reports = run(scenario())
    assert len(engine.inputs) == 1
    assert [(r.text, r.reason) for r in reports] == [
        ("hello", None),
        ("hello", "forced"),
    ]


# @spec SESS-SEG-007
def test_an_empty_forced_report_advances_the_generation(build):
    async def scenario():
        engine = FakeEngine(default=Park())
        _, lease = await opened(build, engine)
        first = await feed(lease, audio(0), force_segment=True)
        second = await feed(lease, audio(FRAME), force_segment=True)
        return engine, first, second

    engine, first, second = run(scenario())
    assert len(engine.inputs) == 1
    assert [(r.reason, r.text, r.generation) for r in first + second] == [
        ("forced", "", 0),
        ("forced", "", 1),
    ]


# @spec SESS-SEG-007
def test_a_force_on_an_empty_append_pads_an_earlier_remainder(build):
    async def scenario():
        engine = FakeEngine(outcomes=[labelled(("▁hello",), (0,))])
        _, lease = await opened(build, engine)
        assert await feed(lease, audio(700)) == []
        assert engine.inputs == []
        reports = await feed(lease, audio(0), force_segment=True)
        return engine, lease, reports

    engine, lease, reports = run(scenario())
    (padded,) = (unit_of(i) for i in engine.inputs)
    assert padded.valid_samples == FRAME and not padded.samples[700:].any()
    assert [(r.text, r.reason) for r in reports] == [
        ("hello", None),
        ("hello", "forced"),
    ]
    assert reports[-1].processed_samples == 700
    assert lease._segmenter.processed_samples == 700


# @spec SESS-SEG-007
def test_a_force_before_the_first_unit_then_ordinary_units(build):
    """The padded unit is the stream's first unit; the next regular unit is
    a later unit, and the origin counts the padded unit's 100 real samples,
    so its frame 2 sits at floor(100 / 1280) + 2 = 2: behind the audio's
    frame 2.08, never ahead of it."""

    async def scenario():
        engine = FakeEngine(
            outcomes=[
                labelled(("▁hello", "▁world"), (0, 1)),
                labelled(("▁good",), (2,)),
            ]
        )
        _, lease = await opened(build, engine, lookahead=3, word_time_offsets=True)
        first = await feed(lease, audio(100), force_segment=True)
        later = await feed(lease, audio(5120, start=100))
        final = await lease.flush()
        return lease, first, later, final

    lease, first, later, final = run(scenario())
    assert [(r.text, r.reason) for r in first] == [("hello", None), ("hello", "forced")]
    assert [r.text for r in later] == [" good"]
    assert final.text == " good" and final.reason == "terminal"
    assert final.words[0].start_ms == 2 * D
    assert final.processed_samples == 5220


# @spec SESS-SEG-007
def test_a_force_on_every_20_ms_append_at_1120_ms(build):
    """Lookahead 13 (1,120 ms units): every 20 ms append with a force pads,
    each final covers all audio sent, and after any number of padded forces
    a word time never leads the audio position and lags it by less than one
    frame: the origin counts samples, so no residue accumulates."""
    appends = 12
    step = 320

    async def scenario():
        engine = FakeEngine(default=labelled(("▁good",), (0,)))
        _, lease = await opened(build, engine, lookahead=13, word_time_offsets=True)
        finals = []
        for k in range(appends):
            reports = await feed(lease, audio(step, start=k * step), force_segment=True)
            finals.append(reports[-1])
        return engine, finals

    engine, finals = run(scenario())
    assert len(engine.inputs) == appends, "every force pads"
    for j, final in enumerate(finals):
        assert final.reason == "forced"
        assert final.text == ("good" if j == 0 else " good")
        assert final.processed_samples == (j + 1) * step
        (word,) = final.words
        audio_ms = j * step // 16
        assert word.start_ms == (j * step // 1280) * D
        assert 0 <= audio_ms - word.start_ms < D


# ------------------------------------------------------------- time base


# @spec SESS-SEG-004, SESS-SEG-008, SESS-FLUSH-002
def test_a_stream_that_ends_before_its_first_ordinary_unit(build):
    async def scenario():
        engine = FakeEngine(outcomes=[labelled(("▁hello",), (0,))])
        _, lease = await opened(build, engine, word_time_offsets=True)
        await feed(lease, audio(500))
        return engine, await lease.flush()

    engine, final = run(scenario())
    (tail,) = (unit_of(i) for i in engine.inputs)
    assert tail.final_tail == 1 and tail.valid_samples == 500
    assert (final.reason, final.text, final.processed_samples) == (
        "terminal",
        "hello",
        500,
    ), "O counts the final tail's valid samples, not n_u · s"
    assert final.processed_samples / 16000 == 0.03125, "audio_processed"
    assert [(w.word, w.start_ms) for w in final.words] == [("hello", 0)]


# @spec SESS-SEG-004, SESS-FLUSH-002
def test_a_final_tail_of_100_samples_yields_no_frame(build):
    """80 ms: after one unit, a final tail of 100 samples commits no mel frame
    and yields no encoder frame (``n_u = 0``). Its empty report reads no rows
    and ``O`` still advances by its 100 valid samples."""

    async def scenario():
        engine = FakeEngine(
            outcomes=[labelled(("▁hello",), (0,)), Park((), park_token=False)]
        )
        _, lease = await opened(build, engine, word_time_offsets=True)
        await feed(lease, audio(FRAME + 100))
        final = await lease.flush()
        return engine, lease, final

    engine, lease, final = run(scenario())
    units = [unit_of(i) for i in engine.inputs]
    assert [(u.final_tail, u.valid_samples) for u in units] == [(0, FRAME), (1, 100)]
    assert lease._timebase.final_tail(100) == 0
    assert (final.reason, final.text) == ("terminal", "hello")
    assert final.processed_samples == FRAME + 100
    assert lease._segmenter.processed_samples == FRAME + 100


# @spec SESS-SEG-003, SESS-SEG-004
def test_a_label_on_a_final_tail_of_100_samples_fails_the_stream(build):
    async def scenario():
        engine = FakeEngine(
            outcomes=[labelled(("▁hello",), (0,)), labelled(("▁world",), (0,))]
        )
        _, lease = await opened(build, engine)
        await feed(lease, audio(FRAME + 100))
        try:
            await lease.flush()
        except Exception as error:  # noqa: BLE001
            return error
        return None

    error = run(scenario())
    assert getattr(error, "reason", None) == "abnormal_end", repr(error)


# @spec SESS-SEG-004
def test_an_empty_report_reads_no_rows(build):
    async def scenario():
        engine = FakeEngine(default=Park((), park_token=False))
        _, lease = await opened(build, engine)
        reports = await feed(lease, audio(FRAME * 3))
        return lease, reports

    lease, reports = run(scenario())
    assert reports == []
    assert lease._segmenter.processed_samples == FRAME * 3


# @spec SESS-SEG-003
def test_a_label_frame_outside_the_unit_fails_the_stream(build):
    async def scenario():
        engine = FakeEngine(outcomes=[labelled(("▁hello",), (1,))])
        _, lease = await opened(build, engine)
        try:
            await feed(lease, audio(FRAME))
        except Exception as error:  # noqa: BLE001
            return error
        return None

    error = run(scenario())
    assert getattr(error, "reason", None) == "abnormal_end", repr(error)


# @spec SESS-SEG-002, SESS-WORD-002
def test_a_model_boundary_closes_a_segment_with_words(build):
    async def scenario():
        engine = FakeEngine()
        engine.outcomes = [
            labelled(("▁hello",), (0,), conf=0.25, eou_id=eou(engine)),
            labelled(("▁world",), (0,)),
        ]
        _, lease = await opened(build, engine, word_time_offsets=True)
        reports = await feed(lease, audio(FRAME * 2))
        return reports, await lease.flush()

    reports, final = run(scenario())
    assert [(r.text, r.reason, r.generation) for r in reports] == [
        ("hello", "model", 0),
        (" world", None, 1),
    ]
    (word,) = reports[0].words
    assert (word.word, word.start_ms, word.end_ms) == ("hello", 0, 0)
    assert word.confidence == pytest.approx(0.25)
    assert reports[1].words is None
    assert final.text == " world" and final.words[0].start_ms == D


# @spec SESS-SEG-015, SESS-FAC-006
def test_open_strips_and_lowercases_text_and_words(build):
    async def scenario():
        engine = FakeEngine()
        engine.outcomes = [labelled(("▁ΟΣ", "Α", "."), (0, 0, 0))]
        _, lease = await opened(
            build, engine, strip_punctuation=True, word_time_offsets=True
        )
        reports = await feed(lease, audio(FRAME))
        return reports, await lease.flush()

    reports, final = run(scenario())
    assert [r.text for r in reports] == ["οσα"]
    assert final.text == "οσα"
    assert [w.word for w in final.words] == ["οσα"]


# @spec SESS-SEG-012, SESS-FAC-006
@pytest.mark.parametrize("leading_space, text", [(True, "   world"), (False, "world")])
def test_open_passes_leading_space(build, leading_space, text):
    async def scenario():
        engine = FakeEngine()
        engine.outcomes = [
            labelled(("▁hello",), (0,), eou_id=eou(engine)),
            labelled(("▁", "▁", "▁world"), (0, 0, 0)),
        ]
        _, lease = await opened(build, engine, leading_space=leading_space)
        return await feed(lease, audio(FRAME * 2))

    reports = run(scenario())
    assert [(r.text, r.reason) for r in reports] == [
        ("hello", "model"),
        (text, None),
    ]


# ---------------------------------------------------------------- options


def sampling(engine):
    (call,) = engine.generate_calls
    return call.sampling_params


NAN = float("nan")


# @spec SESS-EP-002, SESS-EP-004, SESS-EP-005, SESS-ENG-013
@pytest.mark.parametrize(
    "options, words, window",
    [
        (None, False, 10),
        (EndpointingOptions(stop_history_ms=0), False, 10),
        # Half-up rounding to the nearest frame: 100 -> 1, 120 -> 2,
        # 4480 -> 56, 4500 -> 56, 5159 -> 64.
        (EndpointingOptions(stop_history_ms=100), False, 1),
        (EndpointingOptions(stop_history_ms=120), False, 2),
        (EndpointingOptions(stop_history_ms=4480), True, 56),
        (EndpointingOptions(stop_history_ms=4500), True, 56),
        (EndpointingOptions(stop_history_ms=5159), False, 64),
        (EndpointingOptions(stop_history_ms=1.0), False, 1),
        # The other five fields are accepted and ignored whatever their value.
        (
            EndpointingOptions(
                stop_history_ms=240,
                stop_threshold=0.5,
                start_history_ms=-3,
                start_threshold=NAN,
                early_stop_history_ms=160,
                early_stop_threshold=7.0,
            ),
            True,
            3,
        ),
        (SimpleNamespace(stop_history_ms=None, stop_threshold="x"), False, 10),
    ],
)
def test_open_options_reach_the_stream_extra_args(build, options, words, window):
    async def scenario():
        engine = FakeEngine()
        _, lease = await opened(
            build, engine, endpointing=options, word_time_offsets=words
        )
        await lease.flush()
        return engine

    params = sampling(run(scenario()))
    assert params.detokenize is False
    assert params.extra_args[ENDPOINT_POLICY_KEY] == {
        "mode": "window",
        "window_frames": window,
    }
    assert params.extra_args.get(LABEL_CONFIDENCE_KEY, False) is words


# @spec SESS-EP-004
@pytest.mark.parametrize(
    "options, code",
    [
        (EndpointingOptions(stop_history_ms=-80), "invalid_config_field"),
        (EndpointingOptions(stop_history_ms=-1), "invalid_config_field"),
        (EndpointingOptions(stop_history_ms=NAN), "invalid_config_field"),
        (SimpleNamespace(stop_history_ms="800"), "invalid_config_field"),
        (SimpleNamespace(stop_history_ms=True), "invalid_config_field"),
        (EndpointingOptions(stop_history_ms=5160), "unsupported_capability"),
        (EndpointingOptions(stop_history_ms=10**9), "unsupported_capability"),
    ],
)
def test_refused_endpointing_names_the_riva_field(build, options, code):
    async def scenario():
        engine = FakeEngine()
        _, factory = build(engine)
        try:
            await factory.open(locale=LOCALE, endpointing=options)
        except Exception as error:  # noqa: BLE001
            return engine, factory, error
        return engine, factory, None

    engine, factory, error = run(scenario())
    assert getattr(error, "session_error", None) == "refused", repr(error)
    assert error.reason == "endpointing"
    assert (error.field, error.code) == ("stop_history", code)
    assert engine.generate_calls == [] and factory.sessions == {}


# @spec SESS-EP-002
@pytest.mark.parametrize("ms, window", [(810, 10), (100, 1), (4500, 56), (5159, 64)])
def test_the_server_default_rounds_to_the_nearest_frame(build, ms, window):
    _, factory = build(default_stop_history_ms=ms)
    assert factory.default_window_frames == window


# @spec SESS-EP-002
@pytest.mark.parametrize("ms", [5160, 0, -80, True, "soon", NAN])
def test_a_server_default_outside_the_window_is_refused_at_startup(build, ms):
    with pytest.raises(ValueError, match="stop_history"):
        build(default_stop_history_ms=ms)


# @spec SESS-EP-002
def test_a_disabled_default_sends_no_policy_unless_the_stream_sets_one(build):
    async def scenario():
        engine = FakeEngine()
        _, factory = build(engine, default_stop_history_ms="disabled")
        plain = await factory.open(locale=LOCALE)
        await plain.flush()
        chosen = await factory.open(
            locale=LOCALE, endpointing=EndpointingOptions(stop_history_ms=160)
        )
        await chosen.flush()
        return engine

    engine = run(scenario())
    first, second = (call.sampling_params for call in engine.generate_calls)
    assert first.extra_args is None
    assert second.extra_args[ENDPOINT_POLICY_KEY]["window_frames"] == 2


# ------------------------------------------------------- the real reader


# @spec SESS-TOK-001
def test_the_vocabulary_reader_reads_the_served_tokenizer(monkeypatch):
    from support.finals import SERVED_BLANK, served

    _, vocab = served()
    transformers = pytest.importorskip("transformers")
    from huggingface_hub import try_to_load_from_cache
    from support.finals import SERVED_REPO, SERVED_REVISION

    # The session conftest replaces the factory's reader with the synthetic
    # vocabulary; undo it (and the layout patch, unused here) to read for real.
    monkeypatch.undo()
    from vllm_nemotron_asr_streaming.session.factory import (
        _vocabulary as real_vocabulary,
    )

    path = try_to_load_from_cache(
        SERVED_REPO, "tokenizer.json", revision=SERVED_REVISION
    )
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=path)
    import vllm.tokenizers

    monkeypatch.setattr(
        vllm.tokenizers, "cached_tokenizer_from_config", lambda config: tokenizer
    )
    hf = make_hf_config(blank=SERVED_BLANK)
    read = real_vocabulary(make_model_config(hf))
    assert read.blank == SERVED_BLANK
    assert read.kinds == vocab.kinds and read.lead == vocab.lead
    assert read.follow == vocab.follow


# --------------------------------------------------------- review fixes


def failed_feed(build, outcomes, samples=FRAME):
    async def scenario():
        engine = FakeEngine(outcomes=outcomes)
        _, lease = await opened(build, engine)
        try:
            await feed(lease, audio(samples))
        except Exception as error:  # noqa: BLE001
            return engine, lease, error
        return engine, lease, None

    return run(scenario())


# @spec SESS-SEG-003
def test_an_output_with_rows_and_no_tokens_fails_the_stream(build):
    from support.fake_engine import Text

    engine, lease, error = failed_feed(
        build, [[Text((), values=((0.5, 0.0),)), Park(ids("▁hello"))]]
    )
    assert getattr(error, "reason", None) == "abnormal_end", repr(error)
    assert lease.state == "failed"


# @spec SESS-SEG-003
def test_split_outputs_with_opposite_row_errors_fail_the_stream(build):
    """One row too many on the first output and one too few on the second add
    up; each output is checked on its own, so no row moves to another label."""
    from support.fake_engine import Text

    engine, lease, error = failed_feed(
        build,
        [
            [
                Text(ids("▁hello"), values=((0.5, 0.0), (0.5, 0.0))),
                Park(ids("▁world"), misaligned=True),
            ]
        ],
    )
    assert getattr(error, "reason", None) == "abnormal_end", repr(error)


# @spec SESS-SEG-003, SESS-SEG-005
def test_a_label_after_the_eou_token_fails_the_stream(build):
    async def scenario():
        engine = FakeEngine()
        engine.outcomes = [Park(ids("▁hello") + (eou(engine),) + ids("▁world"))]
        _, lease = await opened(build, engine)
        try:
            await feed(lease, audio(FRAME))
        except Exception as error:  # noqa: BLE001
            return error
        return None

    error = run(scenario())
    assert getattr(error, "reason", None) == "abnormal_end", repr(error)


# @spec SESS-SEG-004, SESS-SEG-008
@pytest.mark.parametrize("tail", [5119, 2560, 1120, 960])
def test_a_later_final_tail_accepts_labels_on_every_frame_it_commits(build, tail):
    """320 ms: after one unit, the final tail of ``tail`` samples yields
    ``n_u = g(9 + floor(tail / 160)) − 2`` encoder frames (4, 2, 1, 1); a
    label on its last frame is valid."""
    n_u = {5119: 4, 2560: 2, 1120: 1, 960: 1}[tail]

    async def scenario():
        engine = FakeEngine(outcomes=[Park(), labelled(("▁hello",), (n_u - 1,))])
        _, lease = await opened(build, engine, lookahead=3, word_time_offsets=True)
        await feed(lease, audio(5120 + tail))
        return await lease.flush()

    final = run(scenario())
    assert final.text == "hello"
    assert final.words[0].start_ms == (4 + n_u - 1) * D


# @spec SESS-SEG-013
def test_a_model_boundary_in_the_last_unit_of_a_forced_feed_comes_first(build):
    async def scenario():
        engine = FakeEngine()
        engine.outcomes = [labelled(("▁hello",), (0,), eou_id=eou(engine))]
        _, lease = await opened(build, engine)
        reports = await feed(lease, audio(FRAME), force_segment=True)
        return engine, reports

    engine, reports = run(scenario())
    assert len(engine.inputs) == 1, "m = 0: no padded unit"
    assert [(r.generation, r.text, r.reason) for r in reports] == [
        (0, "hello", "model"),
        (1, "", "forced"),
    ]


# @spec SESS-FAC-009
def test_a_model_without_token_value_names_is_refused():
    from vllm_nemotron_asr_streaming.session import create_session_factory

    config = make_model_config(make_hf_config())
    del config.token_value_names
    with pytest.raises(TypeError, match="token_values"):
        create_session_factory(FakeEngine(), config)


# @spec SESS-FAC-009
@pytest.mark.parametrize("columns", [("confidence",), ("frame",), ("other", "frame")])
def test_a_missing_value_column_is_refused(build, columns):
    with pytest.raises(TypeError, match="token_values column"):
        build(value_columns=columns)


# @spec SESS-FAC-009
def test_value_columns_are_read_by_their_declared_position(build):
    """Columns ``(frame, confidence)``: the session reads each by name."""

    async def scenario():
        engine = FakeEngine(outcomes=[Park(ids("▁hello"), values=((0.0, 0.25),))])
        _, factory = build(engine, value_columns=("frame", "confidence"))
        lease = await factory.open(locale=LOCALE, word_time_offsets=True)
        await feed(lease, audio(FRAME))
        return await lease.flush()

    final = run(scenario())
    (word,) = final.words
    assert (word.word, word.start_ms) == ("hello", 0)
    assert word.confidence == pytest.approx(0.25)
