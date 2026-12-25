# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of step 3a's packing, envelope rules and session.

* ``plan_call`` gives every call's decoded frames, ring and left counter as
  ``buffered_call`` moves them, at every table geometry: the session times
  labels from it without reading the page.
* The packer frames a live stream as ``C + R``, then ``C``, then the held
  remainder; a file as NeMo's script frames it, with exactly one final call,
  also when the file ends on a call boundary.
* The host envelope rules (``envelope_rule_fault``).
* The session: label times on the decoded-frame origin (OR-11's session
  half), words' confidences, a refused endpoint window and forced end of
  utterance, and ``transcribe_file`` sending exactly one final unit.
"""

from __future__ import annotations

import asyncio
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from parakeet_unified.test_buffered_units import _model  # noqa: E402

from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.packer import (  # noqa: E402
    ParakeetPacker,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    CARRIER_WIDTH,
    GEOMETRY_TABLE,
)

F = B.SAMPLES_PER_FRAME
DEFAULT = GEOMETRY_TABLE.index((70, 7, 7))


def _packer(geometry=(70, 7, 7)):
    return ParakeetPacker(
        geometry=B.Geometry(*geometry),
        geometry_index=GEOMETRY_TABLE.index(tuple(geometry)),
        carrier_token_id=1026,
        clock_ms=lambda: 1234,
    )


@pytest.mark.parametrize(
    "geometry", GEOMETRY_TABLE, ids=lambda g: "_".join(map(str, g))
)
def test_plan_call_moves_the_counters_as_the_buffered_call(geometry):
    model = _model()
    g = B.Geometry(*geometry)
    rng = np.random.default_rng(sum(geometry))
    for seconds in (0.05, 1.3, 2.9):
        audio = (rng.standard_normal(int(seconds * 16000)) * 0.1).astype(np.float32)
        layout = B.build_state_layout(model.cfg)
        page = torch.zeros(layout.page_size_bytes, dtype=torch.uint8)
        B.initialize_page(page, layout)
        views = B.page_views(page, layout)
        packer = _packer(geometry)
        units = packer.append(audio) + [packer.close()]
        ring = left = 0
        for unit in units:
            samples = torch.from_numpy(unit.row[7 : 7 + unit.real_samples].copy())
            record = B.buffered_call(model, g, views, samples, final=unit.final_tail)
            ring, left, n = B.plan_call(
                g, ring, left, unit.real_samples, unit.final_tail
            )
            assert n == record.n_decode == unit.n_u
            assert ring == int(views["counters"][B.RING_SAMPLES])
            assert left == int(views["counters"][B.LEFT_SAMPLES])
            assert all(0 <= f < max(n, 1) for f in record.frames)
            assert len(record.frames) == len(record.labels)


def test_live_packing_sizes_and_envelope():
    packer = _packer()
    g = B.Geometry(70, 7, 7)
    audio = np.arange(
        g.first_call_samples + 2 * g.chunk_samples + 100, dtype=np.float32
    )
    units = packer.append(audio[:5000]) + packer.append(audio[5000:])
    assert [u.real_samples for u in units] == [g.first_call_samples] + [
        g.chunk_samples
    ] * 2
    assert not any(u.final_tail for u in units)
    tail = packer.close()
    assert tail.final_tail and tail.real_samples == 100
    for unit in units + [tail]:
        assert unit.row.shape == (CARRIER_WIDTH,)
        assert list(unit.row[:7]) == [
            3,
            unit.real_samples,
            DEFAULT,
            unit.final_tail,
            0,
            0,
            1234,
        ]
        assert unit.prompt_token_ids == [1026]
    assert np.array_equal(
        units[1].row[7 : 7 + g.chunk_samples],
        audio[g.first_call_samples : g.first_call_samples + g.chunk_samples],
    )
    with pytest.raises(ValueError):
        packer.append(audio)
    with pytest.raises(ValueError):
        _packer().pad()


def test_file_units_are_built_as_they_are_taken():
    """A long file's carrier rows are built one unit at a time, so the
    session holds at most one batch of them."""
    packer = _packer((70, 1, 1))
    built = []
    make = packer._unit

    def counting(*args, **kwargs):
        built.append(1)
        return make(*args, **kwargs)

    packer._unit = counting
    units = packer.iter_file(np.zeros(16000 * 60, dtype=np.float32))
    assert built == []
    next(units)
    next(units)
    assert len(built) == 2
    with pytest.raises(ValueError, match="finished"):
        packer.append(np.zeros(1, dtype=np.float32))


def test_an_empty_close_is_one_final_unit():
    packer = _packer()
    g = B.Geometry(70, 7, 7)
    packer.append(np.zeros(g.first_call_samples, dtype=np.float32))
    tail = packer.close()
    assert tail.final_tail and tail.real_samples == 0 and tail.n_u == 7


@pytest.mark.parametrize("extra", [0, 1, 4000])
def test_a_file_has_exactly_one_final_unit(extra):
    g = B.Geometry(70, 7, 7)
    n = g.first_call_samples + 3 * g.chunk_samples + extra
    units = _packer().pack_file(np.zeros(n, dtype=np.float32))
    assert [u.final_tail for u in units] == [False] * (len(units) - 1) + [True]
    assert sum(u.real_samples for u in units) == n
    expected = B.frame_file(n, g)
    assert [(u.real_samples, u.final_tail) for u in units] == [
        (stop - start, final) for start, stop, final in expected
    ]
    if extra == 0:
        assert len(units) == 4 and units[-1].real_samples == g.chunk_samples


# ---------------------------------------------------------- envelope rules


def _header(valid, *, final=False, version=3, reserved=0.0, index=DEFAULT):
    return (
        float(version),
        float(valid),
        float(index),
        float(final),
        0.0,
        reserved,
        5.0,
    )


@pytest.mark.parametrize(
    "header, width, first, fault",
    [
        (_header(17920), 7 + 17920, True, None),
        (_header(8960), 7 + 8960, False, None),
        (_header(100, final=True), 7 + 100, False, None),
        (_header(0, final=True), 7, False, None),
        (_header(17920, version=2), 7 + 17920, True, "version 2"),
        (_header(17920, reserved=1.0), 7 + 17920, True, "slot 5"),
        (_header(17920), 7 + 17000, True, "exceed the item"),
        (_header(8960), 7 + 8960, True, "not 17920"),
        (_header(17920), 7 + 17920, False, "not 8960"),
        (_header(9000, final=True), 7 + 9000, False, "exceeds 8960"),
    ],
)
def test_the_host_envelope_rules(header, width, first, fault):
    pytest.importorskip("vllm")
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_model import (
        envelope_rule_fault,
    )

    got = envelope_rule_fault(header, width, first)
    if fault is None:
        assert got is None
    else:
        assert got is not None and fault in got, got


# ------------------------------------------------------------------ session


def _factory(engine):
    pytest.importorskip("vllm")
    from support.parakeet_harness import tiny_nemo_config
    from support.vocab import make_vocabulary

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
    )
    from vllm_nemotron_asr_streaming.parakeet_unified.session import (
        ParakeetSessionFactory,
    )

    hf = ParakeetUnifiedServingConfig(
        nemo_model_config=tiny_nemo_config(), num_asr_labels=1024, n_layers=2
    )
    return ParakeetSessionFactory(engine, hf, vocabulary=make_vocabulary(1024)), hf


@pytest.fixture
def carrier_rows(monkeypatch):
    """The engine double parses this architecture's carrier width."""
    pytest.importorskip("vllm")
    import support.fake_engine as fake_engine

    monkeypatch.setattr(fake_engine, "ROW_WIDTH", CARRIER_WIDTH)


def _engine(outcomes):
    from support.fake_engine import FakeEngine

    return FakeEngine(blank=1024, outcomes=outcomes)


def test_the_factory_declares_no_endpointing_and_refuses_a_window():
    from vllm_nemotron_asr_streaming.session.errors import SessionRefused

    factory, _ = _factory(_engine([]))
    assert factory.supports_endpointing is False
    assert factory.default_window_frames is None

    async def run():
        with pytest.raises(SessionRefused) as info:
            await factory.open(
                locale="en-US",
                endpointing=types.SimpleNamespace(stop_history_ms=800),
            )
        assert info.value.reason == "endpointing"
        assert not factory.sessions

    asyncio.run(run())


def test_label_times_follow_the_decoded_frames_and_forced_eou_is_refused(carrier_rows):
    """Two regular units and the final unit: each label's stream frame is
    the earlier units' decoded frames plus its own frame, on the 80 ms base;
    a word's confidence is its labels' mean."""
    from support.fake_engine import Finish, Park
    from support.vocab import ID

    from vllm_nemotron_asr_streaming.session.errors import SessionRefused

    hello, world = ID["▁hello"], ID["▁world"]
    engine = _engine(
        [
            Park((hello,), values=((0.25, 3.0),)),
            Park((world,), values=((0.75, 6.0),)),
            Park((hello,), values=((0.5, 2.0),)),
        ]
    )
    engine.close_outcome = Finish()
    factory, _ = _factory(engine)
    g = B.Geometry(70, 7, 7)

    async def run():
        lease = await factory.open(locale="en-US", word_time_offsets=True)
        accepted = []
        with pytest.raises(SessionRefused):
            await lease.feed(
                np.zeros(10, dtype=np.float32),
                on_accepted=accepted.append,
                force_segment=True,
            )
        assert accepted == []
        audio = np.zeros(g.first_call_samples + g.chunk_samples + 500, dtype=np.float32)
        await lease.feed(audio, on_accepted=accepted.append)
        terminal = await lease.flush()
        await lease.release()
        return terminal

    terminal = asyncio.run(run())
    words = terminal.words
    # Unit 1 decodes 7 frames, unit 2 7: stream frames 3, 7 + 6, 14 + 2.
    assert [(w.start_ms, w.end_ms) for w in words] == [
        (3 * 80, 3 * 80),
        (13 * 80, 13 * 80),
        (16 * 80, 16 * 80),
    ]
    assert [w.confidence for w in words] == [0.25, 0.75, 0.5]


def test_transcribe_file_sends_exactly_one_final_unit(carrier_rows):
    from support.fake_engine import Finish, Park

    engine = _engine([])
    engine.default = Park(())
    engine.close_outcome = Finish()
    factory, _ = _factory(engine)
    g = B.Geometry(70, 7, 7)
    n = g.first_call_samples + 40 * g.chunk_samples  # ends on a call boundary

    async def run():
        return await factory.transcribe_file(
            np.zeros(n, dtype=np.float32), locale="en-US"
        )

    result = asyncio.run(run())
    assert result.processed_samples == n
    rows = [np.asarray(i.prompt["multi_modal_data"]["audio"]) for i in engine.inputs]
    finals = [int(r[3]) for r in rows]
    assert len(rows) == 41 and finals == [0] * 40 + [1]
    assert int(rows[-1][1]) == g.chunk_samples


def test_a_packing_failure_after_a_sent_batch_fails_the_lease(
    carrier_rows, monkeypatch
):
    """A unit that cannot be built after a batch has been sent fails the
    lease with ``rejected_input`` and requests the task's cancellation."""
    from support.fake_engine import Finish, Park

    from vllm_nemotron_asr_streaming.parakeet_unified import packer as packer_mod
    from vllm_nemotron_asr_streaming.parakeet_unified.session import FILE_FEED_UNITS
    from vllm_nemotron_asr_streaming.session.errors import SessionFailed
    from vllm_nemotron_asr_streaming.session.factory import FAILED

    original = packer_mod.ParakeetPacker.iter_file

    def failing(self, samples):
        for i, unit in enumerate(original(self, samples)):
            if i == FILE_FEED_UNITS:
                raise ValueError("injected packing failure")
            yield unit

    monkeypatch.setattr(packer_mod.ParakeetPacker, "iter_file", failing)
    engine = _engine([])
    engine.default = Park(())
    engine.close_outcome = Finish()
    factory, _ = _factory(engine)
    g = B.Geometry(70, 7, 7)
    n = g.first_call_samples + (2 * FILE_FEED_UNITS) * g.chunk_samples

    async def run():
        lease = await factory.open(locale="en-US")
        with pytest.raises(SessionFailed) as info:
            await lease.transcribe(np.zeros(n, dtype=np.float32))
        assert info.value.reason == "rejected_input"
        assert isinstance(info.value.__cause__, ValueError)
        assert lease.state == FAILED
        assert lease._cancel_requested
        assert len(engine.inputs) == FILE_FEED_UNITS
        await lease.release()

    asyncio.run(run())


def test_stream_driver_feeds_units_and_reads_reports(tmp_path):
    """OR-15's driver (``engine_child._run_streams``) on a fake engine: each
    stream packs its file at its geometry and sends every unit; the reports
    before the terminal output are kept in order, per stream."""
    import asyncio
    from types import SimpleNamespace

    import numpy as np
    import soundfile
    from support import engine_child

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
        ParakeetUnifiedServingConfig,
    )

    sent: dict[str, list] = {}

    class Engine:
        model_config = SimpleNamespace(hf_config=ParakeetUnifiedServingConfig())

        async def generate(self, inputs, params, request_id):
            sent[request_id] = []
            async for item in inputs:
                sent[request_id].append(item.prompt)
                n = len(sent[request_id])
                yield SimpleNamespace(
                    finished=False,
                    outputs=[SimpleNamespace(token_ids=[n], finish_reason="stop")],
                )
            yield SimpleNamespace(
                finished=True,
                outputs=[SimpleNamespace(token_ids=[], finish_reason="stop")],
            )

    path = tmp_path / "a.wav"
    soundfile.write(path, np.zeros(16000 * 3, np.float32), 16000)
    wide = GEOMETRY_TABLE.index((70, 13, 13))
    reply: dict = {"reads": {}}
    phases = [
        [
            {"id": "x", "audio": str(path), "geometry": 16},
            {"id": "y", "audio": str(path), "geometry": wide},
        ]
    ]
    asyncio.run(engine_child._run_streams(Engine(), phases, reply))
    for stream_id, index in (("x", 16), ("y", wide)):
        result = reply["reads"]["streams"][stream_id]
        prompts = sent[stream_id]
        assert [ids for ids, _ in result["reports"]] == [
            [n] for n in range(1, len(prompts) + 1)
        ]
        assert result["finish_reason"] == "stop" and result["terminal"] == []
        rows = [p["multi_modal_data"]["audio"] for p in prompts]
        assert all(int(row[2]) == index for row in rows)
        assert [int(row[3]) for row in rows] == [0] * (len(rows) - 1) + [1]
        assert sum(int(row[1]) for row in rows) == 16000 * 3


@pytest.mark.parametrize(
    "override, field",
    [
        ({}, None),
        ({"num_prompts": 2}, "num_prompts"),
        ({"audio_chunk_token_id": 1027}, "audio_chunk_token_id"),
        ({"eos_token_id": 1024}, "eos_token_id"),
        ({"vocab_size": 1031}, "vocab_size"),
        ({"blank_token_id": 1023}, "blank_token_id"),
        ({"hidden_size": 17927}, "hidden_size"),
        ({"precision": "float16"}, "precision"),
        ({"default_geometry": [70, 7, 0]}, "default_geometry"),
    ],
)
def test_serving_errors_refuse_overrides_that_break_the_serving_schema(override, field):
    """``--hf-overrides`` sets attributes after the config is built; the
    validator refuses any that break the derived token IDs, the one prompt
    or the fixed numerical assumptions."""
    from support import parakeet_harness as ph

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
        serving_errors,
    )

    config = ParakeetUnifiedServingConfig(
        nemo_model_config=ph.tiny_nemo_config(), n_layers=2
    )
    for name, value in override.items():
        setattr(config, name, value)
    errors = serving_errors(config)
    if field is None:
        assert errors == []
    else:
        assert any(e.startswith(field) for e in errors), errors


def test_serving_errors_refuse_another_fft_size():
    """plan_call's frame counts assume the checkpoint's 512-point centred
    STFT; 513 points need the same filterbank bins but frame differently."""
    from support import parakeet_harness as ph

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
        serving_errors,
    )

    nemo = ph.tiny_nemo_config()
    nemo["preprocessor"]["n_fft"] = 513
    errors = serving_errors(
        ParakeetUnifiedServingConfig(nemo_model_config=nemo, n_layers=2)
    )
    assert any(e.startswith("n_fft") for e in errors), errors


def test_serving_errors_refuse_another_emission_bound():
    from support import parakeet_harness as ph

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
        serving_errors,
    )

    nemo = ph.tiny_nemo_config()
    nemo["decoding"]["greedy"]["max_symbols"] = 12
    errors = serving_errors(ParakeetUnifiedServingConfig(nemo_model_config=nemo))
    assert any(e.startswith("max_symbols") for e in errors), errors
