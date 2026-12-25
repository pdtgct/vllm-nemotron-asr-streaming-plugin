# SPDX-License-Identifier: Apache-2.0
"""Parakeet Unified served on the CPU engine harness (step 3a).

A small random model in a converted directory, through core's runner calls as
the harness drives them: each stream's labels and frames per call against
step 2's ``buffered_call`` (OR-11's harness half on the small model), streams
interleaved and at two geometries in one step (OR-8), the failure classes
(OR-12), the forced maximum emission (OR-7c+) and the profile step's shape
(OR-16)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from support import model_harness as h  # noqa: E402
from support import parakeet_harness as ph  # noqa: E402

from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

pytestmark = pytest.mark.engine

DEFAULT = GEOMETRY_TABLE.index((70, 7, 7))
WIDEST = GEOMETRY_TABLE.index((70, 13, 13))


def _env(tmp_path, *, max_num_seqs=4, ring_slots=1, **card):
    directory = ph.write_parakeet_dir(tmp_path / "parakeet", **card)
    vllm_config = ph.build_vllm_config(directory, max_num_seqs=max_num_seqs)
    if ring_slots == 2:
        vllm_config.scheduler_config.async_scheduling = True
    assert vllm_config.max_concurrent_batches == ring_slots
    model = ph.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    runner = h.Runner(vllm_config, model, state)
    runner.profile_run(core_embeds=False)
    runner.bind_pool(h.real_bindings(h.model_spec(model), capacity=16))
    return SimpleNamespace(
        model=model, state=state, runner=runner, config=model.config, dir=directory
    )


@pytest.fixture
def env(tmp_path):
    return _env(tmp_path)


def _audio(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * 16000)) * 0.1).astype(np.float32)


def _calls(audio: np.ndarray, geometry: B.Geometry) -> list[tuple[np.ndarray, bool]]:
    """The live framing: ``C + R`` frames, then ``C``, then the remainder as
    the final call."""
    calls, start, first = [], 0, True
    while True:
        size = geometry.first_call_samples if first else geometry.chunk_samples
        if len(audio) - start < size:
            calls.append((audio[start:], True))
            return calls
        calls.append((audio[start : start + size], False))
        start += size
        first = False


def _reference(env, audio: np.ndarray, geometry: B.Geometry):
    """Step 2's buffered call, per call: labels and per-label frames."""
    layout = B.build_state_layout(env.model.core.cfg)
    page = torch.zeros(layout.page_size_bytes, dtype=torch.uint8)
    B.initialize_page(page, layout)
    views = B.page_views(page, layout)
    out = []
    for samples, final in _calls(audio, geometry):
        record = B.buffered_call(
            env.model.core, geometry, views, torch.from_numpy(samples), final=final
        )
        out.append((record.labels, record.frames))
    return out


def _run(env, streams: dict[str, tuple[int, int, np.ndarray]], *, opt_in=()):
    """Deliver each stream's calls, one per step, all streams in each step
    while they have calls. ``streams`` maps a request ID to ``(slot, geometry
    index, audio)``. Returns each stream's ``(labels, frames, confidences)``
    per call."""
    plans = {
        r: _calls(audio, B.Geometry(*GEOMETRY_TABLE[g]))
        for r, (_, g, audio) in streams.items()
    }
    results = {r: [] for r in streams}
    step = 0
    while any(step < len(p) for p in plans.values()):
        new = []
        live = {}
        for r, (slot, g, _) in streams.items():
            if step >= len(plans[r]):
                continue
            samples, final = plans[r][step]
            item = ph.envelope(samples, geometry_index=g, final=final)
            extra = {"label_confidence": True} if r in opt_in else None
            new.append(ph.unit_request(env.config, r, step, item, extra_args=extra))
            live[r] = slot
        env.runner.real_step(h.scheduler_output(new=tuple(new), handles=live))
        labels = env.runner.label_log[-1]
        values = env.runner.value_log[-1]
        for r in live:
            rows = values.get(r, [])
            results[r].append(
                (
                    labels[r],
                    [int(v[1]) for v in rows],
                    [float(v[0]) for v in rows],
                )
            )
        step += 1
    return results


def test_one_stream_matches_the_buffered_call(env):
    audio = _audio(3.3, 1)
    geometry = B.Geometry(*GEOMETRY_TABLE[DEFAULT])
    served = _run(env, {"a": (1, DEFAULT, audio)})["a"]
    reference = _reference(env, audio, geometry)
    assert [s[0] for s in served] == [r[0] for r in reference]
    assert [s[1] for s in served] == [r[1] for r in reference]
    assert all(not failed for _, failed in env.runner.commit_log)


def test_the_small_model_emits_labels(env):
    """The comparisons above and below are not vacuous."""
    served = _run(env, {"a": (1, DEFAULT, _audio(3.3, 1))})["a"]
    assert sum(len(s[0]) for s in served) > 0


def _pages(env):
    return env.model._persistent_state_layer.component_pools


# ------------------------------------------------------------------ OR-8


@pytest.mark.parametrize("ring_slots", [1, 2])
def test_interleaved_streams_at_two_geometries_match_each_alone(tmp_path, ring_slots):
    """Three streams of different lengths, two geometries, in shared steps,
    report what each reports alone, and every shared step holds both
    geometries while both have calls."""
    env = _env(tmp_path, ring_slots=ring_slots)
    streams = {
        "a": (1, DEFAULT, _audio(3.3, 1)),
        "b": (2, WIDEST, _audio(4.1, 2)),
        "c": (3, DEFAULT, _audio(1.7, 3)),
    }
    together = _run(env, streams)
    for r, (_, g, audio) in streams.items():
        reference = _reference(env, audio, B.Geometry(*GEOMETRY_TABLE[g]))
        assert [s[0] for s in together[r]] == [x[0] for x in reference], r
        assert [s[1] for s in together[r]] == [x[1] for x in reference], r
    alone_env = _env(tmp_path / "alone", ring_slots=ring_slots)
    for r, (slot, g, audio) in streams.items():
        assert _run(alone_env, {r: (slot + 4, g, audio)})[r] == together[r], r


# ------------------------------------------------------- confidence (OR-11)


def test_confidence_only_for_the_opted_in_row(env):
    """Two rows of the same audio side by side, one opted in: the same labels
    and frames, the opted-in row's confidences in ``(0, 1]``, the other's
    zero."""
    audio = _audio(2.5, 5)
    out = _run(
        env, {"in": (1, DEFAULT, audio), "out": (2, DEFAULT, audio)}, opt_in={"in"}
    )
    labels_in = [c[0] for c in out["in"]]
    assert labels_in == [c[0] for c in out["out"]]
    assert [c[1] for c in out["in"]] == [c[1] for c in out["out"]]
    conf_in = [v for c in out["in"] for v in c[2]]
    conf_out = [v for c in out["out"] for v in c[2]]
    assert conf_in and all(0.0 < v <= 1.0 for v in conf_in)
    assert conf_out and all(v == 0.0 for v in conf_out)


def test_the_opted_in_confidences_are_the_decoders(env):
    """The first call's confidences equal the batched call's own."""
    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    geometry = B.Geometry(*GEOMETRY_TABLE[DEFAULT])
    audio = _audio(1.2, 6)[: geometry.first_call_samples]
    out = _run(env, {"in": (1, DEFAULT, audio)}, opt_in={"in"})["in"]
    layout = env.model._state_spec
    pools = {
        d.name: d.initializer((2, *d.shape), dtype=d.dtype, device="cpu")
        for d in layout.descriptors
    }
    staged = batched.stage(
        env.model.core,
        geometry,
        pools,
        torch.tensor([1]),
        torch.from_numpy(audio).reshape(1, -1),
        torch.tensor([len(audio)]),
        torch.tensor([False]),
    )
    n = int(staged.num_labels[0])
    assert out[0][0] == staged.labels[0, :n].tolist()
    assert out[0][2] == staged.confidence[0, :n].tolist()


# ----------------------------------------------------------------- OR-12

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (  # noqa: E402
    ROW_STATUS_BURST_OVERFLOW,
    ROW_STATUS_DECODE_INVARIANT,
    ROW_STATUS_ENVELOPE,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
    ROW_STATUS_STREAM_FAILED,
)
from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (  # noqa: E402
    ROW_STATUS_FINALIZED,
    ROW_STATUS_GEOMETRY,
)

G = B.Geometry(*GEOMETRY_TABLE[DEFAULT])


def _step(
    env, rows: dict[str, tuple[int, int, torch.Tensor]], *, tokens=None, extra=None
):
    """One step: ``rows`` maps a request ID to ``(slot, sequence, item)``."""
    tokens = tokens or {}
    extra = extra or {}
    new = tuple(
        ph.unit_request(
            env.config, r, seq, item, token=tokens.get(r), extra_args=extra.get(r)
        )
        for r, (_, seq, item) in rows.items()
    )
    env.runner.real_step(
        h.scheduler_output(new=new, handles={r: s for r, (s, _, _) in rows.items()})
    )
    statuses, failed = env.runner.commit_log[-1]
    return statuses, failed, env.runner.label_log[-1]


def _first(seed=0, *, final=False, **kw):
    return ph.envelope(
        _audio(2, seed)[: G.first_call_samples],
        geometry_index=DEFAULT,
        final=final,
        **kw,
    )


def _later(seed=0, *, final=False, index=DEFAULT, **kw):
    return ph.envelope(
        _audio(2, seed)[: G.chunk_samples], geometry_index=index, final=final, **kw
    )


def _healthy_reference(env_factory):
    env = env_factory()
    _, _, first = _step(env, {"ok": (2, 0, _first(9))})
    _, _, second = _step(env, {"ok": (2, 1, _later(10))})
    return first["ok"], second["ok"]


@pytest.mark.parametrize(
    "item, token",
    [
        (lambda: _first(1), "eos"),  # wrong first carrier
        (lambda: _first(1, version=2), None),
        (lambda: _first(1, reserved=1.0), None),
        (lambda: _first(1, valid=G.first_call_samples + 5), None),  # truncated payload
        (
            lambda: ph.envelope(
                _audio(2, 1)[: G.first_call_samples - 1280], geometry_index=DEFAULT
            ),
            None,
        ),
        (
            lambda: ph.envelope(
                _audio(2, 1)[: G.first_call_samples + 1280], geometry_index=DEFAULT
            ),
            None,
        ),
    ],
    ids=["carrier", "version-2", "slot-5", "truncated", "undersized", "oversized"],
)
def test_a_planning_fault_fails_its_stream_alone(tmp_path, item, token):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    pages = _pages(env)
    before = pages["counters"][1].clone()
    tok = {"bad": int(env.config.eos_token_id)} if token == "eos" else None
    statuses, failed, labels = _step(
        env, {"bad": (1, 0, item()), "ok": (2, 0, _first(9))}, tokens=tok
    )
    assert "bad" in failed and statuses["bad"] == ROW_STATUS_PLANNED_REJECTION
    assert labels["bad"] == [] and labels["ok"] == reference[0]
    assert statuses["ok"] == 0
    # The planning-failed row stores nothing: its page is its initialized page.
    assert torch.equal(pages["counters"][1], before * 0)
    assert int(pages["geometry"][1].abs().sum()) == 0
    # The stream stays failed; the healthy one goes on.
    statuses, failed, labels = _step(
        env, {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))}
    )
    assert "bad" in failed and labels["ok"] == reference[1]


def test_an_endpoint_policy_sent_to_the_engine_fails_at_planning(env):
    policy = {"endpoint_policy": {"mode": "window", "window_frames": 10}}
    statuses, failed, _ = _step(
        env, {"bad": (1, 0, _first(1)), "ok": (2, 0, _first(9))}, extra={"bad": policy}
    )
    assert failed == {"bad"} and statuses["bad"] == ROW_STATUS_PLANNED_REJECTION


def _start_two(env):
    _step(env, {"bad": (1, 0, _first(1)), "ok": (2, 0, _first(9))})


def _device_failed(env, statuses, failed, labels, reference, bit):
    from vllm_nemotron_asr_streaming.parakeet_unified.batched import FLAG_FAILED

    assert failed == {"bad"}, (statuses, failed)
    assert statuses["bad"] & bit, statuses
    assert labels["bad"] == [] and statuses["ok"] == 0
    assert labels["ok"] == reference[1]
    # The raw sampler output of the failed row (row 0): labels and values
    # zero; the count zero, except that an overflow keeps its count above
    # the bound.
    sampled = env.runner.sampler_log[-1]
    if bit == ROW_STATUS_BURST_OVERFLOW:
        assert int(sampled.num_sampled[0]) > int(env.model.row_bound)
    else:
        assert int(sampled.num_sampled[0]) == 0
    assert int(sampled.sampled_token_ids[0].abs().sum()) == 0
    values = getattr(sampled, "token_values", None)
    if values is not None:
        assert float(values[0].abs().sum()) == 0.0
    pages = _pages(env)
    assert int(pages["counters"][1][B.FLAGS]) & FLAG_FAILED
    # A successor input already delivered fails with the stream-failed bit.
    statuses, failed, labels = _step(
        env, {"bad": (1, 2, _later(4)), "ok": (2, 2, _later(11))}
    )
    assert "bad" in failed and statuses["bad"] & ROW_STATUS_STREAM_FAILED
    assert labels["bad"] == []
    # The failed page is recycled: once the stream retires, a new stream on
    # the same page starts clean and decodes as a fresh stream does.
    env.state.remove_request("bad")
    statuses, failed, labels = _step(env, {"next": (1, 0, _first(9))})
    assert not failed and statuses["next"] == 0
    assert labels["next"] == reference[0]
    assert not int(pages["counters"][1][B.FLAGS]) & FLAG_FAILED


def test_a_wrong_later_carrier_fails_on_the_device(tmp_path):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    out = _step(
        env,
        {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))},
        tokens={"bad": int(env.config.eos_token_id)},
    )
    _device_failed(env, *out, reference, ROW_STATUS_ROLE_MISMATCH)


def test_a_changed_geometry_fails_on_the_device(tmp_path):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    other = GEOMETRY_TABLE.index((70, 7, 13))  # the same chunk: the host takes it
    out = _step(env, {"bad": (1, 1, _later(3, index=other)), "ok": (2, 1, _later(10))})
    _device_failed(env, *out, reference, ROW_STATUS_GEOMETRY)


def test_a_payload_past_the_valid_samples_fails_on_the_device(tmp_path):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    item = _later(3, final=True, valid=G.chunk_samples - 640)
    out = _step(env, {"bad": (1, 1, item), "ok": (2, 1, _later(10))})
    _device_failed(env, *out, reference, ROW_STATUS_ENVELOPE)


def test_a_header_unlike_the_screened_one_fails_on_the_device(tmp_path, monkeypatch):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    forward = type(env.model)._run_step

    def moved(self, projection, *args):
        header = list(projection.stream_headers["bad"])
        header[6] = (header[6] + 1) % (1 << 24)
        projection.stream_headers["bad"] = tuple(header)
        return forward(self, projection, *args)

    monkeypatch.setattr(type(env.model), "_run_step", moved)
    out = _step(env, {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))})
    monkeypatch.setattr(type(env.model), "_run_step", forward)
    _device_failed(env, *out, reference, ROW_STATUS_ENVELOPE)


def test_an_input_after_the_final_unit_fails_on_the_device(tmp_path):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _step(env, {"bad": (1, 0, _first(1, final=True)), "ok": (2, 0, _first(9))})
    out = _step(env, {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))})
    _device_failed(env, *out, reference, ROW_STATUS_FINALIZED)


def test_non_finite_decoder_state_fails_on_the_device(tmp_path):
    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    _pages(env)["pred_h"][1].fill_(float("nan"))
    out = _step(env, {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))})
    _device_failed(env, *out, reference, ROW_STATUS_DECODE_INVARIANT)


def test_an_overflow_reports_its_count_above_the_bound(tmp_path, monkeypatch):
    """The raw sampler output: the over-bound row keeps its count, above
    the bound, with its failure flag; its labels and values are zero."""
    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    env = _env(tmp_path)
    reference = _healthy_reference(lambda: _env(tmp_path / "ref"))
    _start_two(env)
    stage = batched.stage

    def forced(model, geometry, pools, slots, *args):
        staged = stage(model, geometry, pools, slots, *args)
        staged.num_labels = torch.where(
            slots == 1, torch.full_like(staged.num_labels, 300), staged.num_labels
        )
        return staged

    monkeypatch.setattr(batched, "stage", forced)
    out = _step(env, {"bad": (1, 1, _later(3)), "ok": (2, 1, _later(10))})
    monkeypatch.setattr(batched, "stage", stage)
    raw = env.runner.sampler_log[-1]
    position = list(env.runner.label_log[-1]).index("bad")
    assert int(raw.num_sampled[position]) == 300
    assert bool(raw.failed[position])
    _device_failed(env, *out, reference, ROW_STATUS_BURST_OVERFLOW)


def test_an_exception_in_the_second_group_leaves_every_page_unchanged(
    tmp_path, monkeypatch
):
    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    env = _env(tmp_path)
    wide = B.Geometry(*GEOMETRY_TABLE[WIDEST])
    wide_first = ph.envelope(
        _audio(3, 2)[: wide.first_call_samples], geometry_index=WIDEST
    )
    _, failed, _ = _step(env, {"a": (1, 0, _first(1)), "b": (2, 0, wide_first)})
    assert not failed
    pages = _pages(env)
    before = {name: view.clone() for name, view in pages.items()}
    stage, calls = batched.stage, []

    def failing(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("injected")
        return stage(*args)

    monkeypatch.setattr(batched, "stage", failing)
    with pytest.raises(RuntimeError, match="injected"):
        _step(
            env,
            {
                "a": (1, 1, _later(3)),
                "b": (
                    2,
                    1,
                    ph.envelope(
                        _audio(2, 4)[: wide.chunk_samples], geometry_index=WIDEST
                    ),
                ),
            },
        )
    assert len(calls) == 2
    for name, view in pages.items():
        assert torch.equal(view, before[name]), name


# ----------------------------------------------------------------- OR-7c+


def test_forced_maximum_emission_reaches_the_sampler_untruncated(tmp_path):
    """Every frame emits ``max_symbols`` labels: a final call at the widest
    geometry reports ``10 x`` its decoded frames, all of them, within the
    271-slot row bound."""
    env = _env(tmp_path)
    joint = env.model.core.joint.joint_net[-1]
    with torch.no_grad():
        joint.weight.zero_()
        joint.bias.zero_()
        joint.bias[5] = 100.0
    wide = B.Geometry(*GEOMETRY_TABLE[WIDEST])
    # The live final call holds one sample short of a full chunk (a full
    # chunk is sent as a non-final call): it decodes C + R frames, the most
    # any call decodes, so it emits 10 x 26 = 260 labels.
    audio = _audio(5, 7)[: wide.first_call_samples + 2 * wide.chunk_samples]
    audio = np.concatenate([audio, _audio(2, 8)[: wide.chunk_samples - 1]])
    calls = _calls(audio, wide)
    assert calls[-1][1] and len(calls[-1][0]) == wide.chunk_samples - 1
    reference = _reference(env, audio, wide)
    out = _run(env, {"a": (1, WIDEST, audio)})["a"]
    assert [c[0] for c in out] == [r[0] for r in reference]
    counts = [len(c[0]) for c in out]
    assert counts[-1] == 10 * (wide.chunk + wide.right) == 260
    assert all(labels == [5] * len(labels) for labels, *_ in out)
    assert counts[:-1] == [10 * wide.chunk] * (len(counts) - 1)
    assert max(counts) <= int(env.model.row_bound) == 271
    assert len(calls) == len(out)
    assert env.runner.sampler_log[-1].sampled_token_ids.shape[1] == 271


# ----------------------------------------------------------------- OR-16


def test_the_profile_step_runs_the_widest_shape(env):
    shape = env.model.profile_shape
    assert shape == {
        "rows": 4,
        "geometry": (70, 13, 13),
        "window_samples": 96 * 1280,
        "decode_frames": 27,
        "labels_width": 270,
    }


def test_step_recorder_records_geometries_rows_and_settings(env, monkeypatch):
    """OR-15's worker reads (``support.parakeet_steps``) on the harness model:
    every real step's staged geometries and row count, the profile call's
    shape and the TF32 settings (peaks are 0 off CUDA)."""
    from support import parakeet_steps

    from vllm_nemotron_asr_streaming.parakeet_unified import batched

    # the recorder replaces batched.stage; restore it after the test
    monkeypatch.setattr(batched, "stage", batched.stage)
    monkeypatch.setattr(parakeet_steps, "STEPS", [])
    assert parakeet_steps.install(env.model)
    narrow, wide = GEOMETRY_TABLE.index((70, 7, 7)), GEOMETRY_TABLE.index((70, 13, 13))
    _run(env, {"a": (1, narrow, _audio(2.0, 1)), "b": (2, wide, _audio(3.0, 2))})
    read = parakeet_steps.read(env.model)
    assert read["steps"][0]["geometries"] == [[70, 7, 7], [70, 13, 13]]
    assert read["steps"][0]["rows"] == 2
    assert all(s["peak_bytes"] == 0 for s in read["steps"])
    assert read["profile_shape"]["geometry"] == (70, 13, 13)
    assert set(read["tf32"]) == {
        "NVIDIA_TF32_OVERRIDE",
        "matmul_allow_tf32",
        "cudnn_allow_tf32",
    }


def test_a_live_streams_page_bound_to_another_request_is_refused(env):
    """A step that binds a live stream's page to another request (a core
    contract violation) is refused before any page is initialized; the live
    stream's page is unchanged."""
    _, failed, _ = _step(env, {"a": (1, 0, _first(1))})
    assert not failed
    pages = _pages(env)
    before = {name: view.clone() for name, view in pages.items()}
    with pytest.raises(ValueError, match="duplicate ownership"):
        _step(env, {"b": (1, 0, _first(2))})
    for name, view in pages.items():
        assert torch.equal(view, before[name]), name


def test_a_retired_streams_page_can_be_bound_again(env):
    _, failed, _ = _step(env, {"a": (1, 0, _first(1))})
    assert not failed
    env.state.remove_request("a")
    _, failed, _ = _step(env, {"b": (1, 0, _first(2))})
    assert not failed
