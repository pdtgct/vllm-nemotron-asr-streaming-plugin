# SPDX-License-Identifier: Apache-2.0
"""Input-driven streams: the output ring, later-input planning and a stream
of several units end to end on the CPU harness (registration design,
Input-driven streams; REG-INPUT, REG-RING, REG-STATE-008, REG-STATE-015).

The ring tests use the ring alone and core's real ``SamplerOutput``. The
stream tests run the real model and model state on CPU through
``support.model_harness.Runner``, which delivers a live stream's later input
as core's input-driven streams do: the compacted layout and the input's
features on the stream's kept row, with no model-state call.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from support import model_harness as h

from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import (
    TOKEN_VALUE_NAMES,
    OutputRing,
    RingSampler,
    core_carries_token_values,
)

#: The eager arms at lookahead 6 (geometry 3, 560 ms), two sequences.
EAGER = {"encoder_execution_arm": "eager", "decode_dispatch_arm": "dense-eager"}
RIGHT_CONTEXT = 6
GEOMETRY = 3


def ring(**overrides) -> OutputRing:
    settings = dict(
        slots=2, max_rows=3, row_bound=5, max_tokens=4, vocab_size=7, device="cpu"
    )
    settings.update(overrides)
    return OutputRing(**settings)


def batch(rows: int) -> SimpleNamespace:
    return SimpleNamespace(num_reqs=rows, req_ids=[f"r{i}" for i in range(rows)])


# ---------------------------------------------------------------------------
# The output ring


def test_real_steps_take_slots_round_robin_and_dummy_steps_take_none():
    """REG-RING-003: the host counter advances once per real step; a dummy
    step, the sampler warm-up's included, takes no slot."""
    out = ring()
    first = out.take()
    out.take_none()  # a dummy step (core's sampler warm-up between steps)
    second = out.take()
    out.take_none()
    third = out.take()
    assert [first.index, second.index, third.index] == [0, 1, 0]
    assert out.steps_taken == 3


def test_a_sampler_call_after_a_dummy_step_reads_the_dummy_slot():
    """REG-RING-003, REG-MEM-013: after a dummy step the sampler reports the dummy slot,
    which no real step writes."""
    out = ring()
    slot = out.take()
    slot.labels[0, 0] = 9
    slot.num_sampled[0] = 1
    out.take_none()
    report = RingSampler(object(), out)(out.sample_logits(1), batch(1))
    assert int(report.num_sampled[0]) == 0
    assert int(report.sampled_token_ids[0, 0]) == 0
    assert out.steps_taken == 1


def test_ring_views_exclude_the_scratch_row():
    """REG-RING-002, REG-RING-004: each slot holds P_max rows and one scratch row; a
    report of P rows views rows ``0..P-1`` of the step's slot."""
    out = ring(max_rows=3)
    slot = out.take()
    assert slot.labels.shape == (4, 5)
    assert slot.rows == 3
    slot.labels[3].fill_(7)  # the scratch row
    slot.labels[:3].fill_(1)
    report = RingSampler(object(), out)(out.sample_logits(3), batch(3))
    assert report.sampled_token_ids.shape == (3, 5)
    assert report.sampled_token_ids.untyped_storage().data_ptr() == (
        slot.labels.untyped_storage().data_ptr()
    )
    assert bool((report.sampled_token_ids == 1).all())


def test_ring_sampler_returns_core_sampler_output_views():
    """REG-RING-004: the sampler returns core's ``SamplerOutput`` built from
    views of the step's slot; ``token_values`` only when core carries it."""
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    out = ring()
    slot = out.take()
    slot.labels[0, :2] = torch.tensor([4, 5])
    slot.num_sampled[:2] = torch.tensor([2, 0], dtype=torch.int32)
    slot.failed[1] = True
    slot.values[0, :2] = torch.tensor([[0.5, 0.0], [0.25, 1.0]])
    report = RingSampler(object(), out)(out.sample_logits(2), batch(2))
    assert isinstance(report, SamplerOutput)
    assert report.sampled_token_ids[0, :2].tolist() == [4, 5]
    assert report.num_sampled.tolist() == [2, 0]
    assert report.num_rejected.tolist() == [0, 0]
    assert report.failed.tolist() == [False, True]
    assert report.logprobs_tensors is None
    if core_carries_token_values():
        assert report.token_values.shape == (2, 5, len(TOKEN_VALUE_NAMES))
        assert report.token_values[0, :2].tolist() == [[0.5, 0.0], [0.25, 1.0]]
    else:
        assert "token_values" not in SamplerOutput.__dataclass_fields__


def test_ring_sampler_delegates_every_other_attribute_to_cores_sampler():
    base = h.RecordingSampler()
    sampler = RingSampler(base, ring())
    sampler.add_request(0, None)
    sampler.apply_staged_writes()
    assert base.calls == ["add_request", "apply_staged_writes"]


def test_sample_logits_and_forward_output_are_fixed_buffers():
    """REG-RING-006, REG-RING-007: ``compute_sample_logits`` returns rows of one fixed
    ``[P_max, vocab]`` buffer; the forward returns a slice of one fixed
    buffer, one element per token position."""
    out = ring(max_rows=3, max_tokens=4, vocab_size=7)
    assert out.sample_logits(2).shape == (2, 7)
    assert out.sample_logits(2).data_ptr() == out.logits.data_ptr()
    assert out.forward_output(4).shape == (4, 1)
    with pytest.raises(ValueError, match="P_max"):
        out.sample_logits(4)
    with pytest.raises(ValueError, match="token positions"):
        out.forward_output(5)


# ---------------------------------------------------------------------------
# Later-input planning (REG-STATE-008)


def _feature(offset: int, *, width: int = 64) -> object:
    request = h.new_request("r", 1, audio=torch.zeros(width))
    (feature,) = request.mm_features
    from vllm.multimodal.inputs import PlaceholderRange

    return dataclasses.replace(
        feature, mm_position=PlaceholderRange(offset=offset, length=1)
    )


@pytest.mark.parametrize(
    ("features", "computed", "layout", "expected"),
    [
        ([1], 1, 2, None),
        ([1], 0, 2, "not past its frontier"),
        ([1], 1, 3, "2 tokens past its frontier"),
        ([], 1, 2, "0 features"),
        ([1, 2], 1, 2, "spans|2 features"),
        ([0], 1, 2, "not on its carrier"),
    ],
)
def test_later_input_is_one_unit_on_the_host(features, computed, layout, expected):
    """REG-STATE-008: a later input is one carrier token with its one feature
    past the frontier; features, offsets and the layout length are checked on
    the host, the token on the device."""
    from vllm_nemotron_asr_streaming.nemotron_asr.plan import later_input_fault

    fault = later_input_fault(
        [_feature(offset) for offset in features],
        num_computed_tokens=computed,
        layout_length=layout,
        carrier_width=1024,
    )
    if expected is None:
        assert fault is None
    else:
        assert fault is not None
        import re

        assert re.search(expected, fault), fault


def test_later_input_with_an_envelope_wider_than_the_carrier_fails():
    from vllm_nemotron_asr_streaming.nemotron_asr.plan import later_input_fault

    fault = later_input_fault(
        [_feature(1, width=2048)],
        num_computed_tokens=1,
        layout_length=2,
        carrier_width=1024,
    )
    assert fault is not None and "carrier" in fault


# ---------------------------------------------------------------------------
# Streams end to end on the CPU harness


@pytest.fixture
def env(monkeypatch, tmp_path):
    """The eager arms at lookahead 6 with two sequences, profiled and with a
    bound pool of eight pages."""
    torch.manual_seed(20261213)
    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(
        card, overrides=dict(EAGER), right_context=RIGHT_CONTEXT, max_num_seqs=2
    )
    model = h.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    runner = h.Runner(vllm_config, model, state)
    runner.profile_run(core_embeds=False)
    runner.bind_pool(h.real_bindings(h.model_spec(model), capacity=8))
    return SimpleNamespace(model=model, state=state, runner=runner, config=model.config)


def unit(env, req_id: str, sequence: int, *, final: bool = False, token=None):
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
        RAW_SAMPLES_PER_CHUNK,
    )

    width = RAW_SAMPLES_PER_CHUNK[tuple(CADENCES)[GEOMETRY]]
    return h.new_request(
        req_id,
        int(env.config.audio_chunk_token_id if token is None else token),
        audio=h.stream_envelope(
            env.config,
            geometry=GEOMETRY,
            sequence=sequence,
            final=final,
            valid_samples=width // 2 if final else None,
        ),
        identifier=f"uuid-{req_id}-{sequence}",
    )


def run_units(env, streams: dict[str, int], units: int, *, slots=None):
    """Deliver ``units`` inputs to each stream, one per step, every stream's
    unit in the same step; the last is a final tail. Returns each stream's
    labels per unit and values per unit."""
    labels = {r: [] for r in streams}
    values = {r: [] for r in streams}
    for sequence in range(units):
        final = sequence == units - 1
        new = tuple(unit(env, r, sequence, final=final) for r in streams)
        env.runner.real_step(h.scheduler_output(new=new, handles=dict(streams)))
        step = env.runner.label_log[-1]
        step_values = env.runner.value_log[-1]
        for r in streams:
            labels[r].append(step[r])
            values[r].append(step_values.get(r, []))
    return labels, values


@pytest.mark.engine
def test_a_stream_reports_all_labels_of_each_unit_in_one_report(env):
    """REG-INPUT, REG-RING-004: each unit is one row of one step, and the row
    reports every label of the unit at once; later inputs reach the stream's
    kept row with no model-state call."""
    calls = []
    add = env.state.add_request
    env.state.add_request = lambda *a: (calls.append(a[1].req_id), add(*a))[1]
    labels, values = run_units(env, {"s1": 1}, 3)
    assert calls == ["s1"]
    assert all(statuses == {"s1": 0} for statuses, _ in env.runner.commit_log)
    assert all(not failed for _, failed in env.runner.commit_log)
    assert env.runner.failed_log == [None, None, None]
    assert all(len(u) > 1 for u in labels["s1"])
    bound = int(env.model.persistent_state_max_row_output_tokens)
    assert all(len(u) <= bound for u in labels["s1"])
    if core_carries_token_values():
        # One value row per label, the in-unit frame column non-negative for a
        # label and the confidence column 0.0 without the stream's opt-in.
        for unit_labels, unit_values in zip(labels["s1"], values["s1"]):
            assert len(unit_values) == len(unit_labels)
            assert all(v[0] == 0.0 for v in unit_values)
    else:
        assert values["s1"] == [[], [], []]
    assert not hasattr(env.model, "token_value_names") or (
        env.model.token_value_names == TOKEN_VALUE_NAMES
    )


@pytest.mark.engine
def test_two_streams_in_one_step_report_what_each_reports_alone(env):
    """Rows are independent: two streams of the same audio in one step
    report the same labels as one stream alone."""
    together, _ = run_units(env, {"a": 1, "b": 2}, 2)
    assert together["a"] == together["b"]


@pytest.mark.engine
def test_a_non_carrier_unit_fails_alone_and_its_neighbour_commits(env):
    """REG-STATE-008, REG-STATE-015: a later input whose token is not the
    stream carrier fails on the device (``ROW_STATUS_ROLE_MISMATCH``) and
    sets its failure flag; the step's other row commits its labels and
    state, and nothing latches."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        BOOK_FAILURE_MARK,
        ROW_STATUS_ROLE_MISMATCH,
    )

    streams = {"bad": 1, "good": 2}
    env.runner.real_step(
        h.scheduler_output(
            new=tuple(unit(env, r, 0) for r in streams), handles=dict(streams)
        )
    )
    # The reference stream's second unit is a regular unit, as "good"'s is.
    reference, _ = run_units(env, {"ref": 3}, 3)
    label = int(env.config.eos_token_id)
    env.runner.real_step(
        h.scheduler_output(
            new=(unit(env, "bad", 1, token=label), unit(env, "good", 1)),
            handles=dict(streams),
        )
    )
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"bad"}
    assert statuses["bad"] & ROW_STATUS_ROLE_MISMATCH
    assert statuses["good"] == 0
    step = env.runner.label_log[-1]
    assert step["bad"] == []
    assert step["good"] == reference["ref"][1]
    # The failed stream's page carries its failure mark, block 0 stays
    # zero; the next unit of the stream fails too, the neighbour's continues.
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        project_nemotron_state_pools,
    )

    pools = project_nemotron_state_pools(
        env.model._persistent_state_layer.component_pools,
        env.model._state_spec,
        n_layers=int(env.config.n_layers),
    )
    book = pools.replay_book
    assert int(book[1, BOOK_FAILURE_MARK]) & ROW_STATUS_ROLE_MISMATCH
    assert int(book[2, BOOK_FAILURE_MARK]) == 0
    assert int(book[0].abs().sum()) == 0
    env.runner.real_step(
        h.scheduler_output(
            new=(unit(env, "bad", 2), unit(env, "good", 2)), handles=dict(streams)
        )
    )
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"bad"}
    assert statuses["good"] == 0


@pytest.mark.engine
def test_a_file_request_fails_at_planning_with_the_refusal(env):
    """The file route is refused until core's transcription route splits a
    file at exact sample positions; a request that carries a file anyway
    fails at planning, alone."""
    import numpy as np

    from vllm_nemotron_asr_streaming.transcription import (
        FILE_TRANSCRIPTION_UNSUPPORTED,
    )

    samples = np.zeros(4000, dtype=np.float32)
    request = h.new_request(
        "f1",
        int(env.config.file_carrier_token_id),
        samples=samples,
        header=[GEOMETRY, 0, 4000],
    )
    env.runner.real_step(
        h.scheduler_output(
            new=(request, unit(env, "s1", 0)), handles={"f1": 1, "s1": 2}
        )
    )
    assert env.state._requests["f1"].fault == FILE_TRANSCRIPTION_UNSUPPORTED
    assert env.runner.failed_log[-1] == {"f1"}
    statuses, failed = env.runner.commit_log[-1]
    assert "f1" in failed and statuses["s1"] == 0
    with pytest.raises(ValueError, match="exact-sample split"):
        type(env.model).get_generation_prompt(SimpleNamespace())


# ---------------------------------------------------------------------------
# Steps in flight (Stage 2): asynchronous scheduling keeps up to
# ``B = max_concurrent_batches`` steps in flight


class _PendingCopy:
    """A host-to-device copy event whose completion the test controls."""

    def __init__(self, log: list) -> None:
        self.done = False
        self.waited = False
        log.append(self)

    def record(self) -> None:
        pass

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.waited = True
        self.done = True


def test_host_staging_reuses_a_buffer_set_only_after_its_copy_completed():
    """REG-STAGE-002: the staging is a ring of ``B + 1`` buffer sets; a set
    is rewritten only after the event behind its last copy completed, and the
    host waits only when every set is pending. While a step's copy is
    outstanding, the next ``B`` steps leave its buffers as they were."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import HostStaging

    events: list[_PendingCopy] = []
    in_flight = 2
    staging = HostStaging(
        4, depth=in_flight + 1, event_factory=lambda: _PendingCopy(events)
    )
    cpu = torch.device("cpu")
    staged = []
    for step in range(in_flight + 1):
        staging.begin_step()
        # On the CPU the "device" copy aliases the pinned buffer, so a later
        # rewrite of the buffer would show in the earlier step's vector.
        staged.append(staging.stage("geometry", torch.full((3,), step), cpu))
        staging.end_step(cpu)
    assert staging.waits == 0
    assert [v.tolist() for v in staged] == [[0] * 3, [1] * 3, [2] * 3]
    # Every set is pending: the next step waits for the oldest copy, once.
    staging.begin_step()
    assert staging.waits == 1 and events[0].waited
    assert not events[1].waited and not events[2].waited
    staging.stage("geometry", torch.full((3,), 3), cpu)
    staging.end_step(cpu)
    assert [v.tolist() for v in staged[1:]] == [[1] * 3, [2] * 3]
    # A completed copy frees its set without a wait.
    events[1].done = True
    staging.begin_step()
    assert staging.waits == 1


@pytest.fixture
def async_env(monkeypatch, tmp_path):
    """``env`` under core's asynchronous scheduling: two steps in flight,
    so a ring of two slots and a staging ring of three buffer sets."""
    torch.manual_seed(20261213)
    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(
        card, overrides=dict(EAGER), right_context=RIGHT_CONTEXT, max_num_seqs=2
    )
    vllm_config.scheduler_config.async_scheduling = True
    assert vllm_config.max_concurrent_batches == 2
    model = h.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    runner = h.Runner(vllm_config, model, state)
    runner.profile_run(core_embeds=False)
    runner.bind_pool(h.real_bindings(h.model_spec(model), capacity=8))
    return SimpleNamespace(model=model, state=state, runner=runner, config=model.config)


def _slot_contents(sampled) -> tuple:
    """The labels, values, counts and failure flags a delayed device-to-host
    copy of the step's ``SamplerOutput`` would read now."""
    counts = sampled.num_sampled.tolist()
    labels = [
        sampled.sampled_token_ids[row, :n].tolist() for row, n in enumerate(counts)
    ]
    values = getattr(sampled, "token_values", None)
    values = (
        None
        if values is None
        else [values[row, :n].tolist() for row, n in enumerate(counts)]
    )
    failed = None if sampled.failed is None else sampled.failed.tolist()
    return labels, values, counts, failed


@pytest.mark.engine
def test_steps_in_flight_keep_their_labels_and_values_until_copied(env, async_env):
    """Stage 2, REG-RING-002, REG-RING-003: with two steps in flight each
    step writes its own ring slot, so a step's sampler output, copied only
    after the next step ran, still holds that step's labels, values, counts
    and flags in order; they equal the synchronous engine's, step by step,
    and so does the resident state afterwards.

    Core issues step ``N + B`` only after step ``N``'s output was copied
    (the engine's batch queue holds ``B`` steps), which is why ``B`` slots
    suffice; the last assertion shows the slot that step ``N + B`` reuses."""
    streams = {"a": 1, "b": 2}
    units = 4
    in_flight = 2
    reference = []
    delayed = []
    for sequence in range(units):
        final = sequence == units - 1
        for e in (env, async_env):
            new = tuple(unit(e, r, sequence, final=final) for r in streams)
            e.runner.real_step(h.scheduler_output(new=new, handles=dict(streams)))
        # The synchronous engine copies each step's output before the next.
        reference.append(_slot_contents(env.runner.sampler_log[-1]))
        log = async_env.runner.sampler_log
        if len(log) >= in_flight:
            # The step issued ``in_flight - 1`` steps ago is copied now.
            delayed.append(_slot_contents(log[-in_flight]))
    delayed.append(_slot_contents(async_env.runner.sampler_log[-1]))
    assert delayed == reference
    assert async_env.runner.commit_log == env.runner.commit_log

    def pools(e):
        return e.model._persistent_state_layer.component_pools

    for name, view in pools(env).items():
        assert torch.equal(view, pools(async_env)[name]), name
    # Step N + B takes step N's slot: the slot indices cycle with period B.
    log = async_env.runner.sampler_log
    assert (
        log[-1].sampled_token_ids.data_ptr()
        == log[-1 - in_flight].sampled_token_ids.data_ptr()
    )
    assert log[-1].sampled_token_ids.data_ptr() != log[-2].sampled_token_ids.data_ptr()


@pytest.mark.engine
def test_a_planning_failure_ends_its_stream_once(async_env):
    """Ruling (d): a planning-failed row is reported through
    ``take_failed_requests`` and through its ring failure flag. Core's
    ``AsyncOutput`` merges the two into one ``failed_req_ids`` per step, and
    the scheduler records an error only for a request it still holds, so the
    stream gets exactly one terminal error, also when asynchronous
    scheduling scheduled the stream's next unit before the failure arrived."""
    import numpy as np
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    env = async_env
    streams = {"bad": 1, "good": 2}

    def bad_unit(sequence: int):
        # A unit at another geometry fails at planning (REG-STATE-015).
        return h.new_request(
            "bad",
            int(env.config.audio_chunk_token_id),
            audio=h.stream_envelope(
                env.config, geometry=GEOMETRY - 1, sequence=sequence
            ),
            identifier=f"uuid-bad-{sequence}",
        )

    class _Held:
        """The scheduler's request: finished once it ended with an error."""

        def __init__(self) -> None:
            self.finished = False

        def is_finished(self) -> bool:
            return self.finished

    scheduler = SimpleNamespace(requests={r: _Held() for r in streams})
    terminal: dict[str, int] = {r: 0 for r in streams}

    def deliver(sampled, host: set[str] | None, req_ids: list[str]) -> None:
        """Core's ``AsyncOutput.get_output`` for one step's sampler output and
        host-reported failures, then the scheduler's failed-row errors."""
        output = ModelRunnerOutput(req_ids=req_ids, failed_req_ids=host)
        copied = object.__new__(AsyncOutput)
        copied.model_runner_output = output
        copied.failed_np = np.asarray(sampled.failed.tolist())
        copied.row_bound_exceeded_np = None
        copied._add_row_statuses()
        errors: dict = {}
        Scheduler._add_failed_row_errors(scheduler, output.failed_req_ids or (), errors)
        for req_id in errors:
            terminal[req_id] += 1
            scheduler.requests[req_id].finished = True

    # Step 1 fails "bad" at planning. Under asynchronous scheduling step 2,
    # issued before step 1's output arrived, carries "bad"'s next unit.
    env.runner.real_step(
        h.scheduler_output(
            new=(bad_unit(0), unit(env, "good", 0)), handles=dict(streams)
        )
    )
    first_host = env.runner.failed_log[-1]
    first_flags = set(
        r
        for r, f in zip(("bad", "good"), env.runner.sampler_log[-1].failed.tolist())
        if f
    )
    env.runner.real_step(
        h.scheduler_output(
            new=(bad_unit(1), unit(env, "good", 1)), handles=dict(streams)
        )
    )
    # Both channels name the row in step 1; the model reports it on the host
    # once per request.
    assert first_host == {"bad"} and first_flags == {"bad"}
    assert not env.runner.failed_log[-1]
    # Outputs arrive in step order, as core's batch queue delivers them.
    for sampled, host in zip(env.runner.sampler_log[-2:], env.runner.failed_log[-2:]):
        deliver(sampled, host, ["bad", "good"])
    assert terminal == {"bad": 1, "good": 0}


# ---------------------------------------------------------------------------
# Gate fixes: row identity, row bound, reserved header slot, failure marks,
# slot order and staging


def _pools(env) -> dict[str, torch.Tensor]:
    """Every component pool, cloned."""
    return {
        name: view.clone()
        for name, view in env.model._persistent_state_layer.component_pools.items()
    }


def _page(env, block: int) -> dict[str, torch.Tensor]:
    """Every component of page ``block``, cloned."""
    return {name: view[block].clone() for name, view in _pools(env).items()}


def _same_page(a: dict, b: dict, *, skip: tuple[str, ...] = ()) -> list[str]:
    """The components of two pages that differ, bit for bit."""

    def bits(t: torch.Tensor) -> torch.Tensor:
        return t.view(torch.int32) if t.is_floating_point() else t

    return [
        name
        for name in a
        if name not in skip and not torch.equal(bits(a[name]), bits(b[name]))
    ]


def _book(env, block: int) -> torch.Tensor:
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        project_nemotron_state_pools,
    )

    pools = project_nemotron_state_pools(
        env.model._persistent_state_layer.component_pools,
        env.model._state_spec,
        n_layers=int(env.config.n_layers),
    )
    return pools.replay_book[block].clone()


#: The component pool of the book's failure mark, slot 5 (REG-FAIL-001).
MARK_COMPONENT = "decode.layers.0.replay.book.pending_echo"


def _envelope_unit(env, req_id: str, *, final=False, valid=None, reserved=None):
    """A unit of ``req_id`` with a hand-set header: a final tail of ``valid``
    samples, or ``reserved`` in the header's reserved slot 5."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import ENV_CHUNK_SEQUENCE

    row = h.stream_envelope(
        env.config, geometry=GEOMETRY, final=final, valid_samples=valid
    )
    if reserved is not None:
        row[ENV_CHUNK_SEQUENCE] = reserved
    return h.new_request(
        req_id,
        int(env.config.audio_chunk_token_id),
        audio=row,
        identifier=f"uuid-{req_id}-{float(row[0])}-{final}-{reserved}",
    )


class _Held:
    """The scheduler's request: finished once it ended with an error."""

    def __init__(self) -> None:
        self.finished = False

    def is_finished(self) -> bool:
        return self.finished


def _core_errors(sampled, host: set[str] | None, req_ids: list[str], bound: int):
    """Core's classification of one step's sampler output: the runner derives
    the invalid-count flag from ``num_sampled`` as core's ``sample_tokens``
    does (``(num_sampled < 0) | (num_sampled > row_bound)``), ``AsyncOutput``
    merges the copied failure and invalid-count flags with the host-reported
    failures, and the scheduler records each request's error. Returns
    ``{req_id: error code}``."""
    import numpy as np
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    num_sampled = sampled.num_sampled.clone()
    exceeded = (num_sampled < 0) | (num_sampled > bound)
    output = ModelRunnerOutput(req_ids=req_ids, failed_req_ids=host)
    copied = object.__new__(AsyncOutput)
    copied.model_runner_output = output
    copied.failed_np = np.asarray(sampled.failed.tolist())
    copied.row_bound_exceeded_np = np.asarray(exceeded.tolist())
    copied._add_row_statuses()
    scheduler = SimpleNamespace(requests={r: _Held() for r in req_ids}, row_bound=bound)
    errors: dict = {}
    if output.failed_req_ids:
        Scheduler._add_failed_row_errors(scheduler, output.failed_req_ids, errors)
    if output.row_bound_exceeded_req_ids:
        Scheduler._add_row_bound_errors(
            scheduler, output.row_bound_exceeded_req_ids, errors
        )
    return {r: e.code for r, e in errors.items()}


@pytest.mark.engine
def test_a_row_mapped_to_another_requests_index_is_refused_before_any_page(env):
    """REG-STATE-002, REG-STATE-004: the model state keeps each request's
    ``req_index`` and checks every scheduled row's ``idx_mapping_np`` against
    it before the fresh-page initialization or the transaction; a permuted
    mapping raises naming the row and both indices, and no page is written
    and no ring slot taken."""
    streams = {"a": 1, "b": 2}
    real = env.runner._real_batch

    def permuted(output, computed):
        batch = real(output, computed)
        index = batch.idx_mapping_np[::-1].copy()
        return dataclasses.replace(
            batch, idx_mapping_np=index, idx_mapping=torch.from_numpy(index)
        )

    env.runner._real_batch = permuted
    before = _pools(env)
    taken = env.state._ring.steps_taken
    with pytest.raises(RuntimeError, match=r"row 0 .*idx_mapping_np 1.*req_index 0"):
        env.runner.real_step(
            h.scheduler_output(
                new=tuple(unit(env, r, 0) for r in streams), handles=dict(streams)
            )
        )
    assert env.state._requests["a"].req_index == 0
    assert env.state._requests["b"].req_index == 1
    after = _pools(env)
    assert [n for n in before if not torch.equal(before[n], after[n])] == []
    assert env.state._ring.steps_taken == taken


@pytest.mark.engine
@pytest.mark.parametrize("reserved", [0.5, float("nan"), 1.0e9], ids=str)
def test_the_reserved_header_slot_is_read_nowhere(env, reserved):
    """REG-INPUT-008, REG-INPUT-009: a version 3 unit whose reserved slot 5
    holds a fraction, NaN or a large value gives the same labels, values,
    statuses and pages as the same unit with 0 there."""
    streams = {"zero": 1, "odd": 2}
    pages = []
    for _ in range(2):
        env.runner.real_step(
            h.scheduler_output(
                new=(
                    _envelope_unit(env, "zero", reserved=0.0),
                    _envelope_unit(env, "odd", reserved=reserved),
                ),
                handles=dict(streams),
            )
        )
        statuses, failed = env.runner.commit_log[-1]
        assert statuses == {"zero": 0, "odd": 0} and not failed
        assert env.runner.failed_log[-1] is None
        labels, values = env.runner.label_log[-1], env.runner.value_log[-1]
        assert labels["zero"] == labels["odd"]
        assert values.get("zero") == values.get("odd")
        pages.append(_same_page(_page(env, 1), _page(env, 2)))
    assert pages == [[], []], pages


@pytest.mark.engine
def test_an_over_bound_row_reports_its_count_and_core_ends_it_as_row_bound_exceeded(
    env, monkeypatch
):
    """REG-FAIL-005, TXG-FI-010, REG-MS-005: a row whose decode reports 142
    labels at the row bound 141 (forced through a test-only override of the
    decode's result; no valid input produces it) reports 142 in
    ``num_sampled``, unclamped, with its failure flag and failure mark set; it
    emits and commits nothing. Core's runner derives the invalid-count flag
    from the count, and the stream ends with ``row_bound_exceeded``, not
    ``model_failure``; the neighbour commits its labels."""
    from vllm_nemotron_asr_streaming.nemotron_asr import advance

    bound = int(env.model.persistent_state_max_row_output_tokens)
    assert bound == 141
    reference, _ = run_units(env, {"ref": 3}, 3)
    streams = {"p": 1, "q": 2}
    env.runner.real_step(
        h.scheduler_output(
            new=tuple(unit(env, r, 0) for r in streams), handles=dict(streams)
        )
    )
    q_before = _page(env, 2)
    real = advance.advance_session

    def forced(*args, **kwargs):
        result = real(*args, **kwargs)
        lengths = result.token_lengths.clone()
        if lengths.shape[0] > 1:
            lengths[1] = bound + 1
        return dataclasses.replace(result, token_lengths=lengths)

    monkeypatch.setattr(advance, "advance_session", forced)
    env.runner.real_step(
        h.scheduler_output(
            new=tuple(unit(env, r, 1) for r in streams), handles=dict(streams)
        )
    )
    sampled = env.runner.sampler_log[-1]
    assert sampled.num_sampled.tolist() == [len(reference["ref"][1]), bound + 1]
    assert sampled.failed.tolist() == [False, True]
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"q"} and statuses["p"] == 0
    assert statuses["q"] & advance.ROW_STATUS_BURST_OVERFLOW
    assert env.runner.label_log[-1] == {"p": reference["ref"][1], "q": []}
    assert env.runner.failed_log[-1] is None
    # The failure mark is set; every other component of the page is as it
    # was before the step.
    assert int(_book(env, 2)[advance.BOOK_FAILURE_MARK]) == statuses["q"]
    assert _same_page(q_before, _page(env, 2), skip=(MARK_COMPONENT,)) == []
    errors = _core_errors(sampled, env.runner.failed_log[-1], ["p", "q"], bound)
    assert errors == {"q": "row_bound_exceeded"}


@pytest.mark.engine
def test_a_fresh_rows_device_failure_fails_the_already_delivered_next_row(async_env):
    """REG-FAIL-002 (second clause), REG-FAIL-001: a stream's first row fails
    on the device (an oversized final tail) while its second input is already
    delivered, as asynchronous scheduling issues it before the failure
    reaches the host. The second row reads the failure mark, fails on the
    device and commits nothing; the neighbour commits both units."""
    from vllm_nemotron_asr_streaming.nemotron_asr import advance
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        ROW_STATUS_FINAL_OVERSIZE,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
        RAW_SAMPLES_PER_CHUNK,
    )

    env = async_env
    width = RAW_SAMPLES_PER_CHUNK[tuple(CADENCES)[GEOMETRY]]
    streams = {"bad": 1, "good": 2}
    env.runner.real_step(
        h.scheduler_output(
            new=(
                _envelope_unit(env, "bad", final=True, valid=width),
                unit(env, "good", 0),
            ),
            handles=dict(streams),
        )
    )
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"bad"} and statuses["good"] == 0
    assert statuses["bad"] & ROW_STATUS_FINAL_OVERSIZE
    assert env.runner.failed_log[-1] is None, "the row failed on the device"
    bad_after_first = _page(env, 1)
    assert int(_book(env, 1)[advance.BOOK_FAILURE_MARK]) != 0
    env.runner.real_step(
        h.scheduler_output(
            new=(unit(env, "bad", 1), unit(env, "good", 1)), handles=dict(streams)
        )
    )
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"bad"} and statuses["good"] == 0
    assert statuses["bad"] & advance.ROW_STATUS_STREAM_FAILED
    assert env.runner.label_log[-1]["bad"] == []
    assert env.runner.label_log[-1]["good"]
    # Nothing committed: the page is as the first row left it, the mark
    # rewritten with the second row's status.
    after = _page(env, 1)
    assert _same_page(bad_after_first, after, skip=(MARK_COMPONENT,)) == []
    assert int(_book(env, 1)[advance.BOOK_FAILURE_MARK]) == statuses["bad"]
    errors = _core_errors(
        env.runner.sampler_log[-1], None, ["bad", "good"], env.model.row_bound
    )
    assert errors == {"bad": "model_failure"}


@pytest.mark.engine
def test_a_row_after_the_committed_final_tail_fails_on_the_device(env):
    """REG-FAIL-004: a stream whose final tail committed sends one more
    row; the row gets a nonzero status, sets its failure flag and commits
    nothing, and core ends the stream with ``model_failure``; the
    neighbour commits."""
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import CTR_FINALIZED

    streams = {"done": 1, "good": 2}
    for sequence, final in ((0, False), (1, True)):
        env.runner.real_step(
            h.scheduler_output(
                new=(
                    unit(env, "done", sequence, final=final),
                    unit(env, "good", sequence),
                ),
                handles=dict(streams),
            )
        )
        assert env.runner.commit_log[-1] == ({"done": 0, "good": 0}, set())
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        project_nemotron_state_pools,
    )

    counters = project_nemotron_state_pools(
        env.model._persistent_state_layer.component_pools,
        env.model._state_spec,
        n_layers=int(env.config.n_layers),
    ).frontend_counters
    assert int(counters[1, CTR_FINALIZED]) == 1
    finished = _page(env, 1)
    env.runner.real_step(
        h.scheduler_output(
            new=(unit(env, "done", 2), unit(env, "good", 2)), handles=dict(streams)
        )
    )
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"done"} and statuses["done"] != 0
    assert statuses["good"] == 0 and env.runner.label_log[-1]["good"]
    assert env.runner.label_log[-1]["done"] == []
    assert _same_page(finished, _page(env, 1), skip=(MARK_COMPONENT,)) == []
    errors = _core_errors(
        env.runner.sampler_log[-1],
        env.runner.failed_log[-1],
        ["done", "good"],
        env.model.row_bound,
    )
    assert errors == {"done": "model_failure"}


@pytest.mark.engine
def test_a_dummy_step_and_sampler_warm_up_between_real_steps_take_no_slot(
    async_env,
):
    """REG-RING-003: through ``NemotronASRModelState.prepare_inputs``, real
    steps take slots 0, 1, 0 of the two-slot ring; a dummy step and core's
    sampler warm-up (``dummy_sampler_run``) between them take none and leave
    the counter where it was."""
    env = async_env
    ring = env.state._ring
    assert ring.num_slots == 2
    streams = {"a": 1}
    taken = []
    for sequence in range(3):
        before = ring.steps_taken
        env.runner.real_step(
            h.scheduler_output(new=(unit(env, "a", sequence),), handles=streams)
        )
        assert ring.steps_taken == before + 1
        taken.append(ring.current.index)
        _, hidden, _ = env.runner.dummy_step(is_profile=False)
        assert ring.current is None
        env.runner.dummy_sampler_run(env.runner.sampler, hidden)
        assert ring.steps_taken == before + 1
    assert taken == [0, 1, 0]


@pytest.mark.engine
def test_fresh_slots_and_row_ends_reach_the_device_through_the_staging_ring(
    env, monkeypatch
):
    """REG-STAGE-001, REG-STAGE-002: the forward stages a step's fresh-row
    slots (``fresh_slots``) and a multi-token step's row ends (``row_ends``)
    through its own staging ring of ``B + 1`` buffer sets, each step between
    ``begin_step`` and ``end_step``, rather than building a device tensor
    from a host list."""
    from support import txg_steps as steps

    staging = env.model._page_staging
    assert staging is not None, "prepare_execution_memory allocates it"
    assert staging.depth == int(env.state.vllm_config.max_concurrent_batches) + 1
    log = []
    stage, begin, end = staging.stage, staging.begin_step, staging.end_step
    monkeypatch.setattr(
        staging, "stage", lambda name, t, d: (log.append(name), stage(name, t, d))[1]
    )
    monkeypatch.setattr(
        staging, "begin_step", lambda: (log.append("begin"), begin())[1]
    )
    monkeypatch.setattr(staging, "end_step", lambda d: (log.append("end"), end(d))[1])
    env.runner.real_step(h.scheduler_output(new=(unit(env, "a", 0),), handles={"a": 1}))
    assert log == ["begin", "fresh_slots", "end"], log
    log.clear()
    wide = steps.with_tokens(unit(env, "wide", 0), int(env.config.audio_chunk_token_id))
    steps.token_step(
        env.runner,
        unit(env, "b", 0),
        wide,
        counts={"wide": 2},
        handles={"b": 2, "wide": 3},
    )
    assert log == ["begin", "fresh_slots", "row_ends", "end"], log
    assert env.runner.failed_log[-1] == {"wide"}
