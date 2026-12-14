# SPDX-License-Identifier: Apache-2.0
"""Transaction-graph cells on input-driven streams, bit for bit against the
graphs-off transaction, through the model's real forward on CPU.

One option-on environment (``support.txgcap_harness.on_cpu``) starts under
the fake-capture seam, and :class:`support.txg_eager.EagerCells` makes each
cell's replay run the cell's own body. Every round schedules the same units
twice in the same worker: once with ``execute`` declining (the graphs-off
transaction, ``advance_model_rows``) and once covered by the cells, each arm
on its own pages. After each step the test compares the step's output ring
slot rows, the runner's reports and every component pool's page of each
stream with its twin in the other arm.
"""

from __future__ import annotations

import contextlib

import pytest
import torch
from support import txg_api as api

#: The CHUNK cells ``1..N`` and the step population the rounds need.
N = 3
CAPACITY = 14


def _slot_rows(state, rows: int) -> dict[str, list]:
    """The rows ``0..rows-1`` of the latest real step's output ring slot."""
    slot = state._ring.sampled_slot()
    return {
        "labels": slot.labels[:rows].clone(),
        "values": slot.values[:rows].clone(),
        "num_sampled": slot.num_sampled[:rows].clone(),
        "failed": slot.failed[:rows].clone(),
        "status": slot.status[:rows].clone(),
    }


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def _pages(env, block: int) -> dict[str, torch.Tensor]:
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        project_nemotron_state_pools,
    )

    pools = project_nemotron_state_pools(
        env.model._persistent_state_layer.component_pools,
        env.model._state_spec,
        n_layers=int(env.config.n_layers),
    )
    pages = {}
    for name in pools.__dataclass_fields__:
        value = getattr(pools, name)
        if isinstance(value, torch.Tensor):
            pages[name] = value[block].clone()
        elif isinstance(value, (list, tuple)):
            for index, pool in enumerate(value):
                pages[f"{name}.{index}"] = pool[block].clone()
    return pages


class Arms:
    """One option-on environment, run as two arms: ``off`` makes the
    binding's ``execute`` decline every step without classifying it, so the
    forward runs the graphs-off transaction; ``on`` lets the cells cover
    it."""

    def __init__(self, env, monkeypatch) -> None:
        from support.txg_eager import EagerCells

        self.env = env
        self.cells = EagerCells(env.model).install(monkeypatch)
        binding = api.binding_of(env.model)
        execute = binding.execute
        self.covered = 0
        self.calls = 0
        self.mode = "off"

        def toggled(*args, **kwargs):
            if self.mode == "off":
                return None
            self.calls += 1
            result = execute(*args, **kwargs)
            self.covered += bool(result)
            return result

        monkeypatch.setattr(binding, "execute", toggled)
        self.handles = {"off": {}, "on": {}}
        self.next_block = {"off": 1, "on": 1 + CAPACITY // 2}

    def rid(self, arm: str, name: str) -> str:
        return f"{arm}-{name}"

    def block(self, arm: str, name: str) -> int:
        handles = self.handles[arm]
        if name not in handles:
            handles[name] = self.next_block[arm]
            self.next_block[arm] += 1
        return handles[name]

    def step(self, arm: str, units: list[tuple[str, object]]) -> dict:
        from support import model_harness as h

        self.mode = arm
        requests = []
        handles = {}
        for name, build in units:
            request = build(self.rid(arm, name))
            requests.append(request)
            handles[request.req_id] = self.block(arm, name)
        runner = self.env.runner
        runner.real_step(h.scheduler_output(new=tuple(requests), handles=handles))
        prefix = f"{arm}-"
        statuses, failed = runner.commit_log[-1]
        return {
            "slot": _slot_rows(self.env.state, len(requests)),
            "labels": {k[len(prefix) :]: v for k, v in runner.label_log[-1].items()},
            "values": {k[len(prefix) :]: v for k, v in runner.value_log[-1].items()},
            "statuses": {k[len(prefix) :]: v for k, v in statuses.items()},
            "failed": {k[len(prefix) :] for k in failed},
            "taken": {k[len(prefix) :] for k in (runner.failed_log[-1] or ())},
        }

    def round(self, units: list[tuple[str, object]]) -> tuple[dict, dict]:
        """The same units in both arms, graphs off first. Returns both
        reports after checking that they and every stream's pages agree."""
        off = self.step("off", units)
        calls, covered = self.calls, self.covered
        on = self.step("on", units)
        problems = []
        for field, a in off["slot"].items():
            if not _same(a, on["slot"][field]):
                problems.append(f"slot {field} differ")
        for field in ("labels", "values", "statuses", "failed", "taken"):
            if off[field] != on[field]:
                problems.append(f"{field} differ: {off[field]} != {on[field]}")
        for name in self.handles["on"]:
            a = _pages(self.env, self.handles["off"][name])
            b = _pages(self.env, self.handles["on"][name])
            for component, page in a.items():
                if not _same(page, b[component]):
                    problems.append(f"stream {name}: page component {component}")
        assert problems == [], problems
        on["calls"], on["covered"] = self.calls - calls, self.covered - covered
        return off, on


@pytest.fixture
def arms(on_cpu, monkeypatch):
    run = on_cpu(n=N, max_num_seqs=N, capacity=CAPACITY)
    run.core.startup()
    return Arms(run.env, monkeypatch)


def _unit(env, **kwargs):
    from support import txgcap_harness as t

    def build(req_id):
        return t.stream_unit(env, req_id, **kwargs)

    return build


def _policy_unit(env, **kwargs):
    from support import model_harness as h
    from support import txgcap_harness as t

    def build(req_id):
        request = t.with_endpoint_policy(
            t.stream_unit(env, req_id, **kwargs), threshold_frames=1
        )
        extra = dict(request.sampling_params.extra_args or {})
        extra["label_confidence"] = True
        return h.with_extra_args(request, extra)

    return build


def _non_carrier_unit(env, *, sequence: int):
    """A later unit whose scheduled token is not the stream carrier (the EOS
    token), with a well-formed envelope: it fails on the device with
    ``ROW_STATUS_ROLE_MISMATCH`` (REG-STATE-015)."""
    from support import model_harness as h

    def build(req_id):
        return h.new_request(
            req_id,
            int(env.config.eos_token_id),
            audio=h.stream_envelope(geometry=env.geometry, sequence=sequence),
            identifier=f"uuid-{req_id}-{sequence}",
        )

    return build


def _bad_version_unit(env):
    """A first unit whose envelope version the model does not accept: the
    row fails at planning (REG-INPUT-009) on the stream carrier."""
    from support import model_harness as h

    def build(req_id):
        row = h.stream_envelope(geometry=env.geometry)
        row[0] = 7.0
        return h.new_request(
            req_id,
            int(env.config.audio_chunk_token_id),
            audio=row,
            identifier=f"uuid-{req_id}-version",
        )

    return build


@contextlib.contextmanager
def _blank_bias(env):
    """Bias the joint's final linear toward blank, as test_endpoint does: the
    test model's untrained weights emit a label on every frame, so with the
    bias every frame of a unit is blank and a stream that emitted labels in
    its earlier unit fires its end of utterance. The bias is a value change
    in place: every captured address stays."""
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import Joint

    joints = [m for m in env.model.modules() if isinstance(m, Joint)]
    assert joints, "the model has no joint"
    saved = []
    with torch.no_grad():
        for joint in joints:
            bias = joint.joint_net[-1].bias
            saved.append((bias, bias.detach().clone()))
            bias[-1] += 1.0e4
    try:
        yield
    finally:
        with torch.no_grad():
            for bias, value in saved:
                bias.copy_(value)


@pytest.mark.engine
# @spec TXG-EQ-001, TXG-CELL-003, TXG-MASK-006, TXG-COV-012, TXG-FAIL-009
# @spec REG-RING-004, REG-FAIL-001, REG-FAIL-003
def test_cells_match_the_graphs_off_transaction_bit_for_bit(arms):
    """Rounds of real steps, each run graphs-off and then by the cells:
    a fresh step of three streams (one with an endpoint policy and the
    label-confidence opt-in), a step whose policy row fires its end of
    utterance, a step whose non-carrier row fails on the device beside two
    neighbours that commit, a step mixing a planning-failed row with CHUNK
    rows, an all-failed step and the final tails. Every output ring row,
    report and page agrees bit for bit, and every step with a CHUNK row is
    covered by a cell."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        BOOK_FAILURE_MARK,
        ROW_STATUS_PLANNED_REJECTION,
        ROW_STATUS_ROLE_MISMATCH,
    )

    env = arms.env
    eou = int(env.config.eou_token_id)
    _, on = arms.round(
        [
            ("p", _policy_unit(env)),
            ("q", _unit(env)),
            ("r", _unit(env)),
        ]
    )
    assert on["covered"] == 1
    assert all(on["labels"][name] for name in "pqr"), "the first unit emitted no label"
    assert on["values"]["p"] and all(row[0] != 0.0 for row in on["values"]["p"])

    # Blank units until the policy row's run reaches its threshold: the row
    # fires inside a cell, emitting the EOU token alone.
    fired_at = None
    with _blank_bias(env):
        for sequence in (1, 2, 3):
            _, on = arms.round(
                [
                    ("p", _policy_unit(env, sequence=sequence)),
                    ("q", _unit(env, sequence=sequence)),
                    ("r", _unit(env, sequence=sequence)),
                ]
            )
            assert on["covered"] == 1
            assert on["labels"]["q"] == [] and on["labels"]["r"] == []
            if on["labels"]["p"]:
                fired_at = sequence
                break
    assert fired_at is not None, "the policy row never fired"
    assert on["labels"]["p"] == [eou], on["labels"]["p"]
    assert on["values"]["p"] == [[0.0, -1.0]], on["values"]["p"]
    sequence = fired_at + 1

    _, on = arms.round(
        [
            ("p", _policy_unit(env, sequence=sequence)),
            ("q", _non_carrier_unit(env, sequence=sequence)),
            ("r", _unit(env, sequence=sequence)),
        ]
    )
    assert on["covered"] == 1
    assert on["failed"] == {"q"}
    assert on["statuses"]["q"] & ROW_STATUS_ROLE_MISMATCH
    assert on["statuses"]["p"] == 0 and on["statuses"]["r"] == 0
    assert on["labels"]["r"], "the non-carrier row's neighbour emitted nothing"
    book = _pages(env, arms.handles["on"]["q"])["replay_book"]
    assert int(book[BOOK_FAILURE_MARK]) & ROW_STATUS_ROLE_MISMATCH

    wrong = (env.geometry + 1) % 4
    _, on = arms.round(
        [
            ("p", _policy_unit(env, sequence=sequence + 1)),
            ("x", _unit(env, geometry=wrong)),
            ("r", _unit(env, sequence=sequence + 1)),
        ]
    )
    assert on["covered"] == 1
    assert on["taken"] == {"x"} and on["failed"] == {"x"}
    assert on["statuses"]["x"] == ROW_STATUS_PLANNED_REJECTION
    rejected = on["slot"]["status"] == ROW_STATUS_PLANNED_REJECTION
    assert int(rejected.sum()) == 1
    assert bool(on["slot"]["failed"][rejected].all())
    assert int(on["slot"]["num_sampled"][rejected].sum()) == 0

    # A row on the stream carrier that fails at planning (an envelope version
    # the model does not accept) is bound non-CHUNK: the cell at K = 2 runs
    # the live rows, and the failed row takes the rejected-row select.
    _, on = arms.round(
        [
            ("p", _policy_unit(env, sequence=sequence + 2)),
            ("v", _bad_version_unit(env)),
            ("r", _unit(env, sequence=sequence + 2)),
        ]
    )
    assert on["covered"] == 1
    assert on["taken"] == {"v"} and on["failed"] == {"v"}
    assert on["statuses"]["v"] == ROW_STATUS_PLANNED_REJECTION
    assert arms.cells.runs[-1] == (env.geometry, "chunk", 2), arms.cells.runs[-1]
    assert on["statuses"]["p"] == 0 and on["statuses"]["r"] == 0

    histogram = dict(api.binding_of(env.model)._histogram)
    _, on = arms.round([("y", _unit(env, geometry=wrong))])
    assert on["calls"] == 0, "an all-failed step reached execute"
    assert on["taken"] == {"y"}
    after = api.binding_of(env.model)._histogram
    assert after.get(0, 0) == histogram.get(0, 0) + 2  # one bypass per arm

    _, on = arms.round(
        [
            ("p", _policy_unit(env, sequence=sequence + 3, final=True)),
            ("r", _unit(env, sequence=sequence + 3, final=True)),
        ]
    )
    assert on["covered"] == 1
    assert arms.cells.runs, "no cell ran"


@pytest.mark.engine
# @spec TXG-FI-010, TXG-CHAIN-004, REG-FAIL-005, REG-FAIL-001
def test_an_over_bound_row_writes_the_same_bits_graphs_off_and_in_a_cell(
    arms, monkeypatch
):
    """A row whose decode reports one label more than the row bound (forced
    through a test-only override of the decode's result) writes the same
    output ring bits, reports and pages graphs-off and in a cell: its count
    above the bound, unclamped, its failure flag and the burst-overflow
    status, no label, and its failure mark; its neighbours commit."""
    import dataclasses

    from vllm_nemotron_asr_streaming.nemotron_asr import advance

    env = arms.env
    bound = int(env.model.persistent_state_max_row_output_tokens)
    units = [("p", _unit(env)), ("q", _unit(env)), ("r", _unit(env))]
    arms.round(units)
    real = advance.advance_session

    def forced(*args, **kwargs):
        result = real(*args, **kwargs)
        lengths = result.token_lengths.clone()
        if lengths.shape[0] > 1:
            lengths[1] = bound + 1
        return dataclasses.replace(result, token_lengths=lengths)

    monkeypatch.setattr(advance, "advance_session", forced)
    later = [(name, _unit(env, sequence=1)) for name in "pqr"]
    _, on = arms.round(later)
    assert on["covered"] == 1
    assert on["slot"]["num_sampled"][1] == bound + 1
    assert on["slot"]["failed"].tolist() == [False, True, False]
    assert on["statuses"]["q"] & advance.ROW_STATUS_BURST_OVERFLOW
    assert on["statuses"]["p"] == 0 and on["statuses"]["r"] == 0
    assert on["failed"] == {"q"} and not on["taken"]
    assert on["labels"]["q"] == [] and on["labels"]["p"] and on["labels"]["r"]
    book = _pages(env, arms.handles["on"]["q"])["replay_book"]
    assert int(book[advance.BOOK_FAILURE_MARK]) == on["statuses"]["q"]
