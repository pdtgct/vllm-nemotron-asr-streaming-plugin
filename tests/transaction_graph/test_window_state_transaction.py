# SPDX-License-Identifier: Apache-2.0
"""The projected attention window through the transaction (O5).

Under ``experimental_encoder_window_state`` ``"projections"`` a row's ring
planes, head and valid count are authored by the transaction itself:
``model_rows_body`` gathers each ring in logical order and describes its slot
scatters, and the commit stores them. These tests drive real steps over real
row fixtures (``support.txg_transaction``) through the graphs-off transaction
(``advance_model_rows``: ``model_rows_body`` then ``commit_model_rows``) and
through the transaction graph's cell body (``TransactionGraphBinding.
_run_cell``, which issues the same descriptors through
``execute_body_scatters``), and compare:

Both storage layouts run every case (``experimental_encoder_window_layout``
``"ring"`` and ``"shift"``; the shift layout keeps the planes in logical
order, advances them by the inputs form's per-row gather and commits them whole
by the page scatter, with no head and no slot scatter).

* statuses, labels and counts with the ``"inputs"`` form's, step by step;
* every page after the step, plane by plane: a failed or rejected row keeps
  its slots, head and valid count bit for bit; a clean row's logical window
  is its old window shifted by its new frames and its head and valid count
  advance together; a fresh row on a reused page never reads the stale
  planes; a row with no new frame (n_b = 0) keeps its planes and head.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from support import txg_eager as eager
from support import txg_transaction as tx

from vllm_nemotron_asr_streaming.nemotron_asr import advance

pytestmark = pytest.mark.engine

CC = ("chunk", False)
CF = ("chunk", True)
OC = ("other", False)
LOOKAHEAD = 3
LAYOUTS = ("ring", "shift")
PROJECTIONS = {"experimental_encoder_window_state": "projections"}


def layout_overrides(layout: str) -> dict:
    return {**PROJECTIONS, "experimental_encoder_window_layout": layout}


@pytest.fixture(scope="module", params=LAYOUTS)
def layout(request):
    return request.param


@pytest.fixture(scope="module")
def forms(tmp_path_factory, layout):
    root = tmp_path_factory.mktemp("window-forms")
    built = {
        "inputs": tx.build_env(root / "inputs", LOOKAHEAD),
        "projections": tx.build_env(
            root / "projections", LOOKAHEAD, overrides=layout_overrides(layout)
        ),
    }
    # The layout the test follows is the layout that was configured.
    assert _shift(built["projections"].template) == (layout == "shift")
    return built


@pytest.fixture
def spied(monkeypatch):
    """Every ``model_rows_body`` result and ``commit_model_rows`` call of the
    graphs-off transaction, recorded."""
    seen = {"bodies": [], "commits": 0}
    body_of = advance.model_rows_body
    commit_of = advance.commit_model_rows

    def body(*args, **kwargs):
        result = body_of(*args, **kwargs)
        seen["bodies"].append(result)
        return result

    def commit(*args, **kwargs):
        seen["commits"] += 1
        return commit_of(*args, **kwargs)

    monkeypatch.setattr(advance, "model_rows_body", body)
    monkeypatch.setattr(advance, "commit_model_rows", commit)
    return seen


# ---------------------------------------------------------------------------
# Page contents


def _view(pools, name, layer, block):
    return pools.tensors[name][layer][block]


def _shift(pools) -> bool:
    """Whether ``pools`` hold the shift layout (planes, no head pools)."""
    return not pools.tensors["head_pools"]


def _logical(pools, layer, block):
    """Layer ``layer``'s key and value planes of ``block`` in logical order."""
    if _shift(pools):
        return tuple(
            pools.tensors[name][layer][block] for name in ("key_pools", "value_pools")
        )
    head = _view(pools, "head_pools", layer, block).reshape(1)
    valid = _view(pools, "len_pools", layer, block).reshape(1)
    key_pool = pools.tensors["key_pools"][layer]
    capacity = int(key_pool.shape[1])
    slot, live = advance._window_ring_index(head, valid, capacity)
    pages = torch.tensor([block])
    return tuple(
        advance._gather_window_plane(pools.tensors[name][layer], pages, slot, live)[0]
        for name in ("key_pools", "value_pools")
    )


def _same(a, b):
    return tx.same_bits(a, b)


def _check_page(before, after, block, *, failed, fresh, label):
    layers = len(before.tensors["key_pools"])
    capacity = int(before.tensors["key_pools"][0].shape[1])
    shift = _shift(before)
    names = ("key_pools", "value_pools", "len_pools") + (
        () if shift else ("head_pools",)
    )
    if failed:
        # A failed or rejected row stores nothing: planes, head and valid
        # count are bit-identical, every layer.
        for layer in range(layers):
            for name in names:
                assert _same(
                    _view(before, name, layer, block), _view(after, name, layer, block)
                ), (label, name, layer)
        return None
    if shift:
        # No head: the frames the step stored are the valid count's growth
        # (the window never saturates in these fixtures).
        old_head = 0
        old = 0 if fresh else int(_view(before, "len_pools", 0, block))
        new_frames = int(_view(after, "len_pools", 0, block)) - old
        assert 0 <= new_frames and old + new_frames < capacity, (label, new_frames)
    else:
        heads = {
            int(_view(after, "head_pools", layer, block)) for layer in range(layers)
        }
        assert len(heads) == 1, (label, heads)
        old_head = 0 if fresh else int(_view(before, "head_pools", 0, block))
        new_frames = (heads.pop() - old_head) % capacity
    for layer in range(layers):
        old_valid = 0 if fresh else int(_view(before, "len_pools", layer, block))
        assert int(_view(after, "len_pools", layer, block)) == min(
            old_valid + new_frames, capacity
        ), (label, layer)
        if fresh:
            old_key = old_value = torch.zeros_like(
                _view(before, "key_pools", layer, block)
            )
        else:
            old_key, old_value = _logical(before, layer, block)
        new_key, new_value = _logical(after, layer, block)
        keep = capacity - new_frames
        assert _same(new_key[:keep], old_key[new_frames:]), (label, "key", layer)
        assert _same(new_value[:keep], old_value[new_frames:]), (label, "value", layer)
        written = {(old_head + j) % capacity for j in range(new_frames)}
        for name in ("key_pools", "value_pools"):
            for slot in range(0 if shift else capacity):
                if slot not in written:
                    assert _same(
                        before.tensors[name][layer][block, slot],
                        after.tensors[name][layer][block, slot],
                    ), (label, name, layer, slot)
        if new_frames:
            assert new_key[keep:].any() and new_value[keep:].any(), (label, layer)
    return new_frames


def _check_step(step, outcome, *, expect_empty=()):
    """Every row's page after ``outcome`` against its page in ``step``;
    returns each row's new frame count (``None`` for a failed row)."""
    frames = []
    for row, fixture in enumerate(step.fixtures):
        block = row + 1
        failed = int(outcome.status[row]) != 0
        count = _check_page(
            step.pools,
            outcome.pools,
            block,
            failed=failed,
            fresh=fixture.fresh and fixture.kind == "chunk",
            label=fixture.name,
        )
        if row in expect_empty:
            assert count == 0, (fixture.name, count)
        frames.append(count)
    # Nothing is ever stored to the null page.
    for (name, after), (_, before) in zip(
        outcome.pools.flat(), step.pools.flat(), strict=True
    ):
        assert _same(after[0], before[0]), f"{name}: the null page changed"
    return frames


def _compare_forms(step_of, forms, spied=None, **overrides):
    """The same step on both forms: equal statuses, labels and counts; the
    projections page checks; returns the projections outcome and step."""
    results = {}
    for form, env in forms.items():
        step = step_of(env)
        results[form] = (step, env.run(step, **overrides))
    (_, ref), (step, got) = results["inputs"], results["projections"]
    for name in ("status", "labels", "num_sampled", "failed"):
        assert torch.equal(getattr(ref, name), getattr(got, name)), name
    return step, got


def _expect_descriptors(spied, env):
    """The ring body described one slot scatter per layer and plane; the shift
    body described none (its planes are page scatters)."""
    layers = len(env.template.tensors["key_pools"])
    assert spied["bodies"], "model_rows_body did not run"
    expected = 0 if _shift(env.template) else 2 * layers
    assert all(len(body.slot_scatters) == expected for body in spied["bodies"][-1:])
    assert spied["commits"] >= 1


# ---------------------------------------------------------------------------
# Graphs-off transaction (model_rows_body, commit_model_rows)


def test_clean_rows_advance_planes_head_and_valid_together(forms, spied):
    step, got = _compare_forms(
        lambda env: env.compose([env.accepted(CC), env.accepted(CF), env.accepted(CC)]),
        forms,
    )
    _expect_descriptors(spied, forms["projections"])
    assert got.status.tolist() == [0, 0, 0]
    frames = _check_step(step, got)
    assert all(count and count > 0 for count in frames), frames


def test_device_failures_and_a_planned_rejection_keep_their_pages(forms, spied):
    """Real statuses: every device-side class a fixture reproduces, on a
    continuing and on a fresh row, a planning-failed row and clean rows
    beside them."""

    def step_of(env):
        rejected = [
            fixture
            for config in (CC, CF)
            for _, fixture in tx.rejection_fixtures(env)[config]
        ]
        assert rejected, "no rejection fixture reproduces a class"
        return env.compose(
            [*rejected, env.accepted(OC), env.accepted(CC), env.accepted(CF)]
        )

    step, got = _compare_forms(step_of, forms)
    statuses = got.status.tolist()
    assert any(s != 0 for s in statuses[:-3]) and statuses[-3] != 0
    assert statuses[-2:] == [0, 0]
    _check_step(step, got)
    # The same classes keep their statuses in the "inputs" form (compared in
    # _compare_forms); a failed row reports no label.
    assert not got.labels[got.status != 0].any()


def _failing_late(real):
    """The chunk transition, then the first row marked as failing the counter
    invariant: a device failure decided after the encoder ran, so the row
    holds new frames in scratch, with every other row untouched."""

    def transition(*args, **kwargs):
        result = real(*args, **kwargs)
        bad = torch.zeros_like(result.counter_invariant_bad)
        bad[0] = True
        return dataclasses.replace(
            result, counter_invariant_bad=result.counter_invariant_bad | bad
        )

    return transition


def test_a_late_device_failure_keeps_its_page(forms, spied):
    """The row fails after the encoder ran, so its new frames exist in
    scratch with a nonzero count, and none of its planes, head or valid
    count is stored."""
    step, got = _compare_forms(
        lambda env: env.compose([env.accepted(CC), env.accepted(CF), env.accepted(CC)]),
        forms,
        bucket_transition=_failing_late(advance.advance_chunk_bucket),
    )
    assert got.status.tolist() == [advance.ROW_STATUS_BOOK_INVARIANT, 0, 0]
    # The failed row's descriptor carried frames: the predicate alone kept them.
    body = spied["bodies"][-1]
    if body.slot_scatters:
        assert int(body.slot_scatters[0].count[0]) > 0
        assert int(body.slot_scatters[0].row_status[0]) != 0
    else:
        # The shift layout: the advanced plane is a page scatter.
        capacity = int(forms["projections"].template.tensors["key_pools"][0].shape[1])
        planes = [op for op in body.scatters if op.pool.shape[1] == capacity]
        assert planes and all(int(op.row_status[0]) != 0 for op in planes)
    _check_step(step, got)


def test_a_fresh_row_on_a_reused_page_never_reads_its_stale_planes(forms, spied):
    def step_of(env):
        # The reused page holds a retired session's planes, head and valid.
        reused = env.accepted(CF).but(page=env.accepted(CC).page)
        return env.compose([reused, env.accepted(CF)])

    step, got = _compare_forms(step_of, forms)
    assert got.status.tolist() == [0, 0]
    frames = _check_step(step, got)
    # The stale row's step equals the clean fresh row's: same frames, and a
    # logical window that is exactly its own new frames over zeros.
    assert frames[0] == frames[1] and frames[0] > 0
    key, _ = _logical(got.pools, 0, 1)
    assert not key[: key.shape[0] - frames[0]].any()
    # Block 1's head and valid count restart from zero.
    if not _shift(got.pools):
        assert int(_view(got.pools, "head_pools", 0, 1)) == frames[0]
    assert int(_view(got.pools, "len_pools", 0, 1)) == frames[0]


def test_a_row_without_a_new_frame_keeps_its_planes_and_head(forms, spied):
    def step_of(env):
        empty = tx.final_tail(env.accepted(CC), 0, LOOKAHEAD)
        return env.compose([empty, env.accepted(CC)])

    step, got = _compare_forms(step_of, forms)
    assert got.status.tolist() == [0, 0]
    frames = _check_step(step, got, expect_empty=(0,))
    assert frames[0] == 0 and frames[1] > 0
    for layer in range(len(got.pools.tensors["key_pools"])):
        for name in ("key_pools", "value_pools") + (
            () if _shift(got.pools) else ("head_pools",)
        ):
            assert _same(
                _view(step.pools, name, layer, 1), _view(got.pools, name, layer, 1)
            ), (name, layer)


def _blank_bias(env, monkeypatch):
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import Joint

    joints = [m for m in env.model.modules() if isinstance(m, Joint)]
    assert joints, "the model has no joint"
    for joint in joints:
        final = joint.joint_net[-1]
        bias = final.bias.detach().clone()
        bias[-1] += 1.0e4
        monkeypatch.setattr(
            final, "bias", torch.nn.Parameter(bias, requires_grad=False)
        )


def _primed(env, windows=(2, 1)):
    from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
        BOOK_HAS_LABEL,
        BOOK_HIST,
        BOOK_SEEN,
        EndpointPolicy,
    )

    step = env.compose([env.accepted(CC), env.accepted(CF)], endpoint=True)
    columns = torch.tensor(
        [EndpointPolicy.window(t).columns() for t in windows], dtype=torch.int64
    )
    plan = dataclasses.replace(
        step.plan,
        endpoint_window=columns[:, 0].clone(),
        endpoint_min_blank=columns[:, 1].clone(),
        endpoint_mask=columns[:, 2].clone(),
    )
    step = dataclasses.replace(step, plan=plan)
    book = step.pools.tensors["endpoint_book_pool"]
    book[1, BOOK_HIST] = -1
    book[1, BOOK_SEEN] = 64
    book[1, BOOK_HAS_LABEL] = 1
    return step


def test_an_endpoint_firing_keeps_the_ring_state_of_its_stream(
    forms, spied, monkeypatch
):
    """The endpoint fires (the primed row's endpoint book resets) and the row
    is a clean row: its ring advances exactly as a continuing row's does."""
    for env in forms.values():
        _blank_bias(env, monkeypatch)
    step, got = _compare_forms(_primed, forms)
    assert got.status.tolist() == [0, 0]
    assert got.pools.tensors["endpoint_book_pool"][1].tolist() == [0, 0, 0]
    frames = _check_step(step, got)
    assert all(count > 0 for count in frames)


# ---------------------------------------------------------------------------
# O4: the memory profile


def test_o4_the_memory_profile_counts_both_staged_planes(forms, monkeypatch):
    """The profile runs the real transaction over pools of the selected
    page, so what it stages is what the transaction allocates. The staged
    bytes are read from the gathered state of each form's run: the inputs
    form's one plane per layer, the projected form's key and value planes
    per layer (each the size of the inputs plane), and, in the ring layout
    only, the scratch for the step's new frames (rows, F, d) of both planes.
    Nothing is compared with a constant."""
    from vllm_nemotron_asr_streaming.nemotron_asr import profile_execution as pe

    staged: dict[str, dict[str, int]] = {}
    for form, env in forms.items():
        recorded: list[dict[str, int]] = []
        real_class = advance._GatheredCaches

        class Recording(real_class):
            def __init__(self, state, log_=recorded):
                super().__init__(state)
                log_.append(
                    {
                        name: sum(
                            t.numel() * t.element_size()
                            for t in (getattr(state, name, None) or ())
                        )
                        for name in ("channel", "key", "value", "new_key", "new_value")
                    }
                )

        with monkeypatch.context() as patch:
            patch.setattr(advance, "_GatheredCaches", Recording)
            rows = 3
            # The profile's transaction (``run_persistent_state_profile``'s
            # ``invoke``) over its own ephemeral pools; the model's encoder
            # execution is sealed by the drive, so the call is made directly.
            model = env.model
            invocation = pe.build_profile_invocation(
                model.config,
                num_rows=rows,
                device=torch.device("cpu"),
                geometry_id=env.geometry,
            )
            body = advance.advance_model_rows(
                model.core,
                invocation.input_ids,
                invocation.inputs_embeds,
                invocation.plan,
                **invocation.pools.pool_kwargs(),
                eou_token_id=int(model.config.eou_token_id),
                decode_resolver=pe._profile_decode_resolver(model),
                # The dynamic encoder: the sealed static arm runs only its warmed
                # populations, and stages the same planes.
                encoder_transition=None,
                placeholder_id=int(model.config.audio_chunk_token_id),
                row_bound=model.row_bound,
                output=None,
                memory_profile=True,
                graph_covers_decode=False,
                staging=None,
            )
        assert recorded, "the profile gathered no state"
        staged[form] = recorded[-1]
        if form == "inputs":
            assert staged[form]["channel"] > 0 and not body.slot_scatters
            continue
        projected = staged[form]
        assert projected["channel"] == 0
        assert projected["key"] == projected["value"] > 0
        if not invocation.pools.head:
            # No scratch, no slot scatter: the planes are advanced in place.
            assert projected["new_key"] == projected["new_value"] == 0
            assert not body.slot_scatters
        else:
            layers = len(env.template.tensors["time_pools"])
            scratch = [op.scratch for op in body.slot_scatters]
            assert len(scratch) == 2 * layers
            assert projected["new_key"] + projected["new_value"] == sum(
                t.numel() * t.element_size() for t in scratch
            )
    # Both planes, either layout: the projected gather is twice the inputs form's.
    assert staged["projections"]["key"] + staged["projections"]["value"] == (
        2 * staged["inputs"]["channel"]
    )


# ---------------------------------------------------------------------------
# The transaction graph's commit (the cell body)


@pytest.fixture(params=LAYOUTS)
def covered(on_cpu, monkeypatch, request):
    run = on_cpu(
        n=4,
        max_num_seqs=4,
        right_context=LOOKAHEAD,
        overrides=layout_overrides(request.param),
    )
    built = eager.build_covered(monkeypatch, run, lookahead=LOOKAHEAD)
    assert _shift(built.env.template) == (request.param == "shift")
    return built


def _covered_scenarios(env):
    rejected = [
        fixture
        for config in (CC, CF)
        for _, fixture in tx.rejection_fixtures(env)[config]
    ][:2]
    reused = env.accepted(CF).but(page=env.accepted(CC).page)
    empty = tx.final_tail(env.accepted(CC), 0, LOOKAHEAD)
    return {
        "clean": [env.accepted(CC), env.accepted(CF), env.accepted(CC)],
        "failed-and-planned": [*rejected, env.accepted(OC), env.accepted(CC)][:4],
        "reused-page": [reused, env.accepted(CC)],
        "no-new-frame": [empty, env.accepted(CC)],
    }


def _covered_step(env, scenario):
    return env.compose(_covered_scenarios(env)[scenario])


@pytest.mark.parametrize(
    "scenario", ["clean", "failed-and-planned", "reused-page", "no-new-frame"]
)
def test_the_cell_commit_equals_the_graphs_off_commit_and_keeps_the_pages(
    covered, scenario
):
    """The cell body (``_run_cell``: ``model_rows_body``, then
    ``execute_body_scatters``) leaves every page of every pool bit-identical
    to the graphs-off transaction's, and the page checks hold on it."""
    env = covered.env
    step = _covered_step(env, scenario)
    assert covered.compare(step) == []
    outcome = covered.run(step)
    assert outcome is not None, "execute declined the step"
    _check_step(
        step,
        outcome,
        expect_empty=(0,) if scenario == "no-new-frame" else (),
    )


def test_the_cell_commit_with_an_endpoint_firing(covered, monkeypatch):
    env = covered.env
    _blank_bias(env, monkeypatch)
    step = _primed(env)
    assert covered.compare(step) == []
    outcome = covered.run(step)
    assert outcome.pools.tensors["endpoint_book_pool"][1].tolist() == [0, 0, 0]
    _check_step(step, outcome)
