# SPDX-License-Identifier: Apache-2.0
"""The model state's call order (REG-MS-007), on CPU.

Core collects each real step it ran before it prepares the next: its
``sample_tokens`` runs ``postprocess_state`` right after ``execute_model``,
under synchronous and asynchronous scheduling alike, and the engine core
calls the next ``execute_model`` only after that. A dummy step (core's
profiling run, its kernel warm-up and the dummy forwards around the serving
capture) is never collected and stages no commit, and the captures run
through ``capture_cudagraphs``, which prepares no step. A real step whose
forward raised before it staged left nothing to collect.

The model state is the real class over a weightless model
(``support.state_layer``) with a real ``BoundedCommitSink`` on CPU. A real
step's completed forward is the sink's completion record: a recorded
completion event (``record_fence``, the record an all-failed step makes) or a
staged commit.
"""

from __future__ import annotations

import pytest
import torch
from support import state_layer as sl

pytestmark = pytest.mark.engine


@pytest.fixture
def state(card_dir):
    served = sl.served_config(card_dir)
    return sl.weightless_state(served, sl.layout_of(served))


def _sink(state):
    """A real commit sink installed as the model's own."""
    from vllm_nemotron_asr_streaming.nemotron_asr.commit_sink import (
        BoundedCommitSink,
    )

    sink = BoundedCommitSink(_Registry(), max_rows=4, device=torch.device("cpu"))
    state.model._commit_sink = sink
    return sink


def _real_step(state, sink, computed: int, *, completes: bool = True):
    """A real step of request ``a``: ``prepare_attn``, ``prepare_inputs``,
    then, when the forward completes, its completion record."""
    sl.attn(state)
    snapshot = sl.inputs(state, ("a",), (computed,))
    assert not snapshot.dummy_run
    if completes:
        sink.record_fence()
    return snapshot


def _dummy_step(state, *, profiling: bool) -> None:
    """A dummy step (a request ID the model state never recorded); the
    profiling dummy step has no ``prepare_attn`` before it."""
    if not profiling:
        sl.attn(state)
    snapshot = sl.inputs(state, ("req_0_random",), (0,))
    assert snapshot.dummy_run and snapshot.is_profile is profiling


# @spec REG-MS-007, REG-ENG-020
def test_steps_prepared_after_each_collection_run_in_order(state):
    sink = _sink(state)
    state.add_request(0, sl.request("a", 1))
    for computed in (0, 1, 2):
        _real_step(state, sink, computed)
        assert sink.awaits_collection
        sl.postprocess(state)
        assert not sink.awaits_collection


# @spec REG-MS-007
@pytest.mark.parametrize("next_step", ["real", "dummy", "profiling"])
def test_a_step_prepared_while_a_real_step_is_uncollected_raises(state, next_step):
    """The next step, real or dummy, is refused before anything changes; the
    refusal names the uncollected step and its request, that core collects
    each real step first, and that a fresh engine is required."""
    sink = _sink(state)
    state.add_request(0, sl.request("a", 1))
    uncollected = _real_step(state, sink, 0)
    epoch = state._epoch
    with pytest.raises(RuntimeError) as excinfo:
        if next_step == "real":
            _real_step(state, sink, 1, completes=False)
        else:
            _dummy_step(state, profiling=next_step == "profiling")
    message = str(excinfo.value)
    for needle in ("'a'", "postprocess_state", "fresh engine"):
        assert needle in message, (needle, message)
    assert state._snapshot is uncollected, "the uncollected step's plan was replaced"
    assert state._epoch == epoch
    assert sink.awaits_collection, "the uncollected commit status was consumed"


# @spec REG-MS-007
def test_a_later_collection_still_collects_the_refused_step(state):
    """The refusal changes nothing, so the earlier step's
    ``postprocess_state`` still collects it, and the next step then runs."""
    sink = _sink(state)
    state.add_request(0, sl.request("a", 1))
    _real_step(state, sink, 0)
    with pytest.raises(RuntimeError):
        _real_step(state, sink, 1, completes=False)
    sl.postprocess(state)
    assert not sink.awaits_collection
    _real_step(state, sink, 1)


# @spec REG-MS-007, REG-MEM-001
def test_dummy_steps_are_never_collected_and_need_no_collection(state):
    """Core's profiling dummy step, its warm-up dummy steps and the dummy
    forwards around the serving capture run no ``postprocess_state``: each
    replaces the previous dummy plan, and a real step follows them."""
    sink = _sink(state)
    state.add_request(0, sl.request("a", 1))
    _dummy_step(state, profiling=True)
    _dummy_step(state, profiling=False)
    _dummy_step(state, profiling=False)
    assert not sink.awaits_collection
    _real_step(state, sink, 0)
    sl.postprocess(state)
    _dummy_step(state, profiling=False)
    _real_step(state, sink, 1)


# @spec REG-MS-007, TXG-EXEC-015, TXG-TXN-008
def test_a_step_whose_reservation_was_cancelled_before_staging_needs_no_collection(
    state,
):
    """A transaction that raises before its stage cancels its reservation
    (TXG-TXN-008), which leaves nothing to collect. Here the step's
    reservation is made and cancelled on the real sink, as that path leaves
    it, and no forward runs; whether the worker goes on after such a failure
    is the environment's choice, and the next step is not refused for it."""
    sink = _sink(state)
    state.add_request(0, sl.request("a", 1))
    _real_step(state, sink, 0, completes=False)
    ticket = sink.reserve(_plan())
    assert not sink.awaits_collection, "a reservation is not yet a commit status"
    ticket.cancel()
    assert not sink.awaits_collection
    _real_step(state, sink, 0)
    sl.postprocess(state)


# @spec REG-MS-007
def test_a_model_without_a_sink_has_nothing_awaiting_collection(state):
    """Before the first real forward the model has no sink: nothing awaits
    collection, so the first step is never refused."""
    assert getattr(state.model, "_commit_sink", None) is None
    assert state.model.commit_status_awaits_collection() is False
    state.add_request(0, sl.request("a", 1))
    sl.attn(state)
    sl.inputs(state, ("a",), (0,))


class _Registry:
    """The lease surface ``BoundedCommitSink.reserve`` and ``collect``
    use: every binding is current."""

    def validate_lease(self, bindings) -> None:
        return None

    def lease_is_current(self, bindings) -> bool:
        return True


def _plan():
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        CommitPlan,
        PreparedRowBinding,
    )

    binding = PreparedRowBinding(
        request_id="a",
        block_id=1,
        admission_generation=1,
        geometry_id=0,
        prompt_index=0,
        prior_prompt_index=0,
        allow_prompt_transition=False,
        is_chunk=True,
        ready_deadline_ns=0,
    )
    return CommitPlan(bindings=(binding,), capture=None, progress=None)


# @spec REG-MS-007
def test_a_staged_commit_awaits_collection_and_a_cancelled_one_does_not():
    from vllm_nemotron_asr_streaming.nemotron_asr.commit_sink import (
        BoundedCommitSink,
    )

    sink = BoundedCommitSink(_Registry(), max_rows=2, device=torch.device("cpu"))
    assert not sink.awaits_collection
    ticket = sink.reserve(_plan())
    assert not sink.awaits_collection, "a reservation is not yet a commit status"
    ticket.stage(torch.zeros(1, dtype=torch.int32))
    assert sink.awaits_collection
    sink.collect()
    assert not sink.awaits_collection
    sink.reserve(_plan()).cancel()
    assert not sink.awaits_collection
