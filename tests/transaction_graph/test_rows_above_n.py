# SPDX-License-Identifier: Apache-2.0
"""A step with more live CHUNK rows than ``N`` (``N < max_num_seqs``) under the
options a wide-session server sets together: ``experimental_narrow_rows``
(geometry-wide carrier rows), ``experimental_decode_gate`` and the FP16
encoder state and compute, at 160 ms.

The step has no cell (the cells are captured only for ``N`` rows and fewer), so
it falls back once, counted ``chunk-uncovered`` at its row count, launches no
cell, and equals the same rows through the model with transaction graphs off.
The buffers a covered step uses are sized by the largest step population
(``min(max_num_seqs, max_num_batched_tokens)``), not by ``N``, so a step of more
than ``N`` rows reaches none of them; this test drives such a step on CPU
through the fake-capture seam (``on_cpu``). The reference runs the same rows
with the eager encoder (the graphed arms warm up on CUDA); the fallback step's
encoder replay is the eager call under the seam.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.engine

N = 2
MAX_NUM_SEQS = 6
ROWS = 5
#: 160 ms.
RIGHT_CONTEXT = 1
OPTIONS = {
    "experimental_narrow_rows": True,
    "experimental_decode_gate": True,
    "experimental_encoder_state_dtype": "float16",
    "experimental_encoder_compute_dtype": "float16",
}


def _rows(geometry: int):
    """``ROWS`` narrow carrier rows: the 7-value header and one regular unit of
    samples (the width ``experimental_narrow_rows`` gives), each its own
    samples."""
    from support import model_harness as h

    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
        RAW_SAMPLES_PER_CHUNK,
    )

    width = RAW_SAMPLES_PER_CHUNK[tuple(CADENCES)[geometry]]
    rows = []
    for index in range(ROWS):
        row = h.stream_envelope(
            geometry=geometry, sequence=index, final=False, valid_samples=width
        )[: 7 + width].clone()
        assert 7 < row.shape[0] and (row.shape[0] - 7) % 1280 == 0
        rows.append(row)
    return rows


def _requests(env, rows):
    from support import model_harness as h

    return [
        h.new_request(
            f"w{index}",
            int(env.config.audio_chunk_token_id),
            audio=row.clone(),
            identifier=f"uuid-w{index}",
        )
        for index, row in enumerate(rows)
    ]


def test_a_step_of_more_rows_than_n_falls_back_once_with_option_off_results(
    on_cpu, off_cpu, monkeypatch
):
    from support import model_harness as h
    from support import txg_steps as steps
    from support import txgcap_harness as t

    # The fake-capture seam has no conditional graph nodes, which the gate's
    # own availability check needs; select the gated decode without it. A step
    # above N runs no capture.
    from vllm_nemotron_asr_streaming.nemotron_asr import rnnt

    monkeypatch.setattr(
        rnnt,
        "select_dense_decode",
        lambda *, compile_decode, gate_decode: rnnt.decode_dense_masked_frames_gated
        if gate_decode
        else rnnt.decode_dense_masked_frames,
    )
    run = on_cpu(
        n=N,
        right_context=RIGHT_CONTEXT,
        max_num_seqs=MAX_NUM_SEQS,
        overrides=OPTIONS,
    )
    env, core = run.env, run.core
    assert env.n == N and env.max_num_seqs == MAX_NUM_SEQS
    core.startup()
    rows = _rows(env.geometry)
    handles = {f"w{index}": index + 1 for index in range(ROWS)}
    before = t.fallback_reasons(env)
    replays = env.fake.replay_count
    hidden, _ = core.step(*_requests(env, rows), handles=handles)
    # One fallback, at the step's row count, and no cell launched.
    after = t.fallback_reasons(env)
    grown = {key: value - before.get(key, 0) for key, value in after.items()}
    grown = {key: value for key, value in grown.items() if value}
    assert grown == {("chunk-uncovered", "chunk", ROWS): 1}, grown
    assert env.fake.replay_count == replays, "a step above N launched a cell"
    assert t.counter(env, "covered_steps") == 0
    assert t.counter(env, "histogram") == {ROWS: 1}

    # The same rows through the model with transaction graphs off.
    off = off_cpu(
        right_context=RIGHT_CONTEXT,
        max_num_seqs=MAX_NUM_SEQS,
        overrides={**OPTIONS, "encoder_execution_arm": "eager"},
    )
    off.runner.profile_run(core_embeds=False)
    off.runner.bind_pool(h.real_bindings(h.model_spec(off.model), capacity=8))
    reference, _ = steps.token_step(off.runner, *_requests(off, rows), handles=handles)
    assert torch.equal(hidden, reference), "the fallback step's output differs"
    for slot in range(1, ROWS + 1):
        assert torch.equal(
            h.slot_bytes(env.runner.bindings, slot),
            h.slot_bytes(off.runner.bindings, slot),
        ), f"slot {slot}'s pages differ from the option-off step's"
    assert not any(env.runner.commit_log[-1][0].values()), (
        "a row of the fallback step failed"
    )
