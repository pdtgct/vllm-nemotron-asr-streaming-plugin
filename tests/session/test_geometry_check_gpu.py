# SPDX-License-Identifier: Apache-2.0
"""The model's geometry check and row-status failures (SESS-MODEL-001 to
SESS-MODEL-003) on an installed engine with the published card: units sent
straight to ``AsyncLLM`` (a direct engine client, the only kind that can send
another geometry) at the server's geometry and at others.

The server runs at 160 ms (``num_lookahead_tokens`` 1), with transaction graphs
off (``--enforce-eager``) and on (the hook configuration with
``transaction_graph_populations`` under the plain serve command's scheduling
and runner settings, TXG-CFG-018: no scheduling and no runner setting, at
core's default KV-cache sizing; TXG-CFG-006 serves
them only at 80 and 160 ms). Every stream is an input-driven stream: the
target core admits it when ``AsyncLLM.generate`` is given an input generator,
delivers each yielded unit to the stream's one live request as a new input
(one unit per stream per step, in order), and publishes one completion report
per applied input: an output that is not finished, with finish reason
``"stop"`` (``FinishReason.INPUT_COMPLETE``), carrying that unit's labels,
possibly none. The model emits no end-of-sequence token, the stream's
sampling parameters set no ``max_tokens``, and a stream closes when the input
generator is exhausted, with one finished output of finish reason ``"stop"``.
A failed row ends its stream alone: ``generate`` raises the failure or ends
with finish reason ``error`` (REG-MS-003, REG-MS-004), and the units before it
keep their reports. Units for another geometry are built with the session
packer: correct ``valid_samples`` for that geometry, so the geometry check,
not the envelope check, is what fails the row.

The A40 round installs the plugin with ``pip install -e .`` so the engine-core
process loads the ``vllm.general_plugins`` entry point; the fixture also calls
``register()`` (idempotent) for the front-end process.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.card, pytest.mark.engine]

#: The server's geometry: right context 1 (160 ms), geometry index 1.
SERVER_RIGHT_CONTEXT = 1
#: Another implemented geometry for a later unit: 560 ms (index 3).
LATER_RIGHT_CONTEXT, LATER_GEOMETRY = 6, 3
#: Another implemented geometry for a first unit: 1120 ms (index 4).
FIRST_RIGHT_CONTEXT, FIRST_GEOMETRY = 13, 4

ARMS = {
    "graphs-off": dict(
        enforce_eager=True,
        hf_overrides={"num_lookahead_tokens": SERVER_RIGHT_CONTEXT},
    ),
    "graphs-on": dict(
        enforce_eager=False,
        async_scheduling=None,
        max_num_seqs=4,
        hf_overrides={
            "num_lookahead_tokens": SERVER_RIGHT_CONTEXT,
            "transaction_graph_populations": [4],
        },
    ),
}


@pytest.fixture(scope="module", params=list(ARMS))
def served_engine(request):
    card = os.environ.get("NEMOTRON_CARD_DIR")
    if not card:
        pytest.skip("NEMOTRON_CARD_DIR not set")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_nemotron_asr_streaming import register

    register()
    loop = asyncio.new_event_loop()
    args = AsyncEngineArgs(
        model=card,
        config_format="nemotron_asr_streaming",
        tokenizer_mode="nemotron_asr_streaming",
        dtype="float32",
        enable_prefix_caching=False,
        max_model_len=4096,
        gpu_memory_utilization=0.5,
        **{"async_scheduling": False, **ARMS[request.param]},
    )

    async def start():
        return AsyncLLM.from_engine_args(args)

    llm = loop.run_until_complete(start())
    yield SimpleNamespace(llm=llm, loop=loop, arm=request.param)
    llm.shutdown()
    loop.close()


def server_prompts(served, units: int, seed: int = 0) -> list[Any]:
    """Units at the server's geometry, from the model's own realtime hook."""
    from vllm_nemotron_asr_streaming.model import Nemotron3_5AsrStreamingForRNNT

    s = 1280 * (SERVER_RIGHT_CONTEXT + 1)
    rng = np.random.default_rng(seed)
    audio = (rng.standard_normal(s * units) * 0.01).astype(np.float32)

    async def stream():
        yield audio

    async def collect():
        hook = Nemotron3_5AsrStreamingForRNNT.buffer_realtime_audio
        return [
            p async for p in hook(stream(), asyncio.Queue(), served.llm.model_config)
        ]

    return served.loop.run_until_complete(collect())


def repacked(prompt: Any, right_context: int, geometry: int):
    """A copy of ``prompt`` whose audio row is a regular unit of another
    geometry (``1280 * (right_context + 1)`` samples), packed by the session
    packer with the prompt's own locale row, carrier token and stamp."""
    from support.fake_engine import unit_of

    from vllm_nemotron_asr_streaming.session.packer import Packer

    template = unit_of(SimpleNamespace(prompt=prompt))
    packer = Packer(
        right_context=right_context,
        geometry_index=geometry,
        locale_row=template.prompt_index,
        carrier_token_id=template.token_ids[0],
        clock_ms=lambda: template.admission_ms_mod,
    )
    samples = np.full(1280 * (right_context + 1), 0.01, dtype=np.float32)
    (unit,) = packer.append(samples)
    return {
        "prompt_token_ids": list(unit.prompt_token_ids),
        "multi_modal_data": {"audio": unit.row},
    }


def with_envelope_version(prompt: Any, version: int):
    """A copy of ``prompt`` whose envelope header carries ``version``, a value
    the model does not accept (REG-INPUT-009); every other value stays."""
    row = torch.as_tensor(np.asarray(prompt["multi_modal_data"]["audio"])).clone()
    row[0] = float(version)
    return {
        "prompt_token_ids": list(prompt["prompt_token_ids"]),
        "multi_modal_data": {"audio": row},
    }


async def drive(served, prompts: list[Any]):
    """Send ``prompts`` as one input-driven stream: the input generator yields
    every unit in order (core reads ahead only within its credits and applies
    one unit per step), and the stream closes when the generator is
    exhausted. Returns every output received and the exception ``generate``
    raised, if any."""
    from vllm.engine.protocol import StreamingInput
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    async def inputs():
        for prompt in prompts:
            yield StreamingInput(prompt=prompt)

    # No ``max_tokens``: core applies no token limit to an input-driven
    # stream, and the model's row bound governs each row.
    params = SamplingParams(
        n=1,
        temperature=0,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=True,
    )
    outputs: list[Any] = []
    error: Exception | None = None
    try:
        async for out in served.llm.generate(inputs(), params, str(uuid.uuid4())):
            outputs.append(out)
    except Exception as exc:  # noqa: BLE001 - a failed row ends the stream
        error = exc
    return SimpleNamespace(outputs=outputs, error=error)


def reports(run) -> int:
    """The completion reports received: outputs that are not finished and
    whose finish reason is ``"stop"`` (one per applied input)."""
    return sum(
        1
        for o in run.outputs
        if not o.finished and o.outputs and o.outputs[0].finish_reason == "stop"
    )


def closed_normally(run) -> bool:
    """The stream ended with one finished output of finish reason ``"stop"``
    and no exception."""
    last = run.outputs[-1] if run.outputs else None
    return (
        run.error is None
        and last is not None
        and last.finished
        and last.outputs[0].finish_reason == "stop"
    )


def failed(run) -> bool:
    """The stream ended as a failure: ``generate`` raised, or its last output
    is finished with finish reason ``error``."""
    if run.error is not None:
        return True
    last = run.outputs[-1] if run.outputs else None
    return (
        last is not None and last.finished and last.outputs[0].finish_reason == "error"
    )


def run_streams(served, *streams):
    async def both():
        return await asyncio.wait_for(
            asyncio.gather(*(drive(served, p) for p in streams)), timeout=240
        )

    return served.loop.run_until_complete(both())


# @spec SESS-MODEL-001, SESS-GEOM-001
def test_a_stream_at_the_servers_geometry_runs_to_a_normal_close(served_engine):
    prompts = server_prompts(served_engine, 2)
    (run,) = run_streams(served_engine, prompts)
    assert closed_normally(run), run.error
    assert reports(run) == len(prompts)


# @spec SESS-MODEL-001, SESS-MODEL-003, REG-MS-005
def test_a_later_unit_at_another_geometry_fails_its_row_alone(served_engine):
    faulty = server_prompts(served_engine, 2, seed=1)
    faulty[1] = repacked(faulty[1], LATER_RIGHT_CONTEXT, LATER_GEOMETRY)
    clean = server_prompts(served_engine, 3, seed=2)
    bad, good = run_streams(served_engine, faulty, clean)
    assert failed(bad)
    assert reports(bad) == 1, "the first unit reported before the second failed"
    # The other stream, sent alongside, is unaffected. Whether the two shared
    # a step cannot be asserted here: the engine core runs in another
    # process and no output names its step. test_startup_gpu's REG-MS-005
    # check records each step's rows in the worker and asserts it.
    assert closed_normally(good), good.error
    assert reports(good) == len(clean)


# @spec SESS-MODEL-002
@pytest.mark.parametrize(
    "right_context,geometry",
    [(FIRST_RIGHT_CONTEXT, FIRST_GEOMETRY), (0, 0)],
    ids=["1120ms", "80ms"],
)
def test_a_first_unit_at_another_geometry_fails_its_row(
    served_engine, right_context, geometry
):
    faulty = server_prompts(served_engine, 1, seed=3)
    faulty[0] = repacked(faulty[0], right_context, geometry)
    clean = server_prompts(served_engine, 2, seed=4)
    bad, good = run_streams(served_engine, faulty, clean)
    assert failed(bad)
    assert reports(bad) == 0
    assert closed_normally(good), good.error
    assert reports(good) == len(clean)


# @spec SESS-MODEL-003, REG-MS-005
def test_a_row_status_of_another_class_fails_that_request_alone(served_engine):
    """A later unit at the server's geometry whose envelope carries a version
    the model does not accept (a collected row status of another class than
    geometry) fails that request; the other stream, sent alongside, continues
    to a normal close. That the two shared a step is not visible to this
    client (see the note in
    ``test_a_later_unit_at_another_geometry_fails_its_row_alone``)."""
    faulty = server_prompts(served_engine, 2, seed=5)
    faulty[1] = with_envelope_version(faulty[1], 7)
    clean = server_prompts(served_engine, 3, seed=6)
    bad, good = run_streams(served_engine, faulty, clean)
    assert failed(bad)
    assert reports(bad) == 1
    assert closed_normally(good), good.error
    assert reports(good) == len(clean)
