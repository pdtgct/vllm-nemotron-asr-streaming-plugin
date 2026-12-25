# SPDX-License-Identifier: Apache-2.0
"""OR-9c's host side without a GPU: the failure stream's driver
(``engine_child._run_streams`` with a ``"failure"`` entry) on a fake engine, and
the step history's parsing and evaluation on synthetic records. The engine
child sends the failure stream, reads the worker's history and repeats the
stream while its order is not shown; these tests feed it histories whose
statuses, ring slots and step numbers they choose."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

import soundfile  # noqa: E402
from support import engine_child  # noqa: E402
from support import parakeet_graph_checks as checks  # noqa: E402

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (  # noqa: E402
    ROW_STATUS_STREAM_FAILED,
)
from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (  # noqa: E402
    ROW_STATUS_GEOMETRY,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
    ParakeetUnifiedServingConfig,
)

pytestmark = pytest.mark.engine

DEFAULT = GEOMETRY_TABLE.index((70, 7, 7))
CHANGED = GEOMETRY_TABLE.index((70, 7, 13))
FAILURE = {"changed_call": 2, "geometry": CHANGED, "calls": 3}


def history(
    request,
    *,
    statuses=(0, ROW_STATUS_GEOMETRY, ROW_STATUS_STREAM_FAILED),
    steps=(10, 11, 12),
    slots=(0, 1, 0),
    generation=1,
    overflow=False,
    suffix="-ab12cd34",
):
    """A history of the failure stream's three calls beside another stream's
    row in every step, as the worker would read it."""
    meta = [
        {
            "step": step,
            "ring_slot": slot,
            "rows": [["other-1", 1], [request + suffix, generation]],
        }
        for step, slot in zip(steps, slots, strict=True)
    ]
    rows = [[0, status] for status in statuses]
    return checks.parse_history(meta, rows, overflow)


def test_parse_history_joins_each_row_to_its_device_status():
    meta = [{"step": 4, "ring_slot": 1, "rows": [["a", 2], ["b", 1]]}]
    parsed = checks.parse_history(meta, [[0, 64, 7]], overflow=False)
    assert parsed["overflow"] is False
    (step,) = parsed["steps"]
    assert step["step"] == 4 and step["ring_slot"] == 1
    assert [(r["request"], r["generation"], r["status"]) for r in step["rows"]] == [
        ("a", 2, 0),
        ("b", 1, 64),
    ]
    # a step the device buffer did not hold has no status
    parsed = checks.parse_history(meta, [], overflow=True)
    assert parsed["overflow"] is True
    assert parsed["steps"][0]["rows"][0]["status"] is None


def test_evaluation_accepts_the_shown_order():
    verdict = checks.evaluate_failure_stream(history("fail"), "fail")
    assert verdict == {"problems": [], "order_shown": True, "calls": 3}


@pytest.mark.parametrize(
    "kwargs, shown",
    [
        ({"steps": (10, 11, 13)}, False),  # another step between calls 2 and 3
        ({"slots": (0, 1, 1)}, False),  # the same ring slot
    ],
)
def test_an_unshown_order_is_not_a_problem(kwargs, shown):
    verdict = checks.evaluate_failure_stream(history("fail", **kwargs), "fail")
    assert verdict["problems"] == [] and verdict["order_shown"] is shown


@pytest.mark.parametrize(
    "kwargs, text",
    [
        ({"statuses": (0, 0, ROW_STATUS_STREAM_FAILED)}, "call 2 has status 0"),
        (
            {"statuses": (0, ROW_STATUS_GEOMETRY, 0)},
            "call 3 has status 0",
        ),
        (
            {"statuses": (ROW_STATUS_GEOMETRY, ROW_STATUS_GEOMETRY, 1)},
            "call 1 has status",
        ),
        ({"overflow": True}, "wrapped"),
    ],
)
def test_a_wrong_status_or_a_wrapped_history_is_a_problem(kwargs, text):
    verdict = checks.evaluate_failure_stream(history("fail", **kwargs), "fail")
    assert any(text in p for p in verdict["problems"]), verdict


def test_the_request_is_matched_by_its_given_name_not_a_longer_one():
    # "fail.2" is another stream, not "fail"'s internal name
    combined = history("fail.2")
    verdict = checks.evaluate_failure_stream(combined, "fail")
    assert verdict["calls"] == 0 and verdict["problems"]
    assert checks.evaluate_failure_stream(combined, "fail.2")["problems"] == []


def test_the_failure_units_change_one_geometry(tmp_path):
    from vllm_nemotron_asr_streaming.parakeet_unified.buffered import Geometry
    from vllm_nemotron_asr_streaming.parakeet_unified.packer import ParakeetPacker

    packer = ParakeetPacker(
        geometry=Geometry(*GEOMETRY_TABLE[DEFAULT]),
        geometry_index=DEFAULT,
        carrier_token_id=1026,
    )
    units = packer.pack_file(np.zeros(16000 * 3, np.float32))
    changed = engine_child.failure_units(units, FAILURE)
    assert len(changed) == 3
    rows = [u.prompt["multi_modal_data"]["audio"] for u in changed]
    assert [int(r[2]) for r in rows] == [DEFAULT, CHANGED, DEFAULT]
    original = [u.prompt["multi_modal_data"]["audio"] for u in units[:3]]
    assert [int(r[2]) for r in original] == [DEFAULT] * 3  # not modified
    with pytest.raises(ValueError, match="needs 40 units"):
        engine_child.failure_units(units, {**FAILURE, "calls": 40})


class Engine:
    """A fake engine: ``generate`` records each stream's units and answers one
    report per unit; ``collective_rpc`` answers the next scripted history."""

    model_config = SimpleNamespace(hf_config=ParakeetUnifiedServingConfig())

    def __init__(self, histories):
        self.sent: dict[str, list] = {}
        self.histories = list(histories)
        self.calls: list[str] = []

    async def generate(self, inputs, params, request_id):
        self.sent[request_id] = []
        async for item in inputs:
            self.sent[request_id].append(item.prompt)
            yield SimpleNamespace(
                finished=False,
                outputs=[SimpleNamespace(token_ids=[1], finish_reason="stop")],
            )
        yield SimpleNamespace(
            finished=True,
            outputs=[SimpleNamespace(token_ids=[], finish_reason="stop")],
        )

    async def collective_rpc(self, name):
        self.calls.append(name)
        script = self.histories.pop(0)
        return [script(self)]


def drive(tmp_path, histories):
    path = tmp_path / "a.wav"
    soundfile.write(path, np.zeros(16000 * 3, np.float32), 16000)
    engine = Engine(histories)
    phases = [
        [
            {"id": "fail", "audio": str(path), "geometry": DEFAULT, "failure": FAILURE},
            {"id": "other", "audio": str(path), "geometry": DEFAULT},
        ]
    ]
    reply: dict = {"reads": {}}
    asyncio.run(engine_child._run_streams(engine, phases, reply))
    return engine, reply


def test_the_driver_sends_three_units_with_the_geometry_changed(tmp_path):
    engine, reply = drive(tmp_path, [lambda e: history("fail")])
    rows = [p["multi_modal_data"]["audio"] for p in engine.sent["fail"]]
    assert [int(r[2]) for r in rows] == [DEFAULT, CHANGED, DEFAULT]
    assert len(engine.sent["other"]) > 3  # the other stream sends its whole file
    sequence = reply["reads"]["failure_sequence"]
    assert sequence["shown"] is True and sequence["problems"] == []
    assert [a["id"] for a in sequence["attempts"]] == ["fail"]
    assert engine.calls == ["parakeet_graph_history"]
    assert len(reply["reads"]["streams"]["fail"]["reports"]) == 3


def test_the_driver_repeats_the_stream_until_the_order_is_shown(tmp_path):
    engine, reply = drive(
        tmp_path,
        [
            lambda e: history("fail", steps=(10, 11, 14)),
            lambda e: history("fail.2", slots=(0, 1, 1)),
            lambda e: history("fail.3"),
        ],
    )
    sequence = reply["reads"]["failure_sequence"]
    assert [a["id"] for a in sequence["attempts"]] == ["fail", "fail.2", "fail.3"]
    assert sequence["shown"] is True
    assert set(engine.sent) == {"fail", "other", "fail.2", "fail.3"}
    assert "fail.3" in reply["reads"]["streams"]


def test_three_attempts_without_the_order_end_unshown(tmp_path):
    engine, reply = drive(
        tmp_path,
        [
            lambda e, s=s: history(s, steps=(10, 11, 15))
            for s in ("fail", "fail.2", "fail.3")
        ],
    )
    sequence = reply["reads"]["failure_sequence"]
    assert len(sequence["attempts"]) == 3
    assert sequence["shown"] is False and sequence["problems"] == []
    assert len(engine.calls) == 3  # never a fourth


def test_a_wrong_status_ends_the_attempts_with_a_problem(tmp_path):
    engine, reply = drive(
        tmp_path,
        [lambda e: history("fail", statuses=(0, 0, ROW_STATUS_STREAM_FAILED))],
    )
    sequence = reply["reads"]["failure_sequence"]
    assert sequence["shown"] is False
    assert any("call 2 has status 0" in p for p in sequence["problems"])
    assert len(sequence["attempts"]) == 1 and len(engine.calls) == 1
