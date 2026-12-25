# SPDX-License-Identifier: Apache-2.0
"""OR-9c/9e: the graphed runner on CUDA.

One engine in a child process per arm (``compiled-graphed``, the default, and
``eager-graphed``), core's graph capture on (not ``--enforce-eager``), TF32
off. The streams of ``test_serving_gpu`` (three clips at two geometries
together, each alone, four full-window streams, one realtime stream) must give
the references' labels, as the eager runner does. The worker's report then
shows the cells captured are the cells expected, that steps replayed them,
and that no step ran eagerly or at an uncaptured geometry. OR-9e is the same
engine under the configuration where core sizes the KV cache from the memory
left after the captures (extensible KV cache off, no fixed KV-cache bytes,
graph memory estimated by core).

The step recorder of ``test_serving_gpu`` wraps ``batched.stage`` with host
reads, which a capture cannot contain, so this test reads only the runner's
own dispatch records. Needs CUDA, ``PARAKEET_UNIFIED_CKPT`` and
``PARAKEET_UNIFIED_FRAMES``. Not a performance figure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
FRAMES = os.environ.get("PARAKEET_UNIFIED_FRAMES")
GEOMETRIES = ("70_7_7", "70_13_13")
#: Another admitted geometry with the default's chunk: the failure stream's
#: second call names it, the host takes it and the device's stamp check fails it.
CHANGED = "70_7_13"


def geometry_indexes() -> list[int]:
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
    )

    return [
        GEOMETRY_TABLE.index(tuple(int(v) for v in name.split("_")))
        for name in (*GEOMETRIES, CHANGED)
    ]


def settings(model_dir: Path, arm: str | None, *, measured: bool) -> dict:
    from parakeet_unified.test_serving_gpu import settings as eager_settings

    config = eager_settings(model_dir)
    config["enforce_eager"] = False
    overrides = {"captured_geometries": geometry_indexes()}
    if arm is not None:
        overrides["parakeet_execution_arm"] = arm
    config["hf_overrides"] = overrides
    if measured:
        # OR-9e: core sizes the KV cache from what is left after the captures
        config["gpu_memory_utilization"] = 0.5
    return config


def request(model_dir: Path, clips: list[dict], arm: str | None, measured: bool):
    from parakeet_unified.test_serving_gpu import request as eager_request

    built = eager_request(model_dir, clips)
    built["settings"] = settings(model_dir, arm, measured=measured)
    default, _, changed = geometry_indexes()
    # OR-9c: three streams at the captured default geometry, so that a
    # three-row group replays the cell above it
    three = [
        {"id": f"three{n}-{c['id']}", "audio": c["path"], "geometry": default}
        for n, c in enumerate(clips)
    ]
    # OR-9c: the failure stream beside two streams whose tokens stay unchanged
    failure = [
        {
            "id": "fail",
            "audio": clips[0]["path"],
            "geometry": default,
            "failure": {"changed_call": 2, "geometry": changed, "calls": 3},
        },
        *[
            {"id": f"tok{n}-{c['id']}", "audio": c["path"], "geometry": default}
            for n, c in enumerate(clips[1:])
        ],
    ]
    built["streams"] = [*built["streams"], three, failure]
    built["reads"] = ["parakeet_record_graph_history"]
    built["after_reads"] = ["parakeet_graph_report", "parakeet_graph_replay_check"]
    env = {"NVIDIA_TF32_OVERRIDE": "0"}
    if measured:
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    built["env"] = env
    return built


def check_report(report: dict, arm: str | None) -> None:
    assert report["arm"] == (arm or "compiled-graphed")
    assert report["cells"] == report["expected_cells"], report
    counters = report["counters"]
    assert counters["eager-steps"] == 0, counters
    assert counters["uncaptured-geometry"] == 0, counters
    assert counters["steps"] > 0
    replayed = [
        group["replayed"] for record in report["dispatch"] for group in record["groups"]
    ]
    assert replayed and all(replayed), "a group ran eagerly"
    assert all(record["commit_replayed"] for record in report["dispatch"])
    # one worker, one capture size per group: no group is larger than its size
    for record in report["dispatch"]:
        for group in record["groups"]:
            assert group["rows"] <= group["size"], record
    assert report["tf32"]["NVIDIA_TF32_OVERRIDE"] == "0"


def run(tmp_path, arm: str | None, measured: bool) -> None:
    from parakeet_unified.test_serving_gpu import (
        clips_and_references,
    )
    from support.engine_child import run_engine

    from vllm_nemotron_asr_streaming.parakeet_unified.convert import convert

    model_dir = convert(CKPT, tmp_path / "converted")
    clips, references = clips_and_references()
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or tmp_path)
    reply = run_engine(
        evidence / f"engine-{arm}-{measured}", request(model_dir, clips, arm, measured)
    )
    (evidence / f"reply-{arm}-{measured}.json").write_text(json.dumps(reply, indent=1))
    assert reply["ok"], reply.get("error")
    check_streams(reply, model_dir, clips, references)
    (report,) = reply["reads"]["parakeet_graph_report"]
    check_report(report, arm)
    check_three_row_group(report)
    check_failure_stream(reply)
    (replay,) = reply["reads"]["parakeet_graph_replay_check"]
    assert replay["ok"], replay["problems"]
    assert replay["observed"]["arm"] == report["arm"]


def check_failure_stream(reply: dict) -> None:
    """OR-9c: call 2 has the geometry status, call 3 the failed-stream status,
    and call 3 directly follows call 2 on the other ring slot (the driver sent
    the stream up to three times to show it)."""
    sequence = reply["reads"]["failure_sequence"]
    assert not sequence["problems"], sequence
    assert sequence["shown"], sequence
    assert len(sequence["attempts"]) <= 3


def check_three_row_group(report: dict) -> None:
    """OR-9c: some step held a three-row group, which replayed the smallest
    capture size above three."""
    size = min(n for n in report["capture_sizes"] if n >= 3)
    groups = [
        group
        for record in report["dispatch"]
        for group in record["groups"]
        if group["rows"] == 3
    ]
    assert any(g["size"] == size and g["replayed"] for g in groups), groups


def check_streams(reply: dict, model_dir: Path, clips: list[dict], references: dict):
    """The label equality of ``test_serving_gpu.check``, without its step
    recorder's reads."""
    streams = reply["reads"]["streams"]
    for stream_id, result in streams.items():
        if stream_id == "realtime" or stream_id.startswith("mem"):
            assert result["finish_reason"] == "stop", (stream_id, result)
            continue
        if stream_id.startswith("fail"):
            continue  # judged by check_failure_stream
        if stream_id.startswith(("three", "tok")):
            name, clip_id = GEOMETRIES[0], stream_id.split("-", 1)[1]
            expected = [c["labels"] for c in references[(clip_id, name)]["calls"]]
            assert [ids for ids, _ in result["reports"]] == expected, stream_id
            assert result["finish_reason"] == "stop", (stream_id, result)
            continue
        if stream_id.startswith("alone-"):
            _, name, clip_id = stream_id.split("-", 2)
        elif stream_id.startswith("wide"):
            name, clip_id = GEOMETRIES[1], stream_id.split("-", 1)[1]
        else:
            clip_id = stream_id[len("together-") :]
            position = [c["id"] for c in clips].index(clip_id)
            name = (GEOMETRIES[0], GEOMETRIES[1], GEOMETRIES[0])[position]
        expected = [call["labels"] for call in references[(clip_id, name)]["calls"]]
        served = [ids for ids, _ in result["reports"]]
        assert served == expected, stream_id
        assert result["finish_reason"] == "stop", (stream_id, result)
        assert result["terminal"] == [], stream_id


def needs(test):
    """Skip without CUDA, the checkpoint or the references."""
    test = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")(test)
    return pytest.mark.skipif(
        not (CKPT and FRAMES), reason="needs the checkpoint and refs"
    )(test)


@needs
@pytest.mark.parametrize("arm", [None, "eager-graphed"])
def test_graphed_streams_equal_the_references(tmp_path, arm):
    run(tmp_path, arm, measured=False)


@needs
def test_graphed_streams_with_measured_graph_memory(tmp_path):
    run(tmp_path, None, measured=True)
