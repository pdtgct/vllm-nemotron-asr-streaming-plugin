# SPDX-License-Identifier: Apache-2.0
"""OR-15: the converted checkpoint served by the installed engine on CUDA.

One ``AsyncLLM`` engine in a child process (``support.engine_child``, mode
``"async"``), ``--enforce-eager`` with async scheduling, TF32 off. Three
clips run concurrently at two geometries, then each clip alone at both, then
one clip on core's realtime path. Every stream's per-call token IDs equal the
NeMo references (step 2 showed the CPU port equal to them), and at least one
recorded step holds rows of both geometries. Not a performance figure.

Needs CUDA, ``PARAKEET_UNIFIED_CKPT`` and ``PARAKEET_UNIFIED_FRAMES``
(``CLIPS_MANIFEST=REF_DIR``, as in ``test_serving_parity``). With
``PARAKEET_UNIFIED_EVIDENCE`` set, the engine's request, reply and log are
written to that directory.
"""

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


def settings(model_dir: Path, device_settings: dict | None = None) -> dict:
    return {
        "model": str(model_dir),
        "config_format": "nemotron_asr_streaming",
        "tokenizer_mode": "nemotron_asr_streaming",
        "dtype": "float32",
        "enforce_eager": True,
        "async_scheduling": True,
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.5,
        "worker_extension_cls": "support.parakeet_steps.ParakeetSteps",
        **(device_settings or {}),
    }


def clips_and_references() -> tuple[list[dict], dict]:
    manifest, ref = FRAMES.split("=", 1)
    clips = json.loads(Path(manifest).read_text())["clips"][:3]
    references = {
        (clip["id"], name): torch.load(Path(ref) / name / f"{clip['id']}.pt")
        for name in GEOMETRIES
        for clip in clips
    }
    return clips, references


def request(model_dir: Path, clips: list[dict], device_settings=None) -> dict:
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
    )

    index = {
        name: GEOMETRY_TABLE.index(tuple(int(v) for v in name.split("_")))
        for name in GEOMETRIES
    }
    # concurrently: two geometries in one phase
    together = [
        {"id": f"together-{c['id']}", "audio": c["path"], "geometry": index[g]}
        for c, g in zip(clips, (GEOMETRIES[0], GEOMETRIES[1], GEOMETRIES[0]))
    ]
    alone = [
        [{"id": f"alone-{g}-{c['id']}", "audio": c["path"], "geometry": index[g]}]
        for g in GEOMETRIES
        for c in clips
    ]
    # OR-16 on the GPU: max_num_seqs streams at the widest geometry at once,
    # so that some step stages max_num_seqs full-window rows
    wide = [
        {"id": f"wide{n}-{c['id']}", "audio": c["path"], "geometry": index[g]}
        for n, c in enumerate([*clips, clips[0]])
        for g in (GEOMETRIES[1],)
    ]
    # OR-16 with full windows: four streams long enough (each clip played
    # eight times, 17.8 s or more) that their windows (7.68 s) fill at the
    # widest geometry and stay full together for many steps, whatever the
    # admission order
    memory = [
        {
            "id": f"mem{n}-{c['id']}",
            "audio": c["path"],
            "geometry": index[g],
            "repeat": 8,
        }
        for n, c in enumerate([*clips, clips[0]])
        for g in (GEOMETRIES[1],)
    ]
    realtime = [[{"id": "realtime", "audio": clips[0]["path"], "realtime": True}]]
    return {
        "mode": "async",
        "settings": settings(model_dir, device_settings),
        "env": {"NVIDIA_TF32_OVERRIDE": "0"},
        "reads": ["parakeet_record_steps"],
        "streams": [together, *alone, wide, memory, *realtime],
        "after_reads": ["parakeet_steps"],
    }


def check(reply: dict, model_dir: Path, clips: list[dict], references: dict) -> None:
    """OR-15's acceptance, on one engine reply."""
    from tokenizers import Tokenizer

    assert reply["ok"], reply.get("error")
    streams = reply["reads"]["streams"]
    geometry_of = {}
    for stream_id, result in streams.items():
        if stream_id == "realtime":
            continue
        if stream_id.startswith("mem"):
            # no reference: the stream must end normally
            assert result["reports"], stream_id
            assert all(reason == "stop" for _, reason in result["reports"]), stream_id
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
        geometry_of[stream_id] = name
        expected = [call["labels"] for call in references[(clip_id, name)]["calls"]]
        served = [ids for ids, _ in result["reports"]]
        # one completion report per unit (delta outputs): a merged report
        # shows as a different number of reports
        assert len(served) == len(expected), (stream_id, len(served), len(expected))
        assert served == expected, stream_id
        assert all(reason == "stop" for _, reason in result["reports"]), stream_id
        assert result["finish_reason"] == "stop", (stream_id, result)
        assert result["terminal"] == [], stream_id
    assert reply["reads"]["parakeet_record_steps"] == [True]
    (read,) = reply["reads"]["parakeet_steps"]  # one worker
    # The override disables TF32 in cuBLAS and cuDNN whatever torch's flags
    # say; the flags are recorded only.
    assert read["tf32"]["NVIDIA_TF32_OVERRIDE"] == "0", read["tf32"]
    steps = read["steps"]
    mixed = [s for s in steps if len({tuple(g) for g in s["geometries"]}) > 1]
    assert mixed, f"no step held both geometries: {steps}"
    assert read["profile_shape"] is not None
    # OR-16: the profile call's peak covers every step's, including one that
    # stages max_num_seqs rows at the profile geometry
    profile = tuple(read["profile_shape"]["geometry"])
    widest = [
        s
        for s in steps
        if s["rows"] == read["profile_shape"]["rows"]
        and all(tuple(g) == profile for g in s["geometries"])
    ]
    assert widest, f"no step staged {read['profile_shape']['rows']} widest rows"
    rows = read["profile_shape"]["rows"]
    assert any(s["full_rows"] == rows for s in widest), (
        f"no step staged {rows} widest rows with full windows"
    )
    assert read["profile_peak_bytes"] > 0
    assert max(s["peak_bytes"] for s in steps) <= read["profile_peak_bytes"], read
    # realtime: the default geometry, live framing; text equals the
    # reference's detokenized labels
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    labels = [
        label
        for call in references[(clips[0]["id"], GEOMETRIES[0])]["calls"]
        for label in call["labels"]
    ]
    realtime = streams["realtime"]
    # live framing equals file framing unless the clip ends on a call
    # boundary (then live sends an empty final call)
    import soundfile

    length = soundfile.info(clips[0]["path"]).frames
    first, chunk = (7 + 7) * 1280, 7 * 1280
    assert length > first and (length - first) % chunk != 0, length
    assert realtime["finish_reason"] == "stop", realtime
    assert realtime["token_ids"] == labels
    assert " ".join(realtime["text"].split()) == " ".join(
        tokenizer.decode(labels).split()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not (CKPT and FRAMES), reason="needs the checkpoint and refs")
def test_served_streams_equal_the_references(tmp_path):
    from support.engine_child import run_engine

    from vllm_nemotron_asr_streaming.parakeet_unified.convert import convert

    model_dir = convert(CKPT, tmp_path / "converted")
    clips, references = clips_and_references()
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or tmp_path)
    reply = run_engine(evidence / "engine", request(model_dir, clips))
    (evidence / "reply.json").write_text(json.dumps(reply, indent=1))
    check(reply, model_dir, clips, references)
