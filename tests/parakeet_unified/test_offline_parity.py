# SPDX-License-Identifier: Apache-2.0
"""Offline parity against saved NeMo references (OR-1, OR-2).

Skipped unless ``PARAKEET_UNIFIED_CKPT`` (the ``.nemo`` archive),
``PARAKEET_UNIFIED_CLIPS`` (a directory with ``manifest.json`` and
``<id>.wav`` at 16 kHz) and ``PARAKEET_UNIFIED_REF`` (``<id>.pt`` and
``meta.json`` from ``make_nemo_reference.py``) are all set. Once they are, the
reference set must be complete: every manifest clip has a reference, every
clip matches its recorded digest, and the references were made from this
checkpoint with the pinned decoding settings. CPU, fp32.

Per clip: normalized features of the valid frames; OR-1, encoder valid frames,
max abs <= 1e-4 up to 20 s and relative L2 <= 1e-5 above; OR-2, token ids
identical.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
soundfile = pytest.importorskip("soundfile")

from parakeet_unified.refset import count_short_and_long  # noqa: E402

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
CLIPS = os.environ.get("PARAKEET_UNIFIED_CLIPS")
REF = os.environ.get("PARAKEET_UNIFIED_REF")
pytestmark = pytest.mark.skipif(
    not (CKPT and CLIPS and REF),
    reason="PARAKEET_UNIFIED_CKPT, _CLIPS and _REF are not all set",
)

# The design's reference set: 20 utterances up to 20 s and 2 above.
MIN_SHORT_CLIPS = 20
MIN_LONG_CLIPS = 2
DECODING = {"strategy": "greedy_batch", "loop_labels": True, "max_symbols": 10}
NEMO_COMMIT = "fa60262c18fc7a41f70626ddc7c88ab05da1c644"

FEATURE_MAX_ABS = 1e-5
SHORT_CLIP_SECONDS = 20.0
SHORT_MAX_ABS = 1e-4
LONG_REL_L2 = 1e-5
SAMPLE_RATE = 16000


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest() -> list[dict]:
    path = Path(CLIPS or "") / "manifest.json"
    if not (CLIPS and path.is_file()):
        return []
    return json.loads(path.read_text())["clips"]


def test_reference_set_is_complete() -> None:
    clips = _manifest()
    assert clips, f"no manifest.json in {CLIPS}"
    short, long = count_short_and_long(clips, CLIPS, SHORT_CLIP_SECONDS)
    assert short >= MIN_SHORT_CLIPS and long >= MIN_LONG_CLIPS
    meta = json.loads((Path(REF) / "meta.json").read_text())
    ids = [c["id"] for c in clips]
    assert meta["clip_ids"] == ids
    assert sorted(p.stem for p in Path(REF).glob("*.pt")) == sorted(ids)
    assert meta["manifest_sha256"] == _sha256(Path(CLIPS) / "manifest.json")
    assert meta["decoding"] == DECODING
    assert meta["nemo_commit"] == NEMO_COMMIT
    assert (meta["device"], meta["dtype"]) == ("cpu", "float32")
    assert meta["checkpoint_sha256"] == _sha256(CKPT)


@pytest.fixture(scope="module")
def model():
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )

    return ParakeetUnifiedOffline.from_nemo(CKPT)


@pytest.mark.parametrize("clip", _manifest(), ids=lambda c: c["id"])
def test_offline_parity(model, clip: dict) -> None:
    wav = Path(CLIPS) / f"{clip['id']}.wav"
    assert _sha256(wav) == clip["sha256"]
    ref = torch.load(
        Path(REF) / f"{clip['id']}.pt", map_location="cpu", weights_only=True
    )
    samples, rate = soundfile.read(wav, dtype="float32")
    assert rate == SAMPLE_RATE
    out = model.transcribe(torch.from_numpy(samples))

    seconds = len(samples) / SAMPLE_RATE
    assert out.n_mel == ref["n_mel"] == len(samples) // 160
    assert out.n_enc == ref["n_enc"]
    assert out.feats.shape == ref["feats"].shape == (128, out.n_mel)
    assert out.enc.shape == ref["enc"].shape == (1024, out.n_enc)
    feat = (out.feats - ref["feats"]).abs().max().item()
    diff = out.enc - ref["enc"]
    max_abs = diff.abs().max().item()
    rel_l2 = (diff.norm() / ref["enc"].norm()).item()
    same = out.ids == list(ref["ids"])
    print(
        f"PARITY {clip['id']} {seconds:6.2f}s n_enc={out.n_enc} "
        f"feat={feat:.2e} enc_maxabs={max_abs:.2e} enc_relL2={rel_l2:.2e} "
        f"tokens_identical={same}"
    )

    assert feat <= FEATURE_MAX_ABS
    if seconds <= SHORT_CLIP_SECONDS:
        assert max_abs <= SHORT_MAX_ABS
    else:
        assert rel_l2 <= LONG_REL_L2
    assert same
