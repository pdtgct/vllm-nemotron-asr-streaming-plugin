# SPDX-License-Identifier: Apache-2.0
"""Offline parity against saved NeMo references (OR-1, OR-2).

Skipped unless ``PARAKEET_UNIFIED_CKPT`` (the ``.nemo`` archive) and
``PARAKEET_UNIFIED_REF`` (a directory of ``<id>.pt`` references, see
``make_nemo_reference.py``) are set. Clips are read from
``PARAKEET_UNIFIED_CLIPS`` (default ``<REF>/../../clips``), ``<id>.wav`` at
16 kHz. CPU, fp32.

Per clip: normalized features of the valid frames; OR-1, encoder valid frames,
max abs <= 1e-4 up to 20 s and relative L2 <= 1e-5 above; OR-2, token ids
identical.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
soundfile = pytest.importorskip("soundfile")

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
REF = os.environ.get("PARAKEET_UNIFIED_REF")
pytestmark = pytest.mark.skipif(
    not (CKPT and REF),
    reason="PARAKEET_UNIFIED_CKPT and PARAKEET_UNIFIED_REF are not set",
)

FEATURE_MAX_ABS = 1e-5
SHORT_CLIP_SECONDS = 20.0
SHORT_MAX_ABS = 1e-4
LONG_REL_L2 = 1e-5
SAMPLE_RATE = 16000


def _clip_ids() -> list[str]:
    if not REF:
        return []
    return sorted(p.stem for p in Path(REF).glob("*.pt"))


@pytest.fixture(scope="module")
def model():
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )

    return ParakeetUnifiedOffline.from_nemo(CKPT)


@pytest.mark.parametrize("clip_id", _clip_ids())
def test_offline_parity(model, clip_id: str) -> None:
    clips = Path(os.environ.get("PARAKEET_UNIFIED_CLIPS", Path(REF) / "../../clips"))
    ref = torch.load(Path(REF) / f"{clip_id}.pt", weights_only=False)
    samples, rate = soundfile.read(clips / f"{clip_id}.wav", dtype="float32")
    assert rate == SAMPLE_RATE
    out = model.transcribe(torch.from_numpy(samples))

    seconds = len(samples) / SAMPLE_RATE
    assert out.n_mel == ref["n_mel"] == len(samples) // 160
    assert out.n_enc == ref["n_enc"]
    feat = (out.feats - ref["feats"]).abs().max().item()
    diff = out.enc - ref["enc"]
    max_abs = diff.abs().max().item()
    rel_l2 = (diff.norm() / ref["enc"].norm()).item()
    same = out.ids == list(ref["ids"])
    print(
        f"PARITY {clip_id} {seconds:6.2f}s n_enc={out.n_enc} "
        f"feat={feat:.2e} enc_maxabs={max_abs:.2e} enc_relL2={rel_l2:.2e} "
        f"tokens_identical={same}"
    )

    assert feat <= FEATURE_MAX_ABS
    if seconds <= SHORT_CLIP_SECONDS:
        assert max_abs <= SHORT_MAX_ABS
    else:
        assert rel_l2 <= LONG_REL_L2
    assert same
