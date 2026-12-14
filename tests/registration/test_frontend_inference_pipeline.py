# SPDX-License-Identifier: Apache-2.0
"""The frontend and encoder-input assembly equal NeMo's cache-aware inference
pipeline bitwise (PORT-FEAT-004), at every geometry.

The reference is public NeMo's cache-aware RNN-T inference pipeline at commit
``981fd4e0d2`` (``nemo.collections.asr.inference``,
``cache_aware_rnnt.yaml``), CPU fp32. For every pipeline step it records the
encoder input it passes to the model (the feature buffer of ``P + C`` mel
frames), its valid length, the pre-encode drop and the encoder's output
length. ``tests/support/inference_pipeline.py`` captures those records from
the unmodified pipeline with NeMo installed and commits them in
``tests/registration/data/frontend_inference_pipeline_goldens.json`` and
``frontend_inference_pipeline_tensors.npz`` beside it; the golden tests need
only torch and this package. The encoder input is compared bitwise under every
torch release and machine the goldens hold a capture for, and elementwise
within the goldens' measured cross-release tolerance everywhere; the
``torch.stft`` input, lengths, drops and flags are compared exactly everywhere
(``tests/support/inference_pipeline.py`` says why). The live test reruns the
pipeline and compares whole tensors bitwise under the running release; it runs
only where NeMo and the checkpoint (``NEMOTRON_NEMO_FILE``) are present.

The plugin side packs each stream as the session does (regular units of one
chunk, then one final tail, possibly empty) and runs every stream of a geometry
in one batch, stream ``i`` starting at step ``i``, so that steps mix first,
continuing and final rows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from support import inference_pipeline as ip  # noqa: E402

CASES = (
    "short",
    "boundary",
    "start_r159",
    "start_r160",
    "start_r319",
    "start_r320",
    "after_r159",
    "after_r160",
    "after_r319",
    "after_r320",
    "open_loud",
    "padded",
    "gapped",
)
WIDTHS = {0: 16, 1: 25, 3: 41, 6: 65, 13: 121}


def _goldens() -> dict:
    return json.loads(ip.GOLDENS.read_text())


def _model_output_lengths():
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
        SubsamplingDwStriding,
    )

    return SubsamplingDwStriding(feat_in=16, d_model=4, conv_channels=2).output_lengths


def _featurizer():
    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import (
        MelFeaturizer,
        synthesize_card_featurizer_buffers,
    )

    fb, window = synthesize_card_featurizer_buffers(n_mels=128)
    return MelFeaturizer(filterbank=fb, window=window)


_RUNS: dict[int, tuple[dict, list]] = {}


def _plugin(lookahead: int):
    if lookahead not in _RUNS:
        _RUNS[lookahead] = ip.plugin_steps(
            lookahead,
            ip.cases(lookahead),
            featurizer=_featurizer(),
            output_lengths=_model_output_lengths(),
        )
    return _RUNS[lookahead]


def test_the_goldens_name_the_reference_and_cover_every_case():
    goldens = _goldens()
    assert goldens["nemo_commit"].startswith(ip.NEMO_COMMIT)
    assert len(goldens["nemo_commit"]) == 40
    assert goldens["config"] == ip.CONFIG
    assert goldens["checkpoint"]["sha256"].startswith("sha256:")
    assert "unmodified" in goldens["reference"]
    assert goldens["tensors"]["capture"] in goldens["captures"]
    for key, cap in goldens["captures"].items():
        assert key == f"{cap['torch']}/{cap['machine']}"
        assert set(cap["digests"]) == {str(g) for g in ip.GEOMETRIES}
    assert sorted(goldens["geometries"]) == sorted(str(g) for g in ip.GEOMETRIES)
    for la in ip.GEOMETRIES:
        geometry = goldens["geometries"][str(la)]
        assert geometry["width"] == WIDTHS[la]
        assert set(geometry["cases"]) == set(CASES)
        for name, steps in geometry["cases"].items():
            n = len(ip.cases(la)[name])
            assert len(steps) == ip.pipeline_step_count(n, la), (la, name)
            assert all(s["drop"] == ip.DROP for s in steps)
    # The tensor fixture holds every golden step, so a truncated fixture
    # cannot quietly check fewer steps.
    expected = {
        f"{la}/{name}/{k}"
        for la in ip.GEOMETRIES
        for name, steps in goldens["geometries"][str(la)]["cases"].items()
        for k in range(len(steps))
    }
    assert set(ip.load_tensors()) == expected


def test_the_prefix_widths_reproduce_the_pipelines_buffer_arithmetic():
    """``P`` is NeMo's feature-buffer width less the chunk, computed in the
    pipeline's own float arithmetic (``cache_aware_rnnt_pipeline.py`` lines
    144-172): 9 at every geometry but 80 ms, where truncation leaves 8."""
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    stride = 0.01
    for la in ip.GEOMETRIES:
        chunk = 8 * (la + 1)
        buffer_secs = 9 * stride + chunk * stride
        assert pre_encode_prefix_frames(la) == int(buffer_secs / stride) - chunk
        assert pre_encode_prefix_frames(la) + chunk == WIDTHS[la]


def test_the_mel_tail_holds_the_widest_prefix():
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import MEL_TAIL_FRAMES
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        MEL_TAIL_CAPACITY,
        PRE_ENCODE_PREFIX_FRAMES,
    )

    widest = max(PRE_ENCODE_PREFIX_FRAMES.values())
    assert MEL_TAIL_FRAMES == MEL_TAIL_CAPACITY == widest == 9


def test_the_buffers_are_the_pipelines():
    """The synthesized filterbank is the pipeline's (release-independent);
    the window is ``torch.hann_window(400, periodic=False)`` of the running
    release, as the pipeline builds it."""
    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import (
        synthesize_card_featurizer_buffers,
    )

    goldens = _goldens()
    fb, window = synthesize_card_featurizer_buffers(n_mels=128)
    assert ip.digest(fb) == goldens["fb_sha256"]
    assert torch.equal(window, torch.hann_window(400, periodic=False))
    cap = goldens["captures"].get(ip.release_key())
    if cap is not None:
        assert ip.digest(window) == cap["window_sha256"]


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_the_stft_input_and_lengths_equal_the_pipeline(lookahead):
    """Under any torch release: the ``torch.stft`` input bitwise, and every
    length, drop, keep-all flag and encoder output length exactly."""
    records, _ = _plugin(lookahead)
    steps = _goldens()["geometries"][str(lookahead)]["cases"]
    problems = ip.compare_steps(lookahead, records, steps)
    assert not problems, "\n".join(problems)


_TENSORS: dict = {}


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_the_encoder_input_is_within_the_cross_release_tolerance(lookahead):
    """Under any torch release: every step's encoder input elementwise
    against the reference tensors, within the tolerance the goldens record
    (measured between torch releases), with ``log(2**-24)`` fill columns and
    padding columns exact."""
    if not _TENSORS:
        _TENSORS.update(ip.load_tensors())
    meta = _goldens()["tensors"]
    records, _ = _plugin(lookahead)
    problems, _ = ip.compare_tensors(
        lookahead, records, _TENSORS, atol=float(meta["atol"])
    )
    assert not problems, "\n".join(problems)


def test_the_tolerance_comparison_rejects_corrupted_encoder_input():
    """The elementwise oracle is the only encoder-input check on a release
    the goldens hold no capture for, so it must fail a NaN and a difference
    above its tolerance, not only pass the real output."""
    import copy

    if not _TENSORS:
        _TENSORS.update(ip.load_tensors())
    atol = float(_goldens()["tensors"]["atol"])
    records, _ = _plugin(1)
    assert ip.compare_tensors(1, records, _TENSORS, atol=atol)[0] == []
    for value in (float("nan"), float("inf")):
        bad = copy.deepcopy(records)
        bad["open_loud"][0]["mel"][0, 9] = value
        problems, _ = ip.compare_tensors(1, bad, _TENSORS, atol=atol)
        assert any("non-finite" in p for p in problems), value
    bad = copy.deepcopy(records)
    bad["open_loud"][0]["mel"][0, 9] += 3 * atol
    problems, _ = ip.compare_tensors(1, bad, _TENSORS, atol=atol)
    assert any("max difference" in p for p in problems)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_the_encoder_input_equals_the_pipeline_bitwise(lookahead):
    """Under a torch release and machine the goldens hold a capture for."""
    captures = _goldens()["captures"]
    cap = captures.get(ip.release_key())
    if cap is None:
        pytest.skip(
            f"no capture for {ip.release_key()} (captures: {sorted(captures)}); "
            "CPU torch.stft and torch.hann_window differ across releases"
        )
    records, _ = _plugin(lookahead)
    problems = ip.compare_digests(lookahead, records, cap["digests"][str(lookahead)])
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_one_batch_mixes_first_continuing_and_final_rows(lookahead):
    _, phases = _plugin(lookahead)
    assert any({"first", "continuing", "final"} <= set(step) for step in phases)


@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_the_first_unit_takes_the_log_mel_zero_prefix(lookahead):
    """A stream that opens with sound: the first unit's whole prefix is
    ``log(2**-24)``, and its own frames are not."""
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import LOG_MEL_ZERO
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    p = pre_encode_prefix_frames(lookahead)
    first = _plugin(lookahead)[0]["open_loud"][0]["mel"]
    fill = torch.tensor(LOG_MEL_ZERO, dtype=torch.float32)
    assert bool((first[:, :p] == fill).all())
    assert not bool((first[:, p:] == fill).all(dim=0).any())
    assert LOG_MEL_ZERO == -16.635532333438686  # NeMo constants.py line 21


@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_a_stream_ending_on_a_chunk_boundary_sends_an_empty_final(lookahead):
    units = _plugin(lookahead)[0]["boundary"]
    assert [u["final"] for u in units] == [False, False, True]
    assert units[-1]["enc_len"] == 0
    assert [u["enc_len"] for u in units[:2]] == [lookahead + 1] * 2


@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_final_residuals_decode_floor_hops_frames(lookahead):
    """``output_lengths(P + floor(v / 160)) − 2`` frames for a final of ``v``
    samples, at stream start and after two chunks: 160 samples give no frame
    at 80 ms (``P = 8``) and one at every other geometry."""
    records = _plugin(lookahead)[0]
    one_hop = 0 if lookahead == 0 else 1
    expected = {159: 0, 160: one_hop, 319: one_hop, 320: 1}
    for r, frames in expected.items():
        for name in (f"start_r{r}", f"after_r{r}"):
            assert records[name][-1]["final"]
            assert records[name][-1]["enc_len"] == frames, (name, lookahead)


# @spec PORT-FEAT-004
@pytest.mark.slow
@pytest.mark.parametrize("lookahead", ip.GEOMETRIES)
def test_the_encoder_input_equals_a_live_pipeline_run(lookahead):
    pytest.importorskip("nemo.collections.asr.inference")
    model = os.environ.get("NEMOTRON_NEMO_FILE")
    root = os.environ.get("NEMO_SPEECH_DIR")
    if not model or not root:
        pytest.skip("NEMOTRON_NEMO_FILE and NEMO_SPEECH_DIR name the reference")
    prov = ip.provenance(Path(root), model)
    goldens = _goldens()
    assert prov["config_sha256"] == goldens["config_sha256"]
    assert prov["checkpoint"]["sha256"] == goldens["checkpoint"]["sha256"]
    captured, _ = ip.capture(Path(root), model, (lookahead,))
    records, _ = _plugin(lookahead)
    problems = ip.compare_live(lookahead, records, captured[lookahead])
    assert not problems, "\n".join(problems)
