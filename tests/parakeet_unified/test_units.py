# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of the Parakeet Unified numerics (no checkpoint needed).

Comparisons with NeMo import it inside the test and skip when it is absent;
the plugin itself never imports NeMo.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from vllm_nemotron_asr_streaming.parakeet_unified.encoder import (  # noqa: E402
    subsampled_length,
)
from vllm_nemotron_asr_streaming.parakeet_unified.featurizer import (  # noqa: E402
    ParakeetMelFeaturizer,
    per_feature_normalize,
)
from vllm_nemotron_asr_streaming.parakeet_unified.masks import (  # noqa: E402
    chunked_limited_with_rc_allowed,
    encoder_masks,
)

# ---------------------------------------------------------------- masks


def _brute_force_allowed(length: int, left: int, chunk: int, right: int):
    """Frame i sees j iff j is in [max(c*C - L, 0), min(c*C + C - 1 + R, T - 1)]."""
    rows = []
    for i in range(length):
        c = i // chunk
        lo = max(c * chunk - left, 0)
        hi = min(c * chunk + chunk - 1 + right, length - 1)
        rows.append([lo <= j <= hi for j in range(length)])
    return torch.tensor(rows, dtype=torch.bool)


@pytest.mark.parametrize(
    ("context", "length"),
    [
        ((70, 7, 7), 85),
        ((70, 13, 13), 85),  # 70 mod 13 != 0: chunks do not line up
        ((70, 1, 0), 40),
        ((70, 2, 13), 100),
        ((0, 4, 0), 17),
        ((70, 7, 7), 3),  # shorter than one chunk
    ],
)
def test_chunk_mask_matches_brute_force(context, length) -> None:
    got = chunked_limited_with_rc_allowed(length, context)
    assert torch.equal(got, _brute_force_allowed(length, *context))


def test_full_context_masks_only_padding() -> None:
    lengths = torch.tensor([5, 3])
    pad, att = encoder_masks(lengths, 5)
    assert pad.tolist() == [
        [False] * 5,
        [False, False, False, True, True],
    ]
    # True = masked: a pair is allowed only when both frames are valid.
    assert not att[0].any()
    assert att[1, :3, :3].sum() == 0
    assert att[1, 3:, :].all() and att[1, :, 3:].all()


def test_chunk_mask_combines_with_padding() -> None:
    pad, att = encoder_masks(torch.tensor([6]), 8, (1, 2, 1))
    allowed = chunked_limited_with_rc_allowed(8, (1, 2, 1))
    valid = torch.arange(8) < 6
    expect = ~(allowed & valid[:, None] & valid[None, :])
    assert torch.equal(att[0], expect)
    assert torch.equal(pad[0], ~valid)


@pytest.mark.parametrize("context", [(70, 7, 7), (70, 13, 13), (70, 1, 0)])
def test_masks_match_nemo_create_masks(context) -> None:
    pytest.importorskip("nemo")
    from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

    me = types.SimpleNamespace(
        self_attention_model="rel_pos", att_context_style="chunked_limited_with_rc"
    )
    lengths = torch.tensor([60, 45])
    nemo_pad, nemo_att = ConformerEncoder._create_masks(
        me, list(context), lengths, 60, None, torch.device("cpu")
    )
    pad, att = encoder_masks(lengths, 60, context)
    assert torch.equal(pad, nemo_pad)
    assert torch.equal(att, nemo_att)


# -------------------------------------------------------------- lengths


@pytest.mark.parametrize("n", [0, 1, 159, 160, 161, 16000, 16050, 33279, 320000])
def test_mel_valid_length_is_floor_n_over_160(n) -> None:
    got = _random_featurizer().output_lengths(torch.tensor([n]))
    assert got.item() == n // 160


def _nemo_calc_length(lengths: torch.Tensor) -> torch.Tensor:
    """NeMo ``calc_length`` for three k=3, s=2, pad (1, 1) stages, float32."""
    out = lengths.to(torch.float)
    for _ in range(3):
        out = torch.floor(torch.div(out + (2 - 3), 2) + 1.0)
    return out.to(torch.int)


def test_encoder_valid_length_matches_nemo_formula() -> None:
    mel = torch.arange(0, 4000)
    assert torch.equal(subsampled_length(mel, 8).to(torch.int), _nemo_calc_length(mel))
    assert subsampled_length(torch.tensor([1043]), 8).item() == 131


def _random_featurizer(n_mels: int = 8) -> ParakeetMelFeaturizer:
    gen = torch.Generator().manual_seed(0)
    fb = torch.rand(n_mels, 257, generator=gen) * 0.02
    window = torch.hann_window(400, periodic=False)
    return ParakeetMelFeaturizer(filterbank=fb, window=window)


@pytest.mark.parametrize("n", [16000, 16050, 16159, 3200])
def test_featurizer_widths(n) -> None:
    feats, valid = _random_featurizer()(
        torch.randn(1, n, generator=torch.Generator().manual_seed(1)),
        torch.tensor([n]),
    )
    assert valid.item() == n // 160
    assert feats.shape[-1] == n // 160 + 1  # physical width
    assert (feats[..., valid.item() :] == 0).all()


# -------------------------------------------------- normalization fixtures


def test_silence_normalizes_to_zero() -> None:
    feats, valid = _random_featurizer()(torch.zeros(1, 16000), torch.tensor([16000]))
    assert valid.item() == 100
    assert (feats == 0).all()


def test_constant_features_are_exactly_zero() -> None:
    x = torch.full((1, 4, 10), -16.635532, dtype=torch.float32)
    out = per_feature_normalize(x, torch.tensor([10]))
    assert (out == 0).all()


def test_one_valid_frame_is_zero_not_nan() -> None:
    x = torch.randn(1, 4, 6)
    out = per_feature_normalize(x, torch.tensor([1]))
    assert torch.isfinite(out).all() and (out == 0).all()


def test_zero_valid_frames_is_zero() -> None:
    out = per_feature_normalize(torch.randn(2, 4, 6), torch.tensor([0, 3]))
    assert (out[0] == 0).all()
    assert (out[1, :, 3:] == 0).all() and out[1, :, :3].abs().sum() > 0


def test_std_uses_n_minus_one() -> None:
    x = torch.tensor([[[1.0, 3.0, 5.0, 100.0]]])
    out = per_feature_normalize(x, torch.tensor([3]))
    std = torch.tensor([1.0, 3.0, 5.0]).std() + 1e-5  # sample std, then + 1e-5
    assert torch.allclose(out[0, 0, :3], (torch.tensor([1.0, 3.0, 5.0]) - 3.0) / std)
    assert out[0, 0, 3] == 0


@pytest.mark.parametrize("valid", [0, 1, 2, 7, 10])
def test_normalize_matches_nemo(valid) -> None:
    pytest.importorskip("nemo")
    from nemo.collections.asr.parts.preprocessing.features import normalize_batch

    if valid == 1 and torch.cuda.is_available():
        pytest.skip("NeMo refuses one valid frame on a CUDA host")
    gen = torch.Generator().manual_seed(valid)
    x = torch.randn(1, 5, 10, generator=gen) * 3 - 12
    ours = per_feature_normalize(x, torch.tensor([valid]))
    theirs, _, _ = normalize_batch(x, torch.tensor([valid]), "per_feature")
    assert torch.equal(ours, theirs)


@pytest.mark.parametrize("n", [16000, 16050, 16159, 320, 200])
def test_featurizer_matches_nemo_preprocessor(n) -> None:
    pytest.importorskip("nemo")
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

    pre = AudioToMelSpectrogramPreprocessor(
        sample_rate=16000,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        features=128,
        n_fft=512,
        dither=0.0,
        pad_to=0,
    ).eval()
    ours = ParakeetMelFeaturizer(
        filterbank=pre.featurizer.fb[0], window=pre.featurizer.window
    )
    gen = torch.Generator().manual_seed(n)
    x = torch.randn(1, n, generator=gen) * 0.1
    length = torch.tensor([n])
    theirs, their_len = pre(input_signal=x, length=length)
    mine, valid = ours(x, length)
    assert valid.item() == their_len.item()
    assert torch.equal(mine, theirs)


def test_silent_featurizer_matches_nemo() -> None:
    pytest.importorskip("nemo")
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

    pre = AudioToMelSpectrogramPreprocessor(
        sample_rate=16000,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        features=128,
        n_fft=512,
        dither=0.0,
        pad_to=0,
    ).eval()
    ours = ParakeetMelFeaturizer(
        filterbank=pre.featurizer.fb[0], window=pre.featurizer.window
    )
    x = torch.zeros(1, 16000)
    theirs, _ = pre(input_signal=x, length=torch.tensor([16000]))
    mine, _ = ours(x, torch.tensor([16000]))
    assert torch.equal(mine, theirs)


# ------------------------------------------------- small random model


def _small_config(**overrides):
    from vllm_nemotron_asr_streaming.parakeet_unified.config import (
        ParakeetUnifiedConfig,
    )

    fields = dict(
        sample_rate=16000,
        n_mels=8,
        n_fft=512,
        win_length=400,
        hop_length=160,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ff_expansion=2,
        subsampling_factor=8,
        subsampling_channels=8,
        conv_kernel=9,
        causal_downsampling=False,
        xscaling=True,
        trained_left=(70,),
        trained_chunk=(1, 2, 7, 13),
        trained_right=(0, 1, 2, 3, 4, 7, 13),
        pred_hidden=16,
        pred_layers=2,
        joint_hidden=16,
        vocab_size=6,
        max_symbols=10,
    )
    fields.update(overrides)
    return ParakeetUnifiedConfig(**fields)


def _small_model(**overrides):
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )

    torch.manual_seed(0)
    cfg = _small_config(**overrides)
    fb = torch.rand(cfg.n_mels, cfg.n_fft // 2 + 1) * 0.02
    window = torch.hann_window(cfg.win_length, periodic=False)
    return ParakeetUnifiedOffline(cfg, fb, window).eval()


@pytest.mark.parametrize("context", [(-1, -1, -1), (70, 7, 7), (70, 13, 13)])
def test_padded_mel_frames_do_not_reach_valid_encoder_frames(context) -> None:
    """Garbage past the valid mel length leaves the valid encoder frames alone."""
    model = _small_model()
    gen = torch.Generator().manual_seed(1)
    valid = 150
    feats = torch.randn(1, 8, valid, generator=gen)
    garbage = torch.randn(1, 8, 57, generator=gen) * 100.0
    padded = torch.cat((feats, garbage), dim=2)
    length = torch.tensor([valid])
    with torch.no_grad():
        alone, n_alone = model.encoder(feats, length, context)
        mixed, n_mixed = model.encoder(padded, length, context)
    n = int(n_alone[0])
    assert n == int(n_mixed[0])
    assert torch.allclose(alone[..., :n], mixed[..., :n], atol=1e-5, rtol=0)


class _ScriptedJoint(torch.nn.Module):
    """Joint whose argmax is set per frame: frame value ``v`` scores label ``v``."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def logits(self, enc_frame: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        label = int(enc_frame[0, 0])
        out = torch.zeros(enc_frame.shape[0], self.num_classes)
        out[:, label] = 1.0
        return out


def _scripted(model, labels: list[int]) -> torch.Tensor:
    model.joint = _ScriptedJoint(model.cfg.vocab_size + 1)
    enc = torch.zeros(len(labels), model.cfg.d_model)
    enc[:, 0] = torch.tensor(labels, dtype=torch.float)
    return enc


def test_max_symbols_forces_frame_advance_and_advances_predictor() -> None:
    model = _small_model()
    blank = model.cfg.blank_id
    steps = []
    step = model.predictor.step

    def counted(labels, state):
        steps.append(int(labels[0]))
        return step(labels, state)

    model.predictor.step = counted
    enc = _scripted(model, [3, blank, 5])
    ids, state = model.decode(enc, model.initial_decode_state())
    assert ids == [3] * 10 + [5] * 10
    # The start label, then every emitted label, including each tenth.
    assert steps == [blank] + [3] * 10 + [5] * 10
    assert int(state.last_label[0]) == 5


def test_blank_frames_preserve_decode_state() -> None:
    model = _small_model()
    blank = model.cfg.blank_id
    _, start = model.decode(_scripted(model, [2]), model.initial_decode_state())
    ids, after = model.decode(_scripted(model, [blank] * 4), start)
    assert ids == []
    assert torch.equal(after.h, start.h) and torch.equal(after.c, start.c)
    assert torch.equal(after.last_label, start.last_label)


def test_config_refuses_unsupported_featurizer_and_conv_options() -> None:
    from vllm_nemotron_asr_streaming.parakeet_unified.config import (
        ParakeetUnifiedConfig,
    )

    def raw(pre=None, enc=None):
        cfg = {
            "preprocessor": {
                "sample_rate": 16000,
                "normalize": "per_feature",
                "window_size": 0.025,
                "window_stride": 0.01,
                "window": "hann",
                "features": 128,
                "n_fft": 512,
                "frame_splicing": 1,
                "pad_to": 0,
                "pad_value": 0.0,
            },
            "encoder": {
                "feat_in": 128,
                "n_layers": 24,
                "d_model": 1024,
                "subsampling": "dw_striding",
                "subsampling_factor": 8,
                "subsampling_conv_channels": 256,
                "causal_downsampling": False,
                "reduction": None,
                "ff_expansion_factor": 4,
                "self_attention_model": "rel_pos",
                "n_heads": 8,
                "att_chunk_context_size": [[70], [1, 2, 7, 13], [0, 7, 13]],
                "att_context_style": "chunked_limited_with_rc",
                "xscaling": True,
                "untie_biases": True,
                "conv_kernel_size": 9,
                "conv_norm_type": "batch_norm",
                "conv_context_size": None,
            },
            "decoder": {
                "vocab_size": 1024,
                "prednet": {"pred_hidden": 640, "pred_rnn_layers": 2},
            },
            "joint": {"jointnet": {"joint_hidden": 640}},
            "decoding": {"greedy": {"max_symbols": 10}},
        }
        cfg["preprocessor"].update(pre or {})
        cfg["encoder"].update(enc or {})
        return cfg

    cfg = ParakeetUnifiedConfig.from_model_config(raw())
    assert cfg.trained_chunk == (1, 2, 7, 13) and cfg.trained_right == (0, 7, 13)
    assert ParakeetUnifiedConfig.from_model_config(
        raw(enc={"conv_context_size": [4, 4]})
    )
    for bad in (
        {"pre": {"pad_to": 16}},
        {"pre": {"preemph": 0.9}},
        {"pre": {"mag_power": 1.0}},
        {"pre": {"frame_splicing": 3}},
        {"enc": {"conv_context_size": [8, 0]}},
        {"enc": {"att_context_style": "regular"}},
        {"enc": {"feat_in": 80}},
        {"pre": {"snip_edges": True}},
        {"pre": {"log_base": 10}},
        {"enc": {"subsampling_factor": 6}},
        {"enc": {"att_chunk_context_size": [[70], [0, 7], [7]]}},
        {"enc": {"att_chunk_context_size": [[70], [], [7]]}},
    ):
        with pytest.raises(ValueError):
            ParakeetUnifiedConfig.from_model_config(raw(**bad))


def test_reference_set_counts_clip_lengths_from_the_audio(tmp_path) -> None:
    """A stale manifest duration must not stand in for long audio."""
    soundfile = pytest.importorskip("soundfile")
    from parakeet_unified.refset import count_short_and_long

    for name, seconds in (("a", 1.0), ("b", 20.5)):
        soundfile.write(
            tmp_path / f"{name}.wav", torch.zeros(int(seconds * 16000)).numpy(), 16000
        )
    clips = [{"id": "a", "dur": 25.0}, {"id": "b", "dur": 1.0}]
    assert count_short_and_long(clips, tmp_path, 20.0) == (1, 1)
    clips = [{"id": "a", "dur": 25.0}, {"id": "a", "dur": 25.0}]
    assert count_short_and_long(clips, tmp_path, 20.0) == (2, 0)
