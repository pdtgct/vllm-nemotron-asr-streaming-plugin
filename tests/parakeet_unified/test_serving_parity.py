# SPDX-License-Identifier: Apache-2.0
"""The published checkpoint, converted and served (OR-10, OR-11).

OR-10 needs ``PARAKEET_UNIFIED_CKPT`` (the ``.nemo`` archive); the converted
directory is written to a temporary directory. OR-11 also needs
``PARAKEET_UNIFIED_FRAMES``: ``CLIPS_MANIFEST=REF_DIR``, a clip manifest and
the references ``make_nemo_buffered_reference.py`` wrote for it with per-label
frames, at ``70_7_7`` and ``70_13_13``. Each clip is served alone through the
CPU engine harness at each geometry, and every call's labels equal NeMo's, and
each label's frame, on the decoded-frame origin the session uses, equals
NeMo's timestamp.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
FRAMES = os.environ.get("PARAKEET_UNIFIED_FRAMES")
pytestmark = pytest.mark.skipif(not CKPT, reason="PARAKEET_UNIFIED_CKPT is not set")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    from vllm_nemotron_asr_streaming.parakeet_unified.convert import convert

    return convert(CKPT, tmp_path_factory.mktemp("converted"))


def test_conversion_keeps_every_tensor_and_the_tokenizer(converted):
    """OR-10: every archive tensor, the filterbank and window included, is
    stored unchanged; the tokenizer decodes every label ID as the
    SentencePiece model does (the unknown piece aside: SentencePiece renders
    it as `` ⁇ ``, the fast tokenizer as nothing) and encodes text alike."""
    import sentencepiece as spm
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    from vllm_nemotron_asr_streaming.parakeet_unified.checkpoint import (
        load_nemo_archive,
    )

    _, state = load_nemo_archive(CKPT)
    stored = load_file(str(converted / "model.safetensors"))
    assert set(stored) == set(state)
    for name, tensor in state.items():
        assert torch.equal(stored[name], tensor), name
    assert "preprocessor.featurizer.fb" in stored
    assert "preprocessor.featurizer.window" in stored
    sp = spm.SentencePieceProcessor(model_file=str(converted / "tokenizer.model"))
    fast = Tokenizer.from_file(str(converted / "tokenizer.json"))
    for i in range(1, sp.get_piece_size()):
        assert fast.decode([i]) == sp.decode([i]), i
    text = "he hoped there would be stew for dinner turnips and carrots"
    assert fast.encode(text).ids == sp.encode(text)


@pytest.mark.skipif(not FRAMES, reason="PARAKEET_UNIFIED_FRAMES is not set")
def test_served_tokenizer_decodes_reference_sequences(converted):
    """OR-10, the sequence half: the tokenizer as served (the plugin's
    tokenizer mode, control tokens special, park as EOS) decodes each
    reference call sequence as the SentencePiece model does. The unknown
    piece, ID 0, is special in the converted tokenizer, so core's
    detokenizer drops it where SentencePiece renders `` ⁇ ``; no reference
    sequence holds it."""
    import sentencepiece as spm

    from vllm_nemotron_asr_streaming.tokenizer_mode import (
        NemotronAsrStreamingTokenizer,
    )

    served = NemotronAsrStreamingTokenizer.from_pretrained(str(converted))
    assert served.eos_token_id == 1025 and len(served) == 1030
    sp = spm.SentencePieceProcessor(model_file=str(converted / "tokenizer.model"))
    checked = 0
    for _, ref in _frame_sets():
        ids = [i for call in torch.load(ref)["calls"] for i in call["labels"]]
        assert 0 not in ids, ref
        assert served.decode(ids, skip_special_tokens=True) == sp.decode(ids), ref
        checked += 1
    assert checked == 6
    assert served.decode([0], skip_special_tokens=True) == ""


def test_conversion_refuses_another_archive(tmp_path):
    from vllm_nemotron_asr_streaming.parakeet_unified import convert as C

    other = tmp_path / "other.nemo"
    other.write_bytes(b"not the admitted archive")
    with pytest.raises(ValueError, match="SHA-256"):
        C.convert(other, tmp_path / "out")


def _frame_sets():
    if not FRAMES:
        return []
    manifest, ref = FRAMES.split("=", 1)
    clips = json.loads(Path(manifest).read_text())["clips"]
    return [
        (clip, Path(ref) / name / f"{clip['id']}.pt")
        for name in ("70_7_7", "70_13_13")
        for clip in clips
    ]


@pytest.mark.engine
@pytest.mark.skipif(not FRAMES, reason="PARAKEET_UNIFIED_FRAMES is not set")
@pytest.mark.parametrize(
    "clip, ref",
    _frame_sets(),
    ids=lambda v: v["id"] if isinstance(v, dict) else v.parent.name,
)
def test_served_calls_equal_nemos_labels_and_frames(converted, clip, ref):
    """OR-11, the harness half: one stream, framed as NeMo frames a file,
    every call's labels and per-label frames equal NeMo's."""
    import soundfile
    from support import model_harness as h
    from support import parakeet_harness as ph

    from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
    )

    pytest.importorskip("vllm")
    reference = torch.load(ref)
    geometry = tuple(int(v) for v in ref.parent.name.split("_"))
    index = GEOMETRY_TABLE.index(geometry)
    vllm_config = ph.build_vllm_config(converted, max_num_seqs=1)
    model = ph.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    runner = h.Runner(vllm_config, model, state)
    runner.profile_run(core_embeds=False)
    runner.bind_pool(h.real_bindings(h.model_spec(model), capacity=4))
    env = SimpleNamespace(config=model.config, runner=runner)
    samples, rate = soundfile.read(clip["path"], dtype="float32")
    assert rate == 16000
    calls = B.frame_file(len(samples), B.Geometry(*geometry))
    assert len(calls) == len(reference["calls"])
    # NeMo's timestamps are stream frames; the model's are relative to each
    # call's first decoded frame, and the session adds the earlier calls'
    # decoded frames (the decoded-frame origin), which must give NeMo's.
    origin = 0
    for sequence, ((start, end, final), expected) in enumerate(
        zip(calls, reference["calls"], strict=True)
    ):
        item = ph.envelope(samples[start:end], geometry_index=index, final=final)
        request = ph.unit_request(env.config, "a", sequence, item)
        runner.real_step(h.scheduler_output(new=(request,), handles={"a": 1}))
        statuses, failed = runner.commit_log[-1]
        assert not failed, statuses
        assert runner.label_log[-1]["a"] == expected["labels"], sequence
        frames = [int(v[1]) for v in runner.value_log[-1].get("a", [])]
        assert [origin + f for f in frames] == expected["frames"], sequence
        assert all(0 <= f < expected["n_decode"] for f in frames), sequence
        origin += expected["n_decode"]
