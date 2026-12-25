"""The conversion's SentencePiece reader against the generated protobuf
module, where that module loads."""

from __future__ import annotations

import os

import pytest

from vllm_nemotron_asr_streaming.parakeet_unified import convert as C


def _pb2():
    try:
        from sentencepiece import sentencepiece_model_pb2
    except Exception as error:  # the generated module refuses an old runtime
        pytest.skip(f"sentencepiece_model_pb2 does not load: {error}")
    return sentencepiece_model_pb2


@pytest.mark.parametrize(
    ("model_type", "byte_fallback", "charsmap"),
    [
        (None, None, None),
        (2, False, b"\x00\x01map"),
        (1, True, b""),
        (2, True, b"x" * 300),
    ],
)
def test_the_reader_equals_the_generated_module(model_type, byte_fallback, charsmap):
    pb2 = _pb2()
    proto = pb2.ModelProto()
    proto.pieces.add(
        piece="<unk>", score=0.0, type=pb2.ModelProto.SentencePiece.UNKNOWN
    )
    proto.pieces.add(piece="▁a", score=-1.5)
    if model_type is not None:
        proto.trainer_spec.model_type = model_type
    if byte_fallback is not None:
        proto.trainer_spec.byte_fallback = byte_fallback
    proto.trainer_spec.vocab_size = 2
    proto.trainer_spec.input.append("train.txt")
    proto.normalizer_spec.name = "nmt_nfkc"
    if charsmap is not None:
        proto.normalizer_spec.precompiled_charsmap = charsmap
    data = proto.SerializeToString()
    spec = C._model_spec(data)
    assert spec.model_type == proto.trainer_spec.model_type
    assert spec.byte_fallback == proto.trainer_spec.byte_fallback
    assert spec.precompiled_charsmap == proto.normalizer_spec.precompiled_charsmap


def test_a_repeated_trainer_spec_merges():
    pb2 = _pb2()
    first, second = pb2.ModelProto(), pb2.ModelProto()
    first.trainer_spec.model_type = 1
    first.trainer_spec.byte_fallback = True
    second.trainer_spec.model_type = 2
    data = first.SerializeToString() + second.SerializeToString()
    merged = pb2.ModelProto()
    merged.ParseFromString(data)
    spec = C._model_spec(data)
    assert (spec.model_type, spec.byte_fallback) == (2, True)
    assert (merged.trainer_spec.model_type, merged.trainer_spec.byte_fallback) == (
        2,
        True,
    )


@pytest.mark.parametrize(
    "data",
    [
        # a truncated first trainer_spec that a second one would complete
        bytes.fromhex("120118120102"),
        # field number zero, at the top level and inside trainer_spec
        bytes.fromhex("0000"),
        bytes.fromhex("12020000"),
    ],
)
def test_input_the_generated_module_rejects_is_refused(data):
    pb2 = _pb2()
    from google.protobuf.message import DecodeError

    with pytest.raises(DecodeError):
        pb2.ModelProto().ParseFromString(data)
    with pytest.raises(ValueError, match="malformed"):
        C._model_spec(data)


def test_an_unknown_model_type_leaves_the_known_one():
    pb2 = _pb2()
    data = bytes.fromhex("1204") + bytes.fromhex("18021863")  # BPE, then 99
    proto = pb2.ModelProto()
    proto.ParseFromString(data)
    assert proto.trainer_spec.model_type == C._BPE
    assert C._model_spec(data).model_type == C._BPE


@pytest.mark.parametrize(
    "data",
    [
        # precompiled_charsmap as a fixed32, model_type as a string
        bytes.fromhex("1a05") + bytes.fromhex("1541424344"),
        bytes.fromhex("1203") + bytes.fromhex("1a0102"),
        # trainer_spec as a varint
        bytes.fromhex("1002"),
    ],
)
def test_a_known_field_with_another_wire_type_is_refused(data):
    with pytest.raises(ValueError, match="malformed"):
        C._model_spec(data)


@pytest.mark.parametrize("data", [b"\x80", b"\x12\x05ab", b"\x13"])
def test_a_malformed_model_is_refused(data):
    with pytest.raises(ValueError, match="malformed"):
        C._model_spec(data)


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_UNIFIED_CKPT"), reason="needs the checkpoint"
)
def test_the_checkpoint_model_reads_as_the_generated_module_reads_it():
    pb2 = _pb2()
    data = C._sentencepiece_bytes(os.environ["PARAKEET_UNIFIED_CKPT"])
    proto = pb2.ModelProto()
    proto.ParseFromString(data)
    spec = C._model_spec(data)
    assert spec.model_type == proto.trainer_spec.model_type == C._BPE
    assert spec.byte_fallback is False
    assert spec.precompiled_charsmap == proto.normalizer_spec.precompiled_charsmap
