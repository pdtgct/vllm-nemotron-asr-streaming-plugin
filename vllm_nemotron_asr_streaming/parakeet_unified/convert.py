# SPDX-License-Identifier: Apache-2.0
"""Convert the Parakeet Unified ``.nemo`` archive into a servable model directory.

Run it as::

    python -m vllm_nemotron_asr_streaming.parakeet_unified.convert \
        <model.nemo> <out_dir>

The directory holds ``config.json`` (the serving configuration, with the
archive's ``model_config.yaml`` under ``nemo_model_config``),
``model.safetensors`` (the archive's state dict, names unchanged),
an HF tokenizer built from the archive's SentencePiece model,
``processor_config.json`` and ``generation_config.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: The admitted checkpoint: ``nvidia/parakeet-unified-en-0.6b``, Hugging Face
#: revision ``fe53cd88``.
ADMITTED_SHA256 = "ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b"

_TOKENIZER_SUFFIX = "tokenizer.model"


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sentencepiece_bytes(path: str | Path) -> bytes:
    """The archive's SentencePiece model, read in memory (one member only)."""
    with tarfile.open(path, "r") as tar:
        members = [
            m
            for m in tar.getmembers()
            if m.isfile() and m.name.endswith(_TOKENIZER_SUFFIX)
        ]
        if len(members) != 1:
            raise ValueError(
                f"{path} has {len(members)} members ending in "
                f"{_TOKENIZER_SUFFIX}, not 1"
            )
        handle = tar.extractfile(members[0])
        assert handle is not None
        return handle.read()


# The three ModelProto fields the conversion reads, by their numbers in
# SentencePiece's public sentencepiece_model.proto. They are read from the
# wire format directly: the package's generated module refuses to load when
# the installed protobuf runtime is older than the one it was generated for.
_TRAINER_SPEC, _NORMALIZER_SPEC = 2, 3  # ModelProto
_MODEL_TYPE, _BYTE_FALLBACK = 3, 35  # TrainerSpec
_PRECOMPILED_CHARSMAP = 2  # NormalizerSpec
_UNIGRAM, _BPE = 1, 2  # TrainerSpec.ModelType; UNIGRAM is the default
_MODEL_TYPES = (1, 2, 3, 4)  # UNIGRAM, BPE, WORD, CHAR
_VARINT, _LENGTH = 0, 2  # wire types
_MAX_FIELD = (1 << 29) - 1


@dataclasses.dataclass(frozen=True)
class _ModelSpec:
    model_type: int
    byte_fallback: bool
    precompiled_charsmap: bytes


def _malformed() -> ValueError:
    return ValueError("the SentencePiece model is malformed")


def _varint(buf: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if at >= len(buf) or shift > 63:
            raise _malformed()
        byte = buf[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
        shift += 7


def _fields(buf: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    """(field number, wire type, value) of each field of one protobuf
    message: an int for a varint, bytes for a length-delimited or
    fixed-width field."""
    at = 0
    while at < len(buf):
        key, at = _varint(buf, at)
        number, wire = key >> 3, key & 7
        if not 1 <= number <= _MAX_FIELD:
            raise _malformed()
        if wire == _VARINT:
            value, at = _varint(buf, at)
            yield number, wire, value
            continue
        if wire == _LENGTH:
            size, at = _varint(buf, at)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
        else:
            raise _malformed()
        if at + size > len(buf):
            raise _malformed()
        yield number, wire, buf[at : at + size]
        at += size


def _field(number: int, wire: int, value: int | bytes, expected: int) -> int | bytes:
    """A known field's value; a known field with another wire type is
    refused (stricter than protobuf, which would keep it as unknown)."""
    if wire != expected:
        raise _malformed()
    return value


def _model_spec(model_bytes: bytes) -> _ModelSpec:
    """The three fields, as protobuf's proto2 parse gives them: each
    occurrence of an embedded message is parsed on its own and merged into
    the earlier ones; a scalar keeps its last value; an enum value outside
    the enum leaves the field as it was."""
    model_type, byte_fallback, charsmap = _UNIGRAM, False, b""
    for number, wire, value in _fields(model_bytes):
        if number == _TRAINER_SPEC:
            spec = _field(number, wire, value, _LENGTH)
            assert isinstance(spec, bytes)
            for inner, inner_wire, inner_value in _fields(spec):
                if inner == _MODEL_TYPE:
                    kind = _field(inner, inner_wire, inner_value, _VARINT)
                    if kind in _MODEL_TYPES:
                        assert isinstance(kind, int)
                        model_type = kind
                elif inner == _BYTE_FALLBACK:
                    byte_fallback = bool(
                        _field(inner, inner_wire, inner_value, _VARINT)
                    )
        elif number == _NORMALIZER_SPEC:
            spec = _field(number, wire, value, _LENGTH)
            assert isinstance(spec, bytes)
            for inner, inner_wire, inner_value in _fields(spec):
                if inner == _PRECOMPILED_CHARSMAP:
                    got = _field(inner, inner_wire, inner_value, _LENGTH)
                    assert isinstance(got, bytes)
                    charsmap = got
    return _ModelSpec(model_type, byte_fallback, charsmap)


def build_tokenizer(model_bytes: bytes) -> Any:
    """An HF ``tokenizers`` BPE tokenizer equal to the SentencePiece model:
    the same pieces at the same IDs, the same merges, the same normalizer and
    word-boundary handling."""
    import sentencepiece as spm
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    spec = _model_spec(model_bytes)
    if spec.model_type != _BPE:
        raise ValueError("the SentencePiece model is not BPE")
    if spec.byte_fallback:
        raise ValueError("byte fallback is not supported")
    processor = spm.SentencePieceProcessor(model_proto=model_bytes)
    unk = processor.id_to_piece(processor.unk_id())
    vocab, merges = _extract(model_bytes)
    tokenizer = Tokenizer(
        models.BPE(vocab=vocab, merges=merges, unk_token=unk, fuse_unk=True)
    )
    charsmap = spec.precompiled_charsmap
    steps = [normalizers.Precompiled(charsmap)] if charsmap else []
    steps.append(normalizers.Replace(" ", "▁"))
    tokenizer.normalizer = normalizers.Sequence(steps)
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="always", split=False
    )
    tokenizer.decoder = decoders.Metaspace(
        replacement="▁", prepend_scheme="always", split=False
    )
    tokenizer.add_special_tokens([unk])
    return tokenizer


def _extract(model_bytes: bytes) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Vocabulary and merges of a SentencePiece BPE model.

    Each piece of two or more characters is the merge of every split of it
    into two pieces of the vocabulary; merges are ranked by the merged piece's
    ID (SentencePiece orders BPE pieces by merge priority), ties by the left
    piece's ID, as Hugging Face's SentencePiece converter ranks them."""
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_proto=model_bytes)
    vocab = {processor.id_to_piece(i): i for i in range(processor.get_piece_size())}
    merges: list[tuple[int, int, str, str]] = []
    for piece, rank in vocab.items():
        for cut in range(1, len(piece)):
            left, right = piece[:cut], piece[cut:]
            if left in vocab and right in vocab:
                merges.append((rank, vocab[left], left, right))
    merges.sort()
    return vocab, [(left, right) for _, _, left, right in merges]


def convert(
    nemo_path: str | Path, out_dir: str | Path, *, check_sha: bool = True
) -> Path:
    from safetensors.torch import save_file

    from vllm_nemotron_asr_streaming.parakeet_unified.checkpoint import (
        load_nemo_archive,
    )
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
        serving_errors,
    )

    digest = sha256_of(nemo_path)
    if check_sha and digest != ADMITTED_SHA256:
        raise ValueError(
            f"checkpoint SHA-256 {digest} is not the admitted {ADMITTED_SHA256}"
        )
    raw_config, state = load_nemo_archive(nemo_path)
    numerics_probe = ParakeetUnifiedServingConfig(nemo_model_config=raw_config)
    numerics = numerics_probe.numerics()
    config = ParakeetUnifiedServingConfig(
        nemo_model_config=raw_config,
        num_asr_labels=numerics.vocab_size,
        n_layers=numerics.n_layers,
        source_sha256=digest,
    )
    errors = serving_errors(config)
    if errors:
        raise ValueError("; ".join(errors))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(out)
    save_file(
        {k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors")
    )
    model_bytes = _sentencepiece_bytes(nemo_path)
    (out / "tokenizer.model").write_bytes(model_bytes)
    build_tokenizer(model_bytes).save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "<unk>",
                "model_max_length": 10**30,
                "clean_up_tokenization_spaces": False,
            },
            indent=2,
        )
    )
    (out / "processor_config.json").write_text(
        json.dumps(
            {
                "num_prompts": 1,
                "prompt_dictionary": {"en-US": 0},
                "feature_extractor": {
                    "sampling_rate": numerics.sample_rate,
                    "feature_size": numerics.n_mels,
                },
            },
            indent=2,
        )
    )
    (out / "generation_config.json").write_text(
        json.dumps(
            {
                "_from_model_config": True,
                "decoder_start_token_id": config.blank_token_id,
                "eos_token_id": config.eos_token_id,
                "pad_token_id": 0,
            },
            indent=2,
        )
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("nemo", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    print(convert(args.nemo, args.out_dir))


if __name__ == "__main__":
    main()
