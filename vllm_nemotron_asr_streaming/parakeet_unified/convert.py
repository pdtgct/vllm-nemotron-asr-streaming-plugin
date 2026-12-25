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
import hashlib
import json
import tarfile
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


def build_tokenizer(model_bytes: bytes) -> Any:
    """An HF ``tokenizers`` BPE tokenizer equal to the SentencePiece model:
    the same pieces at the same IDs, the same merges, the same normalizer and
    word-boundary handling."""
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as model_pb2
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    proto = model_pb2.ModelProto()
    proto.ParseFromString(model_bytes)
    if proto.trainer_spec.model_type != model_pb2.TrainerSpec.BPE:
        raise ValueError("the SentencePiece model is not BPE")
    if proto.trainer_spec.byte_fallback:
        raise ValueError("byte fallback is not supported")
    processor = spm.SentencePieceProcessor(model_proto=model_bytes)
    unk = processor.id_to_piece(processor.unk_id())
    vocab, merges = _extract(model_bytes)
    tokenizer = Tokenizer(
        models.BPE(vocab=vocab, merges=merges, unk_token=unk, fuse_unk=True)
    )
    charsmap = proto.normalizer_spec.precompiled_charsmap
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
