# SPDX-License-Identifier: Apache-2.0
"""Write NeMo offline references for the parity test (a dev tool, not a test).

Imports NeMo, which the plugin never does. For each clip of a manifest it saves
``<out>/<id>.pt`` with the normalized features of the valid frames, the encoder
output of the valid frames and the greedy token ids, all from NeMo run on CPU
in fp32 on that clip alone, and ``<out>/meta.json`` with what the references
depend on: the checkpoint's SHA-256, the NeMo commit, the decoding settings,
the manifest's SHA-256 and the clip ids. The decoding settings are set here,
not inherited from the checkpoint:

    python make_nemo_reference.py CKPT.nemo CLIPS_DIR/manifest.json OUT_DIR
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import soundfile
import torch

DECODING = {"strategy": "greedy_batch", "loop_labels": True, "max_symbols": 10}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(ckpt: str, manifest: str, out: str) -> None:
    import nemo
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    nemo_commit = subprocess.check_output(
        ["git", "-C", str(Path(nemo.__file__).parent), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    model = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cpu").eval()
    assert next(model.parameters()).device.type == "cpu"
    decoding = copy.deepcopy(model.cfg.decoding)
    with open_dict(decoding):
        decoding.strategy = DECODING["strategy"]
        decoding.greedy.loop_labels = DECODING["loop_labels"]
        decoding.greedy.max_symbols = DECODING["max_symbols"]
    model.change_decoding_strategy(decoding, verbose=False)
    clips = json.loads(Path(manifest).read_text())["clips"]
    Path(out).mkdir(parents=True, exist_ok=True)
    for clip in clips:
        assert sha256(clip["path"]) == clip["sha256"], f"{clip['id']} digest"
        samples, _ = soundfile.read(clip["path"], dtype="float32")
        x = torch.from_numpy(samples)[None]
        # NeMo's transcribe() leaves the encoder in training mode (dropout on)
        # when it returns, so every use below starts from an explicit eval().
        model.eval()
        with torch.no_grad():
            feats, n_mel = model.preprocessor(
                input_signal=x, length=torch.tensor([x.shape[1]])
            )
            enc, enc_len = model.encoder(audio_signal=feats, length=n_mel)
            again, _ = model.encoder(audio_signal=feats, length=n_mel)
        assert torch.equal(enc, again), "encoder output is not deterministic"
        n_enc = int(enc_len[0])
        hyp = model.transcribe([clip["path"]], batch_size=1, verbose=False)[0]
        model.eval()
        hyp2 = model.transcribe([clip["path"]], batch_size=1, verbose=False)[0]
        assert list(hyp.y_sequence) == list(hyp2.y_sequence), "ids not deterministic"
        torch.save(
            {
                "feats": feats[0, :, : int(n_mel[0])].clone(),
                "n_mel": int(n_mel[0]),
                "enc": enc[0, :, :n_enc].clone(),
                "n_enc": n_enc,
                "ids": [int(i) for i in hyp.y_sequence],
                "text": hyp.text,
            },
            Path(out) / f"{clip['id']}.pt",
        )
        print(clip["id"], n_enc, len(hyp.y_sequence), flush=True)
    meta = {
        "checkpoint_sha256": sha256(ckpt),
        "nemo_commit": nemo_commit,
        "decoding": DECODING,
        "device": "cpu",
        "dtype": "float32",
        "manifest_sha256": sha256(manifest),
        "clip_ids": [clip["id"] for clip in clips],
    }
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
