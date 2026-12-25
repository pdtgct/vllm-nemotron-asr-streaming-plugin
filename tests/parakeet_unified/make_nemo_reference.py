# SPDX-License-Identifier: Apache-2.0
"""Write NeMo offline references for the parity test (a dev tool, not a test).

Imports NeMo, which the plugin never does. For each clip of a manifest it saves
``<out>/<id>.pt`` with the normalized features of the valid frames, the encoder
output of the valid frames and the greedy token ids, all from NeMo run on CPU
in fp32 on that clip alone:

    python make_nemo_reference.py CKPT.nemo CLIPS_DIR/manifest.json OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile
import torch


def main(ckpt: str, manifest: str, out: str) -> None:
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cpu").eval()
    assert next(model.parameters()).device.type == "cpu"
    clips = json.loads(Path(manifest).read_text())["clips"]
    Path(out).mkdir(parents=True, exist_ok=True)
    for clip in clips:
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
                "ids": list(hyp.y_sequence),
                "text": hyp.text,
            },
            Path(out) / f"{clip['id']}.pt",
        )
        print(clip["id"], n_enc, len(hyp.y_sequence), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
