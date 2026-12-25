# SPDX-License-Identifier: Apache-2.0
"""Read a ``.nemo`` archive: its ``model_config.yaml`` and weights state dict."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

import torch

CONFIG_MEMBER = "model_config.yaml"
WEIGHTS_MEMBER = "model_weights.ckpt"


def load_nemo_archive(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return ``(config dict, state dict)`` from a ``.nemo`` tar, on CPU.

    The archive is untrusted input: the YAML is parsed with ``safe_load`` and
    the weights with ``weights_only=True``. Members are read in memory and
    never extracted to disk.
    """
    import yaml

    with tarfile.open(path, "r") as tar:
        names = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for member in (CONFIG_MEMBER, WEIGHTS_MEMBER):
            if member not in names:
                raise FileNotFoundError(f"{member} not in {path}")
        cfg_file = tar.extractfile(names[CONFIG_MEMBER])
        weights_file = tar.extractfile(names[WEIGHTS_MEMBER])
        assert cfg_file is not None and weights_file is not None
        config = yaml.safe_load(cfg_file.read())
        state = torch.load(
            io.BytesIO(weights_file.read()), map_location="cpu", weights_only=True
        )
    return config, state
