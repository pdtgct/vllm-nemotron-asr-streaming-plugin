# SPDX-License-Identifier: Apache-2.0
"""Read a ``.nemo`` archive: its ``model_config.yaml`` and weights state dict."""

from __future__ import annotations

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
    never extracted to disk, and an archive with two members of the same file
    name is refused rather than one silently replacing the other.
    """
    import yaml

    with tarfile.open(path, "r") as tar:
        names: dict[str, tarfile.TarInfo] = {}
        for m in tar.getmembers():
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name in names:
                raise ValueError(f"{path} has two members named {name}")
            names[name] = m
        for member in (CONFIG_MEMBER, WEIGHTS_MEMBER):
            if member not in names:
                raise FileNotFoundError(f"{member} not in {path}")
        cfg_file = tar.extractfile(names[CONFIG_MEMBER])
        weights_file = tar.extractfile(names[WEIGHTS_MEMBER])
        assert cfg_file is not None and weights_file is not None
        config = yaml.safe_load(cfg_file.read())
        # The tar member is seekable, so torch.load reads it in place.
        state = torch.load(weights_file, map_location="cpu", weights_only=True)
    return config, state
