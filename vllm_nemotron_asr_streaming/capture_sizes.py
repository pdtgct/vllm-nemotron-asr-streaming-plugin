# SPDX-License-Identifier: Apache-2.0
"""Encoder capture sizes: the row counts at which a graphed encoder arm
warms, stages and captures its graphs.

The hf-config key ``encoder_capture_sizes`` selects the list:

* ``"vllm"``, the default when the key is absent: 1, 2, 4, the multiples of
  8 below 256 and the multiples of 16 from 256, each below ``max_num_seqs``,
  then ``max_num_seqs``. This is the pattern of core's default CUDA graph
  capture sizes (``VllmConfig._set_cudagraph_sizes``), which the plugin
  cannot read because core clears its list in every runner configuration the
  plugin accepts.
* ``"exact"``: every count from 1 to ``max_num_seqs``.

A CHUNK bucket of ``n`` rows replays the graph of ``capture_size_for(n,
sizes)``, the smallest listed size at least ``n``; a transaction-graph chunk
cell at ``n`` CHUNK rows nests the same entry (TXG-CAP-003), so transaction
graphs add no condition. ``capture_size_errors`` holds the configuration's
refusals, those of ``encoder_capture_sizes`` and of the retired keys
``encoder_population_bucketing`` and ``chunk_bucket_graph_populations``, which
the model-configuration hook and the encoder binding's construction both
apply.

Importing this module imports neither vLLM nor torch.
"""

from __future__ import annotations

from typing import Any

#: The hf-config key that selects the encoder capture sizes.
KEY = "encoder_capture_sizes"
#: The accepted values, in documentation order.
MODES: tuple[str, ...] = ("vllm", "exact")
#: The value an absent key reads as.
DEFAULT_MODE = "vllm"
#: The retired key that selected powers-of-two tiers for the compiled arm.
RETIRED_KEY = "encoder_population_bucketing"
#: The retired key that selected CHUNK-bucket graphs; transaction graphs
#: (``transaction_graph_populations``) replace them.
RETIRED_CHUNK_KEY = "chunk_bucket_graph_populations"

_ABSENT = object()


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def served_mode(hf_config: Any) -> Any:
    """The served ``encoder_capture_sizes``: the configuration's value, or
    ``"vllm"`` when the key is absent. The value is returned as given, so
    ``capture_size_errors`` can refuse a malformed one."""
    value = getattr(hf_config, KEY, _ABSENT)
    return DEFAULT_MODE if value is _ABSENT else value


# @spec REG-MEM-029
def encoder_capture_sizes(max_num_seqs: int, mode: str) -> tuple[int, ...]:
    """The ascending encoder capture sizes for ``max_num_seqs`` in ``mode``."""
    if not _positive_int(max_num_seqs):
        raise ValueError(
            f"max_num_seqs must be a positive integer, got {max_num_seqs!r}"
        )
    if mode == "exact":
        return tuple(range(1, max_num_seqs + 1))
    if mode != "vllm":
        raise ValueError(
            f"{KEY} {mode!r} is not one of the accepted values "
            + ", ".join(f'"{m}"' for m in MODES)
        )
    grid = [1, 2, 4, *range(8, 256, 8), *range(256, max_num_seqs, 16)]
    return (*(size for size in grid if size < max_num_seqs), max_num_seqs)


# @spec REG-MEM-031
def capture_size_for(n: int, sizes: tuple[int, ...]) -> int:
    """The smallest of ``sizes`` (ascending) that holds ``n`` rows."""
    if not _positive_int(n):
        raise ValueError(f"encoder bucket rows must be a positive integer, got {n!r}")
    for size in sizes:
        if n <= size:
            return size
    raise ValueError(
        f"encoder bucket of {n} rows exceeds the largest capture size "
        f"{sizes[-1] if sizes else 0}"
    )


# @spec REG-VAL-009
def capture_size_errors(hf_config: Any) -> list[str]:
    """The refusals of ``encoder_capture_sizes`` and of the retired keys
    ``encoder_population_bucketing`` (present) and
    ``chunk_bucket_graph_populations`` (non-empty; an empty value selects
    nothing and is accepted), each naming its remedy."""
    errors: list[str] = []
    mode = served_mode(hf_config)
    accepted = " or ".join(f'"{m}"' for m in MODES)
    if not (isinstance(mode, str) and mode in MODES):
        errors.append(
            f"{KEY} {mode!r} is not supported for this model: set {KEY} to "
            f"{accepted} in --hf-overrides"
        )
    if getattr(hf_config, RETIRED_KEY, _ABSENT) is not _ABSENT:
        errors.append(
            f"{RETIRED_KEY} is not supported for this model: remove it; "
            f"{KEY} ({accepted}) selects the encoder capture sizes"
        )
    if getattr(hf_config, RETIRED_CHUNK_KEY, ()):
        errors.append(
            f"{RETIRED_CHUNK_KEY} is not supported for this model: remove it; "
            "transaction graphs (transaction_graph_populations) replace "
            "CHUNK-bucket graphs"
        )
    return errors


__all__ = [
    "DEFAULT_MODE",
    "KEY",
    "MODES",
    "RETIRED_CHUNK_KEY",
    "RETIRED_KEY",
    "capture_size_errors",
    "capture_size_for",
    "encoder_capture_sizes",
    "served_mode",
]
