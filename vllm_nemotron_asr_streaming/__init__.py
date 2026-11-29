# SPDX-License-Identifier: Apache-2.0
"""Streaming Nemotron ASR plugin for vLLM core.

``register`` is the ``vllm.general_plugins`` entry point. Importing this
package does not import vLLM.

The model registry names the model class through this package,
``vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT`` (REG-003).
Core keys its model-info cache on a hash of the referenced module's file,
and for a package's ``__init__.py`` the hash covers every module of the
package, so a changed class setting invalidates the entry. The package
resolves the class on first access (:func:`__getattr__`, REG-019), so
importing it still imports no model module (REG-012).
"""

from __future__ import annotations

from typing import Any

from .identity import ARCHITECTURE, OFFLINE_ARCHITECTURE
from .plugin import register

__all__ = [
    "ARCHITECTURE",
    "OFFLINE_ARCHITECTURE",
    "register",
]

_MODEL_CLASS = "Nemotron3_5AsrStreamingForRNNT"


# @spec REG-019
def __getattr__(name: str) -> Any:
    """The model class, imported from ``.model`` on first access; any other
    missing attribute raises ``AttributeError``."""
    if name == _MODEL_CLASS:
        from .model import Nemotron3_5AsrStreamingForRNNT

        return Nemotron3_5AsrStreamingForRNNT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
