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

import logging
from typing import Any

from .identity import ARCHITECTURE, OFFLINE_ARCHITECTURE
from .plugin import register

__all__ = [
    "ARCHITECTURE",
    "OFFLINE_ARCHITECTURE",
    "register",
]

_MODEL_CLASS = "Nemotron3_5AsrStreamingForRNNT"


# @spec REG-021
def _place_logger_under_vllm() -> None:
    """Make vLLM's ``vllm`` logger the parent of the package's root logger.

    Core's default logging configuration attaches its handler to ``vllm``
    alone, so without this a module logger of the package has no handler
    under ``vllm serve``. Only the parent changes: the root logger keeps the
    handlers, level and ``propagate`` it has, which are Python's defaults (no
    handler, ``NOTSET``, true) unless an existing logging configuration named
    it. Logging configuration may already exist when the package is imported;
    its settings are preserved. The target core configures logging
    explicitly, and the order of that step relative to plugin loading depends
    on the entry path. Setting the root logger's own level again clears the
    level decisions that loggers cache, which assigning ``parent`` does not,
    so a module logger that checked a level before the import follows the
    new chain. Under core's default configuration the root logger reaches
    the handler and level vLLM sets, including after vLLM reconfigures
    logging. ``getLogger`` imports no vLLM module. Python documents
    ``Logger.parent`` as read-only; vLLM-Omni assigns it the same way for
    ``vllm_omni``.
    """
    root = logging.getLogger(__name__)
    root.parent = logging.getLogger("vllm")
    root.setLevel(root.level)


_place_logger_under_vllm()


# @spec REG-019
def __getattr__(name: str) -> Any:
    """The model class, imported from ``.model`` on first access; any other
    missing attribute raises ``AttributeError``."""
    if name == _MODEL_CLASS:
        from .model import Nemotron3_5AsrStreamingForRNNT

        return Nemotron3_5AsrStreamingForRNNT
    if name == "ParakeetUnifiedForRNNT":
        from .parakeet_unified.serving_model import ParakeetUnifiedForRNNT

        return ParakeetUnifiedForRNNT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
