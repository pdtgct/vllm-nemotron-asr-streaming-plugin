# SPDX-License-Identifier: Apache-2.0
"""Architecture identity.

``nvidia/nemotron-3.5-asr-streaming-0.6b`` ``config.json`` lists
``architectures: ["Nemotron3_5AsrForRNNT"]``. That string is also the
model-registry key of the offline plugin
(``Sohaib-Ahmed21/vllm-nemotron-asr-plugin``) and of the source port's
``vllm/models/nemotron_asr/identity.py``. ``ModelRegistry.register_model``
overwrites an existing key. This package registers a different name and
leaves the offline key untouched.
"""

from __future__ import annotations

# Hub ``architectures[0]`` and the offline plugin registry key.
OFFLINE_ARCHITECTURE = "Nemotron3_5AsrForRNNT"

# Hub ``model_type``. The offline plugin also uses this string as its
# tokenizer mode and renderer key. This package does not register it.
OFFLINE_MODEL_TYPE = "nemotron3_5_asr"

# Name of the config format (``--config-format``) and the tokenizer mode
# (``--tokenizer-mode``) this package registers.
CONFIG_FORMAT = "nemotron_asr_streaming"
TOKENIZER_MODE = "nemotron_asr_streaming"

ARCHITECTURE = "Nemotron3_5AsrStreamingForRNNT"
# The package resolves the class on first access; core then keys its
# model-info cache on every module of the package (REG-003, REG-019).
LAZY_MODEL = "vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT"

# The second architecture: nvidia/parakeet-unified-en-0.6b, served from a
# directory its converter writes (``parakeet_unified/convert.py``).
PARAKEET_ARCHITECTURE = "ParakeetUnifiedForRNNT"
PARAKEET_LAZY_MODEL = "vllm_nemotron_asr_streaming:ParakeetUnifiedForRNNT"

__all__ = [
    "ARCHITECTURE",
    "CONFIG_FORMAT",
    "LAZY_MODEL",
    "OFFLINE_ARCHITECTURE",
    "OFFLINE_MODEL_TYPE",
    "PARAKEET_ARCHITECTURE",
    "PARAKEET_LAZY_MODEL",
    "TOKENIZER_MODE",
]
