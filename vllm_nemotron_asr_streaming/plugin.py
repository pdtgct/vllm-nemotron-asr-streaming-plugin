# SPDX-License-Identifier: Apache-2.0
"""``vllm.general_plugins`` entry point.

``register`` checks that the vLLM build carries the state-layer surface the
model uses (``_require_core``), then registers the streaming architecture, its
model-configuration hook, the card parser and the tokenizer mode. It does not
import a model class module, initialize a device or load weights, so a
process that has not initialized CUDA can still load the plugin. The model
adapter's own dependencies are checked when the model class module is
imported (``engine_flags.check_adapter_dependencies``).
"""

from __future__ import annotations


# @spec REG-002
def _require_core() -> None:
    """Refuse a vLLM build without RFC 1's state layer and vllm#67583's
    model-state hooks, naming every missing item, before any registry
    changes (``engine_flags.CORE_CHECK_DEPENDENCIES``). No client call is checked:
    on the target core ``AsyncLLM.generate`` admits a persistent-state
    stream without an admission argument, and the session factory checks its
    own calls."""
    from vllm_nemotron_asr_streaming.engine_flags import missing_core_items

    missing = missing_core_items()
    if missing:
        raise RuntimeError(
            "vllm-nemotron-asr-streaming requires a vLLM build with RFC 1's "
            "state layer and vllm#67583's model-state hooks; this build lacks "
            + ", ".join(missing)
        )


# @spec REG-002, REG-003, REG-004, REG-005, REG-006, REG-007, REG-008, REG-009
def register() -> None:
    """Register the streaming architecture with vLLM.

    Safe to call more than once in one process. Never writes the offline
    architecture key or its configuration hook.
    """
    _require_core()

    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.transformers_utils import config as transformers_config

    from .card_parser import NemotronAsrStreamingConfigParser
    from .identity import (
        ARCHITECTURE,
        CONFIG_FORMAT,
        LAZY_MODEL,
        OFFLINE_ARCHITECTURE,
        PARAKEET_ARCHITECTURE,
        PARAKEET_LAZY_MODEL,
        TOKENIZER_MODE,
    )
    from .parakeet_unified.streaming_config import ParakeetUnifiedStreamingConfig
    from .streaming_config import Nemotron3_5AsrStreamingConfig

    if ARCHITECTURE == OFFLINE_ARCHITECTURE:
        raise RuntimeError(
            f"refusing to register the offline architecture {OFFLINE_ARCHITECTURE!r}"
        )
    offline_model_before = ModelRegistry.models.get(OFFLINE_ARCHITECTURE)
    offline_config_before = MODELS_CONFIG_MAP.get(OFFLINE_ARCHITECTURE)

    module_name, _, class_name = LAZY_MODEL.partition(":")
    registered = ModelRegistry.models.get(ARCHITECTURE)
    if (
        getattr(registered, "module_name", None) != module_name
        or getattr(registered, "class_name", None) != class_name
    ):
        ModelRegistry.register_model(ARCHITECTURE, LAZY_MODEL)
    MODELS_CONFIG_MAP[ARCHITECTURE] = Nemotron3_5AsrStreamingConfig
    for key, target in ((PARAKEET_ARCHITECTURE, PARAKEET_LAZY_MODEL),):
        module_name, _, class_name = target.partition(":")
        registered = ModelRegistry.models.get(key)
        if (
            getattr(registered, "module_name", None) != module_name
            or getattr(registered, "class_name", None) != class_name
        ):
            ModelRegistry.register_model(key, target)
    MODELS_CONFIG_MAP[PARAKEET_ARCHITECTURE] = ParakeetUnifiedStreamingConfig

    parsers = transformers_config._CONFIG_FORMAT_TO_CONFIG_PARSER
    if parsers.get(CONFIG_FORMAT) is not NemotronAsrStreamingConfigParser:
        transformers_config.register_config_parser(CONFIG_FORMAT)(
            NemotronAsrStreamingConfigParser
        )

    tokenizer_target = (
        "vllm_nemotron_asr_streaming.tokenizer_mode",
        "NemotronAsrStreamingTokenizer",
    )
    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != tokenizer_target:
        TokenizerRegistry.register(TOKENIZER_MODE, *tokenizer_target)

    # In this core build the tokenizer mode also selects the renderer; the
    # standard HF renderer serves token-id prompts with multimodal data.
    renderer_target = ("vllm.renderers.hf", "HfRenderer")
    if RENDERER_REGISTRY.renderers.get(TOKENIZER_MODE) != renderer_target:
        RENDERER_REGISTRY.register(TOKENIZER_MODE, *renderer_target)

    if ModelRegistry.models.get(OFFLINE_ARCHITECTURE) != offline_model_before:
        raise RuntimeError(
            f"streaming registration changed the offline architecture "
            f"{OFFLINE_ARCHITECTURE!r}"
        )
    if MODELS_CONFIG_MAP.get(OFFLINE_ARCHITECTURE) != offline_config_before:
        raise RuntimeError(
            f"streaming registration changed the offline config hook "
            f"{OFFLINE_ARCHITECTURE!r}"
        )
    for key in (ARCHITECTURE, PARAKEET_ARCHITECTURE):
        if ModelRegistry.models.get(key) is None:
            raise RuntimeError(f"{key!r} was not registered")
