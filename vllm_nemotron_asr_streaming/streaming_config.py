# SPDX-License-Identifier: Apache-2.0
"""Post-override validation for the streaming architecture key.

Registered in ``MODELS_CONFIG_MAP`` under ``Nemotron3_5AsrStreamingForRNNT``
only. ``verify_and_update_model_config`` runs at the end of model
configuration, after core has applied every ``--hf-overrides`` key, resolves
the server's one geometry (``lookahead.served_lookahead``) and the encoder's
precision, and turns the multimodal processor cache off;
``verify_and_update_config`` runs once while the engine configuration is
resolved and refuses the engine settings the model cannot run under, the
transaction-graph conditions included.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from .capture_sizes import capture_size_errors
from .card_parser import SCHEMA_FIELDS, schema_errors
from .engine_flags import check_engine_config
from .identity import ARCHITECTURE
from .locales import locale_language, unmapped_languages
from .lookahead import cadence_label, served_lookahead

logger = logging.getLogger(__name__)


_ABSENT = object()


#: The opt-in variants of the ``dense-graphed`` decoder; at most one may be true.
DECODE_OPTIONS = ("experimental_decode_compile", "experimental_decode_gate")


# @spec REG-VAL-010
def _decode_option_errors(hf_config: Any) -> list[str]:
    """The refusals of the decoder's two experimental options: a value other
    than ``true`` or ``false`` (a quoted ``"false"`` would read as true), and
    both options on."""
    values = {name: getattr(hf_config, name, False) for name in DECODE_OPTIONS}
    errors = [
        f"{name} {value!r} is not supported for this model: set {name} to true "
        "or false in --hf-overrides"
        for name, value in values.items()
        if not isinstance(value, bool)
    ]
    if all(value is True for value in values.values()):
        errors.append(
            " and ".join(DECODE_OPTIONS) + " cannot both be set: remove one of them"
        )
    return errors


#: The encoder's compute precision setting.
ENCODER_COMPUTE_DTYPE = "experimental_encoder_compute_dtype"

#: The storage precision setting of the encoder's attention and convolution state.
ENCODER_STATE_DTYPE = "experimental_encoder_state_dtype"


# @spec REG-VAL-012, REG-VAL-013
def _resolve_encoder_precision(hf_config: Any) -> list[str]:
    """Write the encoder's compute dtype and the dtype that stores its
    attention and convolution state into the served configuration, and return
    the refusals.

    An absent or null compute dtype becomes ``float16``, or ``float32`` in
    vLLM's batch-invariant mode, whose results on this plugin are recorded at
    FP32 only. An absent or null state dtype follows the compute dtype: an FP16
    encoder reads that state at FP16 whatever stores it, while an FP32
    encoder's state would lose precision at FP16, so that pair is refused. Every
    later reader, in every process, sees the resolved values. A configuration
    that never passes this hook keeps the FP32 reference.
    """
    given = {
        name: getattr(hf_config, name, None)
        for name in (ENCODER_COMPUTE_DTYPE, ENCODER_STATE_DTYPE)
    }
    errors = [
        f"{name} {value!r} is not supported for this model: "
        f'set {name} to "float16" or "float32" in --hf-overrides'
        for name, value in given.items()
        if value is not None and value not in ("float16", "float32")
    ]
    if errors:
        return errors
    compute = given[ENCODER_COMPUTE_DTYPE]
    if compute is None:
        # The same reading of the variable as installed_batch_invariant_mode.
        batch_invariant = bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))
        compute = "float32" if batch_invariant else "float16"
    state = given[ENCODER_STATE_DTYPE]
    if state is None:
        state = compute
    if state == "float16" and compute == "float32":
        return [
            f"{ENCODER_STATE_DTYPE} 'float16' needs the FP16 encoder, and this "
            f"server's encoder computes at float32: remove {ENCODER_STATE_DTYPE}, "
            f'or set {ENCODER_COMPUTE_DTYPE} to "float16" in --hf-overrides'
        ]
    setattr(hf_config, ENCODER_COMPUTE_DTYPE, compute)
    setattr(hf_config, ENCODER_STATE_DTYPE, state)
    logger.info(
        "Encoder precision for %s: compute %s%s, stored state %s%s. Set %s or %s "
        'in --hf-overrides to "float16" or "float32" to change them.',
        ARCHITECTURE,
        compute,
        "" if given[ENCODER_COMPUTE_DTYPE] is not None else " (default)",
        state,
        "" if given[ENCODER_STATE_DTYPE] is not None else " (default)",
        ENCODER_COMPUTE_DTYPE,
        ENCODER_STATE_DTYPE,
    )
    return []


def _lookahead_errors(hf_config: Any) -> list[str]:
    """Check the server's geometry; set the nominal context."""
    errors: list[str] = []
    served_set = getattr(hf_config, "supported_num_lookahead_tokens", _ABSENT)
    if served_set is not _ABSENT:
        errors.append(
            f"supported_num_lookahead_tokens {served_set!r} is refused: a "
            "server serves one geometry, selected with num_lookahead_tokens "
            "in --hf-overrides (or the checkpoint's default lookahead); remove "
            "supported_num_lookahead_tokens"
        )
    try:
        lookahead: int | None = served_lookahead(hf_config)
    except ValueError as exc:
        errors.append(str(exc))
        lookahead = None
    if lookahead is not None:
        hf_config.att_context_right = lookahead
        card = getattr(hf_config, "card_num_lookahead_tokens", None)
        if isinstance(card, (list, tuple)) and lookahead not in card:
            logger.warning(
                "Serving lookahead %s (%s), a geometry the checkpoint does not "
                "declare (it declares %s).",
                lookahead,
                cadence_label(lookahead),
                sorted(card),
            )
    # Native burst's lookahead rule (REG-LA-007) holds only on a core that
    # runs native burst; on the state layer native burst itself is refused
    # once, in the engine hook (REG-ENG-019), so no lookahead advice is given.
    return errors


def _locale_errors(hf_config: Any) -> list[str]:
    errors: list[str] = []
    table = getattr(hf_config, "prompt_dictionary", None)
    language_locales = getattr(hf_config, "language_locales", None)
    if language_locales is None:
        return errors
    if not isinstance(language_locales, dict):
        return [
            f"language_locales must map languages to locales, got {language_locales!r}"
        ]
    if not isinstance(table, dict):
        return errors
    for language, locale in language_locales.items():
        if locale not in table:
            errors.append(
                f"language_locales entry {language!r}: {locale!r} is not a "
                "locale of the served locale table"
            )
        elif locale_language(locale) != language:
            errors.append(
                f"language_locales entry {language!r}: {locale!r} is not a "
                f"locale of language {language!r}"
            )
    return errors


# @spec REG-ENG-037, REG-ENG-038
def _turn_off_mm_processor_cache(
    model_config: Any, architecture: str = ARCHITECTURE
) -> None:
    """Set the multimodal processor cache's size to 0 and log it once.

    Core reads no per-model setting for the size and records no source for it,
    so an explicit ``--mm-processor-cache-gb`` is replaced like core's default,
    as core's own override for encoder-decoder models replaces it. The log
    names ``architecture``, so another plugin's model can reuse this function.
    """
    mm_config = getattr(model_config, "multimodal_config", None)
    if mm_config is None:
        return
    previous = mm_config.mm_processor_cache_gb
    mm_config.mm_processor_cache_gb = 0
    replaced = f"; replaced {previous:g}" if previous else ""
    logger.info(
        "Multimodal processor cache off for %s (mm_processor_cache_gb 0%s): the "
        "cache avoids processing a repeated multimodal item again, a purpose "
        "that does not apply to streaming audio, so --mm-processor-cache-gb "
        "has no effect for this model.",
        architecture,
        replaced,
    )


def _generation_errors(model_config: Any, park: int | None) -> list[str]:
    errors: list[str] = []
    if park is not None:
        eos = model_config.try_get_generation_config().get("eos_token_id")
        if eos is not None:
            ids = [eos] if isinstance(eos, int) else list(eos)
            if ids != [park]:
                errors.append(
                    f"the generation configuration has eos_token_id {eos!r}; "
                    f"only the park token {park} may be an EOS. Pass "
                    "--generation-config <dir> naming a directory whose "
                    "generation_config.json has no other EOS"
                )
    if "max_tokens" in model_config.get_diff_sampling_param():
        errors.append(
            "the default sampling parameters set max_tokens (a token limit "
            "from the checkpoint's generation configuration or "
            "--override-generation-config). Pass --generation-config vllm "
            "and remove any token-limit --override-generation-config"
        )
    return errors


class Nemotron3_5AsrStreamingConfig(VerifyAndUpdateConfig):
    """Refuse a served configuration or engine the streaming model cannot run."""

    @staticmethod
    # @spec REG-LA-002, REG-LA-003, REG-LA-004, REG-LA-006, REG-LA-008
    # @spec REG-VAL-001, REG-VAL-002, REG-VAL-003, REG-VAL-004, REG-VAL-005
    # @spec REG-VAL-006, REG-VAL-007, REG-VAL-009, REG-VAL-012, REG-VAL-013
    # @spec REG-ENG-037, REG-ENG-038
    def verify_and_update_model_config(model_config: Any) -> None:
        from .nemotron_asr.manifests import REALTIME_MAX_TOKENS

        hf_config = model_config.hf_config
        view = {name: getattr(hf_config, name, None) for name in SCHEMA_FIELDS}
        errors = schema_errors(view, None)
        errors += _lookahead_errors(hf_config)

        # A compacted stream holds core's frontier token and the unit's input
        # token before the unit's emitted tokens.
        smallest = 2 + REALTIME_MAX_TOKENS
        max_model_len = getattr(model_config, "max_model_len", None)
        if isinstance(max_model_len, int) and max_model_len < smallest:
            errors.append(
                f"max_model_len {max_model_len} is below {smallest}, the smallest "
                "context that holds one stream unit (the frontier token, the "
                f"input token and {REALTIME_MAX_TOKENS} emitted tokens)"
            )
        errors += _locale_errors(hf_config)
        # Encoder capture sizes and the retired bucketing key; validation
        # reads the value and never writes it (REG-VAL-007).
        errors += capture_size_errors(hf_config)
        errors += _decode_option_errors(hf_config)
        errors += _resolve_encoder_precision(hf_config)
        blank = view.get("blank_token_id")
        park = (
            blank + 1
            if isinstance(blank, int) and not isinstance(blank, bool)
            else None
        )
        errors += _generation_errors(model_config, park)
        table = getattr(hf_config, "prompt_dictionary", None)
        language_locales = getattr(hf_config, "language_locales", None)
        if (
            isinstance(table, dict)
            and all(isinstance(row, int) for row in table.values())
            and (language_locales is None or isinstance(language_locales, dict))
        ):
            for language in unmapped_languages(table, language_locales):
                logger.warning(
                    "Complete-file requests for language %r cannot be mapped to "
                    "a prompt row: its locales use several rows. Add a "
                    "language_locales entry to serve it.",
                    language,
                )
        if errors:
            raise ValueError(
                f"{ARCHITECTURE} configuration refused: " + "; ".join(errors)
            )
        _turn_off_mm_processor_cache(model_config)

    @staticmethod
    # @spec REG-VAL-003, REG-VAL-008, REG-ENG-005, REG-ENG-027
    def verify_and_update_config(vllm_config: Any) -> None:
        # One ValueError lists every failed engine check: the engine settings,
        # the hook configuration's conditions at the hook stage
        # (``engine_flags.runner_mode_refusals``), native burst on the state
        # layer and the transaction-graph conditions
        # (``transaction_graph_config_errors``), evaluated on the geometry
        # ``verify_and_update_model_config`` resolved. Settings core's own
        # persistent-state check refuses first reach this hook only when it is
        # called directly.
        check_engine_config(vllm_config, ARCHITECTURE)
