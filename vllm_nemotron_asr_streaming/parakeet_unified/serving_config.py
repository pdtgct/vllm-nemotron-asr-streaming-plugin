# SPDX-License-Identifier: Apache-2.0
"""The serving configuration of Parakeet Unified (``config.json``).

Two configurations are kept apart. The numerical one is step 1's frozen
:class:`ParakeetUnifiedConfig`, rebuilt from the archive's ``model_config.yaml``
that ``config.json`` stores verbatim under ``nemo_model_config``, so the same
refusals run when a server starts. The serving one, here, carries what the
engine and the shared serving code read: the control tokens, the carrier
width, the geometry table and the served default.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
    SAMPLES_PER_FRAME,
    Geometry,
)
from vllm_nemotron_asr_streaming.parakeet_unified.config import (
    ParakeetUnifiedConfig,
)

MODEL_TYPE = "parakeet_unified"
ARCHITECTURE = "ParakeetUnifiedForRNNT"

#: The checkpoint's one trained left context, in encoder frames.
LEFT_CONTEXT = 70
#: The admitted chunk and right contexts, in table order (``C`` outer). Index
#: ``i`` of :data:`GEOMETRY_TABLE` is the envelope header's geometry index.
TABLE_CHUNKS: tuple[int, ...] = (1, 2, 7, 13)
TABLE_RIGHTS: tuple[int, ...] = (1, 2, 3, 4, 7, 13)
GEOMETRY_TABLE: tuple[tuple[int, int, int], ...] = tuple(
    (LEFT_CONTEXT, c, r) for c in TABLE_CHUNKS for r in TABLE_RIGHTS
)
DEFAULT_GEOMETRY: tuple[int, int, int] = (LEFT_CONTEXT, 7, 7)

#: Stream envelope header values ahead of the samples (``plan.py``).
ENVELOPE_HEADER_VALUES = 7
#: The carrier row: the header and the largest first call, ``(C + R)`` frames
#: of the largest admitted geometry.
CARRIER_WIDTH = ENVELOPE_HEADER_VALUES + max(c + r for _, c, r in GEOMETRY_TABLE) * (
    SAMPLES_PER_FRAME
)

#: Output slots of one call at any table geometry: ``10 x (C + R + 1)`` labels
#: of the largest geometry and one control token.
OUTPUT_BOUND = 10 * max(c + r + 1 for _, c, r in GEOMETRY_TABLE) + 1

#: The control tokens, from the blank, in the tokenizer mode's order.
_CONTROL_OFFSETS = {
    "park": 1,
    "audio_chunk": 2,
    "eou": 3,
    "file_carrier": 4,
    "continuation": 5,
}
NUM_CONTROLS = 6


class ParakeetUnifiedServingConfig(PretrainedConfig):
    """``hidden_size`` is the carrier row width, not the encoder width
    (``d_model`` in the numerical configuration). ``vocab_size``, the engine
    logit width, covers the labels, the blank (``num_asr_labels``) and the five
    control tokens after it."""

    model_type = MODEL_TYPE

    def __init__(
        self,
        *,
        nemo_model_config: dict[str, Any] | None = None,
        num_asr_labels: int = 1024,
        geometries: list[list[int]] | None = None,
        default_geometry: list[int] | None = None,
        precision: str = "float32",
        prompt_dictionary: dict[str, int] | None = None,
        source_sha256: str | None = None,
        hidden_size: int = CARRIER_WIDTH,
        n_layers: int = 24,
        **kwargs: Any,
    ) -> None:
        blank = int(num_asr_labels)
        self.nemo_model_config = nemo_model_config
        self.num_asr_labels = blank
        self.blank_token_id = blank
        self.vocab_size = blank + NUM_CONTROLS
        self.audio_chunk_token_id = blank + _CONTROL_OFFSETS["audio_chunk"]
        self.eou_token_id = blank + _CONTROL_OFFSETS["eou"]
        self.file_carrier_token_id = blank + _CONTROL_OFFSETS["file_carrier"]
        self.continuation_token_id = blank + _CONTROL_OFFSETS["continuation"]
        self.geometries = [list(g) for g in (geometries or GEOMETRY_TABLE)]
        self.default_geometry = list(default_geometry or DEFAULT_GEOMETRY)
        self.precision = precision
        self.prompt_dictionary = dict(prompt_dictionary or {"en-US": 0})
        self.num_prompts = 1
        self.source_sha256 = source_sha256
        self.hidden_size = int(hidden_size)
        self.n_layers = int(n_layers)
        for key in ("eos_token_id", "vocab_size", "blank_token_id"):
            kwargs.pop(key, None)
        kwargs.setdefault("architectures", [ARCHITECTURE])
        super().__init__(eos_token_id=blank + _CONTROL_OFFSETS["park"], **kwargs)

    def numerics(self) -> ParakeetUnifiedConfig:
        """Step 1's numerical configuration, with its refusals."""
        if self.nemo_model_config is None:
            raise ValueError("nemo_model_config is not set")
        return ParakeetUnifiedConfig.from_model_config(self.nemo_model_config)

    def geometry(self, index: int) -> Geometry:
        return Geometry(*self.geometries[index])

    def default_geometry_index(self) -> int:
        return self.geometries.index(list(self.default_geometry))


#: The keys of the graphed configuration, which ``--enforce-eager`` refuses.
_GRAPH_KEYS = ("parakeet_execution_arm", "captured_geometries", "encoder_capture_sizes")
_ABSENT = object()


def graph_errors(config: Any, *, enforce_eager: bool) -> list[str]:
    """The refusals of the graphed configuration's keys: the execution arm,
    the captured geometries (distinct admitted table indices) and the
    encoder capture sizes. Under ``--enforce-eager`` each is refused, since it
    would have no effect."""
    from vllm_nemotron_asr_streaming.capture_sizes import capture_size_errors

    present = [k for k in _GRAPH_KEYS if getattr(config, k, _ABSENT) is not _ABSENT]
    if enforce_eager:
        return [
            f"{key} has no effect under --enforce-eager: remove it, or remove "
            "--enforce-eager"
            for key in present
        ]
    errors: list[str] = []
    arm = getattr(config, "parakeet_execution_arm", _ABSENT)
    if arm is not _ABSENT and arm not in ("compiled-graphed", "eager-graphed"):
        errors.append(
            f"parakeet_execution_arm {arm!r} is not 'compiled-graphed' or "
            "'eager-graphed'"
        )
    captured = getattr(config, "captured_geometries", _ABSENT)
    if captured is not _ABSENT:
        valid = (
            isinstance(captured, (list, tuple))
            and len(captured) > 0
            and all(
                isinstance(i, int)
                and not isinstance(i, bool)
                and 0 <= i < len(GEOMETRY_TABLE)
                for i in captured
            )
            and len(set(captured)) == len(captured)
        )
        if not valid:
            errors.append(
                f"captured_geometries {captured!r} is not a non-empty list of "
                f"distinct geometry table indices in [0, {len(GEOMETRY_TABLE)})"
            )
    errors += capture_size_errors(config)
    return errors


def serving_errors(
    config: ParakeetUnifiedServingConfig, *, enforce_eager: bool = False
) -> list[str]:
    """Why ``config`` (after ``--hf-overrides``) cannot be served, or ``[]``."""
    errors: list[str] = graph_errors(config, enforce_eager=enforce_eager)
    if [tuple(g) for g in config.geometries] != list(GEOMETRY_TABLE):
        errors.append("geometries is not the admitted geometry table")
    if tuple(config.default_geometry) not in GEOMETRY_TABLE:
        errors.append(f"default_geometry {config.default_geometry} is not admitted")
    if config.precision != "float32":
        errors.append(f"precision {config.precision!r} is not supported")
    if config.hidden_size != CARRIER_WIDTH:
        errors.append(f"hidden_size {config.hidden_size} is not {CARRIER_WIDTH}")
    if dict(config.prompt_dictionary) != {"en-US": 0}:
        errors.append("prompt_dictionary is not {'en-US': 0}")
    if getattr(config, "num_prompts", None) != 1:
        errors.append(f"num_prompts {getattr(config, 'num_prompts', None)} is not 1")
    # The derived token IDs must follow the blank, whatever an override set.
    blank = int(config.num_asr_labels)
    derived = {
        "blank_token_id": blank,
        "vocab_size": blank + NUM_CONTROLS,
        "eos_token_id": blank + _CONTROL_OFFSETS["park"],
        "audio_chunk_token_id": blank + _CONTROL_OFFSETS["audio_chunk"],
        "eou_token_id": blank + _CONTROL_OFFSETS["eou"],
        "file_carrier_token_id": blank + _CONTROL_OFFSETS["file_carrier"],
        "continuation_token_id": blank + _CONTROL_OFFSETS["continuation"],
    }
    for name, value in derived.items():
        got = getattr(config, name, None)
        if got != value:
            errors.append(f"{name} {got} is not {value} (num_asr_labels {blank})")
    try:
        numerics = config.numerics()
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"nemo_model_config is not supported: {error}")
        return errors
    if numerics.vocab_size != config.num_asr_labels:
        errors.append(
            f"num_asr_labels {config.num_asr_labels} is not the model's "
            f"{numerics.vocab_size} labels"
        )
    if numerics.n_layers != config.n_layers:
        errors.append(f"n_layers {config.n_layers} is not {numerics.n_layers}")
    # OUTPUT_BOUND and the carrier assume 10 labels a frame and 1,280
    # samples (80 ms at 16 kHz) a frame.
    if numerics.max_symbols != 10:
        errors.append(f"max_symbols {numerics.max_symbols} is not 10")
    if numerics.sample_rate != 16000:
        errors.append(f"sample_rate {numerics.sample_rate} is not 16000")
    # plan_call's length arithmetic assumes the checkpoint's centred STFT.
    if numerics.n_fft != 512:
        errors.append(f"n_fft {numerics.n_fft} is not 512")
    if numerics.hop_length * numerics.subsampling_factor != SAMPLES_PER_FRAME:
        errors.append(
            f"hop_length {numerics.hop_length} x subsampling_factor "
            f"{numerics.subsampling_factor} is not {SAMPLES_PER_FRAME} samples"
        )
    for left, chunk, right in GEOMETRY_TABLE:
        if (
            left not in numerics.trained_left
            or chunk not in numerics.trained_chunk
            or right not in numerics.trained_right
        ):
            errors.append(f"geometry {(left, chunk, right)} is not trained")
    return errors
