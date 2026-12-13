# SPDX-License-Identifier: Apache-2.0
"""Per-stream options resolved at ``open`` into the stream's ``extra_args``.

Riva's ``EndpointingConfig`` fields are dispositioned by the utterance finals
design, 3.5: only ``stop_history`` selects anything; the other fields are
accepted only at their documented build defaults. The resolved policy goes to
the model through ``extra_args["endpoint_policy"]`` (REG-STATE-020), and the
per-label confidence opt-in through ``extra_args["label_confidence"]``.

Importing this module needs only the standard library.
"""

from __future__ import annotations

import math
from typing import Any

from .errors import SessionRefused

ENDPOINT_POLICY_KEY = "endpoint_policy"
LABEL_CONFIDENCE_KEY = "label_confidence"

#: The server's ``stop_history`` when a stream sets none.
DEFAULT_STOP_HISTORY_MS = 800
#: Residue frames of NeMo's cache-aware greedy-blank rule, as the model's
#: endpoint policy names them.
RESIDUE_FRAMES = 2

#: Fields accepted only at the documented build default, with that default.
BUILD_DEFAULTS: dict[str, float] = {
    "stop_threshold": 0.98,
    "start_history_ms": 300,
    "start_threshold": 0.2,
}
#: Fields refused when non-zero, until two-pass end of utterance lands.
TWO_PASS_FIELDS = ("early_stop_history_ms", "early_stop_threshold")
ENDPOINTING_FIELDS = (
    "start_history_ms",
    "start_threshold",
    "stop_history_ms",
    "stop_threshold",
    "early_stop_history_ms",
    "early_stop_threshold",
)

#: The Riva ``EndpointingConfig`` field each option restates.
RIVA_FIELDS = {
    "start_history_ms": "start_history",
    "start_threshold": "start_threshold",
    "stop_history_ms": "stop_history",
    "stop_threshold": "stop_threshold",
    "early_stop_history_ms": "stop_history_eou",
    "early_stop_threshold": "stop_threshold_eou",
}

INVALID_FIELD = "invalid_config_field"
UNSUPPORTED = "unsupported_capability"


class EndpointingRefused(SessionRefused):
    """An endpointing value the session does not accept. ``field`` is the
    Riva ``EndpointingConfig`` field name, ``option`` the
    ``EndpointingOptions`` attribute, and ``code`` is
    ``invalid_config_field`` or ``unsupported_capability``."""

    def __init__(self, option: str, code: str, message: str) -> None:
        self.option = option
        self.field = RIVA_FIELDS[option]
        self.code = code
        super().__init__("endpointing", message)


def _value(options: Any, name: str) -> Any:
    value = getattr(options, name, None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EndpointingRefused(
            name, INVALID_FIELD, f"endpointing {name} {value!r} is not a number"
        )
    if not math.isfinite(value):
        raise EndpointingRefused(
            name, INVALID_FIELD, f"endpointing {name} {value!r} is not finite"
        )
    return None if value == 0 else value


# @spec SESS-EP-004, SESS-EP-005
def resolve_stop_history(
    options: Any, *, default_ms: int | None, frame_ms: int
) -> int | None:
    """The stream's ``stop_history`` in milliseconds, or ``None`` for
    endpointing disabled. ``options`` is ``None`` or an object with the six
    ``EndpointingOptions`` attributes; ``None`` and 0 mean the server
    default. Raises ``EndpointingRefused`` for a value the session does not
    accept, naming the field."""
    if options is None:
        return default_ms
    for name in TWO_PASS_FIELDS:
        if _value(options, name) is not None:
            raise EndpointingRefused(
                name,
                UNSUPPORTED,
                f"endpointing {name} is not supported for this model",
            )
    for name, default in BUILD_DEFAULTS.items():
        value = _value(options, name)
        # Riva carries these fields as float32: 0.98 arrives as
        # 0.9800000190734863, so compare at float32 precision.
        if value is not None and not math.isclose(value, default, rel_tol=1e-6):
            raise EndpointingRefused(
                name,
                UNSUPPORTED,
                f"endpointing {name} {value!r} is not supported for this model; "
                f"only the build default {default} is",
            )
    stop = _value(options, "stop_history_ms")
    if stop is None:
        return default_ms
    if stop < 0 or stop != int(stop) or int(stop) % frame_ms != 0:
        raise EndpointingRefused(
            "stop_history_ms",
            INVALID_FIELD,
            f"endpointing stop_history_ms {stop!r} is not a positive multiple "
            f"of {frame_ms} ms",
        )
    return int(stop)


# @spec SESS-EP-002, SESS-ENG-013
def stream_extra_args(
    *, stop_history_ms: int | None, frame_ms: int, word_time_offsets: bool
) -> dict[str, Any] | None:
    """The stream's sampling ``extra_args``, or ``None`` when it sets none."""
    extra: dict[str, Any] = {}
    if stop_history_ms is not None:
        extra[ENDPOINT_POLICY_KEY] = {
            "mode": "greedy_blank",
            "threshold_frames": stop_history_ms // frame_ms,
            "residue_frames": RESIDUE_FRAMES,
        }
    if word_time_offsets:
        extra[LABEL_CONFIDENCE_KEY] = True
    return extra or None


def parse_default_stop_history(value: Any) -> int | None:
    """A server startup setting: a positive number of milliseconds, rounded
    up to whole frames by the caller, or ``"disabled"``."""
    if value is None:
        return DEFAULT_STOP_HISTORY_MS
    if isinstance(value, str) and value.strip().lower() == "disabled":
        return None
    number = int(value)
    if number <= 0:
        raise ValueError(f"the default stop_history must be positive, not {value!r}")
    return number
