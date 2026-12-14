# SPDX-License-Identifier: Apache-2.0
"""Per-stream options resolved at ``open`` into the stream's ``extra_args``.

Riva's ``EndpointingConfig`` fields are dispositioned by the utterance finals
design, 3.5: only ``stop_history`` acts. It sets the window of the model's
end-of-utterance detector in whole encoder frames, ``T``; the other five
fields are accepted and ignored whatever their value. The window goes to the
model through ``extra_args["endpoint_policy"]`` (REG-STATE-020), and the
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
#: The widest detector window the model's 64-bit blank mask holds.
MAX_WINDOW_FRAMES = 64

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


def window_frames(stop_history_ms: float, frame_ms: int) -> int:
    """``T``: ``stop_history`` in whole frames, halves rounded up, at least
    one frame (100 ms gives 1, 800 ms 10, 4500 ms 56 at 80 ms)."""
    return max(1, math.floor((stop_history_ms + frame_ms / 2) / frame_ms))


# @spec SESS-EP-004, SESS-EP-005
def resolve_window(
    options: Any, *, default_frames: int | None, frame_ms: int
) -> int | None:
    """The stream's detector window ``T`` in frames, or ``None`` for
    endpointing disabled. ``options`` is ``None`` or an object with the six
    ``EndpointingOptions`` attributes; only ``stop_history_ms`` is read, and
    ``None`` or 0 means the server default. Raises ``EndpointingRefused`` for
    a ``stop_history_ms`` the session does not accept."""
    value = None if options is None else getattr(options, "stop_history_ms", None)
    if value is None:
        return default_frames
    name = "stop_history_ms"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EndpointingRefused(
            name, INVALID_FIELD, f"endpointing {name} {value!r} is not a number"
        )
    if not math.isfinite(value) or value < 0:
        raise EndpointingRefused(
            name,
            INVALID_FIELD,
            f"endpointing {name} {value!r} is not a non-negative number",
        )
    if value == 0:
        return default_frames
    frames = window_frames(value, frame_ms)
    if frames > MAX_WINDOW_FRAMES:
        raise EndpointingRefused(
            name,
            UNSUPPORTED,
            f"endpointing {name} {value!r} is not supported for this model; "
            f"the window holds at most {MAX_WINDOW_FRAMES} frames "
            f"({MAX_WINDOW_FRAMES * frame_ms + frame_ms // 2 - 1} ms)",
        )
    return frames


# @spec SESS-EP-002, SESS-ENG-013
def stream_extra_args(
    *, window: int | None, word_time_offsets: bool
) -> dict[str, Any] | None:
    """The stream's sampling ``extra_args``, or ``None`` when it sets none."""
    extra: dict[str, Any] = {}
    if window is not None:
        extra[ENDPOINT_POLICY_KEY] = {"mode": "window", "window_frames": window}
    if word_time_offsets:
        extra[LABEL_CONFIDENCE_KEY] = True
    return extra or None


def parse_default_stop_history(value: Any, *, frame_ms: int) -> int | None:
    """A server startup setting: a positive number of milliseconds whose
    window fits the model (below 5160 ms at 80 ms), or ``"disabled"``.
    Returns ``T``, or ``None`` for endpointing disabled."""
    if value is None:
        value = DEFAULT_STOP_HISTORY_MS
    if isinstance(value, str) and value.strip().lower() == "disabled":
        return None
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            "the default stop_history must be a positive number of milliseconds "
            f'or "disabled", not {value!r}'
        )
    frames = window_frames(number, frame_ms)
    if frames > MAX_WINDOW_FRAMES:
        raise ValueError(
            f"the default stop_history {value!r} needs a window of {frames} "
            f"frames; the model holds at most {MAX_WINDOW_FRAMES}"
        )
    return frames
