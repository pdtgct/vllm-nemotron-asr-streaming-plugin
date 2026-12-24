# SPDX-License-Identifier: Apache-2.0
"""The audio packer: 16 kHz samples to the model's input units.

One packer serves a session or a core realtime stream, and is fixed to one
geometry. Importing this module needs only numpy. ``pack_realtime`` is the
shared driver for core's ``/v1/realtime`` route; it imports the plugin's
lookahead and locale tables when it runs.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Samples per 80 ms input frame at 16 kHz.
FRAME_SAMPLES = 1280
#: Header values: version, valid_samples, geometry_id, final_tail,
#: prompt_index, reserved (always 0), admission_ms_mod.
HEADER_WIDTH = 7
#: The widest regular unit (right context 13): 1280 * 14 samples.
MAX_UNIT_SAMPLES = FRAME_SAMPLES * 14
ROW_WIDTH = HEADER_WIDTH + MAX_UNIT_SAMPLES
#: The model configuration key that selects geometry-wide rows (opt-in,
#: experimental): each row is ``HEADER_WIDTH`` plus the geometry's unit
#: samples rather than ``ROW_WIDTH``. The model pads an envelope narrower
#: than its carrier row on the device, so the samples it reads are the same;
#: the multimodal hand-off carries no zero padding. Every unit on a server
#: has the same geometry, so every row has the same width and core's
#: same-shape stacking holds.
NARROW_ROWS_KEY = "experimental_narrow_rows"


def narrow_rows(hf_config: Any) -> bool:
    """The served configuration's ``experimental_narrow_rows``: ``False``
    when absent; any value other than ``True`` or ``False`` raises."""
    value = getattr(hf_config, NARROW_ROWS_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"{NARROW_ROWS_KEY} must be true or false, got {value!r}")
    return value
#: The envelope version (SESS-PACK-001): slot 5 is reserved and 0, since
#: the model counts a stream's applied inputs itself.
ENVELOPE_VERSION = 3
#: Every header value is an integer below this, so it is exact in float32.
HEADER_LIMIT = 1 << 24


@dataclass(frozen=True)
class Unit:
    """One input unit: a one-token prompt and one audio row."""

    prompt_token_ids: list[int]
    row: np.ndarray
    final_tail: bool
    #: The audio item's multimodal identifier, unique per unit
    #: (SESS-PACK-009).
    identifier: str

    @property
    def prompt(self) -> dict[str, Any]:
        """The token prompt core's input processing parses."""
        return {
            "prompt_token_ids": list(self.prompt_token_ids),
            "multi_modal_data": {"audio": self.row},
            "multi_modal_uuids": {"audio": [self.identifier]},
        }


def wall_clock_ms() -> int:
    return int(time.time() * 1000)


class Packer:
    """Turns appended samples into units of ``1280 * (right_context + 1)``."""

    # @spec SESS-PACK-001, SESS-PACK-002, SESS-PACK-004, SESS-PACK-005
    # @spec SESS-PACK-006, SESS-PACK-007
    # @spec SESS-PACK-009, SESS-PACK-010
    def __init__(
        self,
        *,
        right_context: int,
        geometry_index: int,
        locale_row: int,
        carrier_token_id: int,
        clock_ms: Callable[[], int] = wall_clock_ms,
        narrow_rows: bool = False,
    ) -> None:
        if right_context < 0:
            raise ValueError("right_context must be non-negative")
        self._unit_samples = FRAME_SAMPLES * (right_context + 1)
        if self._unit_samples > MAX_UNIT_SAMPLES:
            raise ValueError(f"right_context {right_context} exceeds the row width")
        self._row_width = (
            HEADER_WIDTH + self._unit_samples if narrow_rows else ROW_WIDTH
        )
        self._geometry_index = int(geometry_index)
        self._locale_row = int(locale_row)
        self._carrier = int(carrier_token_id)
        self._clock_ms = clock_ms
        self._buffer = np.empty(0, dtype=np.float32)
        self._closed = False

    @property
    def buffered(self) -> int:
        """Samples appended but not yet in an emitted unit."""
        return int(self._buffer.shape[0])

    def set_locale_row(self, row: int) -> None:
        """Units packed after this call carry ``row`` as ``prompt_index``."""
        self._locale_row = int(row)

    def _stamp(self) -> int:
        return int(self._clock_ms()) % HEADER_LIMIT

    def _unit(self, samples: np.ndarray, *, final_tail: bool, stamp: int) -> Unit:
        row = np.zeros(self._row_width, dtype=np.float32)
        row[:HEADER_WIDTH] = (
            ENVELOPE_VERSION,
            samples.shape[0],
            self._geometry_index,
            1 if final_tail else 0,
            self._locale_row,
            0,
            stamp,
        )
        row[HEADER_WIDTH : HEADER_WIDTH + samples.shape[0]] = samples
        return Unit([self._carrier], row, final_tail, f"unit-{uuid.uuid4().hex}")

    def append(self, samples: np.ndarray) -> list[Unit]:
        """Add samples; return the regular units they complete, in order."""
        if self._closed:
            raise RuntimeError("the packer is closed")
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        merged = np.concatenate((self._buffer, data)) if self._buffer.size else data
        count = merged.shape[0] // self._unit_samples
        if count == 0:
            self._buffer = merged.copy()
            return []
        stamp = self._stamp()
        units = []
        for i in range(count):
            lo = i * self._unit_samples
            units.append(
                self._unit(
                    merged[lo : lo + self._unit_samples],
                    final_tail=False,
                    stamp=stamp,
                )
            )
        self._buffer = merged[count * self._unit_samples :].copy()
        return units

    @property
    def unit_samples(self) -> int:
        """Samples in a regular unit."""
        return self._unit_samples

    @property
    def row_width(self) -> int:
        """Values in every row this packer emits."""
        return self._row_width

    # @spec SESS-EP-003
    def pad(self) -> Unit | None:
        """Pad the buffered samples with zeros to one regular unit and emit
        it: a forced end of utterance (the utterance finals design, 4.2).
        Return ``None`` when nothing is buffered."""
        if self._closed:
            raise RuntimeError("the packer is closed")
        m = self._buffer.shape[0]
        if m == 0:
            return None
        samples = np.zeros(self._unit_samples, dtype=np.float32)
        samples[:m] = self._buffer
        unit = self._unit(samples, final_tail=False, stamp=self._stamp())
        self._buffer = np.empty(0, dtype=np.float32)
        return unit

    def close(self) -> Unit:
        """Return the final tail (the remaining samples, possibly none): the
        stream's last unit."""
        if self._closed:
            raise RuntimeError("the packer is closed")
        tail = self._unit(self._buffer, final_tail=True, stamp=self._stamp())
        self._buffer = np.empty(0, dtype=np.float32)
        self._closed = True
        return tail


async def _drain(queue: asyncio.Queue) -> None:
    while True:
        await queue.get()


# @spec SESS-RT-001, SESS-RT-002, SESS-RT-003, SESS-EP-001
# @spec SESS-GEOM-001, SESS-GEOM-002
async def pack_realtime(
    audio_stream: AsyncIterator[Any],
    input_stream: asyncio.Queue,
    hf_config: Any,
    *,
    locale: str | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Pack ``audio_stream`` for core's realtime route.

    Yields one prompt per unit at the server's geometry (``served_lookahead``)
    and ``locale`` (a key of the locale table; the default locale when
    ``None``), then the final tail when ``audio_stream`` ends.
    ``input_stream`` is drained, unused, for the life of the stream.
    """
    from vllm_nemotron_asr_streaming.locales import default_locale
    from vllm_nemotron_asr_streaming.lookahead import (
        geometry_index,
        served_lookahead,
    )

    table = hf_config.prompt_dictionary
    if locale is not None:
        if locale not in table:
            raise ValueError(
                f"locale {locale!r} is not in the locale table: {sorted(table)}"
            )
    else:
        locale = default_locale(table)
    if locale is None:
        raise ValueError(
            "the locale table has several locales and no 'auto'; the realtime "
            f"route cannot choose one: {sorted(table)}"
        )
    right_context = served_lookahead(hf_config)
    packer = Packer(
        right_context=right_context,
        geometry_index=geometry_index(right_context),
        locale_row=table[locale],
        carrier_token_id=hf_config.audio_chunk_token_id,
        narrow_rows=narrow_rows(hf_config),
    )
    drain = asyncio.ensure_future(_drain(input_stream))
    drain.add_done_callback(lambda t: t.cancelled() or t.exception())
    try:
        async for chunk in audio_stream:
            for unit in packer.append(chunk):
                yield unit.prompt
        yield packer.close().prompt
    finally:
        drain.cancel()
