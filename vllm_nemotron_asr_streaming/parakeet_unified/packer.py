# SPDX-License-Identifier: Apache-2.0
"""The session packer of Parakeet Unified: client audio to call units.

The same envelope as the cache-aware packer (version 3: valid samples,
geometry index, final flag, prompt index, reserved 0, admission stamp), with
this architecture's framing: a live stream sends ``C + R`` frames first, then
``C`` each, and on close one final unit with what it holds, which may be
empty; a file is framed as NeMo's script frames it, the call that reaches the
end of the file final. Each unit records ``n_u``, the frames its call decodes,
so the segmenter's origin advances by decoded frames, not by samples received.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
    Geometry,
    plan_call,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    CARRIER_WIDTH,
    ENVELOPE_HEADER_VALUES,
)
from vllm_nemotron_asr_streaming.session.packer import (
    ENVELOPE_VERSION,
    HEADER_LIMIT,
    _drain,
    wall_clock_ms,
)


@dataclass(frozen=True)
class ParakeetUnit:
    """One call unit: a one-token prompt, its audio row and its decoded frames."""

    prompt_token_ids: list[int]
    row: np.ndarray
    final_tail: bool
    identifier: str
    #: Real samples this unit carries.
    real_samples: int
    #: Encoder frames this unit's call decodes.
    n_u: int

    @property
    def prompt(self) -> dict[str, Any]:
        return {
            "prompt_token_ids": list(self.prompt_token_ids),
            "multi_modal_data": {"audio": self.row},
            "multi_modal_uuids": {"audio": [self.identifier]},
        }


class ParakeetPacker:
    """Packs one stream at one geometry."""

    def __init__(
        self,
        *,
        geometry: Geometry,
        geometry_index: int,
        carrier_token_id: int,
        locale_row: int = 0,
        clock_ms: Callable[[], int] = wall_clock_ms,
    ) -> None:
        if geometry.chunk <= 0 or geometry.right <= 0:
            raise ValueError(f"geometry {geometry} is not admitted")
        self._geometry = geometry
        self._index = int(geometry_index)
        self._carrier = int(carrier_token_id)
        self._locale_row = int(locale_row)
        self._clock_ms = clock_ms
        self._held = np.zeros(0, dtype=np.float32)
        self._ring = 0
        self._left = 0
        self._started = False
        self._closed = False

    @property
    def buffered(self) -> int:
        return int(self._held.shape[0])

    def set_locale_row(self, row: int) -> None:
        if int(row) != 0:
            raise ValueError("this architecture has one prompt row, 0")
        self._locale_row = 0

    def unit_samples(self) -> int:
        g = self._geometry
        return g.chunk_samples if self._started else g.first_call_samples

    def _unit(self, samples: np.ndarray, *, final: bool) -> ParakeetUnit:
        if ENVELOPE_HEADER_VALUES + samples.shape[0] > CARRIER_WIDTH:
            raise ValueError(f"{samples.shape[0]} samples exceed the carrier")
        self._ring, self._left, n_u = plan_call(
            self._geometry, self._ring, self._left, int(samples.shape[0]), final
        )
        row = np.zeros(CARRIER_WIDTH, dtype=np.float32)
        row[:ENVELOPE_HEADER_VALUES] = (
            ENVELOPE_VERSION,
            samples.shape[0],
            self._index,
            1 if final else 0,
            self._locale_row,
            0,
            int(self._clock_ms()) % HEADER_LIMIT,
        )
        row[ENVELOPE_HEADER_VALUES : ENVELOPE_HEADER_VALUES + samples.shape[0]] = (
            samples
        )
        self._started = True
        return ParakeetUnit(
            [self._carrier],
            row,
            final,
            f"unit-{uuid.uuid4().hex}",
            int(samples.shape[0]),
            n_u,
        )

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("the stream has finished")

    def append(self, samples: np.ndarray) -> list[ParakeetUnit]:
        """Units a live stream can send now; the rest is held."""
        self._check_open()
        self._held = np.concatenate(
            (self._held, np.asarray(samples, dtype=np.float32).reshape(-1))
        )
        units = []
        while self._held.shape[0] >= self.unit_samples():
            need = self.unit_samples()
            units.append(self._unit(self._held[:need], final=False))
            self._held = self._held[need:]
        return units

    def pad(self) -> None:
        raise ValueError("this architecture has no end of utterance to force")

    def close(self) -> ParakeetUnit:
        """The live stream's final unit: whatever is held, possibly nothing."""
        self._check_open()
        self._closed = True
        held, self._held = self._held, np.zeros(0, dtype=np.float32)
        return self._unit(held, final=True)

    def pack_file(self, samples: np.ndarray) -> list[ParakeetUnit]:
        """A whole file's units, as NeMo's script frames it (see
        :meth:`iter_file`)."""
        return list(self.iter_file(samples))

    def iter_file(self, samples: np.ndarray) -> Iterator[ParakeetUnit]:
        """A whole file's units, one at a time, as NeMo's script frames it:
        the call that reaches the end of the file is final, so a file that
        ends on a call boundary sends no further unit. Each unit's carrier
        row is built only when it is taken, so a long file never holds more
        rows than its consumer keeps."""
        self._check_open()
        if self._started or self.buffered:
            raise ValueError("pack_file needs a fresh packer")
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._closed = True
        return self._file_units(audio)

    def _file_units(self, audio: np.ndarray) -> Iterator[ParakeetUnit]:
        start = 0
        while True:
            end = min(start + self.unit_samples(), audio.shape[0])
            final = end >= audio.shape[0]
            yield self._unit(audio[start:end], final=final)
            if final:
                return
            start = end


async def pack_realtime(
    audio_stream: AsyncIterator[Any],
    input_stream: Any,
    hf_config: Any,
) -> AsyncIterator[dict[str, Any]]:
    """Core's ``/v1/realtime`` route for this architecture: units at the
    server's default geometry, then the final unit when the audio ends."""
    import asyncio

    index = hf_config.geometries.index(list(hf_config.default_geometry))
    packer = ParakeetPacker(
        geometry=Geometry(*hf_config.default_geometry),
        geometry_index=index,
        carrier_token_id=hf_config.audio_chunk_token_id,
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
