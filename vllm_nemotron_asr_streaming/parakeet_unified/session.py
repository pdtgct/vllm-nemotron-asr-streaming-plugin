# SPDX-License-Identifier: Apache-2.0
"""The session factory of Parakeet Unified.

The shared session (lease lifecycle, engine binding, segments, vocabulary)
with this architecture's packer and time base. Each unit carries the frames
its call decodes (``n_u``), and the segmenter's origin advances by them: a
call decodes frames that lag the samples received by ``R`` frames. There is no
end-of-utterance detector, so the factory declares no endpointing and refuses
a client endpoint window and a forced end of utterance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm_nemotron_asr_streaming.locales import default_locale
from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
    SAMPLES_PER_FRAME,
    Geometry,
)
from vllm_nemotron_asr_streaming.parakeet_unified.packer import (
    ParakeetPacker,
    ParakeetUnit,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    GEOMETRY_TABLE,
)
from vllm_nemotron_asr_streaming.session.errors import SessionRefused
from vllm_nemotron_asr_streaming.session.factory import (
    FILE_FEED_UNITS,
    FLUSHED,
    OPEN,
    PUNCT_RUN_KEEP,
    VALUE_COLUMNS,
    SessionLease,
    StreamingSessionFactory,
    _check_samples,
)
from vllm_nemotron_asr_streaming.session.options import (
    UNSUPPORTED,
    EndpointingRefused,
    stream_extra_args,
)
from vllm_nemotron_asr_streaming.session.segments import (
    FileTranscript,
    SegmentReport,
    UnitFrames,
    join_finals,
)
from vllm_nemotron_asr_streaming.session.vocabulary import Vocabulary

#: The encoder frame: 10 ms hop times subsampling 8.
FRAME_MS = 80

NO_FORCED_EOU = "a forced end of utterance is not supported for this model"


@dataclass(frozen=True)
class _Frames:
    frame_ms: int = FRAME_MS
    frame_samples: int = SAMPLES_PER_FRAME


def _unit_frames(unit: ParakeetUnit) -> UnitFrames:
    return UnitFrames(
        n_u=unit.n_u,
        real_samples=unit.real_samples,
        final_tail=unit.final_tail,
        decoded_origin=True,
    )


class ParakeetSessionLease(SessionLease):
    """A lease over :class:`ParakeetPacker`: each unit's frames are its own."""

    async def feed(
        self,
        samples: np.ndarray,
        *,
        on_accepted: Any,
        force_segment: bool = False,
    ) -> list[SegmentReport]:
        if force_segment:
            # Refused before the input is accepted or packed.
            raise SessionRefused("endpointing", NO_FORCED_EOU)
        with self._call("feed"):
            _check_samples(samples)
            on_accepted(len(samples))
            with self._io():
                units = [(u, _unit_frames(u)) for u in self._packer.append(samples)]
                await self._send(units)
                return self._take_reports()

    async def flush(self) -> SegmentReport:
        with self._call("flush"), self._io():
            return await self._close_with(self._packer.close())

    async def _close_with(self, tail: ParakeetUnit) -> SegmentReport:
        """Send the stream's final unit and the close, then wait for the end."""
        import asyncio

        await self._send([(tail, _unit_frames(tail))], close=True)
        self._take_reports()
        task = self.task
        assert task is not None
        await asyncio.wait({task})
        if (
            self.state == OPEN
            and self._end_error is None
            and self._finished
            and self._finished_after_close
            and self._finish_reason == "stop"
        ):
            self.state = FLUSHED
            return self._segmenter.terminal()
        self._end_taken = True
        self._fail(
            "abnormal_end" if self._end_error is None else self._unit_end_reason()
        )
        raise self._failure()

    async def transcribe(self, samples: np.ndarray) -> list[SegmentReport]:
        """A whole file, framed as NeMo's script frames it: its non-final
        units a bounded number at a time, then exactly one final unit and the
        close. Returns the closed reports with text, the terminal one last."""
        with self._call("feed"):
            _check_samples(samples)
            units = self._packer.iter_file(samples)
        finals: list[SegmentReport] = []
        # Units are built as they are sent, at most FILE_FEED_UNITS held; a
        # unit that cannot be built fails the lease and cancels its task.
        final = None
        while final is None:
            with self._call("feed"), self._io():
                batch: list[ParakeetUnit] = []
                try:
                    for unit in units:
                        if unit.final_tail:
                            final = unit
                            break
                        batch.append(unit)
                        if len(batch) == FILE_FEED_UNITS:
                            break
                except Exception as error:
                    # Units already sent are outstanding in the engine: fail
                    # the lease and cancel its task, as a rejected feed does.
                    self._fail_and_cancel("rejected_input")
                    raise self._failure() from error
                if batch:
                    await self._send([(u, _unit_frames(u)) for u in batch])
                    finals.extend(
                        r
                        for r in self._take_reports()
                        if r.reason is not None and r.text
                    )
        with self._call("flush"), self._io():
            terminal = await self._close_with(final)
        if terminal.text:
            finals.append(terminal)
        return finals


class ParakeetSessionFactory(StreamingSessionFactory):
    """Sessions at the server's geometry, without endpointing."""

    supports_endpointing = False
    supports_word_time_offsets = True
    supports_punctuation_cleanup = True
    supports_transcribe_file = True

    def __init__(
        self,
        engine_client: Any,
        hf_config: Any,
        *,
        vocabulary: Vocabulary,
        value_columns: tuple[str, ...] = VALUE_COLUMNS,
        punct_run_keep: str = PUNCT_RUN_KEEP,
        **_: Any,
    ) -> None:
        self._engine = engine_client
        self._vocabulary = vocabulary
        self.supports_strip_punctuation = vocabulary.space_id is not None
        missing = [name for name in VALUE_COLUMNS if name not in value_columns]
        if missing:
            raise TypeError(
                "the served model declares no token_values column "
                f"{', '.join(map(repr, missing))}; it declares {value_columns!r}"
            )
        self._confidence_column = value_columns.index("confidence")
        self._frame_column = value_columns.index("frame")
        self._eou_token_id = int(hf_config.eou_token_id)
        self._punct_run_keep = punct_run_keep
        self._locale_table = dict(hf_config.prompt_dictionary)
        self._carrier_token_id = int(hf_config.audio_chunk_token_id)
        default = [int(v) for v in hf_config.default_geometry]
        if tuple(default) not in GEOMETRY_TABLE:
            raise TypeError(f"the served default geometry {default} is not admitted")
        self._geometry = Geometry(*default)
        self._geometry_index = GEOMETRY_TABLE.index(tuple(default))
        self._frames = _Frames()
        if vocabulary.blank != int(hf_config.blank_token_id):
            raise TypeError(
                f"the session vocabulary has {vocabulary.blank} labels; the "
                f"served blank_token_id is {hf_config.blank_token_id}"
            )
        #: No endpoint window: this architecture has no detector.
        self.default_window_frames = None
        self.locales = frozenset(self._locale_table)
        self.default_locale = default_locale(self._locale_table)
        self.sessions = {}
        self.closed = False
        self._admission_closed = False
        self._cleanup_tasks = set()
        self._faults = []

    def _make_lease(
        self,
        *,
        locale: str,
        endpointing: Any,
        word_time_offsets: bool,
        punctuation_cleanup: bool,
        strip_punctuation: bool,
        leading_space: bool,
    ) -> SessionLease:
        import uuid

        window = getattr(endpointing, "stop_history_ms", None)
        if window not in (None, 0):
            raise EndpointingRefused(
                "stop_history_ms",
                UNSUPPORTED,
                "endpointing stop_history_ms is not supported for this model",
            )
        words = bool(word_time_offsets)
        return ParakeetSessionLease(
            self,
            str(uuid.uuid4()),
            ParakeetPacker(
                geometry=self._geometry,
                geometry_index=self._geometry_index,
                carrier_token_id=self._carrier_token_id,
                locale_row=self._locale_table[locale],
            ),
            locale,
            self._segmenter(
                word_time_offsets=words,
                punctuation_cleanup=punctuation_cleanup,
                strip_punctuation=strip_punctuation,
                leading_space=leading_space,
            ),
            None,
            stream_extra_args(window=None, word_time_offsets=words),
        )

    async def transcribe_file(
        self,
        samples: np.ndarray,
        *,
        locale: str,
        endpointing: Any = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
    ) -> FileTranscript:
        _check_samples(samples)
        lease = await self.open(
            locale=locale,
            endpointing=endpointing,
            word_time_offsets=word_time_offsets,
            punctuation_cleanup=punctuation_cleanup,
            strip_punctuation=strip_punctuation,
        )
        try:
            finals = await lease.transcribe(samples)
        except BaseException:
            lease._request_cancel()
            self._start_cleanup(lease)
            raise
        await lease.release()
        words = (
            tuple(w for r in finals for w in (r.words or ()))
            if word_time_offsets
            else None
        )
        return FileTranscript(
            finals=tuple(finals),
            text=join_finals(finals),
            words=words,
            processed_samples=len(samples),
        )
