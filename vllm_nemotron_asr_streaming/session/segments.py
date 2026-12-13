# SPDX-License-Identifier: Apache-2.0
"""Segments, transcript cleanup and words from a stream's labels.

The session builds every report from the labels the engine returns, each with
the encoder frame of the step that emitted it and, when words are requested,
its confidence (the core field ``token_values``). This module is the
utterance finals design's sections 3.3 (report rules, limits), 4.2 (labels of
a padded unit), 4.3 (cleanup order) and 4.4 (word grouping and times), with
no engine or asyncio dependency: the lease feeds it one completion report at
a time and returns the reports it builds.

Importing this module needs only the standard library and NumPy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .vocabulary import CONTENT, PUNCT, SPACE, SPECIAL, Vocabulary

#: Retained text limit per segment, in UTF-8 bytes (SESS-TXT-004).
SEGMENT_TEXT_LIMIT_BYTES = 1 << 20
#: Stored labels per segment, text and special-token labels together.
SEGMENT_LABEL_LIMIT = 1 << 20
#: The smallest positive normal float32, the lower clamp of a word confidence
#: (the utterance finals design, 4.4): a reported word confidence is never 0.0.
MIN_CONFIDENCE = 1.17549435e-38

#: Which label of an adjacent punctuation run cleanup keeps (4.3). Pending
#: the black-box NIM run (T6), the default keeps the first.
PunctRunKeep = Literal["first", "last"]
PUNCT_RUN_KEEP: PunctRunKeep = "first"

Reason = Literal["model", "forced", "terminal"]


@dataclass(frozen=True)
class EndpointingOptions:
    """Riva ``EndpointingConfig`` in milliseconds and fractions; ``None`` or 0
    means the server default. A frontend may pass any object with these
    attributes."""

    start_history_ms: int | None = None
    start_threshold: float | None = None
    stop_history_ms: int | None = None
    stop_threshold: float | None = None
    early_stop_history_ms: int | None = None
    early_stop_threshold: float | None = None


@dataclass(frozen=True)
class WordTiming:
    word: str
    #: First label's stream frame × frame duration.
    start_ms: int
    #: Last label's stream frame × frame duration; ``>= start_ms``.
    end_ms: int
    #: Mean of the labels' confidences, clamped to ``[MIN_CONFIDENCE, 1.0]``.
    confidence: float


@dataclass(frozen=True)
class SegmentReport:
    #: 0-based index of the segment in the stream.
    generation: int
    #: The tokenizer's decoding of the segment's kept text labels.
    text: str
    #: ``None``: the segment is open.
    reason: Reason | None
    #: Real 16 kHz samples in all completed units; padding excluded.
    processed_samples: int
    #: The first text label does not begin with ``▁``.
    joins_previous: bool = False
    #: Closed reports only, when the stream requested words.
    words: tuple[WordTiming, ...] | None = None


@dataclass(frozen=True)
class FileTranscript:
    """The result of ``StreamingSessionFactory.transcribe_file``
    (SESS-FILE-003)."""

    #: The stream's closed segments with text, in order.
    finals: tuple[SegmentReport, ...]
    #: The finals' texts joined in order (``join_finals``).
    text: str
    #: The finals' words in order, in stream time; ``None`` unless the call
    #: requested words.
    words: tuple[WordTiming, ...] | None
    #: Real 16 kHz samples transcribed: the file's length.
    processed_samples: int


# @spec SESS-FILE-003
def join_finals(finals: Sequence[SegmentReport]) -> str:
    """The finals' texts in order, with one space before each final after
    the first unless it continues the previous final's word
    (``joins_previous``) or whitespace already separates the two texts."""
    parts: list[str] = []
    for report in finals:
        if (
            parts
            and not report.joins_previous
            and not parts[-1][-1:].isspace()
            and not report.text[:1].isspace()
        ):
            parts.append(" ")
        parts.append(report.text)
    return "".join(parts)


class ReportRejected(Exception):
    """A completion report breaks the label contract, or a segment exceeds a
    limit; ``reason`` is the lease's failure reason."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class UnitFrames:
    """What the session knows of the unit a completion report answers."""

    #: Encoder frames the unit commits: a text label's frame is in
    #: ``[0, n_u)``.
    n_u: int
    #: Real samples the unit carries.
    real_samples: int
    #: ``b`` for a padded unit (labels with ``frame >= b`` are dropped);
    #: ``None`` for an unpadded unit.
    padded_b: int | None = None
    final_tail: bool = False


class _Segment:
    """The open segment's stored labels, in arrival order.

    ``ids``, ``frames`` (stream frames) and ``confs`` are parallel; text and
    special-token labels are both stored, special-token labels only for the
    frame move of 4.4.
    """

    __slots__ = (
        "ids",
        "frames",
        "confs",
        "text_positions",
        "raw",
        "text_bytes",
        "has_content",
        "prev_kind",
        "last_space_stored",
    )

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.frames: list[int] = []
        self.confs: list[float] = []
        #: Positions of stored text labels.
        self.text_positions: list[int] = []
        #: Concatenated ``follow`` texts of the stored text labels.
        self.raw = ""
        self.text_bytes = 0
        #: A content label has arrived: C-LEAD has nothing more to remove.
        self.has_content = False
        #: Kind of the last text label that arrived (kept or not), or None.
        self.prev_kind: int | None = None
        #: The last arriving text label was a ``▁`` label that is stored.
        self.last_space_stored = False


class Segmenter:
    """Turns a stream's completion reports into segment reports.

    ``eou_id`` is the model's end-of-utterance token; ``frame_ms`` is ``d``.
    ``words`` and ``cleanup`` are the stream's options, fixed at open.
    """

    def __init__(
        self,
        vocabulary: Vocabulary,
        *,
        eou_id: int,
        frame_ms: int,
        words: bool = False,
        cleanup: bool = False,
        run_keep: PunctRunKeep = PUNCT_RUN_KEEP,
        confidence_column: int = 0,
        frame_column: int = 1,
        text_limit: int = SEGMENT_TEXT_LIMIT_BYTES,
        label_limit: int = SEGMENT_LABEL_LIMIT,
    ) -> None:
        if run_keep not in ("first", "last"):
            raise ValueError(f"run_keep must be 'first' or 'last', not {run_keep!r}")
        self._vocab = vocabulary
        self._eou = int(eou_id)
        self.frame_ms = int(frame_ms)
        self.words = bool(words)
        self.cleanup = bool(cleanup)
        self._run_keep = run_keep
        self._conf_col = confidence_column
        self._frame_col = frame_column
        self._text_limit = text_limit
        self._label_limit = label_limit
        self.generation = 0
        self.processed_samples = 0
        #: The origin: stream frame of frame 0 of the next unit.
        self.origin = 0
        self._segment = _Segment()
        #: The open segment's text in its last open report.
        self._reported = ""
        #: Stream frame, after the frame move, of the stream's last text
        #: label that is not ``▁`` in a closed segment.
        self._last_frame: int | None = None

    # ------------------------------------------------------------- reports

    # @spec SESS-SEG-004, SESS-SEG-005, SESS-SEG-006, SESS-SEG-013
    def take(
        self, token_ids: Sequence[int], token_values: Any, unit: UnitFrames
    ) -> list[SegmentReport]:
        """Apply one completion report; return the report it causes, if any.

        A report whose last label-or-EOU token is the EOU token closes the
        open segment, unless the segment is empty (the boundary is then
        dropped) or the unit is padded or the final tail (the token is
        ignored). Control tokens after it do not count; a label
        after it breaks the report contract.
        """
        ids = [int(t) for t in token_ids]
        rows = self._rows(ids, token_values)
        vocab = self._vocab
        boundary = False
        for position, token in enumerate(ids):
            kind = vocab.kind(token)
            if kind is None:
                if token == self._eou:
                    boundary = True
                continue
            if boundary:
                raise ReportRejected(
                    "abnormal_end",
                    f"label {token} follows the end-of-utterance token",
                )
            confidence, frame = rows[position]
            if kind != SPECIAL:
                if not (
                    math.isfinite(frame)
                    and frame == math.floor(frame)
                    and 0 <= frame < unit.n_u
                ):
                    raise ReportRejected(
                        "abnormal_end",
                        f"label {token} has frame {frame!r}, not an integer in "
                        f"[0, {unit.n_u})",
                    )
            elif not math.isfinite(frame):
                frame = 0.0
            if unit.padded_b is not None and not frame < unit.padded_b:
                continue
            self._arrive(token, kind, self.origin + int(frame), confidence)
        self.processed_samples += unit.real_samples
        self.origin += unit.n_u if unit.padded_b is None else unit.padded_b
        if boundary and unit.padded_b is None and not unit.final_tail:
            if not self._empty():
                return [self._close("model")]
            # An empty segment's model boundary is dropped; its labels stay.
        if unit.final_tail:
            return []
        return self._open_report()

    # @spec SESS-SEG-007
    def force(self) -> SegmentReport:
        """Close the open segment at a forced end of utterance."""
        return self._close("forced")

    # @spec SESS-SEG-008
    def terminal(self) -> SegmentReport:
        """Close the open segment at the stream's normal close."""
        return self._close("terminal")

    # ----------------------------------------------------------- internals

    def _rows(self, ids: list[int], token_values: Any) -> list[tuple[float, float]]:
        if token_values is None:
            if ids:
                raise ReportRejected(
                    "abnormal_end",
                    "a completion report with tokens carries no token_values",
                )
            return []
        shape = getattr(token_values, "shape", None)
        count = shape[0] if shape is not None else len(token_values)
        if count != len(ids):
            raise ReportRejected(
                "abnormal_end",
                f"a completion report has {len(ids)} tokens and {count} "
                "token_values rows",
            )
        if not ids:
            return []
        rows = (
            token_values.tolist() if hasattr(token_values, "tolist") else token_values
        )
        c, f = self._conf_col, self._frame_col
        return [(float(row[c]), float(row[f])) for row in rows]

    # @spec SESS-SEG-009, SESS-SEG-010, SESS-SEG-014
    def _arrive(self, token: int, kind: int, frame: int, confidence: float) -> None:
        """Store one kept label, applying C-RUN and C-LEAD when cleanup is
        on (4.3)."""
        seg = self._segment
        if kind == SPECIAL:
            self._store(token, frame, confidence, text=False)
            return
        prev_kind = seg.prev_kind
        prev_space_stored = seg.last_space_stored
        seg.prev_kind = kind
        seg.last_space_stored = False
        if self.cleanup and kind == PUNCT:
            in_run = prev_kind == PUNCT and not self._vocab.starts_with_space(token)
            if in_run:
                if self._run_keep == "first":
                    return
                # "last": the run's stored label, if any, gives way.
                last = seg.text_positions[-1] if seg.text_positions else None
                if last is not None and self._vocab.kind(seg.ids[last]) == PUNCT:
                    self._remove_last_text()
            if not seg.has_content:
                # C-LEAD: no segment begins with punctuation; a ``▁`` label
                # directly before a removed mark goes with it.
                if prev_space_stored and prev_kind == SPACE:
                    self._remove_last_text()
                return
        self._store(token, frame, confidence, text=True)
        if kind == SPACE:
            seg.last_space_stored = True
        elif kind == CONTENT:
            seg.has_content = True

    def _store(self, token: int, frame: int, confidence: float, *, text: bool) -> None:
        seg = self._segment
        if len(seg.ids) >= self._label_limit:
            raise ReportRejected(
                "output_capacity",
                f"a segment holds more than {self._label_limit} labels",
            )
        if text:
            # The first text label adds its text as the first label of a
            # text, which drops a leading space; ``text_bytes`` is exact.
            vocab = self._vocab
            size = (vocab.follow_bytes if seg.text_positions else vocab.lead_bytes)[
                token
            ]
            if seg.text_bytes + size > self._text_limit:
                raise ReportRejected(
                    "output_capacity",
                    f"a segment's text exceeds {self._text_limit} bytes",
                )
            seg.text_bytes += size
            seg.raw += self._vocab.follow[token]
            seg.text_positions.append(len(seg.ids))
        seg.ids.append(token)
        seg.frames.append(frame)
        seg.confs.append(confidence)

    def _remove_last_text(self) -> None:
        seg = self._segment
        position = seg.text_positions.pop()
        token = seg.ids[position]
        del seg.ids[position], seg.frames[position], seg.confs[position]
        # Positions after it are special-token labels, not in text_positions.
        follow = self._vocab.follow[token]
        if follow:
            seg.raw = seg.raw[: len(seg.raw) - len(follow)]
        sizes = (
            self._vocab.follow_bytes if seg.text_positions else self._vocab.lead_bytes
        )
        seg.text_bytes -= sizes[token]

    def _text(self, *, withhold_trailing_mark: bool = False) -> str:
        seg = self._segment
        positions = seg.text_positions
        if not positions:
            return ""
        raw = seg.raw
        if withhold_trailing_mark and self._vocab.kind(seg.ids[positions[-1]]) == PUNCT:
            if len(positions) == 1:
                return ""
            raw = raw[: len(raw) - len(self._vocab.follow[seg.ids[positions[-1]]])]
        first = seg.ids[positions[0]]
        return self._vocab.lead[first] + raw[len(self._vocab.follow[first]) :]

    def _empty(self) -> bool:
        return not self._text().strip()

    def _joins_previous(self) -> bool:
        seg = self._segment
        if not seg.text_positions:
            return False
        return not self._vocab.starts_with_space(seg.ids[seg.text_positions[0]])

    # @spec SESS-SEG-005
    def _open_report(self) -> list[SegmentReport]:
        withhold = self.cleanup and self._run_keep == "last"
        text = self._text(withhold_trailing_mark=withhold)
        if text == self._reported or not text.strip():
            return []
        self._reported = text
        return [
            SegmentReport(
                generation=self.generation,
                text=text,
                reason=None,
                processed_samples=self.processed_samples,
                joins_previous=self._joins_previous(),
            )
        ]

    def _close(self, reason: Reason) -> SegmentReport:
        empty = self._empty()
        words: tuple[WordTiming, ...] | None = None
        if self.words:
            words = () if empty else self._words()
        report = SegmentReport(
            generation=self.generation,
            text="" if empty else self._text(),
            reason=reason,
            processed_samples=self.processed_samples,
            joins_previous=False if empty else self._joins_previous(),
            words=words,
        )
        self.generation += 1
        self._segment = _Segment()
        self._reported = ""
        return report

    # ---------------------------------------------------------------- words

    # @spec SESS-WORD-001, SESS-WORD-002
    def _moved_frames(self) -> list[int]:
        """NeMo's move of punctuation and special-token frames (E16), applied
        to the segment's labels with special-token labels present (4.4)."""
        seg = self._segment
        vocab = self._vocab
        kinds = [vocab.kinds[t] for t in seg.ids]
        frames = list(seg.frames)
        move_u = [k in (PUNCT, SPECIAL, SPACE) for k in kinds]
        if all(move_u):
            return frames
        n = len(kinds)
        i = 0
        while i < n:
            if not move_u[i]:
                i += 1
                continue
            start = i
            last_move = -1
            while i < n and move_u[i]:
                if kinds[i] != SPACE:
                    last_move = i
                i += 1
            if last_move < 0:
                continue
            if start > 0:
                left = frames[start - 1]
            elif self._last_frame is not None:
                left = self._last_frame
            else:
                left = 0
            for k in range(start, last_move + 1):
                frames[k] = left
        return frames

    # @spec SESS-WORD-003, SESS-WORD-004, SESS-WORD-005
    def _words(self) -> tuple[WordTiming, ...]:
        """Group the closed segment's text labels into words (4.4)."""
        seg = self._segment
        vocab = self._vocab
        frames = self._moved_frames()
        labels = [(seg.ids[p], frames[p], seg.confs[p]) for p in seg.text_positions]
        for token, frame, _ in reversed(labels):
            if vocab.kinds[token] != SPACE:
                self._last_frame = frame
                break
        kinds = [vocab.kinds[t] for t, _, _ in labels]
        # The next label that is not ``▁``, for each position.
        next_non_space: list[int | None] = [None] * len(labels)
        upcoming: int | None = None
        for i in range(len(labels) - 1, -1, -1):
            next_non_space[i] = upcoming
            if kinds[i] != SPACE:
                upcoming = kinds[i]

        groups: list[list[int]] = []
        current: list[int] | None = None
        for i, (token, _, _) in enumerate(labels):
            kind = kinds[i]
            if kind == PUNCT:
                if current is not None:
                    current.append(i)
                elif groups:
                    groups[-1].append(i)
                else:
                    current = [i]
                continue
            if vocab.cjk[token]:
                if current is not None:
                    groups.append(current)
                groups.append([i])
                current = None
                continue
            starts = vocab.starts_with_space(token) and not (
                kind == SPACE and next_non_space[i] == PUNCT
            )
            if not starts and current is None and kind == SPACE and groups:
                # A ``▁`` before a mark, with no word being built: it goes
                # with the mark, which joins the previous word.
                groups[-1].append(i)
                continue
            if starts or current is None:
                if current is not None:
                    groups.append(current)
                current = [i]
            else:
                current.append(i)
        if current is not None:
            groups.append(current)

        words: list[WordTiming] = []
        for group in groups:
            text = "".join("".join(vocab.follow[labels[i][0]] for i in group).split())
            if not text:
                continue
            mean = sum(labels[i][2] for i in group) / len(group)
            if not mean >= MIN_CONFIDENCE:
                mean = MIN_CONFIDENCE
            words.append(
                WordTiming(
                    word=text,
                    start_ms=labels[group[0]][1] * self.frame_ms,
                    end_ms=labels[group[-1]][1] * self.frame_ms,
                    confidence=min(mean, 1.0),
                )
            )
        return tuple(words)
