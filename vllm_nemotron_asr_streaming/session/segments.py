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
import re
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

#: A run of two or more U+0020, which W1 collapses (4.3).
_SPACE_RUN = re.compile(" {2,}")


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
    #: The tokenizer's decoding of the segment's kept text labels, with the
    #: leading space of SESS-SEG-012 and, with cleanup, the whitespace rules
    #: of SESS-SEG-017.
    text: str
    #: ``None``: the segment is open.
    reason: Reason | None
    #: The stream's sample origin ``O`` after the report's unit: real 16 kHz
    #: samples of every completed unit, padding excluded (SESS-SEG-004).
    processed_samples: int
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
    """The finals' texts concatenated in order. On a stream opened with
    ``leading_space=True`` every final after the stream's first with text
    keeps its leading space, so the concatenation is the stream's transcript
    (SESS-SEG-012); with cleanup, a final's dropped trailing space begins the
    next final instead (SESS-SEG-017)."""
    return "".join(report.text for report in finals)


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
    #: The unit's labels count from the frames earlier units decoded, not
    #: from the samples they carried: the stream frame of a label is the sum
    #: of the earlier units' ``n_u`` plus its frame. For a model whose call
    #: decodes frames that lag the samples it received.
    decoded_origin: bool = False


class _Segment:
    """The open segment's stored labels, in arrival order.

    ``ids``, ``frames`` (stream frames) and ``confs`` are parallel; text and
    special-token labels are both stored, special-token labels only for the
    frame move of 4.4. ``pieces`` holds each stored text label's text after
    another label, parallel to ``text_positions``.
    """

    __slots__ = (
        "ids",
        "frames",
        "confs",
        "text_positions",
        "pieces",
        "text_bytes",
        "has_content",
        "run_mark",
        "in_run",
        "separator_pending",
    )

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.frames: list[int] = []
        #: ``None`` for a label that carries no confidence (a separator).
        self.confs: list[float | None] = []
        #: Positions of stored text labels.
        self.text_positions: list[int] = []
        self.pieces: list[str] = []
        self.text_bytes = 0
        #: A content label has arrived: C-LEAD has nothing more to remove.
        self.has_content = False
        #: A punctuation run is open: since its first mark only marks and
        #: ``▁`` labels arrived (C-RUN).
        self.in_run = False
        #: Index in ``text_positions`` of the run's kept mark, or None.
        self.run_mark: int | None = None
        #: Strip removed a ``▁``-initial mark; the next kept text label that
        #: does not begin with ``▁`` gets a separator before it.
        self.separator_pending = False


class Segmenter:
    """Turns a stream's completion reports into segment reports.

    ``eou_id`` is the model's end-of-utterance token; ``frame_ms`` is ``d``
    and ``frame_samples`` is ``s``. ``words``, ``cleanup``, ``strip`` and
    ``leading_space`` are the stream's options, fixed at open.
    """

    def __init__(
        self,
        vocabulary: Vocabulary,
        *,
        eou_id: int,
        frame_ms: int,
        frame_samples: int | None = None,
        words: bool = False,
        cleanup: bool = False,
        strip: bool = False,
        leading_space: bool = True,
        run_keep: PunctRunKeep = PUNCT_RUN_KEEP,
        confidence_column: int = 0,
        frame_column: int = 1,
        text_limit: int = SEGMENT_TEXT_LIMIT_BYTES,
        label_limit: int = SEGMENT_LABEL_LIMIT,
    ) -> None:
        if run_keep not in ("first", "last"):
            raise ValueError(f"run_keep must be 'first' or 'last', not {run_keep!r}")
        if strip and vocabulary.space_id is None:
            raise ValueError("strip needs a vocabulary with a bare ▁ label")
        self._vocab = vocabulary
        self._eou = int(eou_id)
        self.frame_ms = int(frame_ms)
        #: ``s``: 16 kHz samples per encoder frame.
        self.frame_samples = (
            int(frame_samples) if frame_samples is not None else 16 * self.frame_ms
        )
        self.words = bool(words)
        self.cleanup = bool(cleanup)
        self.strip = bool(strip)
        self.leading_space = bool(leading_space)
        self._run_keep = run_keep
        self._conf_col = confidence_column
        self._frame_col = frame_column
        self._text_limit = text_limit
        self._label_limit = label_limit
        self.generation = 0
        #: ``O``: 0 at open; advanced by each unit's real samples (``n_u · s``
        #: for a regular unpadded unit, ``m`` for a padded one, never its
        #: padding); never reset.
        self.processed_samples = 0
        #: The frames earlier units decoded, for units with ``decoded_origin``.
        self.decoded_frames = 0
        self._segment = _Segment()
        #: The stream has returned a closed report with non-empty text.
        self._spoken = False
        #: W2's carry: with cleanup, an earlier non-terminal closed report
        #: dropped trailing ``▁`` labels, and no segment has closed with
        #: non-empty text since; the open segment's reports begin with one
        #: U+0020 (4.3).
        self._carry = False
        #: Stream frame, after the frame move, of the stream's last text
        #: label that is not ``▁`` in a closed segment.
        self._last_frame: int | None = None

    # ------------------------------------------------------------- reports

    # @spec SESS-SEG-002, SESS-SEG-004, SESS-SEG-005, SESS-SEG-013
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
        if unit.decoded_origin:
            base = self.decoded_frames
        else:
            base = self.processed_samples // self.frame_samples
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
            self._arrive(token, kind, base + int(frame), confidence)
        # A regular unpadded unit carries ``n_u · s`` samples; a padded unit
        # its ``m`` real samples; the final tail its valid samples.
        self.processed_samples += unit.real_samples
        self.decoded_frames += unit.n_u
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

    def _last_kept_is_space(self) -> bool:
        seg = self._segment
        return bool(seg.text_positions) and (
            self._vocab.kinds[seg.ids[seg.text_positions[-1]]] == SPACE
        )

    # @spec SESS-SEG-009, SESS-SEG-010, SESS-SEG-014, SESS-SEG-015
    def _arrive(self, token: int, kind: int, frame: int, confidence: float) -> None:
        """Store one kept label, applying strip, C-RUN and C-LEAD as the
        stream's options say (4.3)."""
        seg = self._segment
        vocab = self._vocab
        if kind == SPECIAL:
            self._store(token, frame, confidence, text=False)
            return
        if self.strip and kind == PUNCT:
            # Strip: every punctuation label goes. A ``▁``-initial mark
            # leaves a pending separator unless a ``▁`` label already ends
            # the kept text.
            if vocab.starts_with_space(token) and not self._last_kept_is_space():
                seg.separator_pending = True
            return
        if seg.separator_pending:
            seg.separator_pending = False
            if not vocab.starts_with_space(token):
                space = vocab.space_id
                assert space is not None
                self._store(space, frame, None, text=True)
        if self.cleanup and kind == PUNCT:
            if not seg.has_content:
                # C-LEAD: no segment begins with punctuation. Before the first
                # content label every stored text label is a ``▁`` label, and
                # each goes with the removed mark; special-token labels stay.
                while seg.text_positions:
                    self._remove_text(len(seg.text_positions) - 1)
                return
            if seg.in_run:
                # C-RUN: a run keeps one mark and all its ``▁`` labels.
                if self._run_keep == "first":
                    return
                if seg.run_mark is not None:
                    self._remove_text(seg.run_mark)
            self._store(token, frame, confidence, text=True)
            seg.in_run = True
            seg.run_mark = len(seg.text_positions) - 1
            return
        self._store(token, frame, confidence, text=True)
        if kind == CONTENT:
            seg.has_content = True
            seg.in_run = False
            seg.run_mark = None

    def _store(
        self, token: int, frame: int, confidence: float | None, *, text: bool
    ) -> None:
        seg = self._segment
        if len(seg.ids) >= self._label_limit:
            raise ReportRejected(
                "output_capacity",
                f"a segment holds more than {self._label_limit} labels",
            )
        if text:
            size = self._vocab.follow_bytes[token]
            if seg.text_bytes + size > self._text_limit:
                raise ReportRejected(
                    "output_capacity",
                    f"a segment's text exceeds {self._text_limit} bytes",
                )
            seg.text_bytes += size
            seg.pieces.append(self._vocab.follow[token])
            seg.text_positions.append(len(seg.ids))
        seg.ids.append(token)
        seg.frames.append(frame)
        seg.confs.append(confidence)

    def _remove_text(self, index: int) -> None:
        """Remove the ``index``-th stored text label."""
        seg = self._segment
        position = seg.text_positions.pop(index)
        token = seg.ids[position]
        del seg.ids[position], seg.frames[position], seg.confs[position]
        seg.pieces.pop(index)
        seg.text_bytes -= self._vocab.follow_bytes[token]
        for later in range(index, len(seg.text_positions)):
            seg.text_positions[later] -= 1

    def _raw(self) -> str:
        """The segment's text with the leading ``▁`` of its first label kept
        as U+0020."""
        return "".join(self._segment.pieces)

    def _empty(self) -> bool:
        return not self._raw().strip()

    def _trailing_spaces(self) -> int:
        """The number of ``▁`` labels that end the segment's text labels."""
        seg = self._segment
        kinds = self._vocab.kinds
        count = 0
        for position in reversed(seg.text_positions):
            if kinds[seg.ids[position]] != SPACE:
                break
            count += 1
        return count

    def _first_content_is_cjk(self) -> bool:
        seg = self._segment
        vocab = self._vocab
        for position in seg.text_positions:
            token = seg.ids[position]
            if vocab.kinds[token] == CONTENT:
                return bool(vocab.cjk[token])
        return False

    # @spec SESS-SEG-012, SESS-SEG-017
    def _text(self, *, closed: bool = False) -> str:
        seg = self._segment
        if not seg.pieces:
            return ""
        if self.cleanup:
            return self._cleaned_text(closed)
        if not self.leading_space:
            text = self._raw().lstrip(" ")
        elif self._spoken:
            text = self._raw()
        else:
            # The stream's first final, and its interims, lose the leading
            # space of the first label: its decoding as the first label.
            first = seg.ids[seg.text_positions[0]]
            text = self._vocab.lead[first] + "".join(seg.pieces[1:])
        return text.lower() if self.strip else text

    def _cleaned_text(self, closed: bool) -> str:
        """The text of a report with cleanup on (4.3): W1, then W2 on a
        closed report, then the leading space per N3, W2's carry,
        ``leading_space`` and W3. W2's labels are dropped before W1 collapses
        the spaces; no text label but ``▁`` decodes to a trailing space, so
        the order does not change the text."""
        pieces = self._segment.pieces
        if closed:
            # W2: a closed report drops its trailing ``▁`` labels.
            pieces = pieces[: len(pieces) - self._trailing_spaces()]
        text = _SPACE_RUN.sub(" ", "".join(pieces))  # W1
        if self._carry:
            text = " " + text.lstrip(" ")
        # After W1 a text has at most one leading space. N3's first final,
        # ``leading_space=False`` and W3 remove it, and win over the carry.
        if not (self._spoken and self.leading_space) or self._first_content_is_cjk():
            text = text.lstrip(" ")
        return text.lower() if self.strip else text

    # @spec SESS-SEG-002
    def _open_report(self) -> list[SegmentReport]:
        if self._empty():
            return []
        return [
            SegmentReport(
                generation=self.generation,
                text=self._text(),
                reason=None,
                processed_samples=self.processed_samples,
            )
        ]

    # @spec SESS-SEG-017
    def _close(self, reason: Reason) -> SegmentReport:
        empty = self._empty()
        words: tuple[WordTiming, ...] | None = None
        if self.words:
            words = () if empty else self._words()
        report = SegmentReport(
            generation=self.generation,
            text="" if empty else self._text(closed=True),
            reason=reason,
            processed_samples=self.processed_samples,
            words=words,
        )
        if not empty:
            self._spoken = True
            self._carry = False
        if self.cleanup and reason != "terminal" and self._trailing_spaces():
            # W2: the next segment's reports begin with the dropped space.
            self._carry = True
        self.generation += 1
        self._segment = _Segment()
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
            values = [labels[i][2] for i in group if labels[i][2] is not None]
            mean = sum(values) / len(values) if values else MIN_CONFIDENCE
            if not mean >= MIN_CONFIDENCE:
                mean = MIN_CONFIDENCE
            words.append(
                WordTiming(
                    word=text.lower() if self.strip else text,
                    start_ms=labels[group[0]][1] * self.frame_ms,
                    end_ms=labels[group[-1]][1] * self.frame_ms,
                    confidence=min(mean, 1.0),
                )
            )
        return tuple(words)
