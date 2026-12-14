# SPDX-License-Identifier: Apache-2.0
"""The session's real-audio time base (utterance finals design, 4.2).

A label's ``frame`` value is the index, within its unit, of the encoder frame
whose step emitted it. The session turns it into a stream frame by adding a
per-stream origin: ``floor(O / s)``, where ``O`` counts the real samples of the
units before it. The engine never learns that a unit holds padding, so only the
session can count real-audio frames.

Importing this module needs only the standard library. The constants that
describe the model's front end are given by the factory, which reads them from
the model package.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameGeometry:
    """The front end and pre-encode subsampling of the served model.

    ``hop_samples`` is the feature hop; one encoder frame spans
    ``hop_samples * subsampling_factor`` samples. ``prefix_frames`` (``P``)
    is the pre-encode prefix every unit's encoder input carries before its
    own feature frames, and ``pre_encode_drop`` the encoder frames every unit
    drops.
    """

    right_context: int
    prefix_frames: int
    hop_samples: int = 160
    sample_rate: int = 16_000
    subsampling_kernel: int = 3
    subsampling_stride: int = 2
    subsampling_stages: int = 3
    pre_encode_drop: int = 2

    @property
    def subsampling_factor(self) -> int:
        return self.subsampling_stride**self.subsampling_stages

    @property
    def frame_samples(self) -> int:
        """``s``: samples per encoder frame."""
        return self.hop_samples * self.subsampling_factor

    @property
    def frame_ms(self) -> int:
        """``d``: the frame duration in milliseconds, subsampling factor ×
        feature hop."""
        ms, remainder = divmod(self.frame_samples * 1000, self.sample_rate)
        if remainder:
            raise ValueError("the encoder frame is not a whole number of milliseconds")
        return ms

    @property
    def cadence_frames(self) -> int:
        """``C``: feature frames in a regular unit."""
        return self.subsampling_factor * (self.right_context + 1)

    @property
    def unit_samples(self) -> int:
        """``U``: samples in a regular unit."""
        return self.frame_samples * (self.right_context + 1)

    def pre_encode_length(self, frames: int) -> int:
        """``L``: the encoder's pre-encode output length for ``frames``
        feature frames (causal convolutions, ``kernel − 1 + stride − 1``
        padding per stage)."""
        pad = (self.subsampling_kernel - 1) + (self.subsampling_stride - 1)
        out = frames
        for _ in range(self.subsampling_stages):
            out = (out + pad - self.subsampling_kernel) // self.subsampling_stride + 1
        return out

    def encoder_frames(self, feature_frames: int) -> int:
        """``n_u`` for a unit that commits ``feature_frames`` feature frames:
        the pre-encode length of ``P + feature_frames`` frames less the drop."""
        if feature_frames <= 0:
            return 0
        return max(
            self.pre_encode_length(self.prefix_frames + feature_frames)
            - self.pre_encode_drop,
            0,
        )


class TimeBase:
    """Per-stream front-end accounting: each unit's ``n_u``. The segmenter
    keeps the sample origin ``O`` (``Segmenter.processed_samples``): 0 at
    open, advanced by each unit's real samples, never by padding, and never
    reset; a label's stream frame is ``floor(O / s) + frame``."""

    def __init__(self, geometry: FrameGeometry) -> None:
        self.geometry = geometry

    def regular(self) -> int:
        """Account a regular unit (padded or not); return its ``n_u``. Every
        regular unit, the stream's first included, commits ``C`` feature
        frames."""
        return self.geometry.encoder_frames(self.geometry.cadence_frames)

    def final_tail(self, valid_samples: int) -> int:
        """Account the final tail of ``valid_samples``; return its ``n_u``.
        The tail commits ``floor(valid_samples / hop)`` feature frames: the
        model zero-pads it to one unit and keeps every encoder frame it
        yields."""
        g = self.geometry
        return g.encoder_frames(valid_samples // g.hop_samples)

    def padded_frames(self, real_samples: int) -> int:
        """``b = ceil(m / s)``: the frames of a padded unit whose time lies
        within the ``m`` real samples, ``frame · s < m``. A label's time is
        its frame's start, ``frame · s`` into the unit, whichever sample the
        frame's evidence ends at, so the cut does not depend on the encoder's
        frame phase."""
        s = self.geometry.frame_samples
        return -(-real_samples // s)
