# SPDX-License-Identifier: Apache-2.0
"""Reference-set helpers for the parity test."""

from __future__ import annotations

from pathlib import Path


def count_short_and_long(clips: list[dict], clips_dir: str | Path, limit: float):
    """Count clips up to ``limit`` seconds and above it, from each WAV's frames.

    Manifest durations are not trusted: a stale one would let short audio pass
    for long audio and skip the long-clip tolerance.
    """
    import soundfile

    short = long = 0
    for clip in clips:
        info = soundfile.info(str(Path(clips_dir) / f"{clip['id']}.wav"))
        if info.frames / info.samplerate > limit:
            long += 1
        else:
            short += 1
    return short, long
