# SPDX-License-Identifier: Apache-2.0
"""The served vocabulary's punctuation labels without an opening mark.

The served card is ``nvidia/nemotron-3.5-asr-streaming-0.6b`` (revision
``ea30d66debe3740a08b573244286791d423d6b3e``), whose labels the T1 goldens
hold. The IDs are written out here, by ID and piece, so that the T1
independent replay shares no code with the model's table builder; a test
checks the builder against them when the served tokenizer is cached.
"""

from __future__ import annotations

SERVED_PUNCTUATION: dict[int, str] = {
    4: ".",
    6: ",",
    163: "?",
    1846: "-",
    1905: "...",
    2763: "؟",
    2764: "،",
    2948: "▁.",
    2949: "▁,",
    2985: '"',
    3253: "।",
    3430: "!",
    3448: "▁。",
    3449: "▁、",
    5086: "〜",
    7440: "？",
    7486: "、",
    7487: "。",
    9595: "·",
    9904: "⁇",
    12943: "，",
}
