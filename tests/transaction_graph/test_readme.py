# SPDX-License-Identifier: Apache-2.0
"""The transaction-graph sections of the user manual and the evidence document
(TXG-DOC-001 to TXG-DOC-003). Text checks only: each section is the first
section of ``docs/manual.md`` or ``docs/evidence.md`` whose heading names
transaction graphs. The manual owns the serve command and the limits; the
evidence document owns the measured figures."""

from __future__ import annotations

import json
import re
import shlex

import pytest

KEY = "transaction_graph_populations"


def transaction_graph_section(text: str, name: str) -> str:
    match = re.search(
        r"^(#{2,3}) [^\n]*transaction graph[^\n]*\n(.*?)(?=^#{1,3} |\Z)",
        text,
        re.S | re.M | re.I,
    )
    assert match, f"{name} has no transaction-graph section"
    return match.group(2)


def _section(repo_root, relative: str):
    """The section text, looked up inside each test so that a missing document
    or section fails the test rather than erroring its setup."""

    def read() -> str:
        path = repo_root / relative
        assert path.exists(), f"{relative} does not exist"
        return transaction_graph_section(path.read_text(), relative)

    return read


@pytest.fixture
def section(repo_root):
    """The user manual's transaction-graph section."""
    return _section(repo_root, "docs/manual.md")


@pytest.fixture
def evidence_section(repo_root):
    """The evidence document's transaction-graph section."""
    return _section(repo_root, "docs/evidence.md")


def passages(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n|\n(?=- )", text)
    return [re.sub(r"\s*\n\s*", " ", b).strip() for b in blocks if b.strip()]


def find(text: str, *needles: str) -> list[str]:
    return [p for p in passages(text) if all(n.lower() in p.lower() for n in needles)]


def serve_commands(text: str) -> list[list[str]]:
    commands = []
    for block in re.findall(r"```[a-z]*\n(.*?)```", text, re.S):
        joined = block.replace("\\\n", " ")
        for line in joined.splitlines():
            if "vllm serve" in line:
                commands.append(shlex.split(line))
    return commands


def flag(argv: list[str], name: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def the_command(section: str) -> list[str]:
    commands = [c for c in serve_commands(section) if any(KEY in a for a in c)]
    assert len(commands) == 1, "the section has no single serve command with the option"
    return commands[0]


def admission_limit(argv: list[str]) -> int:
    """``--max-num-active-seqs`` when the command sets it, otherwise
    ``--max-num-seqs``."""
    active = flag(argv, "--max-num-active-seqs")
    seqs = flag(argv, "--max-num-seqs")
    assert seqs is not None, "the command sets no --max-num-seqs"
    return int(active if active is not None else seqs)


#: The serve flags that select a KV-cache sizing other than core's default,
#: the extensible KV cache.
SIZING_FLAGS = (
    "--num-gpu-blocks-override",
    "--kv-cache-memory-bytes",
    "--no-enable-extensible-kv-cache",
)


#: Runner and scheduling flags; the serve command sets none (TXG-CFG-018).
RUNNER_AND_SCHEDULING_FLAGS = (
    "--async-scheduling",
    "--no-async-scheduling",
    "--enforce-eager",
    "-cc.cudagraph_mode",
    "-cc.mode",
    "-O",
    "--compilation-config",
)


# @spec TXG-DOC-001
def test_serve_command_sets_no_runner_or_scheduling_flag(section):
    """The plain serve command's runner and scheduling (TXG-CFG-018)."""
    argv = the_command(section())
    for argument in argv:
        for name in RUNNER_AND_SCHEDULING_FLAGS:
            assert not (argument == name or argument.startswith(name + "=")), argv
        assert not argument.startswith("-cc."), argv
        assert not re.fullmatch(r"-O\d?", argument), argv


#: TXG-DOC-001's serve command and its verified ``N`` follow the tier 5 A40
#: round on the target core (TXG-QUAL-028); until that round passes, the
#: manual claims nothing for core's default sizing, so these checks fail.
AWAITS_TIER_5 = pytest.mark.xfail(
    strict=True,
    reason=(
        "the manual gives core's default KV-cache sizing and the verified N "
        "only after the tier 5 A40 round on the target core passes"
    ),
)


@AWAITS_TIER_5
# @spec TXG-DOC-001
def test_serve_command_runs_cores_default_kv_cache_sizing(section):
    """The command sets no KV-cache sizing: core's default, the extensible KV
    cache, which the tier 5 exactness and served runs use (TXG-QUAL-001)."""
    argv = the_command(section())
    set_flags = [
        f for f in SIZING_FLAGS if f in argv or any(a.startswith(f + "=") for a in argv)
    ]
    assert set_flags == [], (
        "the serve command selects a KV-cache sizing other than core's default",
        set_flags,
    )


# @spec TXG-DOC-001
def test_serve_command_runs_the_hook_configuration(section):
    section = section()
    argv = the_command(section)
    assert "--enforce-eager" not in argv
    overrides = json.loads(flag(argv, "--hf-overrides"))
    assert overrides.get("num_lookahead_tokens") in (0, 1)
    populations = overrides[KEY]
    assert isinstance(populations, list) and populations
    # The eager-graphed encoder, which the transaction-graph rounds ran
    # with, named explicitly because the card's default encoder is
    # dense-graphed.
    assert overrides.get("encoder_execution_arm") == "eager-graphed"
    assert overrides.get("decode_dispatch_arm", "dense-graphed") == "dense-graphed"
    assert not overrides.get("chunk_bucket_graph_populations")
    # The default encoder capture sizes: no encoder_capture_sizes key.
    assert "encoder_capture_sizes" not in overrides, overrides
    assert flag(argv, "--max-model-len") is not None
    max_num_seqs = flag(argv, "--max-num-seqs")
    assert max_num_seqs is not None
    assert max(populations) <= int(max_num_seqs)
    assert max(populations) <= admission_limit(argv)


#: A sentence that names the target build, the core the plugin is pinned to.
TARGET_BUILD = re.compile(r"(?i)\btarget (core|build)\b")
#: A negated or absent verification ("No ... has been verified", "has not
#: been verified", "unverified").
NEGATED = re.compile(
    r"(?i)\b(no|not|never|nor|none)\b[^.;:]*\bverified\b|\bunverified\b"
)


def verified_claims(section: str, *needles: str) -> list[str]:
    """The sentences that claim, without negation, that the tier 5 run on
    the A40 verified something on the target build, and name every needle."""
    claims = []
    for passage in passages(section):
        for sentence in re.split(r"(?<=[.;])\s+", passage):
            lowered = sentence.lower()
            if (
                all(n.lower() in lowered for n in ("A40", "tier 5", "verified"))
                and all(
                    re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", sentence)
                    for n in needles
                )
                and TARGET_BUILD.search(sentence)
                and not NEGATED.search(sentence)
            ):
                claims.append(sentence)
    return claims


@AWAITS_TIER_5
# @spec TXG-DOC-001
def test_serve_command_is_the_one_tier_5_verified(section):
    """The command's ``--max-num-seqs`` and ``N`` are the ones the tier 5 run
    verified to fit the A40 on the target build: one sentence that names the
    target build makes the claim, and no negation ("No block count or ``N``
    has been verified on the target core") counts."""
    section = section()
    argv = the_command(section)
    overrides = json.loads(flag(argv, "--hf-overrides"))
    n = str(max(overrides[KEY]))
    seqs = flag(argv, "--max-num-seqs")
    assert verified_claims(section, n), (
        "no sentence claims the tier 5 A40 run verified N on the target build"
    )
    assert verified_claims(section, seqs), (
        "no sentence claims the tier 5 A40 run verified --max-num-seqs on the "
        "target build"
    )


# @spec TXG-DOC-001
def test_a_negated_or_other_build_claim_is_no_verified_claim():
    """The check of the verified ``N`` takes no negated sentence and no claim
    for another build as the target build's."""
    negated = (
        "No block count or `N` = 63 has been verified on the target core by tier 5 "
        "on the A40."
    )
    other = (
        "On the state-pool build, the tier 5 run on one A40 verified that `N` = 63 "
        "and `--max-num-seqs 64` fit."
    )
    claim = (
        "On the target core, the tier 5 run on one A40 verified that `N` = 63 and "
        "`--max-num-seqs 64` fit at 80 ms and at 160 ms."
    )
    assert verified_claims(negated, "63") == []
    assert verified_claims(other, "63") == []
    assert verified_claims(claim, "63") == [claim]
    assert verified_claims(claim, "64") == [claim]
    assert verified_claims(claim, "6") == []


# @spec TXG-DOC-002
def test_section_states_measured_memory_and_capture_time(evidence_section):
    section = evidence_section()
    assert find(section, "graph memory", "A40"), "no graph-memory figure on the A40"
    assert re.search(r"\d+(\.\d+)?\s*(MiB|GiB|MB|GB)", section), "no memory figure"
    assert find(section, "transient peak"), "no transient peak"
    assert re.search(r"capture time[^.]*\d+(\.\d+)?\s*s", section, re.I), (
        "no capture time"
    )
    assert find(section, "build"), "no build named with the figures"
    assert re.search(r"\b(80|160)\s*ms\b", section), (
        "no geometry named with the figures"
    )
    assert re.search(r"\bN\s*=\s*\d+", section), "no N named with the figures"


# @spec TXG-DOC-002
def test_section_states_the_histogram_n_was_chosen_from(evidence_section):
    section = evidence_section()
    assert find(section, "(K, E)", "histogram"), "no (K, E) histogram"


# @spec TXG-DOC-003
def test_section_states_the_fixed_budget_rule(section):
    section = section()
    assert find(section, "--kv-cache-memory-bytes", "room", "startup log"), (
        "no passage says a fixed budget must leave room for the graphs, which the "
        "startup log reports"
    )


# @spec TXG-DOC-003
def test_section_states_that_the_default_sizing_sizes_the_cache_after_the_captures(
    section,
):
    section = section()
    assert find(section, "default", "after the captures", "memory"), (
        "no passage says that under core's default KV-cache sizing core sizes the "
        "KV cache after the captures, from the memory they leave"
    )


# @spec TXG-DOC-003
@pytest.mark.parametrize(
    "needles",
    [
        ("one geometry", "80", "160"),
        ("`N`", "bounded", "max_num_seqs", "--max-num-active-seqs"),
        ("fixed block count or budget", "when set", "admission limit plus one"),
        ("`chunk-uncovered`", "without transaction graphs", "counted"),
        ("multi-token", "without transaction graphs", "counted"),
        ("--enforce-eager", "refused"),
        ("native burst", "refused"),
        ("scheduling", "runner mode", "not conditions"),
        ("frontend", "locale only"),
    ],
    ids=[
        "geometry",
        "bounded-n",
        "block-count",
        "beyond-n-chunk",
        "multi-token",
        "enforce-eager",
        "native-burst",
        "scheduling-and-runner-modes",
        "frontend",
    ],
)
def test_section_states_the_limits(section, needles):
    section = section()
    assert find(section, *needles), f"no passage states {needles}"


def table_rows(text: str) -> list[list[str]]:
    """The cells of every Markdown table row, separator rows excluded."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
            continue
        rows.append(cells)
    return rows


# @spec TXG-DOC-003
@pytest.mark.parametrize(
    "setting",
    [
        "--no-async-scheduling",
        "-cc.cudagraph_mode none",
        "-cc.mode none",
        *SIZING_FLAGS,
    ],
)
def test_no_table_row_requires_a_scheduling_runner_or_sizing_setting(section, setting):
    """No table row of the section names a scheduling, runner-mode or
    KV-cache sizing setting as a requirement: the option starts with every
    scheduling setting, every runner mode the hook configuration accepts and
    every sizing core offers."""
    section = section()
    rows = [r for r in table_rows(section) if setting in r[0]]
    assert rows == [], (f"a table row names {setting}", rows)


# @spec TXG-DOC-003
def test_each_claim_names_its_tier_and_build(section):
    section = section()
    claims = [p for p in passages(section) if re.search(r"\btier [1-5]\b", p, re.I)]
    assert claims, "no claim names its acceptance tier"
    for claim in claims:
        assert re.search(r"\bbuild\b|stage [12]", claim, re.I), claim
