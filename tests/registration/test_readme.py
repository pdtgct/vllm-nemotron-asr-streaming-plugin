# SPDX-License-Identifier: Apache-2.0
"""Document statements the registration specs require (REG-DOC-001 to
REG-DOC-008, REG-ENG-007, REG-ENG-010). Text checks only: each looks for one
passage (a paragraph or a list item) that carries every element of the
required statement in the document that owns it, or reads the README's serve
command. The README owns the overview, the build definitions, the serve
command and the performance summary; ``docs/manual.md`` owns the serving
detail and the transcription-route caveats; ``docs/evidence.md`` owns the
acceptance claims."""

from __future__ import annotations

import re
import tomllib

import pytest


@pytest.fixture
def readme(repo_root) -> str:
    return (repo_root / "README.md").read_text()


@pytest.fixture
def manual(repo_root) -> str:
    return (repo_root / "docs" / "manual.md").read_text()


@pytest.fixture
def quickstart(repo_root) -> str:
    return (repo_root / "docs" / "quickstart.md").read_text()


@pytest.fixture
def evidence(repo_root) -> str:
    path = repo_root / "docs" / "evidence.md"
    assert path.exists(), "docs/evidence.md does not exist"
    return path.read_text()


def passages(text: str) -> list[str]:
    """Paragraphs and top-level list items, with line breaks folded."""
    blocks = re.split(r"\n\s*\n|\n(?=- )", text)
    return [re.sub(r"\s*\n\s*", " ", b).strip() for b in blocks if b.strip()]


def find(text: str, *needles: str) -> list[str]:
    """Passages that contain every needle (case-insensitive)."""
    return [p for p in passages(text) if all(n.lower() in p.lower() for n in needles)]


def stale_realtime(text: str) -> list[str]:
    """Sentences that list the Riva Realtime WebSocket among routes with no
    stage 2 record (the v0.2.0rc2 round recorded it)."""
    return [
        s
        for p in passages(text)
        for s in re.split(r"(?<=[.;])\s+", p)
        if re.search(r"Riva Realtime WebSocket", s)
        and re.search(r"(have|has) no stage 2 record", s)
        and not re.search(r"has one from", s)
    ]


#: Claims the v0.2.0rc2 facts contradict, rejected anywhere in a document:
#: name -> (pattern a sentence matches, pattern that clears it).
STALE_CLAIMS: dict[str, tuple[str, str | None]] = {
    # The rc2 round recorded the Realtime WebSocket.
    "realtime without a record": (
        r"Riva Realtime WebSocket[^.;]*\b(have|has) no stage 2 record",
        r"has one from",
    ),
    # The historical stage 2 round is not the only GPU round: the v0.2.0rc2
    # round ran on the release core.
    "only round historical": (
        r"\bonly\b[^.;]*\b(A40|GPU|stage 2)\b[^.;]*\brounds?\b[^.;]*historical"
        r"|historical[^.;]*\bonly\b[^.;]*\b(A40|GPU|stage 2)\b[^.;]*\brounds?\b",
        r"v0\.2\.0rc2|release core",
    ),
    # The release core refuses chunked prefill for this model.
    "chunked prefill on by default": (r"chunked prefill is on by default", None),
    # No acceptance tier ran for the current pair.
    "qualified for the current pair": (r"qualified for the current pair", None),
    # The model refuses core's file route on every core.
    "max-model-len holds a file": (r"holds a 600 s file", None),
    # On the release core --max-model-len bounds no stream, a file included.
    "max-model-len holds the longest file": (r"holds the longest file", None),
    "raise max-model-len with the file": (r"raise `--max-model-len` with", None),
    "core stops a file at max-model-len": (r"stops a file request at", None),
    # A generation exception ends a realtime stream with one processing_error
    # event and no transcription.done (core's realtime route at fab1cba836).
    "done whatever the finish reason": (
        r"whatever (?:the|its) finish reason|regardless of (?:the )?finish reason",
        None,
    ),
    "stage 1 serves the release": (r"\bstage 1 serves the model\b", None),
    # The 2026-12-15 tiers round ran tiers 1 to 5 on the release core and
    # transaction graphs with the compiled encoder at 80 ms.
    "no tier on the release core": (
        r"no acceptance tier has run (?:on the release core|for it on the release core)"
        r"|no GPU round of the acceptance tiers has run",
        None,
    ),
    "tier 1 not rerun for rc2": (
        r"(?:tier 1 is|and is) not rerun\s+for v0\.2\.0rc2|not rerun for v0\.2\.0rc2",
        None,
    ),
    "transaction graphs unmeasured at 80 ms": (
        r"not yet at 80 ms|`dense-graphed` encoder with transaction graphs is not yet measured"
        r"|transaction graphs\s+is measured at 160 ms only|transaction graphs is measured at 160 ms only",
        None,
    ),
    "no tier record on input-driven streams": (
        r"onto input-driven streams has no tier record|had no acceptance-tier run"
        r"|tier 4 awaits measurement",
        None,
    ),
    "tiers not yet rerun": (r"tiers are not\s+yet rerun", None),
}


def stale_claims(text: str) -> list[str]:
    """Every sentence of ``text`` that makes a claim of ``STALE_CLAIMS``,
    labelled with the claim's name."""
    found = []
    for p in passages(text):
        for s in re.split(r"(?<=[.;])\s+", p):
            for name, (pattern, clear) in STALE_CLAIMS.items():
                if re.search(pattern, s, re.I) and not (
                    clear and re.search(clear, s, re.I)
                ):
                    found.append(f"{name}: {s}")
    return found


def qualification(text: str, *needles: str) -> list[str]:
    """Passages that state the factory is qualified (the whole word,
    never "unqualified") and carry every needle."""
    return [
        p
        for p in find(text, "factory", *needles)
        if re.search(r"\bqualified\b", p, re.I)
        and not re.search(r"unqualified|not qualified", p, re.I)
    ]


def section(text: str, title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert match, f"the document has no '{title}' section"
    return match.group(1)


# @spec REG-DOC-001
def test_readme_defines_stage_1(readme):
    """Stage 1 is ``pdtgct/vllm`` at ``9503e3b878`` alone: RFC 1's state
    layer with vllm#67583's model-state hooks and the state-group layout
    accessor, without input-driven streams."""
    assert find(
        readme,
        "stage 1",
        "pdtgct/vllm",
        "9503e3b878",
        "alone",
        "state layer",
        "67583",
        "ModelState.state_group_layouts",
        "without input-driven streams",
    ), (
        "no passage defines stage 1 as pdtgct/vllm at 9503e3b878 alone, with "
        "RFC 1's state layer, vllm#67583's hooks and the state-group layout "
        "accessor, without input-driven streams"
    )


# @spec REG-DOC-001
def test_readme_says_v020rc4_is_not_supported_on_stage_1_or_stage_2(readme):
    assert find(
        readme,
        "not supported on stage 1 or stage 2",
        "register()",
        "does not refuse them by name",
    ), (
        "no passage states that v0.2.0rc4 is not supported on stage 1 or stage 2 "
        "and that register() does not refuse them by name"
    )
    assert not find(readme, "stage 1 serves the model"), (
        "a passage presents stage 1 as a build that serves this release"
    )


# @spec REG-DOC-001
def test_readme_defines_stage_2_with_its_commit(readme):
    assert find(readme, "stage 2", "bd06e77e05", "stage 1", "65546", "67294"), (
        "no passage defines stage 2 as stage 1 plus RFC 2 (#65546, #67294) at "
        "commit bd06e77e05"
    )
    assert find(
        readme, "bd06e77e05", "65546", "merged upstream", "33d6db79bc", "67294"
    ), "the stage 2 definition does not state that #65546 is merged upstream"
    assert find(readme, "bd06e77e05", "without", "/health_generate"), (
        "the stage 2 definition does not exclude #67294's /health_generate changes"
    )


# @spec REG-DOC-001
def test_readme_separates_pin_historical_record_and_current_qualification(readme):
    """Kept apart: the current pin (v0.5.0rc2 at 1f7a89a) and its tier 1 run
    with v0.2.0rc4, the historical record (5f1ca15 with v0.4.0b4,
    2026-12-08), the v0.2.0rc1 tier 1 qualification with v0.5.0rc1, tier 1
    passed again for v0.2.0rc2 in the tiers round on the release core, and
    the v0.2.0rc2 A40 round."""
    assert find(
        readme,
        "factory",
        "v0.5.0rc2 (`1f7a89a`), the current compatibility pin",
        "Tier 1 passed for v0.2.0rc4 with v0.5.0rc2",
        "#v020rc4-with-frontend-v050rc2",
        "qualified the factory for plugin v0.2.0rc1 with v0.5.0rc1",
        "passed again for v0.2.0rc2",
        "#acceptance-tiers-on-v020rc2-and-the-release-core",
        "#v020rc2-on-an-a40",
        "v0.4.0b4",
        "5f1ca15",
        "2026-12-08",
        "historical",
    ), (
        "no passage separates the current pin, the v0.2.0rc1 tier 1 "
        "qualification, the v0.2.0rc2 round and the historical 2026-12-08 record"
    )


# @spec REG-DOC-001
def test_readme_install_section_names_the_core_and_the_frontend(readme, repo_root):
    """A released vLLM is not enough: the install steps name the core with
    RFC 1 and RFC 2 and the frontend, each at its full commit, the frontend's
    being the test group's pin."""
    group = tomllib.loads((repo_root / "pyproject.toml").read_text())
    pins = group["dependency-groups"]["test"]
    commit = next(
        p.rpartition("@")[2] for p in pins if p.startswith("vllm-riva-frontend @")
    )
    install = section(readme, "Install and test")
    assert find(install, "released vLLM does not contain")
    assert find(
        install,
        "RFC 1",
        "RFC 2",
        "pdtgct/vllm",
        "fab1cba8362a36f888c1fccd2c4e9f6c5b881782",
    )
    assert find(install, "vllm-riva-frontend` v0.5.0rc2", commit)


# @spec REG-DOC-001
def test_readme_states_which_stage_2_routes_have_no_record(readme):
    covered = [
        p
        for p in find(
            readme,
            "exercised",
            "`StreamingRecognize`",
            "file route",
            "mixed concurrent traffic",
            "shutdown with open streams",
            "no stage 2 record",
        )
        if re.search(r"`Recognize`", p)
    ]
    assert covered, (
        "no passage states the stage 2 rounds' coverage (`StreamingRecognize` and "
        "`Recognize`) and the routes without a stage 2 record (file route, mixed "
        "concurrent traffic, shutdown with open streams)"
    )
    assert find(readme, "Riva Realtime WebSocket", "v0.2.0rc2", "#v020rc2-on-an-a40"), (
        "the Riva Realtime WebSocket's v0.2.0rc2 record is not cited"
    )
    assert not stale_realtime(readme), (
        "a passage lists the Riva Realtime WebSocket among routes with no "
        "stage 2 record"
    )
    assert not find(readme, "qualified for the current pair"), (
        "a passage says the factory is qualified for the current pair"
    )
    assert not find(readme, "Riva Realtime WebSocket", "qualified"), (
        "a passage pairs the Riva Realtime WebSocket with qualification"
    )


# @spec REG-DOC-001
def test_readme_names_neither_state_pool_draft_as_part_of_a_build(readme):
    """vllm#67374 and #67375 are the drafts the state layer replaces: no
    passage that defines stage 1 or stage 2 names them."""
    defining = [
        p
        for p in passages(readme)
        if re.search(r"\bstage [12]\b", p, re.I)
        and re.search(r"\bstage [12]\b[^.]*\b(is|adds|plus)\b", p, re.I)
    ]
    assert defining, "no passage defines a build"
    bad = [p for p in defining if "67374" in p or "67375" in p]
    assert not bad, "a build definition names #67374 or #67375:\n" + "\n".join(bad)


# @spec REG-DOC-001
def test_readme_defines_stage_2(readme):
    assert find(readme, "stage 2", "stage 1", "65546", "67294", "frontend"), (
        "no passage defines stage 2 as stage 1 plus RFC 2 (#65546, #67294) and a "
        "frontend endpoint plugin"
    )


CLAIM = re.compile(r"^(achieved|partly achieved|not met)\b", re.I)


def claims(evidence: str) -> list[str]:
    """Every acceptance claim in ``docs/evidence.md``: a passage that opens
    with its result."""
    return [p.lstrip("- ") for p in passages(evidence) if CLAIM.match(p.lstrip("- "))]


def historical_builds(evidence: str) -> list[str]:
    """The builds the evidence's Builds section marks historical: the name
    that opens each list item reading ``<name> (historical...``."""
    names = re.findall(r"^- ([^(\n]+?) \(historical", section(evidence, "Builds"), re.M)
    return [name.strip().lower() for name in names]


def marked_historical(claim: str, evidence: str) -> bool:
    """A claim is marked historical when it says so or names a build the
    Builds section marks historical."""
    text = claim.lower()
    return "historical" in text or any(b in text for b in historical_builds(evidence))


# @spec REG-DOC-002
def test_every_acceptance_claim_names_its_tier_build_and_revisions(evidence):
    found = claims(evidence)
    assert found, "docs/evidence.md has no acceptance claim"
    bad = []
    for claim in found:
        names_build = re.search(r"stage [12]\b", claim, re.I) is not None
        names_revision = re.search(r"\b[0-9a-f]{7,40}\b", claim) is not None
        if not re.search(r"\btier \d", claim, re.I):
            bad.append(f"no tier: {claim}")
        elif not names_revision:
            bad.append(f"no source revision: {claim}")
        elif not (names_build or marked_historical(claim, evidence)):
            bad.append(f"neither a stage 1/2 build nor marked historical: {claim}")
    assert not bad, "\n".join(bad)


# @spec REG-DOC-002
def test_claims_from_earlier_builds_are_marked_historical(evidence):
    """Evidence gathered on an earlier build (the state-pool build, the
    RFC 1 + RFC 2 integration build) is historical: each such claim says so
    or names a build that the Builds section marks historical."""
    assert "state-pool build" in historical_builds(evidence), historical_builds(
        evidence
    )
    for claim in claims(evidence):
        if re.search(r"stage [12]\b", claim, re.I):
            continue
        assert marked_historical(claim, evidence), claim


# @spec REG-DOC-002
def test_readme_states_no_acceptance_claim(readme):
    """Acceptance claims live in docs/evidence.md, not in the README."""
    found = claims(readme)
    assert not found, "the README carries acceptance claims:\n" + "\n".join(found)


FIGURE = re.compile(r"\d[\d,.]*\s*(%|ms\b|s\b|MiB\b|GiB\b)")


# @spec REG-DOC-004
def test_readme_states_expected_performance_and_links_the_evidence(readme):
    body = section(readme, "Expected performance")
    assert "docs/evidence.md" in body, "the section does not link docs/evidence.md"
    assert FIGURE.search(body), "the section states no measured figure"


# @spec REG-DOC-004
def test_every_readme_performance_figure_names_its_condition(readme):
    """Each passage with a measured figure names its tier, build and GPU, or
    links the docs/evidence.md entry that does."""
    bad = []
    for passage in passages(section(readme, "Expected performance")):
        if not FIGURE.search(passage):
            continue
        linked = re.search(r"docs/evidence\.md#[a-z0-9-]+", passage) is not None
        named = all(
            re.search(q, passage, re.I) for q in (r"\btier \d", r"stage [12]\b", r"A40")
        )
        if not (linked or named):
            bad.append(passage)
    assert not bad, "figures without their condition:\n" + "\n".join(bad)


# @spec REG-DOC-005
def test_readme_names_the_complete_audio_work_and_how_this_plugin_differs(readme):
    assert find(readme, "59827", "Sohaib-Ahmed21/vllm-nemotron-asr-plugin"), (
        "no passage names vllm#59827 and the offline plugin's repository"
    )
    assert find(readme, "59827", "complete", "stream"), (
        "no passage says #59827 serves complete audio and this plugin adds streaming"
    )


# @spec REG-DOC-005
def test_readme_lists_the_rfcs_and_their_prs_with_merge_status(readme):
    for number in ("65543", "65545", "9848"):
        assert number in readme, f"RFC issue {number} missing"
    assert "pstate-impl-20261122" in readme, "RFC 1's state-layer implementation"
    for number in ("67583", "65546", "67294", "65549", "9849"):
        assert number in readme, f"PR {number} missing"
    assert find(
        readme, "RFCs", "under review", "65546", "merged upstream", "33d6db79bc"
    ), "no passage says the RFCs are under review and #65546 is merged upstream"
    assert find(readme, "every other pull request", "not merged"), (
        "no passage says the other listed pull requests are not merged"
    )
    assert not find(readme, "none is merged"), "a blanket 'none is merged' remains"


# @spec REG-DOC-005
def test_readme_says_what_the_frontend_serves(readme):
    assert find(
        readme, "vllm-riva-frontend", "StreamingRecognize", "Recognize", "file"
    ), "no passage says the frontend serves streams and files"


# @spec REG-DOC-003
def test_manual_states_the_unguarded_core_risks_of_vllm_67151(manual):
    assert find(manual, "67151", "beam", "max_model_len", "untrusted"), (
        "no passage states that without vllm#67151 the guards are inactive, beam "
        "search can issue up to n × max_model_len engine requests per upload, "
        "and the route must not be exposed to untrusted clients"
    )
    assert find(manual, "67151", "per beam"), (
        "the beam-search bound does not say one request per beam per pass"
    )


# @spec REG-DOC-003
def test_manual_states_the_partial_text_endings_without_67144_and_67151(manual):
    assert find(manual, "67144", "error", "abort", "partial text", "200"), (
        "no passage states that without vllm#67144 a file ending in error or "
        "abort returns partial text with HTTP 200"
    )
    assert find(manual, "67151", "length", "partial text", "200"), (
        "no passage states that without vllm#67151 a file ending in a "
        "server-caused length returns partial text with HTTP 200"
    )


# @spec REG-DOC-003
def test_manual_limits_state_how_stage_1_realtime_refuses_a_stream(manual):
    """On stage 1, core's ``/v1/realtime`` sends ``session.created`` when it
    accepts the connection, so a stream core cannot admit (``active_limit``
    or ``engine_paused``) is refused only at the first commit, as an
    ``error`` event with ``code`` ``processing_error`` naming the reason."""
    limits = section(manual, "Limits and the support boundary")
    assert find(
        limits,
        "session.created",
        "first commit",
        "error",
        "processing_error",
        "active_limit",
        "engine_paused",
    ), (
        "the Limits section has no passage stating that stage 1's /v1/realtime "
        "refuses a stream it cannot admit (active_limit or engine_paused) only at "
        "the first commit, as an error event with code processing_error naming "
        "the reason"
    )


# @spec REG-DOC-006
def test_manual_builds_section_gives_each_build_with_its_commit(manual):
    builds = section(manual, "Builds and compatibility")
    stage_1 = [p for p in passages(builds) if re.search(r"stage 1", p, re.I)]
    assert any("9503e3b878" in p and "state_group_layouts" in p for p in stage_1), (
        "the stage 1 build is not given with its commit"
    )
    rows = [line for line in builds.splitlines() if line.startswith("| Stage 2")]
    assert rows, "the stage 2 build is not given"
    assert "bd06e77e058fc7baf019087e119d9a5b37551423" in rows[0], rows[0]
    assert "33d6db79bc" in rows[0] and "merged upstream" in rows[0], rows[0]
    assert "/health_generate" in rows[0] and "without" in rows[0], rows[0]
    assert find(builds, "stage 2", "stage 1", "65546", "67294", "frontend"), (
        "the stage 2 build is not defined as stage 1 plus RFC 2 and a frontend"
    )


# @spec REG-DOC-006
def test_manual_builds_section_separates_pin_historical_record_and_qualification(
    manual,
):
    builds = section(manual, "Builds and compatibility")
    assert find(
        builds,
        "factory",
        "paired with `vllm-riva-frontend` v0.5.0rc2",
        "current compatibility pin (`1f7a89a`)",
        "Tier 1 passed for v0.2.0rc4 with it",
        "#v020rc4-with-frontend-v050rc2",
        "qualified for the pair `v0.2.0rc1` with `v0.5.0rc1`",
        "tier 1 on CPU",
        "passed again for v0.2.0rc2",
        "#acceptance-tiers-on-v020rc2-and-the-release-core",
        "#v020rc2-on-an-a40",
        "historical qualification record",
        "v0.4.0b4",
        "5f1ca15",
        "2026-12-08",
    ), (
        "the builds section does not separate the current pin, the v0.2.0rc1 "
        "tier 1 qualification, the v0.2.0rc2 round and the historical "
        "2026-12-08 record"
    )
    assert not find(manual, "qualified for the current pair"), (
        "a passage says the factory is qualified for the current pair"
    )
    assert not stale_realtime(manual), (
        "a passage lists the Riva Realtime WebSocket among routes with no "
        "stage 2 record"
    )


# @spec REG-DOC-006
def test_manual_install_offers_no_historical_core_with_the_release_plugin(manual):
    install = section(manual, "Installation")
    assert "to reproduce the recorded measurements" not in install
    assert install.count("git checkout ") == 1, "one core checkout only"


# @spec SESS-FAC-008
def test_evidence_records_tier_1_for_the_rc1_pair(evidence):
    record = section(evidence, "Tier 1 on plugin `v0.2.0rc1` with frontend `v0.5.0rc1`")
    assert "6cd0a5c9e22971b560363959ed207922e72bcd7b" in record
    assert find(record, "Achieved", "tier 1", "SESS-FAC-007", "none skipped")
    assert find(record, "GPU rounds", "historical")


# @spec REG-DOC-006
def test_manual_installs_the_plugin_at_the_release_tag(manual):
    tag = "v0.2.0rc4"
    install = section(manual, "Installation")
    assert f"vllm-nemotron-asr-streaming-plugin.git@{tag}" in install, (
        "the installation does not pin the plugin at the release tag"
    )
    assert "plugin.git@main" not in manual, "the manual installs the plugin from main"


# @spec REG-DOC-006
def test_quickstart_installs_the_plugin_at_the_release_tag(quickstart):
    tag = "v0.2.0rc4"
    assert f"vllm-nemotron-asr-streaming-plugin.git@{tag}" in quickstart, (
        "the quick start's install command does not pin the plugin release tag"
    )
    assert "plugin.git@main" not in quickstart, "the quick start installs from main"
    rows = [ln for ln in quickstart.splitlines() if ln.startswith("| This plugin")]
    assert rows and tag in rows[0], "the revision table does not name the release tag"


# @spec REG-DOC-006
def test_manual_opening_names_the_release_and_its_core(manual):
    opening = manual.split("\n## ", 1)[0]
    assert "vllm-nemotron-asr-streaming` v0.2.0rc4" in opening
    assert "fab1cba8362a36f888c1fccd2c4e9f6c5b881782" in opening
    assert "at `main`" not in opening


# @spec REG-DOC-006, REG-002
def test_manual_startup_failure_entry_gives_the_core_checks_message(manual):
    builds = section(manual, "Builds and compatibility")
    message = (
        "requires a vLLM build with RFC 1's state layer and vllm#67583's "
        "model-state hooks"
    )
    assert any(
        "register()" in line and message in line for line in builds.splitlines()
    ), "no startup-failure entry gives register()'s refusal with its message"


# --------------------------------------------------------------------------
# Serve command (REG-ENG-007) and the serving guidance in the manual
# (REG-ENG-010)
# --------------------------------------------------------------------------


def serve_command(readme: str) -> str:
    """The first fenced block that runs ``vllm serve``, continuation lines
    joined."""
    blocks = re.findall(r"```[a-z]*\n(.*?)```", readme, flags=re.S)
    commands = [b for b in blocks if "vllm serve" in b]
    assert commands, "README has no `vllm serve` command"
    return re.sub(r"\\\s*\n\s*", " ", commands[0])


def flag_value(command: str, flag: str) -> str | None:
    match = re.search(rf"{re.escape(flag)}[ =](\S+)", command)
    return match.group(1) if match else None


# @spec REG-ENG-007
def test_readme_serve_command_shows_every_required_flag(readme):
    command = serve_command(readme)
    for flag in (
        "--dtype float32",
        "--config-format nemotron_asr_streaming",
        "--tokenizer-mode nemotron_asr_streaming",
    ):
        assert flag in command, f"{flag} missing from: {command}"
    assert flag_value(command, "--max-model-len") == "77000", command
    assert flag_value(command, "--max-num-seqs") == "64", command


# @spec REG-ENG-007
def test_readme_serve_command_sets_no_runner_or_scheduling_flag(readme):
    """The plain command: no runner flag and no scheduling flag, so core's
    defaults apply (the hook configuration's segment graphs, REG-ENG-012, and
    asynchronous scheduling). ``--enforce-eager`` is a reference configuration
    the manual documents, never the default."""
    command = serve_command(readme)
    for flag in (
        "--enforce-eager",
        "--compilation-config",
        "--no-async-scheduling",
        "--async-scheduling",
    ):
        assert flag not in command, f"{flag} in: {command}"
    # Any ``-cc`` form (``-cc.x``, ``-cc {}``, ``-cc=...``) or ``-O<n>`` level.
    assert not re.search(r"(?<![\w-])-cc(?![\w-])|(?<![\w-])-cc\.", command), command
    assert not re.search(r"(?<![\w-])-O\s*=?\s*\d", command), command


# @spec REG-ENG-007
def test_readme_serve_command_serves_the_defaults(readme):
    """No geometry, no served set and no segment-arm override: the card's
    default geometry (320 ms) and the default arms."""
    command = serve_command(readme)
    for key in (
        "num_lookahead_tokens",
        "supported_num_lookahead_tokens",
        "encoder_execution_arm",
        "decode_dispatch_arm",
    ):
        assert key not in command, f"{key} in: {command}"


# @spec REG-ENG-007
def test_readme_serve_command_sets_no_multimodal_processor_cache_size(readme):
    """The plugin sets the size itself (REG-ENG-037), so the command does not."""
    command = serve_command(readme)
    assert "--mm-processor-cache-gb" not in command, command
    assert "mm_processor_cache_gb" not in command, command


# @spec REG-ENG-039
def test_readme_says_the_plugin_turns_the_multimodal_processor_cache_off(readme):
    assert find(
        section(readme, "Serve"),
        "multimodal processor cache",
        "off",
        "--mm-processor-cache-gb",
        "no effect",
        "repeated multimodal item",
        "streaming audio",
        "IPC reuse",
    ), (
        "no passage beside the serve command states that the plugin turns the "
        "multimodal processor cache off, that --mm-processor-cache-gb has no "
        "effect, why, and that no processor or IPC reuse occurs"
    )


# @spec REG-ENG-007
def test_readme_serve_command_turns_on_no_refused_setting(readme):
    """``--no-enable-prefix-caching`` may be omitted (core resolves it off for
    this model); an unset ``--async-scheduling`` resolves to asynchronous
    scheduling (on), which the plugin accepts; nothing turns on a
    setting REG-ENG-001 to REG-ENG-005 refuses."""
    command = serve_command(readme)
    for refused in (
        " --async-scheduling",
        " --enable-prefix-caching",
        "--speculative-config",
        "--kv-transfer-config",
        "--enable-dbo",
        "--enable-sleep-mode",
        "--fault-tolerance-config",
        "--enable-fault-tolerance",
        "--enable-elastic-ep",
        "--tensor-parallel-size",
        "--pipeline-parallel-size",
        "--data-parallel-size",
    ):
        assert refused not in command, f"{refused} in: {command}"


# @spec REG-ENG-007
def test_readme_serve_command_leaves_chunked_prefill_and_the_budget_to_core(readme):
    """The command sets neither chunked-prefill flag nor a token budget: core
    resolves both (REG-ENG-034)."""
    command = serve_command(readme)
    for flag in (
        "--enable-chunked-prefill",
        "--no-enable-chunked-prefill",
        "--max-num-batched-tokens",
    ):
        assert flag not in command, f"{flag} in: {command}"


# @spec REG-ENG-007
def test_readme_names_the_verified_max_num_seqs_and_no_interim_value(readme):
    """The ``--max-num-seqs`` value is the one tier 2's serving checks verified
    (a passage naming tier 2 and the value); the README marks nothing interim."""
    value = flag_value(serve_command(readme), "--max-num-seqs")
    assert value == "64"
    assert find(readme, "--max-num-seqs", "tier 2", value), (
        f"no passage says tier 2 verified --max-num-seqs {value}"
    )
    assert not find(readme, "--max-num-seqs", "interim"), "interim value is retired"


# @spec REG-ENG-007
def test_readme_calls_enforce_eager_a_reference_and_states_no_latency_tier(readme):
    assert find(readme, "--enforce-eager", "reference configuration"), (
        "the README does not call --enforce-eager a reference configuration"
    )
    assert find(readme, "no latency tier", "asynchronous"), (
        "the README does not say that no latency tier is met for asynchronous scheduling"
    )


def _number(value: int) -> str:
    """A regex matching ``value`` with or without thousands separators."""
    text = str(value)
    if len(text) <= 3:
        return rf"\b{text}\b"
    return rf"\b{text[:-3]}[,  ]?{text[-3:]}\b"


def find_re(text: str, *patterns: str) -> list[str]:
    return [p for p in passages(text) if all(re.search(q, p, re.I) for q in patterns)]


# @spec REG-ENG-010
def test_readme_links_the_serving_guidance_beside_its_serve_command(readme):
    assert "docs/manual.md#serving-configurations" in section(readme, "Serve"), (
        "the README's Serve section does not link the manual's serving configurations"
    )


# @spec REG-ENG-010
def test_manual_says_how_num_lookahead_tokens_selects_another_geometry(manual):
    found = find_re(
        manual,
        r"num_lookahead_tokens",
        r"--hf-overrides",
        r"\b0\b",
        r"\b1\b",
        r"\b6\b",
        r"\b13\b",
    )
    assert found, (
        "no passage says that num_lookahead_tokens in --hf-overrides selects "
        "0, 1, 6 or 13"
    )


# @spec REG-ENG-010
def test_manual_says_max_model_len_does_not_bound_a_stream(manual):
    """On the release core ``--max-model-len`` bounds no stream's length,
    a file streamed through ``transcribe_file`` included; the 600 s sizing
    of core's file route is historical."""
    assert find_re(
        manual,
        r"release core",
        r"`--max-model-len` does not bound",
        r"transcribe_file",
        r"\b143\b",
    ), (
        "no passage states that on the release core --max-model-len bounds no "
        "stream or transcribe_file file, with the plugin's floor of 143"
    )
    assert find_re(
        manual, r"sized `--max-model-len`", r"core's transcription route", r"historical"
    ), "the 600 s sizing of core's file route is not marked historical"
    assert not find_re(manual, r"holds a 600 s file"), (
        "a passage says --max-model-len holds a 600 s file"
    )


# @spec REG-ENG-010
def test_manual_scopes_superlinear_segment_graph_memory_to_enforce_eager(manual):
    assert find_re(
        manual,
        r"--enforce-eager",
        r"--max-num-seqs",
        r"faster than linear|super-?linear|more than linear",
    ), (
        "no passage says that, under --enforce-eager, segment-graph memory grows "
        "faster than linearly with --max-num-seqs"
    )
    assert find_re(manual, r"about linearly", r"startup"), (
        "no passage says the serve command's retained memory grows about linearly"
    )


# @spec REG-ENG-010
def test_manual_names_the_eager_arm_overrides_and_their_runner(manual):
    assert find(
        manual,
        "encoder_execution_arm",
        "eager",
        "decode_dispatch_arm",
        "dense-eager",
        "--enforce-eager",
    ), "no passage names the eager-arm overrides with the --enforce-eager they require"


# @spec REG-ENG-010
def test_manual_names_the_compiled_default_encoder_and_the_uncompiled_override(manual):
    """The compiled default encoder, said to run under the serve command (no
    ``--enforce-eager`` needed), its startup compile of a singleton frame and
    one batch-dynamic frame, and the override that selects the uncompiled
    graphed encoder."""
    found = find(manual, '{"encoder_execution_arm": "eager-graphed"}')
    assert found, "the manual gives no override selecting the uncompiled encoder"
    assert find_re(manual, r"default encoder", r"dense-graphed", r"compiles"), (
        "no passage says the default encoder is the compiled dense-graphed"
    )
    assert find_re(manual, r"compiled", r"serve command", r"--enforce-eager"), (
        "no passage says the compiled encoder runs under the serve command"
    )
    assert find_re(manual, r"singleton frame", r"batch-dynamic frame", r"startup"), (
        "no passage says the compiled encoder compiles two frames at startup"
    )
    assert not find_re(
        manual, r"compiled[^.]*dense-graphed[^.]*(also )?needs?[^.]*--enforce-eager"
    ), "the manual still says the compiled encoder needs --enforce-eager"


# @spec REG-ENG-010
def test_manual_says_a_fixed_kv_cache_budget_must_leave_room_for_graphs(manual):
    assert find_re(manual, r"--kv-cache-memory-bytes", r"segment.graph"), (
        "no passage says a fixed --kv-cache-memory-bytes must leave room for the "
        "segment graphs"
    )


# --------------------------------------------------------------------------
# Chunked prefill and the token budget (REG-DOC-007, REG-DOC-008)
#
# Each statement is judged by a matcher function; the wording fixtures after
# the document tests run the same matchers on passages that must and must not
# count as the statement.
# --------------------------------------------------------------------------

#: A passage naming chunked prefill, by name or by its flags.
CHUNKED = r"chunked prefill|--(no-)?enable-chunked-prefill"
#: Chunked prefill turned on, in a passage's words. ``--no-enable-...`` does
#: not contain ``--enable-...``.
CHUNKED_ON = r"chunked prefill (is |stays |left |turned )?on\b|--enable-chunked-prefill"
#: Chunked prefill turned off, in a passage's words.
CHUNKED_OFF = (
    r"chunked prefill (is |was |stays |left |turned )?off\b|without chunked prefill"
    r"|turn(s|ing|ed)? (chunked prefill off|off chunked prefill)"
    r"|disabl\w+ chunked prefill|--no-enable-chunked-prefill"
)
#: ``max_num_seqs × max_model_len`` in code or flag spelling.
SEQS_TIMES_LEN = r"max[_-]num[_-]seqs`?\s*(×|x|\*)\s*`?(--)?max[_-]model[_-]len"
#: Words that deny or withdraw what follows them in a sentence.
_DENIAL = r"\b(?:not|never|no|off|ignor\w*|regardless|\w+n't)\b"


def _within(pattern: str) -> str:
    """``pattern`` reached within one sentence with no denial on the way."""
    return rf"(?:(?!{_DENIAL})[^.])*{pattern}"


#: Chunked prefill on by default, with no denial between the two.
ON_BY_DEFAULT = r"chunked prefill" + _within(r"\bon by default")
#: Rising to ``--max-model-len``.
RISE = r"\b(?:ris|rais)\w*\b[^.]*--max-model-len"
#: The unset budget's rise to ``--max-model-len`` named as what does not
#: happen.
INSTEAD_OF_RISING = r"\b(instead of|rather than)\b[^.]*" + RISE
#: The budget core's ``EngineArgs`` resolves for the entry point, device and
#: performance mode, with none of the three denied.
CORE_DEFAULT = (
    r"EngineArgs"
    + _within(r"entry point")
    + _within(r"\bdevice")
    + _within(r"performance mode")
)


def sentences(passage: str) -> list[str]:
    """A passage's sentences (a period, then a space and a capital, a code
    span or a bracket, ends one)."""
    return re.split(r"(?<=[.!?])\s+(?=[A-Z`(\[])", passage)


def serving(manual: str) -> str:
    return section(manual, "Serving configurations")


def unset_budget_statements(text: str) -> list[str]:
    """Passages stating that with chunked prefill on an unset
    ``--max-num-batched-tokens`` keeps core's ``EngineArgs`` budget for the
    entry point, device and performance mode, capped at ``max_num_seqs ×
    max_model_len``, instead of rising to ``--max-model-len``. A passage in
    which a sentence says the budget rises to ``--max-model-len`` neither as
    what does not happen nor with chunked prefill off does not count."""

    def rises(sentence: str) -> bool:
        return bool(
            re.search(RISE, sentence, re.I)
            and not re.search(INSTEAD_OF_RISING, sentence, re.I)
            and not re.search(CHUNKED_OFF, sentence, re.I)
        )

    return [
        p
        for p in find_re(
            text,
            r"\bunset\b",
            CHUNKED_ON,
            r"--max-num-batched-tokens",
            CORE_DEFAULT,
            SEQS_TIMES_LEN,
            INSTEAD_OF_RISING,
        )
        if not any(rises(s) for s in sentences(p))
    ]


MEMORY_FIGURE = re.compile(r"\d[\d,.]*\s*(GiB|MiB|GB|MB)\b")
#: A measurement that did not record its chunked-prefill setting, said so.
CHUNKED_UNRECORDED = (
    r"chunked prefill (setting )?(was )?not recorded"
    r"|did not record (its|the) chunked-prefill setting"
)


def memory_attribution_faults(text: str) -> list[str]:
    """Sentences that report a memory figure without stating the
    chunked-prefill setting it was measured with (on or off, in the sentence
    itself, a leading condition such as "With chunked prefill off," included)
    or that the measurement did not record it,
    and sentences reporting the historical measurement (a 77,000-token budget
    on core ``9503e3b878``, measured with chunked prefill off) that do not
    attribute it to chunked prefill off. An explicit budget, 77,000 tokens
    included, may be measured with chunked prefill on."""
    faults = []
    for p in passages(text):
        for s in sentences(p):
            if not MEMORY_FIGURE.search(s):
                continue
            on = re.search(CHUNKED_ON, s, re.I)
            off = re.search(CHUNKED_OFF, s, re.I)
            unrecorded = re.search(CHUNKED_UNRECORDED, s, re.I)
            if not (on or off or unrecorded):
                faults.append(s)
            elif (
                "9503e3b878" in s
                and "77,000-token budget" in s
                and (not off or re.search(r"9503e3b878[^.,;]*" + CHUNKED_ON, s, re.I))
            ):
                faults.append(s)
    return faults


#: Names of the token budget.
_BUDGET = r"(token budget|--max-num-batched-tokens|max_num_batched_tokens)"
#: A verb relating ``--max-model-len`` and the budget, in either order.
_RELATION = re.compile(
    r"\b(sets?|setting|raise[sd]?|raising|rises?|rising|rose|determine[sd]?"
    r"|determining|equals?|equal to)\b",
    re.I,
)
#: The budget *is* ``--max-model-len`` or a number (not denied).
_COPULA = re.compile(
    _BUDGET + r"`?\s+(is|are|becomes)\s+(?!not\b|never\b)"
    r"(set to |raised to |at least )?(`?--max-model-len|\d)",
    re.I,
)
#: A denial directly before a relation (``never raises``, ``does not set``).
_NEGATED = re.compile(r"\b(not|never|no longer|\w+n't)\s+(\w+\s+)?$", re.I)
#: ``It`` or ``this`` standing for ``--max-model-len`` in a passage that names
#: it.
_PRONOUN_CLAIM = re.compile(
    r"\b(it|this) (also )?(sets?|raises?|determines?)\b[^.]*" + _BUDGET, re.I
)
#: Chunked prefill off as the claim's own condition: leading the sentence
#: (``With chunked prefill off,``, ``With --no-enable-chunked-prefill``,
#: ``Turning chunked prefill off``) or closing it (``... only when chunked
#: prefill is off``). ``unless ... off`` and a mention of off elsewhere in the
#: sentence are not conditions of the claim.
_OFF = r"(chunked prefill (is |turned )?off|`?--no-enable-chunked-prefill`?)(?![\w-])"
_OFF_CONDITION = re.compile(
    rf"^(only\s+)?((with|when|if|once)\s+{_OFF}|turning chunked prefill off\b)"
    rf"|\b(only\s+)?(with|when|if|once)\s+{_OFF}\W*$",
    re.I,
)


def _relates_budget(sentence: str) -> bool:
    """``sentence`` names ``--max-model-len`` and the token budget and
    relates them by a relation that is not denied."""
    if "--max-model-len" not in sentence or not re.search(_BUDGET, sentence, re.I):
        return False
    if _COPULA.search(sentence):
        return True
    return any(
        not _NEGATED.search(sentence[: m.start()]) for m in _RELATION.finditer(sentence)
    )


def budget_claims(text: str) -> list[str]:
    """Sentences that say ``--max-model-len`` sets, raises, determines or is
    the token budget (in either order, or through ``it`` in a passage naming
    it), not denied, other than under chunked prefill off as the claim's own
    condition."""
    return [
        s
        for p in passages(text)
        if "--max-model-len" in p
        for s in sentences(p)
        if (_relates_budget(s) or _PRONOUN_CLAIM.search(s))
        and not _OFF_CONDITION.search(s.strip())
    ]


# @spec REG-DOC-007
def test_manual_says_chunked_prefill_is_off_and_refused(manual):
    """On the release core chunked prefill is off for this model and core
    refuses ``--enable-chunked-prefill`` with its own message."""
    assert find_re(
        serving(manual),
        r"chunked prefill is off for this model",
        r"refuses\s+(an explicit\s+)?`--enable-chunked-prefill`",
        r"enable_chunked_prefill is not supported for this model",
    ), (
        "the Serving configurations section does not say that chunked prefill "
        "is off for this model and that core refuses --enable-chunked-prefill"
    )


# @spec REG-DOC-007
def test_manual_says_an_unset_budget_keeps_cores_default(manual):
    """With chunked prefill on, an unset ``--max-num-batched-tokens`` keeps
    the budget core's ``EngineArgs`` resolves for the entry point, device and
    performance mode, capped at ``max_num_seqs × max_model_len``, instead of
    rising to ``--max-model-len``."""
    assert unset_budget_statements(serving(manual)), (
        "no passage says that with chunked prefill on an unset "
        "--max-num-batched-tokens keeps core's EngineArgs budget for the entry "
        "point, device and performance mode, capped at max_num_seqs × "
        "max_model_len, instead of rising to --max-model-len"
    )


# @spec REG-DOC-007
def test_manual_says_what_turning_chunked_prefill_off_does(manual):
    """Off: an unset budget rises to at least ``--max-model-len``, an explicit
    one below it is rejected, and core sizes its per-token buffers from it."""
    assert find_re(
        serving(manual),
        CHUNKED_OFF,
        r"at least `?--max-model-len",
        r"reject",
        r"per-token buffer",
    ), (
        "no passage says that turning chunked prefill off raises an unset budget "
        "to at least --max-model-len, rejects an explicit budget below it and "
        "sizes core's per-token buffers from it"
    )


# @spec REG-DOC-007
def test_manual_says_cores_incorrect_output_warning_does_not_apply(manual):
    assert find_re(
        serving(manual),
        r"warning",
        r"incorrect output",
        r"does not apply|do(es)? not affect|not apply",
        CHUNKED,
    ), (
        "no passage says that core's warning that disabling chunked prefill may "
        "give incorrect outputs does not apply to this model"
    )


# @spec REG-DOC-007
def test_manual_says_a_larger_max_num_seqs_needs_an_explicit_budget(manual):
    assert find_re(
        serving(manual),
        CHUNKED_ON,
        r"--max-num-seqs",
        r"--max-num-batched-tokens",
        r"at least `?--max-num-seqs",
    ), (
        "no passage says that with chunked prefill on a --max-num-seqs above the "
        "token budget needs an explicit --max-num-batched-tokens of at least "
        "--max-num-seqs"
    )


# @spec REG-DOC-007
def test_manual_names_the_chunked_prefill_setting_of_each_memory_cost(manual):
    """Each passage of the section that reports a measured memory cost says
    whether chunked prefill was on or off (or that the measurement did not
    record it), and each measurement with a
    77,000-token budget (chunked prefill off) says chunked prefill was off in
    its own sentence. No particular measurement need be reported."""
    faults = memory_attribution_faults(serving(manual))
    assert not faults, (
        "memory costs without their chunked-prefill setting:\n" + "\n".join(faults)
    )


# @spec REG-DOC-008
def test_readme_does_not_say_max_model_len_raises_the_budget(readme):
    """Only turning chunked prefill off makes ``--max-model-len`` raise the
    token budget; a sentence that ties the two says chunked prefill is off."""
    bad = budget_claims(readme)
    assert not bad, (
        "the README says --max-model-len sets or raises the token budget:\n"
        + "\n".join(bad)
    )


# @spec REG-DOC-008
def test_readme_links_the_manual_for_the_token_budget(readme):
    assert find(readme, "token budget", "docs/manual.md#serving-configurations"), (
        "no README passage links the manual's Serving configurations section "
        "for the token budget"
    )


# --------------------------------------------------------------------------
# Wording fixtures for the matchers above
# --------------------------------------------------------------------------

_ON_BY_DEFAULT_WORDING = {
    "Chunked prefill is on by default for this model.": True,
    "For this model, chunked prefill is on by default; turn it off with "
    "`--no-enable-chunked-prefill`.": True,
    "Chunked prefill is not on by default.": False,
    "Chunked prefill is off by default, and prefix caching is on by default.": False,
    "Core turns chunked prefill on for this model.": False,
}


@pytest.mark.parametrize("text", list(_ON_BY_DEFAULT_WORDING))
# @spec REG-DOC-007
def test_on_by_default_wording(text):
    assert bool(find_re(text, ON_BY_DEFAULT)) is _ON_BY_DEFAULT_WORDING[text]


_UNSET_BUDGET_WORDING = {
    "With chunked prefill on, an unset `--max-num-batched-tokens` keeps the budget "
    "core's `EngineArgs` resolves for the entry point, device and performance "
    "mode, capped at `max_num_seqs × max_model_len`, instead of rising to "
    "`--max-model-len`.": True,
    "With chunked prefill on, an unset `--max-num-batched-tokens` keeps the budget "
    "core's `EngineArgs` resolves for the entry point, device and performance "
    "mode, capped at `max_num_seqs × max_model_len`, rather than raising it to "
    "`--max-model-len`. Turning chunked prefill off raises an unset budget to at "
    "least `--max-model-len`.": True,
    # the budget rises, and the alternative is what does not happen
    "With chunked prefill on, an unset `--max-num-batched-tokens` rises to "
    "`--max-model-len` rather than keeping the budget core's `EngineArgs` "
    "resolves for the entry point, device and performance mode, capped at "
    "`max_num_seqs × max_model_len`.": False,
    # the device and performance mode are ignored
    "With chunked prefill on, an unset `--max-num-batched-tokens` keeps core's "
    "`EngineArgs` budget for the entry point, ignoring the device and "
    "performance mode, capped at `max_num_seqs × max_model_len`, instead of "
    "rising to `--max-model-len`.": False,
    # a second sentence says the budget rises anyway
    "With chunked prefill on, an unset `--max-num-batched-tokens` keeps the budget "
    "core's `EngineArgs` resolves for the entry point, device and performance "
    "mode, capped at `max_num_seqs × max_model_len`, instead of rising to "
    "`--max-model-len`. In practice it rises to `--max-model-len`.": False,
    # not about an unset budget
    "With chunked prefill on, `--max-num-batched-tokens` keeps the budget core's "
    "`EngineArgs` resolves for the entry point, device and performance mode, "
    "capped at `max_num_seqs × max_model_len`, instead of rising to "
    "`--max-model-len`.": False,
    # chunked prefill off
    "With chunked prefill off, an unset `--max-num-batched-tokens` keeps the "
    "budget core's `EngineArgs` resolves for the entry point, device and "
    "performance mode, capped at `max_num_seqs × max_model_len`, instead of "
    "rising to `--max-model-len`.": False,
}


@pytest.mark.parametrize("text", list(_UNSET_BUDGET_WORDING))
# @spec REG-DOC-007
def test_unset_budget_wording(text):
    assert bool(unset_budget_statements(text)) is _UNSET_BUDGET_WORDING[text]


_MEMORY_WORDING = {
    "With chunked prefill off and a 77,000-token budget, the server reported "
    "13.67 GiB less available KV cache memory than with chunked prefill on and a "
    "2048-token budget.": True,
    "With chunked prefill on, the server reported 31.2 GiB of available KV cache "
    "memory.": True,
    "The plugin keeps the carrier width whatever the chunk size.": True,
    # an explicit 77,000-token budget measured with chunked prefill on
    "With chunked prefill on and a 77,000-token budget, we measured 20 GiB of "
    "memory.": True,
    # the historical measurement, attributed off
    "With chunked prefill off, core `9503e3b878` with a 77,000-token budget "
    "reported 13.67 GiB less available KV cache memory.": True,
    # a measurement that did not record its setting, said so
    "Under `--enforce-eager` at 64 rows, 160 ms retained 1.8 GiB (unpublished "
    "measurement; chunked prefill not recorded).": True,
    # the historical measurement may not be called unrecorded
    "Core `9503e3b878` with a 77,000-token budget reported 13.67 GiB less "
    "available KV cache memory (chunked prefill not recorded).": False,
    # neither setting named
    "Core `9503e3b878` with a 77,000-token budget reported 13.67 GiB less "
    "available KV cache memory than core `cbf13fed4a` with chunked prefill and a "
    "2048-token budget.": False,
    # a mention of chunked prefill in another sentence of the passage
    "Without chunked prefill, which this model does not use, core raises the "
    "budget. At 320 ms a server with a 77,000-token budget reported 13.67 GiB "
    "less available KV cache memory.": False,
    # the historical measurement attributed on
    "With chunked prefill on, core `9503e3b878` with a 77,000-token budget left "
    "13.67 GiB less available KV cache memory.": False,
    # one attributed and one unattributed figure sentence in a passage
    "With chunked prefill on, the server reported 31.2 GiB of available KV cache "
    "memory. The eager arm adds 0.4 GiB.": False,
}


@pytest.mark.parametrize("text", list(_MEMORY_WORDING))
# @spec REG-DOC-007
def test_memory_attribution_wording(text):
    assert (not memory_attribution_faults(text)) is _MEMORY_WORDING[text]


_BUDGET_CLAIM_WORDING = {
    "`--max-model-len` never raises the token budget with chunked prefill on.": True,
    "`--max-model-len` does not set the token budget.": True,
    "With `--no-enable-chunked-prefill`, `--max-model-len` raises an unset token "
    "budget to at least its value.": True,
    "Turning chunked prefill off makes `--max-model-len` raise the token budget.": True,
    "At that lookahead, `--max-model-len 77000` holds a 600 s file. The token "
    "budget is core's ([manual](docs/manual.md#serving-configurations)).": True,
    "With chunked prefill off, an unset token budget rises to at least "
    "`--max-model-len`.": True,
    "`--max-model-len` raises the token budget with chunked prefill on.": False,
    # the off flag elsewhere in the passage does not condition the claim
    "`--max-model-len 77000` holds a 600 s file. It also raises core's token "
    "budget to 77,000. Pass `--no-enable-chunked-prefill` to turn chunked "
    "prefill off.": False,
    "`--max-model-len` also sets `--max-num-batched-tokens`.": False,
    # the off flag elsewhere in the sentence does not condition the claim
    "With chunked prefill on, `--max-model-len` raises the token budget; "
    "`--no-enable-chunked-prefill` is optional.": False,
    "Core sets the token budget to `--max-model-len`.": False,
    "The token budget is raised to `--max-model-len 77000`.": False,
    "With `--max-model-len 77000` the token budget is 77,000.": False,
    "`--max-model-len` determines the token budget.": False,
    # an exception is not the claim's condition
    "`--max-model-len` raises the token budget unless chunked prefill is off.": False,
}


@pytest.mark.parametrize("text", list(_BUDGET_CLAIM_WORDING))
# @spec REG-DOC-008
def test_budget_claim_wording(text):
    assert (not budget_claims(text)) is _BUDGET_CLAIM_WORDING[text]


# --------------------------------------------------------------------------
# Stale v0.2.0rc2 claims, rejected document-wide
# --------------------------------------------------------------------------

STALE_DOCUMENTS = (
    "README.md",
    "docs/quickstart.md",
    "docs/manual.md",
    "docs/evidence.md",
    "docs/compatibility.md",
    "docs/high-level-design.md",
)


# @spec REG-DOC-001, REG-DOC-007
@pytest.mark.parametrize("name", STALE_DOCUMENTS)
def test_no_document_makes_a_stale_release_claim(repo_root, name):
    found = stale_claims((repo_root / name).read_text())
    assert not found, f"{name} makes claims v0.2.0rc2 contradicts:\n" + "\n".join(found)


#: One sentence per claim family, appended outside the canonical paragraphs.
STALE_MUTATIONS = {
    "realtime without a record": "The Riva Realtime WebSocket has no stage 2 record.",
    "only round historical": "The only A40 stage 2 round is historical.",
    "chunked prefill on by default": "Chunked prefill is on by default for this model.",
    "qualified for the current pair": "The factory is qualified for the current pair.",
    "max-model-len holds a file": "`--max-model-len 77000` holds a 600 s file.",
    "max-model-len holds the longest file": (
        "Send files to a server whose `--max-model-len` holds the longest file."
    ),
    "raise max-model-len with the file": (
        "For long files, raise `--max-model-len` with the duration."
    ),
    "core stops a file at max-model-len": (
        "Core stops a file request at the `--max-model-len`."
    ),
    "done whatever the finish reason": (
        "Core sends `transcription.done` whatever the finish reason."
    ),
    "stage 1 serves the release": "Stage 1 serves the model alone.",
    "no tier on the release core": "No acceptance tier has run on the release core.",
    "tier 1 not rerun for rc2": "Tier 1 is not rerun for v0.2.0rc2.",
    "transaction graphs unmeasured at 80 ms": (
        "Transaction graphs are measured at 160 ms and not yet at 80 ms."
    ),
    "no tier record on input-driven streams": (
        "The release configuration had no acceptance-tier run."
    ),
    "tiers not yet rerun": "The tiers are not yet rerun.",
}


@pytest.mark.parametrize("name", STALE_DOCUMENTS)
@pytest.mark.parametrize("claim", sorted(STALE_MUTATIONS))
def test_stale_claim_check_rejects_an_appended_sentence(repo_root, name, claim):
    text = (repo_root / name).read_text() + "\n" + STALE_MUTATIONS[claim] + "\n"
    found = stale_claims(text)
    assert any(f.startswith(f"{claim}: ") for f in found), (claim, found)
