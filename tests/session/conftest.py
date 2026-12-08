# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the session segment.

The frontend's seam conformance suite is registered for pytest's assertion
rewriting here, before ``test_frontend_conformance`` imports it (SESS-FAC-007).

The session factory's tests drive it through ``support.fake_engine``, the
repository's double of the target core's persistent-state stream
(``pdtgct/vllm`` at ``9503e3b878``) as the session design states it; tier 2
checks the factory against the real core.
"""

from __future__ import annotations

import os
import sys

import pytest

#: A development override: the ``src`` directory of a revised
#: ``vllm-riva-frontend-dev`` checkout whose suite replaces the pinned one.
#: Such a run is never a tier 1 run (SESS-FAC-007).
SEAM_SUITE_SRC = os.environ.get("NEMOTRON_SEAM_SUITE_SRC")
if SEAM_SUITE_SRC:
    sys.path.insert(0, SEAM_SUITE_SRC)

pytest.register_assert_rewrite("vllm_riva_frontend_dev.seam_conformance")

from support.fake_engine import FakeEngine, make_hf_config  # noqa: E402

#: Why the pinned seam conformance suite is not run (SESS-FAC-007).
PENDING_COUNTERPART = (
    "the pinned vllm-riva-frontend v0.4.0b3 seam conformance suite holds and "
    "fails a retirement wait apart from the generation task, which the target "
    "core offers no way to arrange; tier 1 needs the counterpart release that "
    "states the session design's ownership (session design, Compatibility "
    "with frontends, What the counterpart release states), and the pin moves "
    "to it with that release; skipped rather than xfailed because its "
    "release-after-cancelled-abort case awaits a release that, under the "
    "session design, waits for the held engine abort and never returns"
)


def pytest_collection_modifyitems(config, items):
    """Skip the star-imported seam conformance tests until the pin names the
    counterpart release (not when a revised suite is run through
    ``NEMOTRON_SEAM_SUITE_SRC``)."""
    if SEAM_SUITE_SRC:
        return
    for item in items:
        function = getattr(item, "function", None)
        if getattr(function, "__module__", "") == (
            "vllm_riva_frontend_dev.seam_conformance"
        ):
            item.add_marker(pytest.mark.skip(reason=PENDING_COUNTERPART))


@pytest.fixture
def build():
    """Return ``build(engine=None, hf=None) -> (engine, factory)``: the
    session factory over ``engine`` (a fresh ``FakeEngine`` by default)."""

    def _build(engine=None, hf=None):
        from vllm_nemotron_asr_streaming.session.factory import (
            StreamingSessionFactory,
        )

        engine = engine if engine is not None else FakeEngine()
        factory = StreamingSessionFactory(engine, hf or make_hf_config())
        return engine, factory

    return _build


@pytest.fixture(autouse=True, params=[40, 57], ids=["blank40", "blank57"])
def layout(request, monkeypatch):
    """Run every session test under two coherent control-token layouts, so a
    session that reads a constant instead of the served configuration fails
    under one of them."""
    import support.fake_engine as fake_engine

    monkeypatch.setattr(fake_engine, "DEFAULT_BLANK", request.param)
    return request.param
