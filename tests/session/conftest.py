# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the session segment.

The frontend's seam conformance suite is registered for pytest's assertion
rewriting here, before ``test_frontend_conformance`` imports it (SESS-FAC-007).

The session factory's tests drive it through ``support.fake_engine``, the
repository's double of the target core's persistent-state stream
(``pdtgct/vllm`` at ``fab1cba836``) as the session design states it; tier 2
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
from support.vocab import make_vocabulary  # noqa: E402


@pytest.fixture
def build():
    """Return ``build(engine=None, hf=None, **options) -> (engine,
    factory)``: the session factory over ``engine`` (a fresh ``FakeEngine``
    by default) with the synthetic vocabulary (``support.vocab``)."""

    def _build(engine=None, hf=None, **options):
        from vllm_nemotron_asr_streaming.session.factory import (
            StreamingSessionFactory,
        )

        engine = engine if engine is not None else FakeEngine()
        hf = hf or make_hf_config()
        factory = StreamingSessionFactory(
            engine, hf, vocabulary=make_vocabulary(hf.blank_token_id), **options
        )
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


@pytest.fixture(autouse=True)
def synthetic_tokenizer(monkeypatch):
    """``create_session_factory`` reads the served tokenizer through core;
    the engine double's model configuration has none, so the session tests
    give the factory the synthetic vocabulary. ``test_segments`` checks the
    real reader on the served tokenizer. The factory module imports vLLM;
    without vLLM no test can build a factory, and the tests that need none
    (the segment rules) run without this fixture's import."""
    try:
        from vllm_nemotron_asr_streaming.session import factory
    except ImportError:
        return

    monkeypatch.setattr(
        factory,
        "_vocabulary",
        lambda model_config: make_vocabulary(model_config.hf_config.blank_token_id),
    )
