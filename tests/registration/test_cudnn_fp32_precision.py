# SPDX-License-Identifier: Apache-2.0
"""The model's cuDNN FP32 precision value (PORT-PREC-034).

``cudnn_fp32_precision`` (``--hf-overrides``) selects torch's per-operation
``torch.backends.cudnn.conv.fp32_precision`` and
``torch.backends.cudnn.rnn.fp32_precision``: ``"ieee"`` (the default) or
``"tf32"``. The value is part of the precision policy's identity, so every
policy's content hash covers it. The process flags are restored after every
test by ``tests/conftest.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging

import pytest
import torch
from support import model_harness as h

pytestmark = pytest.mark.engine

KEY = "cudnn_fp32_precision"
VALUES = ("ieee", "tf32")
#: Encoder policies by their configuration selector.
ENCODER_POLICIES = ("float32", "float16")
#: Refused values: null, non-strings and other strings.
REFUSED = (None, 1, True, 0.5, ["ieee"], "IEEE", "TF32", "fp32", "highest", "")

#: Identities before the value existed (mapping-only hash). Evidence taken
#: then ran cuDNN with TF32 permitted; no current policy may share one.
PRE_CHANGE = {
    "float32": (
        "pp-d479361445b4",
        "sha256:d479361445b45b54ce1b0df4cd11b7ee1a06deb235ceeb8cf97c565bed2f5ccd",
    ),
    "float16": (
        "pp-3ec52e514040",
        "sha256:3ec52e5140406e62843b98a897fae2fb72c08027e809bb994e515ef220eba76e",
    ),
}
MAPPINGS = {
    "float32": {"*": "fp32"},
    "float16": {"*": "fp32", "encoder_compute": "fp16"},
}


def _precision():
    from vllm_nemotron_asr_streaming.nemotron_asr import precision

    return precision


def _flags() -> tuple[str, str]:
    cudnn = torch.backends.cudnn
    return cudnn.conv.fp32_precision, cudnn.rnn.fp32_precision


def _set_flags(conv: str, rnn: str) -> None:
    torch.backends.cudnn.conv.fp32_precision = conv
    torch.backends.cudnn.rnn.fp32_precision = rnn


class _Config:
    """A configuration carrying only the precision selectors."""

    def __init__(self, **values):
        for name, value in values.items():
            setattr(self, name, value)


def _config(encoder: str | None = None, **values) -> _Config:
    if encoder is not None:
        values["experimental_encoder_compute_dtype"] = encoder
    return _Config(**values)


def _expected_hash(mapping: dict[str, str], value: str) -> str:
    canonical = json.dumps(
        {"tensor_dtypes": mapping, "cudnn_fp32_precision": value},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoder", ENCODER_POLICIES)
@pytest.mark.parametrize("value", VALUES)
# @spec PORT-PREC-034
def test_the_hash_covers_the_canonical_schema(encoder, value):
    """``{"tensor_dtypes": <mapping>, "cudnn_fp32_precision": <value>}``,
    keys sorted, compact separators, ASCII: the scheme the harness repeats
    byte for byte."""
    policy = _precision().resolve_precision_policy(_config(encoder, **{KEY: value}))
    assert policy.cudnn_fp32_precision == value
    expected = _expected_hash(MAPPINGS[encoder], value)
    assert policy.content_hash == expected
    assert policy.identifier == "pp-" + expected.removeprefix("sha256:")[:12]


@pytest.mark.parametrize("encoder", ENCODER_POLICIES)
# @spec PORT-PREC-034
def test_the_two_values_have_different_identities(encoder):
    resolve = _precision().resolve_precision_policy
    ieee = resolve(_config(encoder, **{KEY: "ieee"}))
    tf32 = resolve(_config(encoder, **{KEY: "tf32"}))
    assert ieee.identifier != tf32.identifier
    assert ieee.content_hash != tf32.content_hash
    assert ieee.dtype_for("encoder_compute") == tf32.dtype_for("encoder_compute")


@pytest.mark.parametrize("encoder", ENCODER_POLICIES)
@pytest.mark.parametrize("value", VALUES)
# @spec PORT-PREC-034
def test_no_policy_keeps_its_identity_from_before_the_value(encoder, value):
    policy = _precision().resolve_precision_policy(_config(encoder, **{KEY: value}))
    identifier, content_hash = PRE_CHANGE[encoder]
    assert policy.identifier != identifier
    assert policy.content_hash != content_hash


# @spec PORT-PREC-034
def test_the_default_policy_identity_is_pinned():
    """Pinned by value: the harness's byte-compatible scheme must give the
    same identifier for the bring-up policy."""
    precision = _precision()
    assert precision.FP32_BRINGUP.cudnn_fp32_precision == "ieee"
    assert precision.FP32_BRINGUP.content_hash == _expected_hash({"*": "fp32"}, "ieee")
    assert precision.FP32_BRINGUP.identifier == "pp-41cc402e178d"


@pytest.mark.parametrize("encoder", (None, *ENCODER_POLICIES))
# @spec PORT-PREC-034
def test_omitted_equals_explicit_ieee(encoder):
    resolve = _precision().resolve_precision_policy
    omitted = resolve(_config(encoder))
    explicit = resolve(_config(encoder, **{KEY: "ieee"}))
    assert omitted is explicit
    assert omitted.cudnn_fp32_precision == "ieee"


# @spec PORT-PREC-034
def test_the_bring_up_selection_keeps_the_bring_up_policy_object():
    """The float32 default stays the ``FP32_BRINGUP`` object; ``"tf32"`` is
    another policy with the same tensor dtypes."""
    precision = _precision()
    assert precision.resolve_precision_policy(_config()) is precision.FP32_BRINGUP
    tf32 = precision.resolve_precision_policy(_config(**{KEY: "tf32"}))
    assert tf32 is not precision.FP32_BRINGUP
    for tensor_class in precision.TENSOR_CLASSES:
        assert tf32.dtype_for(tensor_class) == precision.FP32_BRINGUP.dtype_for(
            tensor_class
        )


@pytest.mark.parametrize("value", REFUSED, ids=repr)
# @spec PORT-PREC-034
def test_a_refused_value_is_refused_by_policy_resolution(value):
    with pytest.raises(ValueError) as excinfo:
        _precision().resolve_precision_policy(_config(**{KEY: value}))
    assert str(excinfo.value) == (
        f"cudnn_fp32_precision={value!r} is not supported for this model"
    )


@pytest.mark.parametrize("value", REFUSED, ids=repr)
# @spec PORT-PREC-034
def test_the_pure_check_reports_a_refused_value(value):
    errors = _precision().cudnn_fp32_precision_errors(_config(**{KEY: value}))
    assert errors == [f"cudnn_fp32_precision={value!r} is not supported for this model"]


@pytest.mark.parametrize("value", (None, *VALUES))
# @spec PORT-PREC-034
def test_the_pure_check_accepts_the_values_and_changes_nothing(value):
    config = _config() if value is None else _config(**{KEY: value})
    before = dict(vars(config))
    flags = _flags()
    assert _precision().cudnn_fp32_precision_errors(config) == []
    assert vars(config) == before
    assert _flags() == flags


# ---------------------------------------------------------------------------
# Applying the value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("start", VALUES)
# @spec PORT-PREC-034
def test_apply_sets_both_flags(value, start):
    precision = _precision()
    _set_flags(start, start)
    policy = precision.resolve_precision_policy(_config(**{KEY: value}))
    precision.apply_cudnn_fp32_precision(policy, batch_invariant=False)
    assert _flags() == (value, value)


# @spec PORT-PREC-034
def test_tf32_with_batch_invariant_mode_is_refused_before_any_flag_changes():
    precision = _precision()
    _set_flags("ieee", "ieee")
    policy = precision.resolve_precision_policy(_config(**{KEY: "tf32"}))
    with pytest.raises(ValueError) as excinfo:
        precision.apply_cudnn_fp32_precision(policy, batch_invariant=True)
    message = str(excinfo.value)
    assert "cudnn_fp32_precision='tf32'" in message, message
    assert "VLLM_BATCH_INVARIANT" in message, message
    assert "not supported for this model" in message, message
    assert _flags() == ("ieee", "ieee")


# @spec PORT-PREC-034
def test_ieee_with_batch_invariant_mode_is_applied():
    precision = _precision()
    _set_flags("tf32", "tf32")
    precision.apply_cudnn_fp32_precision(precision.FP32_BRINGUP, batch_invariant=True)
    assert _flags() == ("ieee", "ieee")


# @spec PORT-PREC-034
def test_a_read_back_mismatch_is_refused(monkeypatch):
    precision = _precision()
    monkeypatch.setattr(
        precision,
        "cudnn_fp32_flags",
        lambda: (
            ("torch.backends.cudnn.conv.fp32_precision", "ieee"),
            ("torch.backends.cudnn.rnn.fp32_precision", "tf32"),
        ),
    )
    with pytest.raises(RuntimeError) as excinfo:
        precision.apply_cudnn_fp32_precision(
            precision.FP32_BRINGUP, batch_invariant=False
        )
    message = str(excinfo.value)
    assert "torch.backends.cudnn.rnn.fp32_precision" in message, message
    assert "'tf32'" in message and "'ieee'" in message, message


# @spec PORT-PREC-034
def test_apply_never_uses_the_legacy_setters(monkeypatch):
    """The legacy aggregate setters would mix the two APIs."""
    precision = _precision()
    calls = []
    monkeypatch.setattr(
        torch._C, "_set_cudnn_allow_tf32", lambda *a: calls.append(("cudnn", a))
    )
    monkeypatch.setattr(
        torch._C, "_set_cublas_allow_tf32", lambda *a: calls.append(("cublas", a))
    )
    for value in VALUES:
        policy = precision.resolve_precision_policy(_config(**{KEY: value}))
        precision.apply_cudnn_fp32_precision(policy, batch_invariant=False)
    assert calls == []


# ---------------------------------------------------------------------------
# The configuration hook
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", VALUES)
# @spec PORT-PREC-034
def test_the_hook_accepts_the_values(make_model_config, card_dir, value):
    flags = _flags()
    model_config = make_model_config(card_dir, overrides={KEY: value})
    assert getattr(model_config.hf_config, KEY) == value
    assert _flags() == flags, "the configuration hook changed a process flag"


# @spec PORT-PREC-034
def test_the_hook_accepts_an_omitted_value(make_model_config, card_dir):
    model_config = make_model_config(card_dir)
    assert not hasattr(model_config.hf_config, KEY)


@pytest.mark.parametrize("value", REFUSED, ids=repr)
# @spec PORT-PREC-034
def test_the_hook_refuses_a_refused_value(make_model_config, card_dir, value):
    flags = _flags()
    with pytest.raises(ValueError) as excinfo:
        make_model_config(card_dir, overrides={KEY: value})
    assert f"cudnn_fp32_precision={value!r} is not supported for this model" in str(
        excinfo.value
    )
    assert _flags() == flags


# ---------------------------------------------------------------------------
# The model constructor
# ---------------------------------------------------------------------------


def _vllm_config(tmp_path, overrides=None):
    card = h.write_runnable_card(tmp_path / "card")
    return h.build_vllm_config(card, overrides=dict(overrides or {}))


def _overrides(encoder: str, value: str | None) -> dict:
    overrides = {"experimental_encoder_compute_dtype": encoder}
    if value is not None:
        overrides[KEY] = value
    return overrides


@pytest.mark.parametrize("arm", ("eager", "eager-graphed"))
@pytest.mark.parametrize("encoder", ENCODER_POLICIES)
@pytest.mark.parametrize("value", VALUES)
# @spec PORT-PREC-034
def test_the_constructor_sets_reads_back_logs_and_records(
    tmp_path, captured_logs, encoder, value, arm
):
    start = "tf32" if value == "ieee" else "ieee"
    vllm_config = _vllm_config(
        tmp_path, {**_overrides(encoder, value), "encoder_execution_arm": arm}
    )
    _set_flags(start, start)
    model = h.build_model(vllm_config)
    assert _flags() == (value, value)
    policy = model.core.policy
    assert policy.cudnn_fp32_precision == value
    assert (
        policy.identifier
        == _precision()
        .resolve_precision_policy(_config(encoder, **{KEY: value}))
        .identifier
    )
    lines = [
        r.getMessage()
        for r in captured_logs.records
        if r.levelno == logging.INFO
        and r.name.startswith("vllm_nemotron_asr_streaming")
        and "cudnn_conv_fp32_precision" in r.getMessage()
    ]
    assert len(lines) == 1, lines
    assert f"cudnn_fp32_precision={value}" in lines[0], lines[0]
    assert f"'cudnn_conv_fp32_precision': '{value}'" in lines[0], lines[0]
    assert f"'cudnn_rnn_fp32_precision': '{value}'" in lines[0], lines[0]
    assert policy.identifier in lines[0], lines[0]
    receipt = model._encoder_execution.ready_receipt()
    assert receipt["precision_policy"] == policy.identifier
    assert receipt["precision_policy_hash"] == policy.content_hash
    assert receipt["cudnn_conv_fp32_precision"] == value
    assert receipt["cudnn_rnn_fp32_precision"] == value


@pytest.mark.parametrize("encoder", ENCODER_POLICIES)
# @spec PORT-PREC-034
def test_the_constructor_default_is_ieee(tmp_path, encoder):
    vllm_config = _vllm_config(tmp_path, _overrides(encoder, None))
    _set_flags("tf32", "tf32")
    model = h.build_model(vllm_config)
    assert _flags() == ("ieee", "ieee")
    explicit = _precision().resolve_precision_policy(_config(encoder, **{KEY: "ieee"}))
    assert model.core.policy is explicit


@pytest.mark.parametrize("value", REFUSED, ids=repr)
# @spec PORT-PREC-034
def test_the_constructor_refuses_a_value_the_hook_did_not_see(tmp_path, value):
    """The constructor's check holds when the configuration hook is bypassed."""
    vllm_config = _vllm_config(tmp_path)
    setattr(vllm_config.model_config.hf_config, KEY, value)
    _set_flags("tf32", "ieee")
    with pytest.raises(ValueError) as excinfo:
        h.build_model(vllm_config)
    assert str(excinfo.value) == (
        f"cudnn_fp32_precision={value!r} is not supported for this model"
    )
    assert _flags() == ("tf32", "ieee")


# @spec PORT-PREC-034
def test_the_constructor_refuses_tf32_under_batch_invariant_mode(tmp_path, monkeypatch):
    from vllm_nemotron_asr_streaming.nemotron_asr import nemotron_asr
    from vllm_nemotron_asr_streaming.nemotron_asr.batch_invariance import (
        BatchInvariantExecution,
    )

    vllm_config = _vllm_config(tmp_path, {KEY: "tf32"})
    monkeypatch.setattr(
        nemotron_asr,
        "installed_batch_invariant_mode",
        lambda: BatchInvariantExecution(True),
    )
    _set_flags("ieee", "ieee")
    with pytest.raises(ValueError) as excinfo:
        h.build_model(vllm_config)
    message = str(excinfo.value)
    assert "cudnn_fp32_precision='tf32'" in message, message
    assert "VLLM_BATCH_INVARIANT" in message, message
    assert _flags() == ("ieee", "ieee")


# @spec PORT-PREC-034
def test_the_constructor_applies_before_any_execution_arm_is_built(
    tmp_path, monkeypatch
):
    from vllm_nemotron_asr_streaming.nemotron_asr import nemotron_asr

    seen = []
    real = nemotron_asr.build_encoder_execution

    def spy(*args, **kwargs):
        seen.append(_flags())
        return real(*args, **kwargs)

    monkeypatch.setattr(nemotron_asr, "build_encoder_execution", spy)
    vllm_config = _vllm_config(tmp_path)
    _set_flags("tf32", "tf32")
    h.build_model(vllm_config)
    assert seen == [("ieee", "ieee")]
