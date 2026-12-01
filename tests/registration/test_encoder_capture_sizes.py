# SPDX-License-Identifier: Apache-2.0
"""Encoder capture sizes: the size list, the size a bucket replays and the
configuration's refusals (REG-MEM-029, REG-MEM-031, REG-VAL-007, REG-VAL-009).

The inventory, the padded replay and its row locality run on the model in
``test_execution_memory.py`` (REG-MEM-030 to REG-MEM-032); the GPU checks are
``test_encoder_padding_gpu.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_nemotron_asr_streaming import capture_sizes as cs

#: Core's default capture grid (1, 2, 4; multiples of 8 below 256; multiples
#: of 16 from 256), written out independently of the implementation.
GRID = [1, 2, 4, *range(8, 256, 8), *range(256, 4096, 16)]


def expected_vllm(max_num_seqs: int) -> list[int]:
    return [size for size in GRID if size < max_num_seqs] + [max_num_seqs]


# @spec REG-MEM-029
@pytest.mark.parametrize(
    "max_num_seqs", [1, 2, 3, 7, 8, 9, 64, 100, 255, 256, 257, 512, 1500]
)
def test_vllm_sizes_follow_core_grid(max_num_seqs):
    sizes = cs.encoder_capture_sizes(max_num_seqs, "vllm")
    assert list(sizes) == expected_vllm(max_num_seqs)
    assert list(sizes) == sorted(set(sizes))
    assert sizes[-1] == max_num_seqs


# @spec REG-MEM-029
def test_vllm_sizes_written_out():
    assert list(cs.encoder_capture_sizes(64, "vllm")) == [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
    ]
    assert list(cs.encoder_capture_sizes(100, "vllm")) == [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        72,
        80,
        88,
        96,
        100,
    ]
    assert list(cs.encoder_capture_sizes(512, "vllm")) == [
        1,
        2,
        4,
        *range(8, 256, 8),
        *range(256, 513, 16),
    ]
    counts = {n: len(cs.encoder_capture_sizes(n, "vllm")) for n in (64, 128, 256, 512)}
    assert counts == {64: 11, 128: 19, 256: 35, 512: 51}


# @spec REG-MEM-029
@pytest.mark.parametrize("max_num_seqs", [1, 2, 9, 64, 257])
def test_exact_sizes_are_every_count(max_num_seqs):
    assert list(cs.encoder_capture_sizes(max_num_seqs, "exact")) == list(
        range(1, max_num_seqs + 1)
    )


# @spec REG-MEM-029
@pytest.mark.parametrize("bad", [0, -1, True, 2.0, "8"])
def test_sizes_refuse_a_bad_maximum(bad):
    with pytest.raises(ValueError):
        cs.encoder_capture_sizes(bad, "vllm")


# @spec REG-MEM-029
def test_sizes_refuse_an_unknown_mode():
    with pytest.raises(ValueError):
        cs.encoder_capture_sizes(8, "powers-of-two")


# @spec REG-MEM-031
@pytest.mark.parametrize("max_num_seqs", [64, 100, 512])
def test_capture_size_for_picks_smallest_cover(max_num_seqs):
    sizes = cs.encoder_capture_sizes(max_num_seqs, "vllm")
    for n in range(1, max_num_seqs + 1):
        size = cs.capture_size_for(n, sizes)
        assert size in sizes and size >= n
        assert all(other < n for other in sizes if other < size), (n, size)
    for bad in (0, -3, True, False, max_num_seqs + 1):
        with pytest.raises(ValueError):
            cs.capture_size_for(bad, sizes)


# ---------------------------------------------------------------------------
# Core's own list (engine tier)
# ---------------------------------------------------------------------------


@pytest.mark.engine
# @spec REG-MEM-029
@pytest.mark.parametrize("max_num_seqs", [1, 3, 8, 9, 64, 100, 255, 256, 257, 400, 512])
def test_vllm_sizes_equal_cores_list_truncated(monkeypatch, max_num_seqs):
    """Core's ``VllmConfig._set_cudagraph_sizes`` at the default token budget
    (2048, the API server's on the A40) and performance mode, under a graphed
    runner mode and the platform's default ceiling of 512, truncated at
    ``max_num_seqs``, equals the ``"vllm"`` list."""
    from vllm.config import vllm as vllm_module
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    monkeypatch.setattr(
        vllm_module.current_platform,
        "get_cudagraph_capture_defaults",
        lambda config: SimpleNamespace(legacy_max_tokens=512),
        raising=False,
    )
    compilation = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=compilation,
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs, max_num_batched_tokens=2048
        ),
        uniform_decode_query_len=1,
        performance_mode="balanced",
        get_decode_cudagraph_query_lens=lambda query_len: {query_len: max_num_seqs},
        # Core writes the final list before it splits it by decode width.
        _split_cudagraph_capture_sizes=lambda *args, **kwargs: None,
    )
    vllm_module.VllmConfig._set_cudagraph_sizes(config)
    core = [s for s in compilation.cudagraph_capture_sizes if s <= max_num_seqs]
    assert core == list(cs.encoder_capture_sizes(max_num_seqs, "vllm"))


# ---------------------------------------------------------------------------
# Configuration refusals (REG-VAL-009) and kept values (REG-VAL-007)
# ---------------------------------------------------------------------------


def _hf(**fields):
    return SimpleNamespace(**fields)


# @spec REG-VAL-009
def test_the_two_values_and_absence_are_accepted():
    for fields in (
        {},
        {"encoder_capture_sizes": "vllm"},
        {"encoder_capture_sizes": "exact"},
    ):
        assert cs.capture_size_errors(_hf(**fields)) == [], fields
    assert cs.served_mode(_hf()) == "vllm"


# @spec REG-VAL-009
@pytest.mark.parametrize("value", ["VLLM", "pow2", "", None, 64, ["vllm"], True])
def test_an_unknown_value_is_refused_naming_both_values(value):
    errors = cs.capture_size_errors(_hf(encoder_capture_sizes=value))
    assert len(errors) == 1, errors
    assert "encoder_capture_sizes" in errors[0]
    assert '"vllm"' in errors[0] and '"exact"' in errors[0], errors


# @spec REG-VAL-009
@pytest.mark.parametrize("value", [True, False])
def test_the_retired_key_is_refused_naming_its_replacement(value):
    errors = cs.capture_size_errors(_hf(encoder_population_bucketing=value))
    assert len(errors) == 1, errors
    assert "encoder_population_bucketing" in errors[0]
    assert "encoder_capture_sizes" in errors[0]
    assert "not supported for this model" in errors[0]


# @spec REG-VAL-009
@pytest.mark.parametrize("value", [None, "vllm", "exact"])
@pytest.mark.parametrize("populations", [[1], [1, 31, 63]])
def test_chunk_bucket_graph_populations_are_refused_naming_transaction_graphs(
    value, populations
):
    """The retired key with a non-empty value is refused at either capture
    size value, naming transaction graphs as the replacement."""
    fields = {"chunk_bucket_graph_populations": populations}
    if value is not None:
        fields["encoder_capture_sizes"] = value
    errors = cs.capture_size_errors(_hf(**fields))
    assert len(errors) == 1, errors
    assert errors[0].startswith(
        "chunk_bucket_graph_populations is not supported for this model"
    ), errors
    assert "transaction_graph_populations" in errors[0], errors
    assert "exact" not in errors[0], errors


# @spec REG-VAL-009
@pytest.mark.parametrize("value", [[], ()], ids=["list", "tuple"])
def test_an_empty_chunk_bucket_graph_populations_adds_no_condition(value):
    assert cs.capture_size_errors(_hf(chunk_bucket_graph_populations=value)) == []


# @spec REG-VAL-009
@pytest.mark.parametrize("value", [None, "vllm", "exact"])
def test_transaction_graphs_accept_either_value(value):
    """Transaction graphs add no condition: with the key absent, ``"vllm"``
    or ``"exact"`` they give no capture-size error."""
    fields = {"transaction_graph_populations": [4]}
    if value is not None:
        fields["encoder_capture_sizes"] = value
    assert cs.capture_size_errors(_hf(**fields)) == []
    # transaction graphs off: an empty list adds no condition either
    assert cs.capture_size_errors(_hf(transaction_graph_populations=[])) == []


# @spec REG-VAL-009
def test_every_condition_is_reported_together():
    errors = cs.capture_size_errors(
        _hf(
            encoder_capture_sizes="vllm",
            encoder_population_bucketing=True,
            chunk_bucket_graph_populations=[1],
            transaction_graph_populations=[2],
        )
    )
    assert len(errors) == 2, errors
    assert "encoder_population_bucketing" in errors[0], errors
    assert "chunk_bucket_graph_populations" in errors[1], errors


# @spec REG-VAL-009
@pytest.mark.parametrize("value", ["pow2", None, 64])
def test_an_unknown_value_with_the_retired_keys_reports_each_condition(value):
    """An unknown value with the retired chunk key reports both conditions,
    each with its own remedy. Transaction graphs add no condition, so an
    unknown value with them on gives only the unknown-value error."""
    errors = cs.capture_size_errors(
        _hf(
            encoder_capture_sizes=value,
            chunk_bucket_graph_populations=[1],
            transaction_graph_populations=[2],
        )
    )
    assert len(errors) == 2, errors
    unknown, chunk = errors
    assert '"vllm"' in unknown and '"exact"' in unknown, unknown
    assert repr(value) in unknown, unknown
    assert "chunk_bucket_graph_populations" in chunk, chunk
    assert "transaction_graph_populations" in chunk, chunk
    only_txg = cs.capture_size_errors(
        _hf(encoder_capture_sizes=value, transaction_graph_populations=[2])
    )
    assert only_txg == [unknown], only_txg


@pytest.mark.engine
# @spec REG-VAL-009, REG-VAL-003
@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"encoder_capture_sizes": "pow2"}, "encoder_capture_sizes"),
        ({"encoder_population_bucketing": True}, "encoder_population_bucketing"),
        (
            {"chunk_bucket_graph_populations": [1]},
            "chunk_bucket_graph_populations",
        ),
    ],
)
def test_startup_refuses_through_the_model_configuration_hook(
    make_model_config, card_dir, overrides, needle
):
    """The model-configuration hook raises one ``ValueError`` that lists the
    condition with the other checks' failures (REG-VAL-003)."""
    with pytest.raises(ValueError) as excinfo:
        make_model_config(card_dir, lookahead=0, overrides=overrides)
    message = str(excinfo.value)
    assert needle in message and "not supported for this model" in message, message


@pytest.mark.engine
# @spec REG-VAL-009, REG-VAL-003
def test_startup_lists_the_condition_with_other_failures(make_model_config, card_dir):
    with pytest.raises(ValueError) as excinfo:
        make_model_config(
            card_dir,
            lookahead=0,
            overrides={
                "encoder_capture_sizes": "pow2",
                "supported_num_lookahead_tokens": [0],
            },
        )
    message = str(excinfo.value)
    assert "encoder_capture_sizes" in message
    assert "supported_num_lookahead_tokens" in message


@pytest.mark.engine
# @spec REG-VAL-007
@pytest.mark.parametrize("value", ["vllm", "exact"])
def test_validation_keeps_the_capture_sizes_override(
    make_model_config, card_dir, value
):
    hf_config = make_model_config(
        card_dir, overrides={"encoder_capture_sizes": value}
    ).hf_config
    assert hf_config.encoder_capture_sizes == value


@pytest.mark.engine
# @spec REG-VAL-007
def test_validation_writes_no_capture_sizes_value(make_model_config, card_dir):
    hf_config = make_model_config(card_dir).hf_config
    assert cs.served_mode(hf_config) == "vllm"
    assert getattr(hf_config, "encoder_capture_sizes", "vllm") == "vllm"
