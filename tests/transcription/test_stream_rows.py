# SPDX-License-Identifier: Apache-2.0
"""The model's ``embed_multimodal`` for stream items (REG-STATE-015): each
envelope becomes its own zero-padded carrier row on the envelope's device,
and an envelope of a width the carrier cannot hold is refused."""

from __future__ import annotations

import pytest


def _weightless_model(model_cls, served_config, device="cpu"):
    """The real model class without weights: only a placeholder parameter
    (the device probe) and the configuration are set."""
    import torch

    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.config = served_config()
    model.register_parameter("probe", torch.nn.Parameter(torch.zeros(1, device=device)))
    return model


def _check_rows(rows, envelopes, hidden, device):
    import torch

    assert len(rows) == len(envelopes)
    for envelope, row in zip(envelopes, rows):
        width = int(envelope.shape[0])
        assert row.shape == (1, hidden)
        assert row.dtype == torch.float32
        assert row.device.type == device
        assert torch.equal(row[0, :width].cpu(), envelope.cpu())
        assert not row[0, width:].any()
    # each row is its own tensor, not a view of a shared batch
    assert len({row.untyped_storage().data_ptr() for row in rows}) == len(rows)


# @spec REG-STATE-015
@pytest.mark.engine
@pytest.mark.parametrize("stacked", [False, True])
def test_stream_rows_are_zero_padded_envelopes(model_cls, served_config, stacked):
    import torch

    model = _weightless_model(model_cls, served_config)
    hidden = int(model.config.hidden_size)
    gen = torch.Generator().manual_seed(0)
    # Core's encoder path stacks same-width envelopes into one tensor and
    # passes envelopes of different widths as a list.
    widths = [40, 40, 40] if stacked else [40, 23, hidden]
    envelopes = [torch.randn(w, generator=gen) for w in widths]
    audio = torch.stack(envelopes) if stacked else envelopes
    _check_rows(model.embed_multimodal(audio=audio), envelopes, hidden, "cpu")


# @spec REG-STATE-015
@pytest.mark.engine
@pytest.mark.parametrize("too", ["narrow", "wide"])
def test_stream_row_of_a_width_the_carrier_cannot_hold_is_refused(
    model_cls, served_config, too
):
    import torch

    model = _weightless_model(model_cls, served_config)
    hidden = int(model.config.hidden_size)
    width = 3 if too == "narrow" else hidden + 1
    with pytest.raises(ValueError, match="^audio envelope"):
        model.embed_multimodal(audio=[torch.zeros(40), torch.zeros(width)])


# @spec REG-STATE-015
@pytest.mark.gpu
def test_stream_rows_stay_on_the_device(model_cls, served_config):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = _weightless_model(model_cls, served_config, device="cuda")
    hidden = int(model.config.hidden_size)
    gen = torch.Generator().manual_seed(1)
    envelopes = [torch.randn(w, generator=gen).cuda() for w in (40, 23)]
    _check_rows(model.embed_multimodal(audio=envelopes), envelopes, hidden, "cuda")
