# SPDX-License-Identifier: Apache-2.0
"""Parakeet Unified numerics in pure PyTorch (no vLLM, no NeMo import).

An independent implementation of the offline path of
``nvidia/parakeet-unified-en-0.6b``: log-mel features, the non-causal
FastConformer encoder and greedy label-looping RNN-T decoding. Numeric
choices that come from NeMo cite its public source at ``fa60262c18``.
"""
