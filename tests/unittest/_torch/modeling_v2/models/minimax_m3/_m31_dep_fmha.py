# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the default FMHA selection of a MiniMax-M3.1 Flash DEP worker."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import MiniMaxM3SparseParams
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
    MiniMaxM31MsaSparseAttention,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_decode import M31MsaDecodeFmha
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_prefill import M31MsaPrefillFmha


def check_default_fmha(
    monkeypatch: pytest.MonkeyPatch,
    backend: type[MiniMaxM31MsaSparseAttention],
    decode: type[M31MsaDecodeFmha] = M31MsaDecodeFmha,
    prefill: type[M31MsaPrefillFmha] = M31MsaPrefillFmha,
) -> None:
    """Each worker specializes one phase and keeps the family implementation for the other."""
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    attn = backend(
        layer_idx=0,
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        sparse_params=MiniMaxM3SparseParams(implementation="msa"),
    )
    manager = attn._fmha_manager
    assert manager is not None
    assert [type(lib) for lib in manager.fmha_libs[:2]] == [decode, prefill]

    # One context row and one generation row exercise both choices in a single selection.
    metadata = cast(
        TrtllmAttentionMetadata,
        SimpleNamespace(
            num_contexts=1, num_generations=1, num_ctx_tokens=1, use_spec_decoding=False
        ),
    )
    q = torch.empty((2, attn.num_heads * attn.head_dim), device="cuda", dtype=torch.bfloat16)
    selected = manager.select(attn, q, None, None, metadata, AttentionForwardArgs())
    assert isinstance(selected, CombinedFmha)
    assert type(selected._get_generation_impl()) is decode
    assert type(selected._get_context_impl()) is prefill
