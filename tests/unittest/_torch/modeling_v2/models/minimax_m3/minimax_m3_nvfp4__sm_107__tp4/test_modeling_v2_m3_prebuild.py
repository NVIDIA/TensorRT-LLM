# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode prebuild (``prebuild_kernels``) takes the 9..16-row generation router's 16-CTA cluster decision from the
device, as the built-in gate expects: a device that cannot co-schedule the cluster must not take ``m3_router_tc``.

The engine builds are stubbed (a real one needs a loaded checkpoint's expert buffers; the engine kernels have their
own tests); the scorer and the full-context plans compile for real on the GPU.
"""

from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers the trtllm ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.mx_gemv import (  # noqa: E501
    op as mx_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

if not torch.cuda.is_available():
    pytest.skip("the prebuild checks require a CUDA device", allow_module_level=True)

INDEX_HEADS = 4
INDEX_DIM = 128
DRAFT_LEN = 3
_CORE_METHODS = (
    "prebuild_kernels",
    "_prebuild_engines",
    "_try_build",
    "_scorer_variants",
    "_prebuild_index_scorer",
    "_prebuild_index_scorer_t2sc",
    "_t2sc_variants",
    "decode_query_lens",
)


@pytest.fixture(autouse=True)
def _restore_modes():
    require, frozen = modeling.require_mode(), mx_gemv.frozen()
    yield
    modeling.set_require(require)
    mx_gemv.freeze(frozen)
    modeling.reset_logged()


class _FakeSparseAttn:
    def __init__(self, indexer_kv_dtype: str):
        self.indexer_kv_dtype = indexer_kv_dtype
        self.m3_config = SimpleNamespace(num_index_heads=INDEX_HEADS, sparse_index_dim=INDEX_DIM)


def _core(num_layers: int = 3, indexer_kv_dtype: str = "fp8"):
    """The parts of ``MiniMaxM3Tp4ModelingV2`` the prebuild reads: one rank (the build agreement takes no
    collective), MoE + sparse layers 1.. (layer 0 dense), no projections, the speculative config; the engine builds
    stubbed."""
    core = SimpleNamespace(
        mapping=SimpleNamespace(tp_size=1, enable_attention_dp=False),
        num_experts=128,
        hidden=6144,
        moe_layers=frozenset(range(1, num_layers)),
        sparse_layers=frozenset(range(1, num_layers)),
        attn=[_FakeSparseAttn(indexer_kv_dtype) for _ in range(num_layers)],
        w={"embed": torch.empty(1, device="cuda")},
        mxfp8=SimpleNamespace(quant_method=SimpleNamespace(use_cutlass=True)),
        model_config=SimpleNamespace(
            spec_config=SimpleNamespace(max_draft_len=DRAFT_LEN, max_total_draft_tokens=DRAFT_LEN)
        ),
        moe_engines={},
        moe16_engines={},
        projections=lambda: [],
    )
    for name in _CORE_METHODS:
        setattr(core, name, getattr(modeling.MiniMaxM3Tp4ModelingV2, name).__get__(core))
    core._build_engine = lambda i, num_tokens, shared=True: ("engine", i, num_tokens)
    core._build_moe16_engine = lambda i, num_tokens: ("engine16", i, num_tokens)
    return core


def test_prebuild_takes_the_router_tc_cluster_decision_from_the_device() -> None:
    core = _core()
    core.prebuild_kernels()
    # The generation router's device decision, as the built-in gate makes it.
    assert core.router_tc_cluster16 == bool(family_ops().minimax_m3_router_tc_cluster16(6144))
