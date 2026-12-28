# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check graph eligibility for short sparse prefill chunks without a CUDA graph or model weights."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default.modeling import (  # noqa: E501
    PrefillTarget as Bf16Prefill,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default.modeling import (  # noqa: E501
    PrefillTarget as Fp8Prefill,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_nvfp4__sm_10x__default.modeling import (  # noqa: E501
    PrefillTarget as Nvfp4Prefill,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_cls, kv_dtype",
    [
        (Bf16Prefill, torch.bfloat16),
        (Fp8Prefill, torch.float8_e4m3fn),
        (Nvfp4Prefill, torch.float8_e4m3fn),
    ],
    ids=["bf16", "fp8", "nvfp4"],
)
def test_short_sparse_prefill_graph_key(target_cls, kv_dtype):
    """A 64-token chunk can replay at 128 rows. Padding to 256 changes the split-K reduction."""
    target = target_cls.__new__(target_cls)
    target._attn_dispatch_memo = {}
    target._live_rows = torch.tensor([64], dtype=torch.int32)
    block_table = torch.empty((1, 512), dtype=torch.int32)
    kv = SimpleNamespace(
        k=torch.empty(1, dtype=kv_dtype), v=torch.empty(1, dtype=kv_dtype), k_scale=None
    )
    pools = SimpleNamespace(kv=[kv], index_cache=[torch.empty(1)], position_cache=torch.empty(1))
    target.core = SimpleNamespace(
        _bound=SimpleNamespace(pools=pools),
        heads_kv=2,
        index_heads=4,
        index_head_dim=128,
        token_topk=2048,
        compress_ratio=4,
        block_topk=512,
    )
    target._step = SimpleNamespace(
        num_tokens=64,
        physical_tokens=128,
        attn={"num_ctx_tokens": 64, "num_contexts": 1},
        qsa=(None,) * 6 + (block_table, 32),
        qsa_rows=(torch.empty(1),),
        fp8_pages=None,
    )
    assert target._attn_graph_key(torch.empty(128, 1), None, None, None, 0) is not None
    target._step.physical_tokens = 256
    assert target._attn_graph_key(torch.empty(256, 1), None, None, None, 0) is None
