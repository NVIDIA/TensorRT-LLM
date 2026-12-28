# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMaxM3SparseAttentionConfig.indexer_kv_dtype='nvfp4' is accepted only on the fused MSA path that reads it."""

import pytest

from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, None),
        ({"fuse_qkv_index_projection": False}, "fuse_qkv_index_projection=True"),
        ({"sparse_disable_index_value": False}, "sparse_disable_index_value=True"),
    ],
)
def test_nvfp4_requirements(kwargs, message):
    kwargs = {
        "implementation": "msa",
        "fuse_qkv_index_projection": True,
        "indexer_kv_dtype": "nvfp4",
        **kwargs,
    }
    if message is None:
        assert MiniMaxM3SparseAttentionConfig(**kwargs).indexer_kv_dtype == "nvfp4"
        return
    with pytest.raises(ValueError, match=message):
        MiniMaxM3SparseAttentionConfig(**kwargs)
