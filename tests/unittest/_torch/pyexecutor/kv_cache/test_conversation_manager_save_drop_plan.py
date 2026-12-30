# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for KVCacheManagerV2 droppable lifecycle detection and ConversationManager gating."""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _has_droppable_lifecycles,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    KVCacheManagerConfig,
    ReusePolicy,
    SsmLayerConfig,
)


@pytest.mark.cpu_only
def test_has_droppable_lifecycles_classification() -> None:
    gpu_tiers = [GpuCacheTierConfig(quota=1 << 20)]
    full_attn_only = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        commit_min_snapshot=True,
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[
                    BufferConfig(role="key", size=64),
                    BufferConfig(role="value", size=64, reuse_policy=ReusePolicy.REQUIRED),
                ],
                sliding_window_size=None,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            # Private SWA and SSM buffers never enter planCommittedBlockDrop.
            AttentionLayerConfig(
                layer_id=1,
                buffers=[BufferConfig(role="key", size=64, reuse_policy=ReusePolicy.PRIVATE)],
                sliding_window_size=128,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            SsmLayerConfig(
                layer_id=2,
                buffers=[BufferConfig(role="state", size=64)],
                reuse_policy=ReusePolicy.PRIVATE,
            ),
        ],
    )
    assert _has_droppable_lifecycles(full_attn_only) is False

    with_swa = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="key", size=64)],
                sliding_window_size=128,
                reuse_policy=ReusePolicy.REQUIRED,
            )
        ],
    )
    assert _has_droppable_lifecycles(with_swa) is True

    with_ssm = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        commit_min_snapshot=True,
        layers=[
            SsmLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="state", size=64)],
                reuse_policy=ReusePolicy.REQUIRED,
            )
        ],
    )
    assert _has_droppable_lifecycles(with_ssm) is True

    private_ssm_with_required_buffer = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        commit_min_snapshot=True,
        layers=[
            SsmLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="state", size=64, reuse_policy=ReusePolicy.REQUIRED)],
                reuse_policy=ReusePolicy.PRIVATE,
            )
        ],
    )
    assert _has_droppable_lifecycles(private_ssm_with_required_buffer) is True

    private_swa_with_required_buffer = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="key", size=64, reuse_policy=ReusePolicy.REQUIRED)],
                sliding_window_size=128,
                reuse_policy=ReusePolicy.PRIVATE,
            )
        ],
    )
    assert _has_droppable_lifecycles(private_swa_with_required_buffer) is True


@pytest.mark.parametrize(
    ("max_attention_window", "expect_conversation_manager"),
    [
        ([256, 256], False),
        ([256, 32], True),
    ],
)
def test_kvcm2_per_conversation_skips_conversation_manager_for_full_attention(
    max_attention_window: list[int],
    expect_conversation_manager: bool,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.cuda.init()

    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    manager = KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=True,
            enable_partial_reuse=True,
            max_gpu_total_bytes=16 << 20,
            max_attention_window=max_attention_window,
            max_util_for_resume=1.0,
            block_reuse_config=BlockReuseConfig(
                policy="per_conversation",
                max_num_turns=2,
                drop_extended_turns=True,
            ),
        ),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=256,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=4096,
        enable_stats=False,
    )
    try:
        assert (manager.conversation_manager is not None) is expect_conversation_manager
    finally:
        manager.shutdown()
