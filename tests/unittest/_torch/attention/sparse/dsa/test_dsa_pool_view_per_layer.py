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
"""The DSA metadata's pool view of a layer's own physical K pool.

A DSA cache that keeps some layers' latent KV as FP8 pages beside NVFP4 ones (a mixed-precision DSA
cache with FP8 KV layers) has one physical K pool per format. ``_ensure_pool_view_cached`` keys
its cache by (manager, pool address): a layer of the other pool recomputes it, the NVFP4 (int8)
pool has no token view, the FP8 pool a ``[tokens, 1, head_dim]`` one, and each pool counts its
own tokens. Plain tensors stand in for the pools, so this runs without a GPU.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata

pytestmark = pytest.mark.cpu_only

_TOKENS_PER_BLOCK = 64
_HEAD_DIM = 576
_SLOTS = 5
# Production page counts per slot: 22 NVFP4 layers and 2 FP8 layers.
_NVFP4_PAGES, _FP8_PAGES = 22, 2


def _metadata():
    """Metadata over a manager with an NVFP4 pool (layers 3, 47) and an FP8 pool (91, 92), and
    the layers whose pool the metadata asked for."""
    nvfp4_pool = torch.zeros(
        _SLOTS, _NVFP4_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM // 2, dtype=torch.int8
    )
    fp8_pool = torch.zeros(
        _SLOTS, _FP8_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM, dtype=torch.float8_e4m3fn
    )
    pools = {3: nvfp4_pool, 47: nvfp4_pool, 91: fp8_pool, 92: fp8_pool}
    asked = []

    def get_primary_pool(layer):
        asked.append(layer)
        return pools[layer]

    def get_unique_primary_pool():
        raise ValueError("Mixed-precision DSA storage requires a layer-specific primary pool.")

    manager = SimpleNamespace(
        get_primary_pool=get_primary_pool,
        get_unique_primary_pool=get_unique_primary_pool,
        tokens_per_block=_TOKENS_PER_BLOCK,
        head_dim=_HEAD_DIM,
    )
    md = SimpleNamespace(
        kv_cache_manager=manager,
        _pool_cache_valid=False,
        _cached_pool_key=None,
        _cached_pool_view=None,
        _cached_num_pool_tokens=0,
        _cached_tokens_per_block=0,
        # One context request (five tokens) and two generation requests (one token each).
        block_table=torch.arange(12, dtype=torch.int32).view(3, 4),
        num_contexts=1,
        num_seqs=3,
        num_ctx_tokens=5,
        num_tokens=7,
        req_idx_per_token=torch.tensor([0, 0, 0, 0, 0, 1, 2], dtype=torch.int32),
    )
    md._ensure_pool_view_cached = MethodType(
        DSAtrtllmAttentionMetadata._ensure_pool_view_cached, md
    )
    return md, nvfp4_pool, fp8_pool, asked


def test_each_physical_pool_has_its_own_view():
    md, nvfp4_pool, fp8_pool, _ = _metadata()
    md._ensure_pool_view_cached(3)
    assert md._cached_pool_view is None
    assert md._cached_num_pool_tokens == _SLOTS * _NVFP4_PAGES * _TOKENS_PER_BLOCK
    assert md._cached_tokens_per_block == _TOKENS_PER_BLOCK

    md._ensure_pool_view_cached(91)
    view = md._cached_pool_view
    assert view is not None and view.dtype == torch.float8_e4m3fn
    assert tuple(view.shape) == (_SLOTS * _FP8_PAGES * _TOKENS_PER_BLOCK, 1, _HEAD_DIM)
    assert view.data_ptr() == fp8_pool.data_ptr()
    assert md._cached_num_pool_tokens == _SLOTS * _FP8_PAGES * _TOKENS_PER_BLOCK

    md._ensure_pool_view_cached(47)
    assert md._cached_pool_view is None
    assert md._cached_num_pool_tokens == _SLOTS * _NVFP4_PAGES * _TOKENS_PER_BLOCK
    assert md._cached_pool_key == (id(md.kv_cache_manager), nvfp4_pool.data_ptr())

    # The batch slices do not depend on the pool.
    assert torch.equal(md._cached_block_table_ctx, md.block_table[:1])
    assert torch.equal(md._cached_block_table_gen, md.block_table[1:3])
    assert md._cached_req_idx_ctx.tolist() == [0] * 5
    assert md._cached_req_idx_gen.tolist() == [0, 1]


def test_a_layer_of_the_same_pool_keeps_the_cached_view():
    md, _, fp8_pool, asked = _metadata()
    md._ensure_pool_view_cached(91)
    sentinel = object()
    md._cached_pool_view = sentinel
    md._ensure_pool_view_cached(92)
    assert md._cached_pool_view is sentinel
    assert asked == [91, 92]

    # A step boundary recomputes it.
    md._pool_cache_valid = False
    md._ensure_pool_view_cached(92)
    assert isinstance(md._cached_pool_view, torch.Tensor)
    assert md._cached_pool_view.data_ptr() == fp8_pool.data_ptr()


def test_without_a_layer_the_unique_pool_is_asked():
    """Callers that pass no layer (single-pool DSA caches) keep asking for the unique pool, keyed by
    the manager alone and of the manager's KV dtype, as before per-layer pools."""
    md, nvfp4_pool, _, asked = _metadata()
    md.kv_cache_manager.get_unique_primary_pool = lambda: nvfp4_pool
    md.kv_cache_manager.dtype = tensorrt_llm.bindings.DataType.NVFP4
    md._ensure_pool_view_cached()
    assert asked == []
    assert md._cached_pool_view is None
    assert md._cached_pool_key == (id(md.kv_cache_manager), None)


def test_transform_local_topk_uses_per_layer_pool_on_mixed_manager(monkeypatch):
    """Real ``transform_local_topk_and_prepare_pool_view`` passes ``local_layer_idx`` through
    to ``_ensure_pool_view_cached`` so mixed NVFP4/FP8 managers never hit
    ``get_unique_primary_pool``."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
        transform_local_topk_and_prepare_pool_view,
    )

    md, _, fp8_pool, asked = _metadata()
    md.kv_cache_manager.get_primary_pool_page_index_params = lambda layer_idx: (1, layer_idx)
    md.kv_cache_manager.get_unique_primary_pool = lambda: (_ for _ in ()).throw(
        RuntimeError("mixed manager must not call get_unique_primary_pool")
    )
    remapped = torch.zeros((2, 4), dtype=torch.int32)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "convert_req_index_to_global",
        lambda *args, **kwargs: remapped,
    )
    topk = torch.zeros((2, 4), dtype=torch.int32)

    out_nvfp4, view_nvfp4 = transform_local_topk_and_prepare_pool_view(
        topk, md, layer_idx=3, is_generation=True
    )
    assert out_nvfp4 is remapped
    assert view_nvfp4 is None

    out_fp8, view_fp8 = transform_local_topk_and_prepare_pool_view(
        topk, md, layer_idx=91, is_generation=True
    )
    assert out_fp8 is remapped
    assert view_fp8 is not None and view_fp8.data_ptr() == fp8_pool.data_ptr()
    assert asked == [3, 91]


@pytest.mark.parametrize(
    "sm_version,num_heads_tp,kernel_heads",
    [(100, 1, 128), (90, 8, 8), (90, 16, 16), (90, 32, 32)],
    ids=["sm100-pad128", "sm90-h8", "sm90-h16", "sm90-h32"],
)
@pytest.mark.parametrize("mode", ["get_local_layer_idx", "layer_offsets"])
def test_bf16_caller_derives_local_layer_for_pool_view(
    monkeypatch, mode, sm_version, num_heads_tp, kernel_heads
):
    """``forward_sparse_mla_kvcache_bf16`` passes the derived local layer index, not the global index,
    to ``_ensure_pool_view_cached``, forwards the selected pool view to FlashMLA, and hands the kernel
    the native 8/16/32 query heads on SM90 (128 padded heads on SM100)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import module as dsa_module

    global_layer_idx, local_layer_idx = 5, 91
    wrong_pool = torch.zeros(
        _SLOTS, _FP8_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM, dtype=torch.bfloat16
    )
    selected_pool = torch.zeros(
        _SLOTS, _FP8_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM, dtype=torch.bfloat16
    )
    pools = {global_layer_idx: wrong_pool, local_layer_idx: selected_pool}
    asked: list[int] = []

    def get_primary_pool(layer: int) -> torch.Tensor:
        asked.append(layer)
        return pools[layer]

    manager = SimpleNamespace(
        get_primary_pool=get_primary_pool,
        get_unique_primary_pool=lambda: (_ for _ in ()).throw(
            AssertionError("mixed manager must not call get_unique_primary_pool")
        ),
        tokens_per_block=_TOKENS_PER_BLOCK,
        head_dim=_HEAD_DIM,
        layer_offsets={global_layer_idx: global_layer_idx}
        if mode == "get_local_layer_idx"
        else {global_layer_idx: local_layer_idx},
    )

    md = object.__new__(DSAtrtllmAttentionMetadata)
    md.kv_cache_manager = manager
    md._pool_cache_valid = False
    md._cached_pool_key = None
    md._cached_pool_view = None
    md._cached_num_pool_tokens = 0
    md._cached_tokens_per_block = 0
    md.block_table = torch.arange(4, dtype=torch.int32).view(1, 4)
    md._seq_lens = torch.tensor([2], dtype=torch.int32)
    md._num_contexts = 1
    md._num_generations = 0
    md._num_ctx_tokens = 2
    md._num_tokens = 2
    md.req_idx_per_token = torch.tensor([0, 0], dtype=torch.int32)

    num_tokens = 2
    qk_nope_head_dim, qk_rope_head_dim, kv_lora_rank, v_head_dim = 4, 2, 4, 4
    topk_indices = torch.zeros((num_tokens, 4), dtype=torch.int32)
    mqa_attrs = {
        "sparse_attn_predict": lambda *_args, **_kwargs: (topk_indices, None),
        "mla_rope_append_paged_kv_assign_q": lambda *_args, **_kwargs: None,
    }
    if mode == "get_local_layer_idx":
        mqa_attrs["get_local_layer_idx"] = lambda _md: local_layer_idx
    mla_stub = SimpleNamespace(
        layer_idx=global_layer_idx,
        mqa=SimpleNamespace(**mqa_attrs),
        num_heads_tp=num_heads_tp,
        qk_head_dim=qk_nope_head_dim + qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        kv_lora_rank=kv_lora_rank,
        v_head_dim=v_head_dim,
        softmax_scale=1.0,
        k_b_proj_trans=torch.zeros(
            (num_heads_tp, kv_lora_rank, qk_nope_head_dim), dtype=torch.bfloat16
        ),
        v_b_proj=torch.zeros((num_heads_tp, kv_lora_rank, v_head_dim), dtype=torch.bfloat16),
        _bmm_bf16_out=lambda *_args, **_kwargs: None,
    )

    captured_pools: list[torch.Tensor] = []
    captured_heads: list[int] = []

    def fake_flash_mla_sparse_fwd(q_concat, kv_cache_pool, _topk, _scale):
        captured_pools.append(kv_cache_pool)
        captured_heads.append(q_concat.shape[1])
        return (
            torch.zeros((q_concat.shape[0], q_concat.shape[1], kv_lora_rank), dtype=q_concat.dtype),
        )

    monkeypatch.setattr(dsa_module, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(dsa_module, "flash_mla_sparse_fwd", fake_flash_mla_sparse_fwd)

    q = torch.zeros(
        (num_tokens, num_heads_tp * (qk_nope_head_dim + qk_rope_head_dim)), dtype=torch.bfloat16
    )
    latent_cache = torch.zeros((num_tokens, kv_lora_rank + qk_rope_head_dim), dtype=torch.bfloat16)
    output = torch.zeros((num_tokens, num_heads_tp * v_head_dim), dtype=torch.bfloat16)

    ret = dsa_module.forward_sparse_mla_kvcache_bf16(
        mla_stub, q, latent_cache, md, output, indexer_intermediates=None, is_generation=False
    )

    assert ret is output
    assert asked == [local_layer_idx]
    assert len(captured_pools) == 1
    assert captured_pools[0].data_ptr() == selected_pool.data_ptr()
    assert tuple(captured_pools[0].shape) == (_SLOTS * _FP8_PAGES * _TOKENS_PER_BLOCK, 1, _HEAD_DIM)
    assert captured_heads == [kernel_heads]


def test_grouped_remap_mixed_pool_guards_and_cache_refresh(monkeypatch):
    """Grouped remap disables cross-pool groups and refreshes per-layer pool views for leaders and
    followers on mixed-pool managers."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention

    nvfp4_pool = torch.zeros(
        _SLOTS, _NVFP4_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM // 2, dtype=torch.int8
    )
    fp8_pool = torch.zeros(
        _SLOTS, _FP8_PAGES, 1, _TOKENS_PER_BLOCK * _HEAD_DIM, dtype=torch.float8_e4m3fn
    )
    # Layers 0 & 1 share nvfp4_pool (valid group); layers 2 & 3 have matching scale but different
    # physical pools (must deactivate the group).
    pools = {0: nvfp4_pool, 1: nvfp4_pool, 2: nvfp4_pool, 3: fp8_pool}
    asked: list[int] = []

    def get_primary_pool(layer: int) -> torch.Tensor:
        asked.append(layer)
        return pools[layer]

    manager = SimpleNamespace(
        indexer_k_cache_local_layer_mask=[True, False, True, False],
        get_primary_pool=get_primary_pool,
        get_unique_primary_pool=lambda: (_ for _ in ()).throw(
            AssertionError("mixed manager must not call get_unique_primary_pool")
        ),
        get_primary_pool_page_index_params=lambda layer_idx: (_NVFP4_PAGES, layer_idx),
        tokens_per_block=_TOKENS_PER_BLOCK,
        head_dim=_HEAD_DIM,
    )
    topk = torch.zeros((2, 4), dtype=torch.int32)
    md = SimpleNamespace(
        kv_cache_manager=manager,
        shared_topk_indices=topk,
        block_table=torch.arange(12, dtype=torch.int32).view(3, 4),
        num_contexts=1,
        num_seqs=3,
        num_ctx_tokens=5,
        num_tokens=7,
        req_idx_per_token=torch.tensor([0, 0, 0, 0, 0, 1, 2], dtype=torch.int32),
        _pool_cache_valid=False,
        _cached_pool_key=None,
        _cached_pool_view=None,
        _cached_num_pool_tokens=0,
        _cached_tokens_per_block=0,
        _group_remap_struct=None,
        _group_remap_struct_kv_id=None,
        _group_remap_batched={},
    )
    md._ensure_pool_view_cached = MethodType(
        DSAtrtllmAttentionMetadata._ensure_pool_view_cached, md
    )
    md._ensure_group_remap_struct = MethodType(
        DSAtrtllmAttentionMetadata._ensure_group_remap_struct, md
    )

    batched_out = torch.arange(16, dtype=torch.int32).view(2, 2, 4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "convert_req_index_to_global_grouped",
        lambda *_args: batched_out,
        raising=False,
    )

    struct = md._ensure_group_remap_struct()
    assert struct["group_active"][0] is True
    assert struct["group_active"][2] is False

    leader = SimpleNamespace(indexer=object())
    follower = SimpleNamespace(indexer=None)
    asked.clear()

    out0 = DSATrtllmAttention._grouped_remap_topk_to_global(leader, topk, md, 0, True)
    assert out0 is not None and torch.equal(out0, batched_out[0])
    assert asked == [0]
    assert md._cached_num_pool_tokens == _SLOTS * _NVFP4_PAGES * _TOKENS_PER_BLOCK

    # Simulate an intervening layer switching the cached pool view to the FP8 pool before follower 1.
    md._ensure_pool_view_cached(3)
    assert md._cached_num_pool_tokens == _SLOTS * _FP8_PAGES * _TOKENS_PER_BLOCK
    asked.clear()

    out1 = DSATrtllmAttention._grouped_remap_topk_to_global(follower, topk, md, 1, True)
    assert out1 is not None and torch.equal(out1, batched_out[1])
    assert asked == [1]
    assert md._cached_num_pool_tokens == _SLOTS * _NVFP4_PAGES * _TOKENS_PER_BLOCK
    assert md._cached_pool_view is None
