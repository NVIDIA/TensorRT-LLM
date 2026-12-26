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
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.fp8_k_nvfp4_v import packed_kv_width, split_kv_pages
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import common
from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


@pytest.fixture
def packed_cache_config() -> KvCacheConfig:
    return KvCacheConfig(
        dtype="fp8_k_nvfp4_v",
        use_kv_cache_manager_v2=True,
        tokens_per_block=32,
        max_gpu_total_bytes=32 << 20,
        enable_block_reuse=False,
    )


@pytest.mark.cpu_only
def test_packed_cache_cost(
    packed_cache_config: KvCacheConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_attention_heads=8, num_key_value_heads=2, head_dim=128
        ),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
    )
    slope, fixed = KVCacheManagerV2.get_cache_size_per_token(
        model, Mapping(), num_layers=2, tokens_per_block=32, kv_cache_config=packed_cache_config
    )
    assert (slope, fixed) == (2 * 2 * (128 + 64 + 8), 0)

    # One recurrent and one attention layer. A supplied slope is already packed.
    state = SimpleNamespace(get_states_bytes_per_layer=lambda _: 512)
    monkeypatch.setattr(common, "_get_local_mamba_cache_layout", lambda *a, **kw: (state, 1, 1))
    for override, expected in ((None, 400), (800, 800)):
        assert common._estimate_mamba_hybrid_cache_cost(
            model,
            Mapping(),
            max_batch_size=2,
            kv_cache_config=packed_cache_config,
            tokens_per_block=32,
            max_seq_len=128,
            num_reserved_dummy_slots=0,
            include_explicit_snapshots=False,
            cap_partial_attention_snapshots=False,
            attention_slope_override=override,
        ) == (expected, 1024)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_manager_pages(packed_cache_config: KvCacheConfig) -> None:
    kwargs = dict(
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=128,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.FP8,
        vocab_size=4096,
    )
    windowed = packed_cache_config.model_copy(update={"max_attention_window": [32]})
    with pytest.raises(ValueError, match="sliding-window"):
        KVCacheManagerV2(windowed, **kwargs)
    manager = KVCacheManagerV2(packed_cache_config, **kwargs)
    requests = None
    try:
        assert manager.kv_factor == 1
        assert manager.get_cache_bytes_per_token() == 2 * 2 * (128 + 64 + 8)
        with pytest.raises(ValueError, match="KV sharing"):
            manager.page_table_spec()
        requests = manager.add_dummy_requests([1, 2], token_nums=[34, 33])
        assert requests
        pages = []
        for layer in range(2):
            cache = manager.get_buffers(layer, kv_layout="HND")
            assert cache.shape[1:] == (1, 2, 32, 200)
            (slots,) = manager.get_batch_cache_indices([1], layer_idx=layer, raw_indices=True)
            (indices,) = manager.get_batch_cache_indices([1], layer_idx=layer)
            assert indices == [slot * manager.get_layer_page_index_scale(layer) for slot in slots]
            assert len(set(indices)) == 2 and 0 <= min(indices) <= max(indices) < len(cache)
            for index in indices:
                page = cache[index].view(torch.uint8)
                page.fill_(len(pages) + 1)
                pages.append(page)
        for i, page in enumerate(pages, 1):
            assert (page == i).all()
        if is_blackwell_datacenter():
            _check_cached_prefill_and_decode(manager)
    finally:
        for request in requests or []:
            manager.free_resources(request)
        manager.shutdown()


def _check_cached_prefill_and_decode(manager: KVCacheManagerV2) -> None:
    from tensorrt_llm._torch.attention.backends.flashinfer import (
        FlashInferAttention,
        FlashInferAttentionMetadata,
    )

    # Different cached values distinguish the two page-table rows. Zero keys give uniform weights.
    cache = manager.get_buffers(0, kv_layout="HND")
    keys, values, scales = split_kv_pages(cache, 128)
    blocks = manager.get_batch_cache_indices([1, 2], layer_idx=0)
    for (prefix, _), scale in zip(blocks, (0.25, 0.75), strict=True):
        keys[prefix].zero_()
        values[prefix].fill_(0x22)
        scales[prefix].fill_(scale)
    metadata = FlashInferAttentionMetadata(
        seq_lens=torch.tensor([2, 1], dtype=torch.int32),
        num_contexts=1,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[32, 32]),
        max_num_requests=2,
        max_num_tokens=3,
        kv_cache_manager=manager,
        request_ids=[1, 2],
        workspace_buffer=torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )
    metadata.prepare()
    layer = FlashInferAttention(layer_idx=0, num_heads=8, num_kv_heads=2, head_dim=128)
    q = torch.full((3, 8 * 128), 512.0, dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((3, 2 * 128))
    v = torch.full_like(k, 1.5)
    v[1].neg_()
    out = layer.forward(q, k, v, metadata)
    expected = q.new_tensor([9.5 / 33, 8 / 34, 25.5 / 33])
    torch.testing.assert_close(out, expected[:, None].expand_as(out), atol=0.01, rtol=0.01)


def test_packed_shared_prefix_graph_replay() -> None:
    if not torch.cuda.is_available() or not is_blackwell_datacenter():
        pytest.skip("Requires SM100 or SM103")
    from tensorrt_llm._torch.attention.backends.flashinfer import (
        FlashInferAttention,
        FlashInferAttentionMetadata,
    )

    # Four logical references to three pages: shared zero prefix, private tails.
    cache = torch.zeros((3, 1, 2, 32, 200), dtype=torch.float8_e4m3fn, device="cuda")
    _, values, scales = split_kv_pages(cache, 128)
    values[1:].fill_(0x22)
    scales[1].fill_(0.5)
    scales[2].fill_(1.5)
    manager = SimpleNamespace(
        is_fp8_k_nvfp4_v=True,
        keeps_recurrent_state=False,
        enable_block_reuse=True,
        blocks_in_primary_pool=3,
        max_blocks_per_seq=2,
        tokens_per_block=32,
        get_buffers=lambda *a, **kw: cache,
        get_batch_cache_indices_flat=lambda ids, *a, **kw: torch.tensor(
            [[0, i] for i in ids], dtype=torch.int32
        ).flatten(),
    )
    base = FlashInferAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=2,
        kv_cache_manager=manager,
        workspace_buffer=torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )
    buffers = Buffers()

    def prepare(ids: list[int]) -> FlashInferAttentionMetadata:
        md = base.create_cuda_graph_metadata(len(ids), buffers=buffers)
        md.request_ids = ids
        md.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[63] * len(ids)
        )
        md.prepare()
        return md

    md = prepare([1, 2])
    layer = FlashInferAttention(layer_idx=0, num_heads=8, num_kv_heads=2, head_dim=128)
    q = torch.zeros((2, 8 * 128), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((2, 2 * 128))
    expected = q.new_tensor([0.5, 1.5])[:, None] * (31 / 64)
    torch.testing.assert_close(layer.forward(q, k, k, md), expected.expand_as(q))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.forward(q, k, k, md)

    smaller = prepare([1])
    assert smaller._xqa_block_index.data_ptr() == md._xqa_block_index.data_ptr()
    md.request_ids = [2, 1]
    md.prepare()
    graph.replay()
    torch.testing.assert_close(out, expected.flip(0).expand_as(out))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dim, width", [(128, 200), (256, 400)])
def test_packed_pages(dim: int, width: int) -> None:
    heads = 2
    assert packed_kv_width(dim) == width
    # Adjacent physical slots can contain pages for other layers.
    raw = torch.zeros((6, 1, heads, 32, width), dtype=torch.uint8)
    cache = raw[::2].view(torch.float8_e4m3fn)
    k, v, sf = split_kv_pages(cache, dim)
    n = heads * 32 * dim
    for i, plane in enumerate((k, v, sf), 1):
        assert plane.stride(0) == 2 * heads * 32 * width
        plane[1].view(torch.uint8).fill_(i)
    page = raw[2].flatten()
    assert (page[:n] == 1).all()
    assert (page[n : n + n // 2] == 2).all()
    assert (page[n + n // 2 :] == 3).all()
    assert raw.count_nonzero() == heads * 32 * width


@pytest.mark.cpu_only
def test_reject_homogeneous_pages() -> None:
    with pytest.raises(ValueError, match="Invalid fp8_k_nvfp4_v cache"):
        split_kv_pages(torch.empty((3, 2, 1, 32, 128), dtype=torch.float8_e4m3fn), 128)


@pytest.mark.parametrize("dim, heads", [(128, 2), (256, 1)])
def test_paged_prefill_and_graph_decode(dim: int, heads: int) -> None:
    if not torch.cuda.is_available() or not is_blackwell_datacenter():
        pytest.skip("Requires SM100 or SM103")
    from tensorrt_llm._torch.attention.kernels.blackwell.fp8_k_nvfp4_v import append_and_attend

    with torch.cuda.stream(torch.cuda.Stream()), torch.device("cuda"):
        torch.manual_seed(123)
        fp8 = torch.float8_e4m3fn
        cache = torch.zeros((4, 1, heads, 32, packed_kv_width(dim)), dtype=fp8)
        table = torch.tensor([[2, 0, 3]], dtype=torch.int32)
        ratio = 16 if dim == 128 else 4
        qk_scale = 0.8 * dim**-0.5
        q = torch.randn(67, heads * ratio, dim, dtype=torch.bfloat16)
        k = torch.randn(67, heads, dim, dtype=torch.bfloat16)
        # Exactly representable E2M1 values, varying E4M3 scales per token and group.
        sf = torch.randint(1, 9, (67, heads, dim // 16, 1)).float() / 16
        # The first scale rounds to zero. The second is the smallest E4M3 subnormal.
        sf[0, 0, 0] = 2**-10
        sf[0, 0, 1] = 2**-9
        pattern = torch.tensor([1, -6, 0, 3, -2, 4, 0.5, -1.5]).repeat(2)
        v = (sf * pattern).reshape_as(k).bfloat16()
        out = torch.empty_like(q)
        workspace = torch.empty(64 << 20, dtype=torch.uint8)
        rows = torch.zeros(67, dtype=torch.int32)
        pos = torch.arange(67, dtype=torch.int32)
        cu_kv = torch.tensor([0, 65], dtype=torch.int32)
        lens = cu_kv[1:]
        ptr = torch.tensor([0, 65], dtype=torch.int32)

        def run(start: int, end: int) -> None:
            append_and_attend(
                q[start:end],
                k[start:end],
                v[start:end],
                cache,
                table,
                rows[start:end],
                pos[start:end],
                lens,
                ptr,
                cu_kv,
                end - start,
                out[start:end],
                qk_scale,
                workspace,
            )

        run(0, 65)
        _, _, scales = split_kv_pages(cache, dim)
        assert scales[2, 0].flatten()[::4][:2].float().tolist() == [0.0, 2**-9]
        ptr[1] = 1
        lens.fill_(66)
        run(65, 66)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(65, 66)
        q_ref = q.to(fp8).float()
        k_ref = k.to(fp8).float().repeat_interleave(ratio, dim=1)
        v_ref = v.float().repeat_interleave(ratio, dim=1)
        v_ref[0, :ratio, :16] = 0
        scores = torch.einsum("thd,shd->hts", q_ref, k_ref) * qk_scale
        scores.masked_fill_(torch.ones(67, 67, dtype=torch.bool).triu(1), -torch.inf)
        ref = torch.einsum("hts,shd->thd", scores.softmax(-1), v_ref)
        torch.testing.assert_close(out[:66].float(), ref[:66], atol=0.08, rtol=0.06)
        for x in (q, k, v, pos):
            x[65].copy_(x[66])
        lens.fill_(67)
        graph.replay()
        torch.testing.assert_close(out[65].float(), ref[66], atol=0.08, rtol=0.06)
        assert cache[1].view(torch.uint8).count_nonzero() == 0


def test_mixed_long_decode_reuses_workspace() -> None:
    if not torch.cuda.is_available() or not is_blackwell_datacenter():
        pytest.skip("Requires SM100 or SM103")

    # B1 with an 8K page table selects a multi-CTA reduction on GB200.
    with torch.cuda.stream(torch.cuda.Stream()), torch.device("cuda"):
        fp8 = torch.float8_e4m3fn
        q = torch.zeros((1, 32, 128), dtype=fp8)
        pages = torch.zeros((256, 1, 8, 32, packed_kv_width(128)), dtype=fp8)
        _, values, scales = split_kv_pages(pages, 128)
        values.fill_(0x22)  # Two E2M1 ones per byte.
        scales[:128].fill_(0.25)
        scales[128:].fill_(0.75)
        table = torch.arange(256, dtype=torch.int32).unsqueeze(0)
        cu_q = torch.tensor([0, 1], dtype=torch.int32)
        cu_kv = torch.tensor([0, 4096], dtype=torch.int32)
        out = torch.empty_like(q, dtype=torch.bfloat16)
        workspace = torch.empty(64 << 20, dtype=torch.uint8)

        def run(buffer: torch.Tensor) -> None:
            torch.ops.trtllm.fmha_paged_fp8_k_nvfp4_v(
                q, pages[:, 0], table, cu_kv[1:], cu_q, cu_kv, out, 1, 128**-0.5, buffer
            )

        with pytest.raises(RuntimeError, match="workspace"):
            run(workspace[:256])
        for index in (0, 1, 6):  # Q, pages and output, respectively.
            args = [q, pages[:, 0], table, cu_kv[1:], cu_q, cu_kv, out]
            tensor = args[index]
            args[index] = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
            with pytest.raises(RuntimeError, match="16-byte aligned"):
                torch.ops.trtllm.fmha_paged_fp8_k_nvfp4_v(*args, 1, 128**-0.5, workspace)
        run(workspace)
        torch.testing.assert_close(out, torch.full_like(out, 0.25))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(workspace)
        for length, expected in [(8192, 0.5), (4096, 0.25)]:
            workspace.fill_(0xFF)
            cu_kv[1:].fill_(length)
            graph.replay()
            torch.testing.assert_close(out, torch.full_like(out, expected))
