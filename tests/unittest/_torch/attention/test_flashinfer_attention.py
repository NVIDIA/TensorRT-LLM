# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import random
import unittest
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional, Union
from unittest import mock

import pytest
import torch
from parameterized import parameterized

import tensorrt_llm
from tensorrt_llm._torch.attention.backends import (FlashInferAttention,
                                                    FlashInferAttentionMetadata)
from tensorrt_llm._torch.attention.backends import \
    flashinfer as flashinfer_backend
from tensorrt_llm._torch.attention.backends import triton_prefill
from tensorrt_llm._torch.attention.backends.flashinfer import (
    FlashInferWrappers, PlanParams)
from tensorrt_llm._torch.attention.backends.interface import (
    CustomAttentionMask, PredefinedAttentionMask)
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX


@pytest.mark.cpu_only
def test_flashinfer_rejects_swa_scratch_before_buffer_allocation() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_swa_scratch_reuse = True
    metadata = object.__new__(FlashInferAttentionMetadata)
    metadata.kv_cache_manager = manager
    with pytest.raises(
            ValueError,
            match="FlashInfer attention does not support SWA scratch reuse"):
        metadata.__post_init__()


class TestingFlashInferAttentionMetadata(FlashInferAttentionMetadata):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._num_times_planned = defaultdict(int)

    def get_num_plans(self, plan_params) -> int:
        return self._num_times_planned[plan_params]

    def _plan_with_params(self, plan_params, flashinfer_backend: str = "fa2"):
        if self.needs_plan(plan_params):
            self._num_times_planned[plan_params] += 1
        return super()._plan_with_params(plan_params, flashinfer_backend)


@dataclass(repr=False)
class Scenario:
    num_layers: int
    num_heads: int
    num_kv_heads: Union[int, List[Optional[int]]]
    head_dim: int
    dtype: torch.dtype
    full_page_table: bool = False

    def __repr__(self) -> str:
        if isinstance(self.num_kv_heads, int):
            num_kv_heads_str = str(self.num_kv_heads)
        else:
            num_kv_heads_str = '_'.join(map(str, self.num_kv_heads))
        return f"num_layers:{self.num_layers}-num_heads:{self.num_heads}-num_kv_heads:{num_kv_heads_str}-head_dim:{self.head_dim}-dtype:{self.dtype}{'-full_page_table' if self.full_page_table else ''}"


@dataclass
class CUDAGraphTestScenario:
    batch_size: int
    num_heads: int
    num_kv_heads: Union[int, List[int]]
    head_dim: int
    dtype: torch.dtype
    backend: str = "fa2"


class TestFlashInferAttention(unittest.TestCase):

    def test_swa_page_sanitization_uses_local_window_order(self) -> None:
        metadata = object.__new__(FlashInferAttentionMetadata)
        metadata.kv_cache_manager = SimpleNamespace(
            layer_offsets={
                4: 0,
                5: 1,
                6: 2
            },
            max_attention_window_vec=[128, None, 128],
        )

        sliding_page_indices = torch.tensor([BAD_PAGE_INDEX, 3],
                                            dtype=torch.int32)
        metadata._sanitize_swa_page_indices(sliding_page_indices, layer_idx=4)
        torch.testing.assert_close(sliding_page_indices,
                                   torch.tensor([0, 3], dtype=torch.int32))

        full_page_indices = torch.tensor([BAD_PAGE_INDEX, 3], dtype=torch.int32)
        metadata._sanitize_swa_page_indices(full_page_indices, layer_idx=5)
        torch.testing.assert_close(
            full_page_indices,
            torch.tensor([BAD_PAGE_INDEX, 3], dtype=torch.int32),
        )

    def test_attention_layer_indices_ignore_zero_kv_layers(self) -> None:

        class FakeHybridManager:

            def __init__(self) -> None:
                self.layer_offsets = {10: 0, 20: 1, 30: 2}
                self.num_kv_heads_per_layer = [8, 0, 8]

            def is_attention_layer(self, layer_idx: int) -> bool:
                return layer_idx != 20

        self.assertEqual(
            flashinfer_backend._get_attention_layer_indices(
                FakeHybridManager()), [10, 30])

    @pytest.mark.post_merge
    def test_attention_layer_indices_support_v1_manager(self) -> None:

        class FakeV1Manager:

            def __init__(self) -> None:
                self.layer_offsets = {10: 0, 20: 1}

        self.assertEqual(
            flashinfer_backend._get_attention_layer_indices(FakeV1Manager()),
            [10, 20])

    def test_hybrid_v2_metadata_uses_first_attention_layer_for_prepare(
            self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        class FakeHybridManager:
            get_buffers: mock.Mock
            get_batch_cache_indices_flat: mock.Mock
            blocks_in_primary_pool = 4
            max_blocks_per_seq = 4
            tokens_per_block = 32
            is_vswa = False

            def __init__(self) -> None:
                self.layer_offsets = {10: 0, 20: 1}
                self.layer_to_pool_mapping_dict = {0: 0, 1: 0}

            def is_attention_layer(self, layer_idx: int) -> bool:
                return layer_idx == 20

            def get_layer_page_index_scale(self, layer_idx: int) -> int:
                return 1

        manager = FakeHybridManager()
        manager.get_buffers = mock.Mock(
            side_effect=lambda layer_idx: torch.empty(4) if layer_idx == 20 else
            self.fail("recurrent layer queried for KV buffers"))
        manager.get_batch_cache_indices_flat = mock.Mock(
            return_value=torch.tensor([2], dtype=torch.int32))

        metadata = FlashInferAttentionMetadata(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[1],
            ),
            max_num_requests=1,
            max_num_tokens=1,
            kv_cache_manager=manager,
            request_ids=[7],
            workspace_buffer=torch.empty(1, dtype=torch.uint8, device="cuda"),
            mamba_metadata=False,
        )

        self.assertEqual(metadata._primary_kv_layer_idx, 20)
        manager.get_buffers.assert_called_once_with(20)

        metadata.prepare()

        manager.get_batch_cache_indices_flat.assert_called_once_with(
            [7], [1], layer_idx=20)

    def test_generation_page_table_uses_reserved_block_count(self):
        manager = SimpleNamespace(get_batch_cache_indices=mock.Mock(
            return_value=[list(range(325))]))

        self.assertEqual(
            flashinfer_backend._get_page_table_num_blocks(manager, [98, 99],
                                                          [3, 324],
                                                          num_contexts=1),
            [3, 325],
        )
        manager.get_batch_cache_indices.assert_called_once_with([99])

    def test_decode_query_width_is_part_of_plan_params(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        metadata = FlashInferAttentionMetadata(
            seq_lens=torch.tensor([1, 1], dtype=torch.int32),
            num_contexts=0,
            kv_cache_manager=None,
            request_ids=[0, 1],
            max_num_requests=3,
            max_num_tokens=18,
        )

        def return_plan_params(plan_params, _flashinfer_backend):
            return plan_params

        with mock.patch.object(
                metadata,
                "_plan_with_params",
                side_effect=return_plan_params,
        ):
            single_token_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )
            metadata.seq_lens = torch.tensor([1, 1, 1], dtype=torch.int32)
            larger_single_token_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )
            metadata.seq_lens = torch.tensor([1, 1], dtype=torch.int32)
            metadata._uses_full_generation_page_table = True
            full_page_single_token_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )
            metadata._uses_full_generation_page_table = False
            metadata._is_shared_kv_draft_view = True
            shared_draft_single_token_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )
            metadata._is_shared_kv_draft_view = False
            metadata.seq_lens = torch.tensor([6, 6], dtype=torch.int32)
            multi_token_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )
            metadata.seq_lens = torch.tensor([6, 6, 6], dtype=torch.int32)
            larger_batch_plan = metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )

        self.assertEqual(single_token_plan.q_len_per_req, 1)
        self.assertEqual(larger_single_token_plan.q_len_per_req, 1)
        self.assertEqual(single_token_plan, larger_single_token_plan)
        self.assertEqual(single_token_plan, full_page_single_token_plan)
        self.assertEqual(single_token_plan, shared_draft_single_token_plan)
        self.assertEqual(multi_token_plan.q_len_per_req, 6)
        self.assertNotEqual(single_token_plan, multi_token_plan)
        # The live generation batch size deliberately does not key the cache. Eager metadata
        # replans every wrapper on each prepare() and sizes their block tables by
        # max_num_requests, so keying on it would allocate a fresh wrapper per batch size seen.
        self.assertEqual(multi_token_plan, larger_batch_plan)

        metadata.seq_lens = torch.tensor([6, 5], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "uniform query length"):
            metadata.plan(
                num_heads=32,
                num_kv_heads=4,
                head_dim=512,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
                attention_mask_type=AttentionMaskType.causal.value,
                flashinfer_backend="trtllm-gen",
            )

    def test_cuda_graph_metadata_owns_a_private_plan_cache(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        metadata = FlashInferAttentionMetadata(
            seq_lens=torch.tensor([1, 1], dtype=torch.int32),
            num_contexts=0,
            kv_cache_manager=None,
            request_ids=[0, 1],
            max_num_requests=4,
            max_num_tokens=16,
        )
        plan_params = PlanParams(
            num_heads=32,
            num_kv_heads=4,
            head_dim=128,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            attention_mask_type=AttentionMaskType.causal,
        )
        eager_wrappers = FlashInferWrappers(is_planned=True)
        metadata._plan_params_to_wrappers[plan_params] = eager_wrappers

        graph_metadata = metadata.create_cuda_graph_metadata(2)

        # Wrappers belong to a metadata instance, and the runner builds one metadata per captured
        # batch size. That partitioning -- not the cache key -- is what keeps a graph wrapper from
        # being reused across batch sizes, so PlanParams need not carry the generation batch size.
        self.assertTrue(graph_metadata.is_cuda_graph)
        self.assertIsNot(graph_metadata._plan_params_to_wrappers,
                         metadata._plan_params_to_wrappers)
        self.assertEqual(graph_metadata._plan_params_to_wrappers, {})
        self.assertIs(metadata._plan_params_to_wrappers[plan_params],
                      eager_wrappers)

    def test_generation_page_table_keeps_logical_positions(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        kv_cache_manager = KVCacheManagerV2(
            KvCacheConfig(max_tokens=256),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=128,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.BF16,
        )
        try:
            kv_cache_manager.add_dummy_requests([0], [32],
                                                is_gen=True,
                                                max_num_draft_tokens=3)
            reserved_blocks = kv_cache_manager.get_batch_cache_indices([0])
            self.assertEqual(len(reserved_blocks[0]), 2)

            metadata = FlashInferAttentionMetadata(
                seq_lens=torch.full((1, ), 4, dtype=torch.int32),
                num_contexts=0,
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=[28],
                    use_full_generation_page_table=True,
                ),
                max_num_requests=1,
                max_num_tokens=4,
                kv_cache_manager=kv_cache_manager,
                request_ids=[0],
            )
            metadata.prepare()

            self.assertEqual(metadata.num_blocks, [2])
            torch.testing.assert_close(
                metadata.paged_kv_indptr_decode[:2],
                torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
            )
            torch.testing.assert_close(
                metadata._paged_kv_last_page_len[:1],
                torch.tensor([32], dtype=torch.int32, device="cuda"),
            )
            torch.testing.assert_close(
                metadata._logical_kv_lens[:1],
                torch.tensor([32], dtype=torch.int32, device="cuda"),
            )
            torch.testing.assert_close(
                metadata.positions,
                torch.tensor([28, 29, 30, 31], dtype=torch.int32,
                             device="cuda"),
            )
        finally:
            kv_cache_manager.shutdown()

    def test_spec_decode_offsets_update_append_and_decode_lengths(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        kv_cache_manager = KVCacheManagerV2(
            KvCacheConfig(max_tokens=256),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=128,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=2,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.BF16,
        )
        try:
            metadata = FlashInferAttentionMetadata(
                seq_lens=torch.full((2, ), 4, dtype=torch.int32),
                num_contexts=0,
                kv_cache_params=KVCacheParams(use_cache=True),
                max_num_requests=2,
                max_num_tokens=8,
                kv_cache_manager=kv_cache_manager,
            )
            cached_token_lens = torch.tensor([31, 62],
                                             dtype=torch.int32,
                                             device="cuda")
            positions = torch.tensor([31, 32, 33, 34, 62, 63, 64, 65],
                                     dtype=torch.int32,
                                     device="cuda")
            metadata._cached_token_lens[:2].copy_(cached_token_lens)
            metadata._logical_kv_lens[:2].copy_(cached_token_lens + 4)
            metadata._uses_full_generation_page_table = True
            metadata._positions[:8].copy_(positions)
            kv_lens_buffer = torch.tensor([35, 66],
                                          dtype=torch.int32,
                                          device="cuda")
            metadata._plan_params_to_wrappers = {
                object():
                FlashInferWrappers(
                    is_planned=True,
                    decode_wrapper=SimpleNamespace(
                        _kv_lens_buffer=kv_lens_buffer),
                )
            }
            offsets = torch.tensor([-3, -1], dtype=torch.int32, device="cuda")

            metadata.apply_spec_decode_kv_lens_offsets(
                offsets,
                num_generations=2,
                tokens_per_generation=4,
            )

            torch.testing.assert_close(
                metadata._cached_token_lens[:2],
                torch.tensor([28, 61], dtype=torch.int32, device="cuda"),
            )
            torch.testing.assert_close(
                metadata._logical_kv_lens[:2],
                torch.tensor([32, 65], dtype=torch.int32, device="cuda"),
            )
            torch.testing.assert_close(
                metadata._positions[:8],
                torch.tensor([28, 29, 30, 31, 61, 62, 63, 64],
                             dtype=torch.int32,
                             device="cuda"),
            )
            torch.testing.assert_close(
                kv_lens_buffer,
                torch.tensor([32, 65], dtype=torch.int32, device="cuda"),
            )

            metadata.apply_spec_decode_kv_lens_offsets(
                offsets,
                num_generations=2,
                tokens_per_generation=4,
                restore=True,
            )
            torch.testing.assert_close(metadata._cached_token_lens[:2],
                                       cached_token_lens)
            torch.testing.assert_close(metadata._logical_kv_lens[:2],
                                       cached_token_lens + 4)
            torch.testing.assert_close(metadata._positions[:8], positions)
            torch.testing.assert_close(
                kv_lens_buffer,
                torch.tensor([35, 66], dtype=torch.int32, device="cuda"),
            )
        finally:
            kv_cache_manager.shutdown()

    # 5 tokens per request (4 drafts + 1 bonus). The FP8 cases use a cast (scale 1.0) cache.
    @parameterized.expand([(head_dim, fp8_kv) for head_dim in (256, 512)
                           for fp8_kv in (False, True)])
    def test_xqa_target_verify(self, head_dim: int, fp8_kv: bool):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")
        if torch.cuda.get_device_capability()[0] not in (9, 10, 12):
            self.skipTest("FlashInfer XQA requires SM90, SM100 or SM120")

        num_heads, num_kv_heads, tokens_per_gen = 8, 2, 5
        num_drafts = tokens_per_gen - 1
        cached = [59, 75]
        kv_cache_manager = KVCacheManagerV2(
            KvCacheConfig(max_tokens=512),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=1,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=32,
            max_seq_len=256,
            max_batch_size=2,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=(tensorrt_llm.bindings.DataType.FP8
                   if fp8_kv else tensorrt_llm.bindings.DataType.BF16),
            spec_config=MTPDecodingConfig(max_draft_len=num_drafts),
        )
        try:
            kv_cache_manager.add_dummy_requests(
                [0, 1], [c + tokens_per_gen + num_drafts for c in cached],
                is_gen=True,
                max_num_draft_tokens=num_drafts)
            buf = kv_cache_manager.get_buffers(0)
            generator = torch.Generator(device="cuda")
            generator.manual_seed(0)
            randn = functools.partial(torch.randn,
                                      dtype=torch.bfloat16,
                                      device="cuda",
                                      generator=generator)
            buf.copy_(randn(buf.shape).to(buf.dtype))
            initial_kv = buf.clone()

            def make_layer(quant_algo):
                return FlashInferAttention(
                    layer_idx=0,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    num_kv_heads=num_kv_heads,
                    quant_config=(QuantConfig(quant_algo=quant_algo,
                                              kv_cache_quant_algo=QuantAlgo.FP8)
                                  if fp8_kv else None))

            layer = make_layer(QuantAlgo.FP8)
            num_tokens = 2 * tokens_per_gen
            q = randn(num_tokens, num_heads * head_dim)
            k = randn(num_tokens, num_kv_heads * head_dim)
            v = randn(k.shape)
            # SM90 XQA runs an FP8 cache with head_dim <= 256 on FP8 MMAs, rounding Q and the
            # softmax weights to e4m3: allow one e4m3 step (2**-4) on the O(1) outputs.
            fp8_mma = (fp8_kv and head_dim <= 256
                       and torch.cuda.get_device_capability()[0] == 9)
            tol = dict(atol=2**-4 if fp8_mma else 2e-2, rtol=2e-2)
            out_scale = torch.tensor([4.0], device="cuda")

            def run(num_cached,
                    offsets=None,
                    metadata=None,
                    backend=layer,
                    **forward_kwargs):
                # Undo the previous run's K/V append.
                buf.copy_(initial_kv)
                kv_cache_params = KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=num_cached,
                    use_full_generation_page_table=True,
                )
                if metadata is None:
                    metadata = FlashInferAttentionMetadata(
                        seq_lens=torch.full((2, ),
                                            tokens_per_gen,
                                            dtype=torch.int32),
                        num_contexts=0,
                        kv_cache_params=kv_cache_params,
                        max_num_requests=2,
                        max_num_tokens=num_tokens,
                        kv_cache_manager=kv_cache_manager,
                        request_ids=[0, 1],
                    )
                else:
                    metadata.kv_cache_params = kv_cache_params
                metadata.prepare()
                if offsets is not None:
                    metadata.apply_spec_decode_kv_lens_offsets(
                        torch.tensor(offsets, dtype=torch.int32, device="cuda"),
                        num_generations=2,
                        tokens_per_generation=tokens_per_gen,
                    )
                return backend.forward(q, k, v, metadata,
                                       **forward_kwargs), metadata

            def reference_attention(window):
                """fp32 attention over each request's cached K/V and this step's K/V."""
                buf.copy_(initial_kv)
                cache = kv_cache_manager.get_buffers(0, kv_layout="HND")
                pages = kv_cache_manager.get_batch_cache_indices([0, 1])
                out = []
                for i, (num_cached, ids) in enumerate(zip(cached, pages)):
                    rows = slice(i * tokens_per_gen, (i + 1) * tokens_per_gen)
                    # [2, tokens, num_kv_heads, head_dim]
                    cached_kv = cache[torch.tensor(ids)].permute(1, 0, 3, 2, 4)
                    cached_kv = cached_kv.flatten(1, 2)[:, :num_cached]
                    new_kv = torch.stack(
                        (k[rows], v[rows])).view(2, tokens_per_gen,
                                                 num_kv_heads, head_dim)
                    kv = torch.cat((cached_kv, new_kv.to(cache.dtype)), dim=1)
                    key, value = kv.float().repeat_interleave(num_heads //
                                                              num_kv_heads,
                                                              dim=2)
                    query = q[rows].float().view(tokens_per_gen, num_heads,
                                                 head_dim)
                    scores = torch.einsum("qhd,khd->hqk", query,
                                          key) / head_dim**0.5
                    key_pos = torch.arange(num_cached + tokens_per_gen,
                                           device="cuda")
                    query_pos = key_pos[num_cached:, None]
                    masked = key_pos > query_pos
                    if window is not None:
                        masked |= key_pos <= query_pos - window
                    probs = scores.masked_fill(masked,
                                               float("-inf")).softmax(-1)
                    out.append(
                        torch.einsum("hqk,khd->qhd", probs,
                                     value).reshape(tokens_per_gen, -1))
                return torch.cat(out).to(q.dtype)

            # Sliding-window and windowless layers must both match the reference. The windowless
            # case runs last: the overlap checks below reuse its reference and metadata.
            for window in (48, None):
                reference = reference_attention(window)
                exact, metadata = run(cached, attention_window_size=window)
                # The full page table routes this generation-only step to XQA.
                self.assertTrue(metadata._xqa_target.in_use)
                torch.testing.assert_close(exact, reference, **tol)
                if fp8_kv:
                    # With an FP8 cache XQA writes the FP8 input of an FP8 o_proj: the output
                    # times out_scale (o_proj's inverse input scale), cast to FP8.
                    fp8_out, _ = run(cached,
                                     attention_window_size=window,
                                     out_scale=out_scale)
                    self.assertEqual(fp8_out.dtype, torch.float8_e4m3fn)
                    torch.testing.assert_close(fp8_out.float() / 4.0,
                                               exact.float(),
                                               atol=1e-2,
                                               rtol=7e-2)
                    # An NVFP4 o_proj also passes out_scale but takes no FP8 input.
                    nvfp4_out, _ = run(cached,
                                       attention_window_size=window,
                                       backend=make_layer(QuantAlgo.NVFP4),
                                       out_scale=out_scale)
                    torch.testing.assert_close(nvfp4_out, exact)

            # Overlap: the host assumed all drafts of request 0 were accepted; the device
            # offset rewinds it, so the step appends and attends exactly as the reference. The
            # first run builds the XQA inputs inside forward, after the offsets; the second
            # rebuilds them in prepare(), before the offsets.
            for prepared in (None, metadata):
                corrected, overlap = run([cached[0] + num_drafts, cached[1]],
                                         [-num_drafts, 0],
                                         metadata=prepared)
                # Request 0 reserves three pages, though the corrected length fills only two.
                self.assertEqual(overlap.num_blocks[0], 3)
                torch.testing.assert_close(corrected, reference, **tol)
        finally:
            kv_cache_manager.shutdown()

    def test_fp8_kv_prefill_runs_on_prims_on_sm120(self):
        """SM120 + FP8 KV: paged prefill takes cute-dsl-prims, survives a
        re-plan, and matches an fp32 reference (Qwen3.6-35B-A3B attention
        shape: a short query over a long cached prefix, a longer chunk, and a
        decode request in the same batch)."""
        if not flashinfer_backend._is_sm120_prims_prefill_arch():
            self.skipTest("cute-dsl-prims needs SM120")

        num_heads, num_kv_heads, head_dim = 16, 2, 256
        cached = [2048, 96, 300]
        new_tokens = [8, 64, 1]
        num_contexts = 2
        request_ids = [0, 1, 2]
        kv_cache_manager = KVCacheManagerV2(
            KvCacheConfig(max_tokens=4096),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=1,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=32,
            max_seq_len=4096,
            max_batch_size=3,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.FP8,
        )
        try:
            kv_cache_manager.add_dummy_requests(
                request_ids, [c + n for c, n in zip(cached, new_tokens)])
            cache = kv_cache_manager.get_buffers(0, kv_layout="HND")
            assert cache is not None
            generator = torch.Generator(device="cuda")
            generator.manual_seed(0)
            randn = functools.partial(torch.randn,
                                      dtype=torch.bfloat16,
                                      device="cuda",
                                      generator=generator)
            cache.copy_(randn(cache.shape).to(cache.dtype))
            initial_kv = cache.clone()
            num_tokens = sum(new_tokens)
            q = randn(num_tokens, num_heads * head_dim)
            k = randn(num_tokens, num_kv_heads * head_dim)
            v = randn(k.shape)

            # fp32 causal attention over each request's FP8 cache, with Q
            # rounded to e4m3 as prims computes it.
            q_fp8 = q.to(torch.float8_e4m3fn).float()
            pages = kv_cache_manager.get_batch_cache_indices(request_ids)
            expected, start = [], 0
            for num_cached, num_new, ids in zip(cached[:num_contexts],
                                                new_tokens, pages):
                rows = slice(start, start + num_new)
                start += num_new
                cached_kv = cache[torch.tensor(ids)].permute(1, 0, 3, 2, 4)
                cached_kv = cached_kv.flatten(1, 2)[:, :num_cached]
                new_kv = torch.stack(
                    (k[rows], v[rows])).view(2, num_new, num_kv_heads,
                                             head_dim).to(cache.dtype)
                key, value = torch.cat(
                    (cached_kv, new_kv),
                    dim=1).float().repeat_interleave(num_heads // num_kv_heads,
                                                     dim=2)
                query = q_fp8[rows].view(num_new, num_heads, head_dim)
                scores = torch.einsum("qhd,khd->hqk", query,
                                      key) / head_dim**0.5
                key_pos = torch.arange(num_cached + num_new, device="cuda")
                probs = scores.masked_fill(key_pos > key_pos[num_cached:, None],
                                           float("-inf")).softmax(-1)
                expected.append(
                    torch.einsum("hqk,khd->qhd", probs,
                                 value).reshape(num_new, -1))
            expected = torch.cat(expected)

            layer = FlashInferAttention(
                layer_idx=0,
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8))
            metadata = FlashInferAttentionMetadata(
                seq_lens=torch.tensor(new_tokens, dtype=torch.int32),
                num_contexts=num_contexts,
                kv_cache_params=KVCacheParams(use_cache=True,
                                              num_cached_tokens_per_seq=cached),
                max_num_requests=3,
                max_num_tokens=num_tokens,
                kv_cache_manager=kv_cache_manager,
                request_ids=request_ids,
            )
            metadata.prepare()
            out = layer.forward(q, k, v, metadata)
            # A second step re-plans the cached wrappers with the decode
            # wrapper's backend ("auto" on SM120, not "fa2"); the prefill
            # wrapper must keep prims and the dtypes it was built for.
            cache.copy_(initial_kv)
            metadata.prepare()
            torch.testing.assert_close(layer.forward(q, k, v, metadata),
                                       out,
                                       rtol=0,
                                       atol=0)
            self.assertEqual(
                {
                    w.prefill_wrapper._backend
                    for w in metadata._plan_params_to_wrappers.values()
                    if w.prefill_wrapper is not None
                }, {flashinfer_backend._PRIMS_PREFILL_BACKEND})
            ctx = out[:start].float()
            # Measured 2.13e-2 on RTX PRO 6000 (FlashInfer 0.7.3): only the
            # e4m3 softmax weights differ from fp32 (these random inputs have
            # far flatter scores than a model's).
            self.assertLess(((ctx - expected).norm() / expected.norm()).item(),
                            3e-2)
        finally:
            kv_cache_manager.shutdown()

    def test_separate_kv_draft_metadata_uses_draft_manager(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest("FlashInfer trtllm-gen requires SM100 or SM103")

        def create_manager():
            return KVCacheManagerV2(
                KvCacheConfig(max_tokens=256),
                tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
                num_layers=1,
                num_kv_heads=1,
                head_dim=128,
                tokens_per_block=32,
                max_seq_len=64,
                max_batch_size=2,
                mapping=Mapping(world_size=1, tp_size=1, rank=0),
                dtype=tensorrt_llm.bindings.DataType.BF16,
            )

        target_manager = create_manager()
        draft_manager = create_manager()
        try:
            target_manager.add_dummy_requests([0, 1], [31, 45], is_gen=True)
            draft_manager.add_dummy_requests([0, 1], [31, 45],
                                             is_gen=True,
                                             max_num_draft_tokens=3)
            metadata = FlashInferAttentionMetadata(
                seq_lens=torch.ones(2, dtype=torch.int32),
                num_contexts=0,
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=[30, 44],
                ),
                max_num_requests=2,
                max_num_tokens=8,
                kv_cache_manager=target_manager,
                request_ids=[0, 1],
                is_cuda_graph=True,
            )
            metadata.prepare()
            draft_metadata = metadata.get_draft_metadata(draft_manager)

            self.assertIs(draft_metadata.kv_cache_manager, draft_manager)
            self.assertFalse(hasattr(metadata, "kv_lens_cuda"))
            torch.testing.assert_close(
                draft_metadata.kv_lens_cuda[:2],
                torch.tensor([31, 45], dtype=torch.int32, device="cuda"),
            )
            draft_blocks = draft_manager.get_batch_cache_indices([0, 1])
            self.assertEqual(draft_metadata.num_blocks,
                             list(map(len, draft_blocks)))

            layer = FlashInferAttention(
                layer_idx=0,
                num_heads=1,
                num_kv_heads=1,
                head_dim=128,
                flashinfer_backend="trtllm-gen",
            )
            q = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            self.assertEqual(
                layer.forward(q, k, v, draft_metadata).shape, q.shape)
            for wrappers in draft_metadata._plan_params_to_wrappers.values():
                torch.testing.assert_close(
                    wrappers.decode_wrapper._kv_lens_buffer[:2],
                    draft_metadata.kv_lens_cuda[:2],
                )

            with mock.patch.object(
                    draft_metadata,
                    "_plan_with_params",
                    wraps=draft_metadata._plan_with_params,
            ) as replan, mock.patch.object(
                    draft_metadata,
                    "_build_decode_block_tables",
            ) as refresh_block_tables:
                metadata.prepare()
            replan.assert_not_called()
            self.assertEqual(refresh_block_tables.call_count,
                             len(draft_metadata._plan_params_to_wrappers))
        finally:
            target_manager.shutdown()
            draft_manager.shutdown()

    def test_ragged_no_kv_cuda_graph_uses_stable_indptr_aliases(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for FlashInfer metadata")

        class FakeRaggedWrapper:

            def plan(self, **kwargs):
                self.plan_kwargs = kwargs

        metadata = FlashInferAttentionMetadata(
            seq_lens=torch.tensor([3, 5], dtype=torch.int32),
            num_contexts=2,
            kv_cache_manager=None,
            request_ids=[0, 1],
            max_num_requests=2,
            max_num_tokens=8,
        )
        metadata.is_cuda_graph = True
        plan_params = PlanParams(
            num_heads=2,
            num_kv_heads=2,
            head_dim=4,
            q_dtype=torch.float16,
            kv_dtype=torch.float16,
            attention_mask_type=AttentionMaskType.padding,
        )
        wrapper = FakeRaggedWrapper()

        with mock.patch.object(
                flashinfer_backend.flashinfer,
                "BatchPrefillWithRaggedKVCacheWrapper",
                FakeRaggedWrapper,
        ):
            metadata._plan_ragged_no_kv(plan_params, wrapper, "cudnn")

        self.assertIn("kv_indptr", wrapper.plan_kwargs)
        self.assertNotIn("v_indptr", wrapper.plan_kwargs)
        self.assertNotIn("o_indptr", wrapper.plan_kwargs)

    @parameterized.expand([
        Scenario(num_layers=1,
                 num_heads=32,
                 num_kv_heads=8,
                 head_dim=128,
                 dtype=torch.bfloat16),
        Scenario(num_layers=2,
                 num_heads=32,
                 num_kv_heads=8,
                 head_dim=64,
                 dtype=torch.float16),
        Scenario(num_layers=2,
                 num_heads=32,
                 num_kv_heads=[8, 16],
                 head_dim=128,
                 dtype=torch.bfloat16),
        Scenario(num_layers=3,
                 num_heads=32,
                 num_kv_heads=[8, None, 16],
                 head_dim=64,
                 dtype=torch.float16),
        Scenario(num_layers=1,
                 num_heads=32,
                 num_kv_heads=8,
                 head_dim=128,
                 dtype=torch.bfloat16,
                 full_page_table=True),
        Scenario(num_layers=3,
                 num_heads=32,
                 num_kv_heads=[8, None, 16],
                 head_dim=64,
                 dtype=torch.float16,
                 full_page_table=True),
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    def test_flashinfer_attention(self, scenario: Scenario):
        if (scenario.full_page_table
                and torch.cuda.get_device_capability()[0] not in (9, 10, 12)):
            self.skipTest("FlashInfer XQA requires SM90, SM100 or SM120")
        num_layers = scenario.num_layers
        num_heads = scenario.num_heads
        num_kv_heads = scenario.num_kv_heads
        head_dim = scenario.head_dim
        dtype = scenario.dtype

        device = torch.device('cuda')

        # TODO: make these a part of the scenario?
        num_gens = 2
        context_sequence_lengths = [3, 2]
        sequence_lengths = context_sequence_lengths + [1] * num_gens
        past_seen_tokens = [30, 40, 62, 75]
        batch_size = num_gens + len(context_sequence_lengths)
        request_ids = list(range(batch_size))
        token_nums = (torch.tensor(sequence_lengths) +
                      torch.tensor(past_seen_tokens)).tolist()

        num_blocks = 16
        tokens_per_block = 128
        max_seq_len = tokens_per_block * num_blocks
        mapping = Mapping(world_size=1, tp_size=1, rank=0)

        if dtype == torch.float16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype for unit test")

        kv_cache_config = KvCacheConfig(max_tokens=num_blocks *
                                        tokens_per_block)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )
        try:
            kv_cache_manager.add_dummy_requests(request_ids, token_nums)

            for i in kv_cache_manager.layer_offsets:
                buf = kv_cache_manager.get_buffers(i)
                if buf is not None:
                    torch.nn.init.normal_(buf)
                    del buf

            if isinstance(num_kv_heads, int):
                num_kv_heads = [num_kv_heads] * num_layers

            contexts_per_layer = []
            gens_per_layer = []

            for layer_idx in range(num_layers):
                kv_heads = num_kv_heads[layer_idx]
                if kv_heads is None:
                    continue

                context_qs = [
                    torch.randn(sequence_length,
                                num_heads * head_dim,
                                dtype=dtype,
                                device=device)
                    for sequence_length in context_sequence_lengths
                ]

                context_ks = [
                    torch.randn(sequence_length,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device)
                    for sequence_length in context_sequence_lengths
                ]
                context_vs = [
                    torch.randn(sequence_length,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device)
                    for sequence_length in context_sequence_lengths
                ]

                contexts_per_layer.append((context_qs, context_ks, context_vs))

                gen_qs = [
                    torch.randn(1,
                                num_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(num_gens)
                ]

                gen_ks = [
                    torch.randn(1,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(num_gens)
                ]

                gen_vs = [
                    torch.randn(1,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(num_gens)
                ]

                gens_per_layer.append((gen_qs, gen_ks, gen_vs))

            layers = [
                FlashInferAttention(
                    layer_idx=layer_idx,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    num_kv_heads=kv_heads,
                ) for layer_idx, kv_heads in enumerate(num_kv_heads)
                if kv_heads is not None
            ]

            # [context_1, context_2, gen_1, gen_2]
            results_1 = []

            seq_lens = torch.tensor(sequence_lengths).int()
            attn_metadata = TestingFlashInferAttentionMetadata(
                seq_lens=seq_lens,
                num_contexts=len(context_sequence_lengths),
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=past_seen_tokens,
                    use_full_generation_page_table=scenario.full_page_table),
                max_num_requests=4,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=request_ids,
            )

            attn_metadata.prepare()
            for attn_layer_idx, flashinfer_attn in enumerate(layers):
                context_qs, context_ks, context_vs = contexts_per_layer[
                    attn_layer_idx]
                gen_qs, gen_ks, gen_vs = gens_per_layer[attn_layer_idx]

                q = torch.cat((*context_qs, *gen_qs))
                k = torch.cat((*context_ks, *gen_ks))
                v = torch.cat((*context_vs, *gen_vs))

                result_1 = flashinfer_attn.forward(q, k, v, attn_metadata)
                self.assertEqual(result_1.size()[0],
                                 sum(context_sequence_lengths) + num_gens)

                # validate kv cache was updated expectedly
                cache_buf = kv_cache_manager.get_buffers(
                    flashinfer_attn.layer_idx,
                    kv_layout=attn_metadata.kv_layout)
                if attn_metadata.kv_layout == "HND":
                    cache_buf = cache_buf.transpose(2, 3).contiguous()
                assert cache_buf is not None
                num_kv_heads = cache_buf.size(-2)

                # validate contexts
                block_ids_per_seq = kv_cache_manager.get_batch_cache_indices(
                    request_ids)
                for seq_id in range(len(context_sequence_lengths)):
                    # get a contiguous copy of the cache for the sequence
                    block_ids = block_ids_per_seq[seq_id]
                    last_block_len = attn_metadata.paged_kv_last_page_len[
                        seq_id]
                    cached_kvs = torch.concat(
                        cache_buf[block_ids, :].unbind(dim=0), dim=1)
                    # only look at new tokens added
                    cached_kvs = cached_kvs[:, past_seen_tokens[seq_id]:
                                            last_block_len]

                    # compare to input kvs
                    torch.testing.assert_close(
                        cached_kvs[0].to(context_ks[seq_id].dtype),
                        context_ks[seq_id].view(-1, num_kv_heads, head_dim))
                    torch.testing.assert_close(
                        cached_kvs[1].to(context_vs[seq_id].dtype),
                        context_vs[seq_id].view(-1, num_kv_heads, head_dim))

                # validate generations (same way)
                for gen_seq_id in range(num_gens):
                    seq_id = len(context_sequence_lengths) + gen_seq_id
                    block_ids = block_ids_per_seq[seq_id]
                    last_block_len = attn_metadata.paged_kv_last_page_len[
                        seq_id]
                    cached_kvs = torch.concat(
                        cache_buf[block_ids, :].unbind(dim=0),
                        dim=1)[:, past_seen_tokens[seq_id]:last_block_len]

                    torch.testing.assert_close(
                        cached_kvs[0],
                        gen_ks[gen_seq_id].view(-1, num_kv_heads, head_dim))
                    torch.testing.assert_close(
                        cached_kvs[1],
                        gen_vs[gen_seq_id].view(-1, num_kv_heads, head_dim))

                results_1.append(result_1)
                if scenario.full_page_table:
                    self.assertTrue(attn_metadata._xqa_target.in_use)
                del cache_buf

            for plan_params in attn_metadata._plan_params_to_wrappers.keys():
                self.assertEqual(attn_metadata.get_num_plans(plan_params), 1)

            # prepare() defers re-planning to forward_impl only when multiple
            # wrappers share one workspace_buffer (hybrid attention); for the
            # single-wrapper case it re-plans eagerly so cuda-graph capture works.
            attn_metadata.prepare()
            defer_plan = len(attn_metadata._plan_params_to_wrappers) > 1
            for wrappers in attn_metadata._plan_params_to_wrappers.values():
                self.assertEqual(wrappers.is_planned, not defer_plan)

            # [context_1, gen_1]
            results_2 = []
            num_cached_tokens_per_seq = [
                j for j in [
                    past_seen_tokens[0], past_seen_tokens[len(
                        context_sequence_lengths)]
                ]
            ]

            seq_lens = torch.tensor([context_sequence_lengths[0], 1],
                                    dtype=torch.int)
            attn_metadata = TestingFlashInferAttentionMetadata(
                seq_lens=seq_lens,
                num_contexts=1,
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=num_cached_tokens_per_seq,
                    use_full_generation_page_table=scenario.full_page_table),
                max_num_requests=2,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=[0, 2],
            )

            attn_metadata.prepare()

            for attn_layer_idx, flashinfer_attn in enumerate(layers):
                context_qs, context_ks, context_vs = contexts_per_layer[
                    attn_layer_idx]
                gen_qs, gen_ks, gen_vs = gens_per_layer[attn_layer_idx]

                result_2 = flashinfer_attn.forward(
                    torch.cat((context_qs[0], gen_qs[0])),
                    torch.cat((context_ks[0], gen_ks[0])),
                    torch.cat((context_vs[0], gen_vs[0])), attn_metadata)
                self.assertEqual(result_2.size()[0],
                                 context_sequence_lengths[0] + 1)
                results_2.append(result_2)

            for plan_params in attn_metadata._plan_params_to_wrappers.keys():
                self.assertEqual(attn_metadata.get_num_plans(plan_params), 1)

            # prepare() defers re-planning to forward_impl only when multiple
            # wrappers share one workspace_buffer (hybrid attention); for the
            # single-wrapper case it re-plans eagerly so cuda-graph capture works.
            attn_metadata.prepare()
            defer_plan = len(attn_metadata._plan_params_to_wrappers) > 1
            for wrappers in attn_metadata._plan_params_to_wrappers.values():
                self.assertEqual(wrappers.is_planned, not defer_plan)

            # [context_2, gen_2]
            results_3 = []
            num_cached_tokens_per_seq = [
                j for j in [
                    past_seen_tokens[1], past_seen_tokens[
                        len(context_sequence_lengths) + 1]
                ]
            ]

            seq_lens = torch.tensor([context_sequence_lengths[1], 1],
                                    dtype=torch.int)
            attn_metadata = TestingFlashInferAttentionMetadata(
                seq_lens=seq_lens,
                num_contexts=1,
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=num_cached_tokens_per_seq,
                    use_full_generation_page_table=scenario.full_page_table),
                max_num_requests=2,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=[1, 3],
            )

            attn_metadata.prepare()
            for attn_layer_idx, flashinfer_attn in enumerate(layers):
                context_qs, context_ks, context_vs = contexts_per_layer[
                    attn_layer_idx]
                gen_qs, gen_ks, gen_vs = gens_per_layer[attn_layer_idx]

                result_3 = flashinfer_attn.forward(
                    torch.cat((context_qs[1], gen_qs[1])),
                    torch.cat((context_ks[1], gen_ks[1])),
                    torch.cat((context_vs[1], gen_vs[1])), attn_metadata)
                self.assertEqual(result_3.size()[0],
                                 context_sequence_lengths[1] + 1)
                results_3.append(result_3)

            for plan_params in attn_metadata._plan_params_to_wrappers.keys():
                self.assertEqual(attn_metadata.get_num_plans(plan_params), 1)

            # prepare() defers re-planning to forward_impl only when multiple
            # wrappers share one workspace_buffer (hybrid attention); for the
            # single-wrapper case it re-plans eagerly so cuda-graph capture works.
            attn_metadata.prepare()
            defer_plan = len(attn_metadata._plan_params_to_wrappers) > 1
            for wrappers in attn_metadata._plan_params_to_wrappers.values():
                self.assertEqual(wrappers.is_planned, not defer_plan)

            # assert value

            for result_1, result_2, result_3 in zip(results_1, results_2,
                                                    results_3):
                torch.testing.assert_close(
                    torch.cat((
                        result_1[:context_sequence_lengths[0] +
                                 context_sequence_lengths[1], :],
                        result_1[sum(context_sequence_lengths
                                     ):sum(context_sequence_lengths) + 2],
                    )),
                    torch.cat((
                        result_2[:context_sequence_lengths[0], :],
                        result_3[:context_sequence_lengths[1], :],
                        result_2[context_sequence_lengths[0]:, :],
                        result_3[context_sequence_lengths[1]:, :],
                    )))

            # Reuse the final context+generation batch to exercise variable
            # prefill bounds without losing the sliding window on decode.
            if scenario.full_page_table:
                for layer in layers:
                    self.assertFalse(
                        layer.supports_variable_window(attn_metadata))
                return
            window = 8
            length = context_sequence_lengths[1]
            prefix = past_seen_tokens[1]
            positions = torch.arange(prefix,
                                     prefix + length,
                                     device=device,
                                     dtype=torch.int32)
            starts = (positions - window + 1).clamp_min(0)
            nhd_metadata = TestingFlashInferAttentionMetadata(
                seq_lens=attn_metadata.seq_lens,
                num_contexts=1,
                kv_cache_params=attn_metadata.kv_cache_params,
                max_num_requests=2,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=[1, 3],
                kv_layout="NHD")
            nhd_metadata.prepare()
            for attn_layer_idx, flashinfer_attn in enumerate(layers):
                context_qs, context_ks, context_vs = contexts_per_layer[
                    attn_layer_idx]
                gen_qs, gen_ks, gen_vs = gens_per_layer[attn_layer_idx]
                q = torch.cat((context_qs[1], gen_qs[1]))
                k = torch.cat((context_ks[1], gen_ks[1]))
                v = torch.cat((context_vs[1], gen_vs[1]))
                reference = flashinfer_attn.forward(
                    q, k, v, attn_metadata, attention_window_size=window)
                self.assertTrue(
                    flashinfer_attn.supports_variable_window(attn_metadata))
                with mock.patch.object(
                        triton_prefill,
                        "triton_prefill_with_custom_mask",
                        wraps=triton_prefill.triton_prefill_with_custom_mask
                ) as compact:
                    actual = flashinfer_attn.forward(
                        q,
                        k,
                        v,
                        attn_metadata,
                        attention_window_size=window,
                        variable_window_token_starts=starts,
                        variable_window_token_ends=positions)
                compact.assert_called_once()
                self.assertIs(
                    compact.call_args.kwargs["variable_window_token_starts"],
                    starts)
                self.assertIs(
                    compact.call_args.kwargs["variable_window_token_ends"],
                    positions)
                with mock.patch.object(flashinfer_attn, "has_fp8_kv_cache",
                                       True), self.assertRaisesRegex(
                                           ValueError, "without FP8 KV"):
                    flashinfer_attn.forward(
                        q,
                        k,
                        v,
                        attn_metadata,
                        variable_window_token_starts=starts,
                        variable_window_token_ends=positions)
                torch.testing.assert_close(actual[:length],
                                           reference[:length],
                                           atol=1e-2,
                                           rtol=1e-2)
                torch.testing.assert_close(actual[length:], reference[length:])

                # Dense custom-mask fallback must preserve decode's sliding window too.
                kv_positions = torch.arange(prefix + length, device=device)
                dense_mask = ((kv_positions[None, :] >= starts[:, None])
                              & (kv_positions[None, :] <= positions[:, None]))
                dense_mask_flat = dense_mask.flatten().contiguous()
                with mock.patch.object(
                        flashinfer_attn, "flashinfer_backend",
                        "trtllm-gen"), mock.patch.object(
                            triton_prefill,
                            "triton_prefill_with_custom_mask",
                            wraps=triton_prefill.triton_prefill_with_custom_mask
                        ) as prefill:
                    dense_actual = flashinfer_attn.forward(
                        q,
                        k,
                        v,
                        attn_metadata,
                        attention_window_size=window,
                        attention_mask=CustomAttentionMask.CUSTOM,
                        attention_mask_data=dense_mask_flat)
                prefill.assert_called_once()
                self.assertIs(prefill.call_args.kwargs["custom_mask"],
                              dense_mask_flat)
                self.assertEqual(prefill.call_args.kwargs["max_len_extend"],
                                 length)
                torch.testing.assert_close(dense_actual[:length],
                                           reference[:length],
                                           atol=1e-2,
                                           rtol=1e-2)
                torch.testing.assert_close(dense_actual[length:],
                                           reference[length:],
                                           atol=1e-2,
                                           rtol=1e-2)

                # Under trtllm-gen + FP8 KV cache, the Triton custom-mask prefill
                # fallback must receive compute-dtype Q/K/V (while decode still uses
                # FP8 Q when generation tokens are present).
                fp8_kv_cache = torch.empty_like(kv_cache_manager.get_buffers(
                    flashinfer_attn.layer_idx,
                    kv_layout=attn_metadata.kv_layout),
                                                dtype=torch.float8_e4m3fn)
                with mock.patch.object(
                        flashinfer_attn, "flashinfer_backend",
                        "trtllm-gen"), mock.patch.object(
                            flashinfer_attn, "has_fp8_kv_cache",
                            True), mock.patch.object(
                                kv_cache_manager,
                                "get_buffers",
                                return_value=fp8_kv_cache), mock.patch.object(
                                    flashinfer_backend, "_append_paged_kv_cache"
                                ) as append_kv, mock.patch.object(
                                    triton_prefill,
                                    "triton_prefill_with_custom_mask"
                                ) as fp8_prefill, mock.patch.object(
                                    attn_metadata,
                                    "plan") as fp8_plan, mock.patch.object(
                                        attn_metadata,
                                        "get_decode_wrapper") as get_decode:
                    flashinfer_attn.forward(
                        q,
                        k,
                        v,
                        attn_metadata,
                        attention_window_size=window,
                        attention_mask=CustomAttentionMask.CUSTOM,
                        attention_mask_data=dense_mask_flat)
                append_kv.assert_called_once()
                self.assertEqual(append_kv.call_args.kwargs["append_key"].dtype,
                                 torch.float8_e4m3fn)
                self.assertEqual(
                    append_kv.call_args.kwargs["append_value"].dtype,
                    torch.float8_e4m3fn)
                fp8_prefill.assert_called_once()
                self.assertEqual(fp8_prefill.call_args.kwargs["q"].dtype,
                                 q.dtype)
                self.assertEqual(fp8_prefill.call_args.kwargs["k"].dtype,
                                 k.dtype)
                self.assertEqual(fp8_prefill.call_args.kwargs["v"].dtype,
                                 v.dtype)
                fp8_plan.assert_called_once()
                self.assertEqual(fp8_plan.call_args.kwargs["q_dtype"],
                                 torch.float8_e4m3fn)
                get_decode.return_value.run.assert_called_once()
                decode_q_arg = get_decode.return_value.run.call_args.args[0]
                self.assertEqual(decode_q_arg.dtype, torch.float8_e4m3fn)
                expected_decode_q = q[attn_metadata.num_ctx_tokens:].view(
                    -1, num_heads, head_dim).to(torch.float8_e4m3fn).to(q.dtype)
                torch.testing.assert_close(decode_q_arg.to(q.dtype),
                                           expected_decode_q,
                                           rtol=0,
                                           atol=0)

                # When the batch has no generation tokens, trtllm-gen + FP8 KV +
                # Triton custom-mask prefill must skip casting Q to FP8 altogether.
                with mock.patch.object(
                        flashinfer_attn, "flashinfer_backend",
                        "trtllm-gen"), mock.patch.object(
                            flashinfer_attn, "has_fp8_kv_cache", True
                        ), mock.patch.object(
                            type(attn_metadata),
                            "num_generations",
                            new_callable=mock.PropertyMock,
                            return_value=0), mock.patch.object(
                                kv_cache_manager,
                                "get_buffers",
                                return_value=fp8_kv_cache), mock.patch.object(
                                    flashinfer_backend, "_append_paged_kv_cache"
                                ), mock.patch.object(
                                    triton_prefill,
                                    "triton_prefill_with_custom_mask"
                                ) as fp8_ctx_only_prefill:
                    flashinfer_attn.forward(
                        q,
                        k,
                        v,
                        attn_metadata,
                        attention_window_size=window,
                        attention_mask=CustomAttentionMask.CUSTOM,
                        attention_mask_data=dense_mask_flat)
                fp8_ctx_only_prefill.assert_called_once()
                self.assertEqual(
                    fp8_ctx_only_prefill.call_args.kwargs["q"].dtype, q.dtype)
                self.assertEqual(
                    fp8_ctx_only_prefill.call_args.kwargs["k"].dtype, k.dtype)
                self.assertEqual(
                    fp8_ctx_only_prefill.call_args.kwargs["v"].dtype, v.dtype)

                # Without a custom mask (use_triton_prefill=False), trtllm-gen +
                # FP8 KV must still cast Q to FP8 for both prefill and decode.
                with (
                        mock.patch.object(flashinfer_attn, "flashinfer_backend",
                                          "trtllm-gen"),
                        mock.patch.object(flashinfer_attn, "has_fp8_kv_cache",
                                          True),
                        mock.patch.object(kv_cache_manager,
                                          "get_buffers",
                                          return_value=fp8_kv_cache),
                        mock.patch.object(flashinfer_backend,
                                          "_append_paged_kv_cache"),
                        mock.patch.object(attn_metadata,
                                          "plan") as fp8_no_mask_plan,
                        mock.patch.object(attn_metadata,
                                          "get_prefill_wrapper") as get_prefill,
                        mock.patch.object(attn_metadata, "get_decode_wrapper")
                        as get_decode_no_mask,
                ):
                    flashinfer_attn.forward(q,
                                            k,
                                            v,
                                            attn_metadata,
                                            attention_window_size=window)
                self.assertEqual(fp8_no_mask_plan.call_args.kwargs["q_dtype"],
                                 torch.float8_e4m3fn)
                self.assertEqual(
                    get_prefill.return_value.run.call_args.args[0].dtype,
                    torch.float8_e4m3fn)
                self.assertEqual(
                    get_decode_no_mask.return_value.run.call_args.args[0].dtype,
                    torch.float8_e4m3fn)

                # The same cached-prefix mixed batch must work in NHD as well.
                nhd_reference = flashinfer_attn.forward(
                    q, k, v, nhd_metadata, attention_window_size=window)
                nhd_actual = flashinfer_attn.forward(
                    q,
                    k,
                    v,
                    nhd_metadata,
                    attention_window_size=window,
                    variable_window_token_starts=starts,
                    variable_window_token_ends=positions)
                torch.testing.assert_close(nhd_actual[:length],
                                           nhd_reference[:length],
                                           atol=1e-2,
                                           rtol=1e-2)
                torch.testing.assert_close(nhd_actual[length:],
                                           nhd_reference[length:])

                # Reuse the backend instance to exercise its request-time probe.
                for owner, attribute, value in (
                    (flashinfer_attn, "flashinfer_backend", "trtllm-gen"),
                    (flashinfer_attn, "is_mla_enable", True),
                    (attn_metadata, "kv_cache_manager", None),
                ):
                    with mock.patch.object(owner, attribute, value):
                        self.assertFalse(
                            flashinfer_attn.supports_variable_window(
                                attn_metadata))
                with mock.patch.object(type(attn_metadata),
                                       "num_contexts",
                                       new_callable=mock.PropertyMock,
                                       return_value=0):
                    self.assertFalse(
                        flashinfer_attn.supports_variable_window(attn_metadata))
                self.assertFalse(
                    flashinfer_attn.supports_variable_window(SimpleNamespace()))
                for geometry in (dict(head_dim=8), dict(num_kv_heads=0),
                                 dict(num_heads=0),
                                 dict(num_heads=3, num_kv_heads=2)):
                    with mock.patch.multiple(flashinfer_attn, **geometry):
                        self.assertFalse(
                            flashinfer_attn.supports_variable_window(
                                attn_metadata))
                quant_config = flashinfer_attn.quant_config
                try:
                    for config, expected in ((None, True), (QuantConfig(
                            kv_cache_quant_algo=QuantAlgo.FP8), False), (None,
                                                                         True)):
                        flashinfer_attn.update_quant_config(config)
                        self.assertEqual(
                            flashinfer_attn.supports_variable_window(
                                attn_metadata), expected)
                finally:
                    flashinfer_attn.update_quant_config(quant_config)

        finally:
            kv_cache_manager.shutdown()

    @parameterized.expand([
        CUDAGraphTestScenario(
            batch_size=1,
            num_heads=32,
            num_kv_heads=32,
            head_dim=128,
            dtype=torch.float16,
        ),
        CUDAGraphTestScenario(
            batch_size=16,
            num_heads=32,
            num_kv_heads=32,
            head_dim=128,
            dtype=torch.bfloat16,
        ),
        CUDAGraphTestScenario(
            batch_size=16,
            num_heads=32,
            num_kv_heads=[32, 16],
            head_dim=128,
            dtype=torch.bfloat16,
        ),
        CUDAGraphTestScenario(
            batch_size=2,
            num_heads=8,
            num_kv_heads=[4, 2],
            head_dim=128,
            dtype=torch.bfloat16,
            backend="trtllm-gen",
        ),
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    def test_attention_with_cuda_graphs(
            self, test_scenario: CUDAGraphTestScenario) -> None:
        if test_scenario.backend == "trtllm-gen" and torch.cuda.get_device_capability(
        ) not in ((10, 0), (10, 3)):
            self.skipTest("FlashInfer trtllm-gen requires SM100 or SM103")
        # This test exercises our CUDAGraph metadata class and makes sure
        # that the flashinfer attention layer is compatible with graph capture/replay.
        # We compare the CUDA graph results to the results without CUDA graph.
        batch_size = test_scenario.batch_size
        num_heads = test_scenario.num_heads
        num_kv_heads = test_scenario.num_kv_heads
        head_dim = test_scenario.head_dim
        dtype = test_scenario.dtype
        device = 'cuda'

        # For simplicity, just use 1 page per request in this example.
        tokens_per_block = 128
        past_seen_tokens = [
            random.randint(1, tokens_per_block - 1) for _ in range(batch_size)
        ]
        request_ids = list(range(batch_size))
        token_nums = (torch.tensor(past_seen_tokens) + 1).tolist()

        num_blocks = 16
        max_seq_len = tokens_per_block * num_blocks
        num_layers = 1 if isinstance(num_kv_heads, int) else len(num_kv_heads)
        mapping = Mapping(world_size=1, tp_size=1, rank=0)

        kv_cache_config = KvCacheConfig(max_tokens=num_blocks *
                                        tokens_per_block)
        if dtype == torch.float16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype for unit test")

        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )
        try:
            kv_cache_manager.add_dummy_requests(request_ids, token_nums)

            gen_qs = []
            gen_ks = []
            gen_vs = []

            for i in range(num_layers):
                kv_cache_manager.get_buffers(i).normal_()
                gen_qs.append([
                    torch.randn(1,
                                num_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(batch_size)
                ])

                kv_heads = num_kv_heads if isinstance(num_kv_heads,
                                                      int) else num_kv_heads[i]
                gen_ks.append([
                    torch.randn(1,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(batch_size)
                ])

                gen_vs.append([
                    torch.randn(1,
                                kv_heads * head_dim,
                                dtype=dtype,
                                device=device) for _ in range(batch_size)
                ])

            layers = []
            for i in range(num_layers):
                kv_heads = num_kv_heads if isinstance(num_kv_heads,
                                                      int) else num_kv_heads[i]
                layers.append(
                    FlashInferAttention(
                        layer_idx=i,
                        head_dim=head_dim,
                        num_heads=num_heads,
                        num_kv_heads=kv_heads,
                        flashinfer_backend=test_scenario.backend,
                    ))

            seq_lens = torch.ones((batch_size, ), dtype=torch.int)
            attn_metadata_ref = TestingFlashInferAttentionMetadata(
                seq_lens=seq_lens,
                num_contexts=0,
                kv_cache_params=KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=past_seen_tokens),
                max_num_requests=batch_size,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=request_ids,
            )

            attn_metadata_ref.kv_cache_manager = kv_cache_manager

            workspace = torch.empty(1024 * 1024 * 128,
                                    dtype=torch.int,
                                    device='cuda')
            attn_metadata_cuda_graph = TestingFlashInferAttentionMetadata(
                seq_lens=seq_lens,
                num_contexts=0,
                is_cuda_graph=True,
                kv_cache_params=KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=past_seen_tokens),
                workspace_buffer=workspace,
                max_num_requests=batch_size,
                max_num_tokens=8192,
                kv_cache_manager=kv_cache_manager,
                request_ids=request_ids,
            )

            # Reorder the requests after warmup so reusing stale page tables or lengths
            # produces a different result from eager attention.
            attn_metadata_cuda_graph.request_ids = list(reversed(request_ids))
            graph_kv_params = attn_metadata_cuda_graph.kv_cache_params
            graph_kv_params.num_cached_tokens_per_seq = list(
                reversed(past_seen_tokens))
            attn_metadata_cuda_graph.prepare()
            results_ref = []

            graph = torch.cuda.CUDAGraph()
            for i in range(num_layers):
                layer = layers[i]
                q = torch.cat(gen_qs[i])
                k = torch.cat(gen_ks[i])
                v = torch.cat(gen_vs[i])
                layer.forward(q, k, v, attn_metadata_cuda_graph)

            attn_metadata_cuda_graph.request_ids = request_ids
            graph_kv_params.num_cached_tokens_per_seq = past_seen_tokens
            attn_metadata_cuda_graph.prepare()
            attn_metadata_ref.prepare()
            for i in range(num_layers):
                q = torch.cat(gen_qs[i])
                k = torch.cat(gen_ks[i])
                v = torch.cat(gen_vs[i])
                layer = layers[i]
                results_ref.append(layer.forward(q, k, v, attn_metadata_ref))

            results_actual = []
            with torch.cuda.graph(graph):
                for i in range(num_layers):
                    layer = layers[i]
                    q = torch.cat(gen_qs[i])
                    k = torch.cat(gen_ks[i])
                    v = torch.cat(gen_vs[i])
                    results_actual.append(
                        layer.forward(q, k, v, attn_metadata_cuda_graph))

            graph.replay()

            for result_actual, result_ref in zip(results_actual, results_ref):
                torch.testing.assert_close(result_actual,
                                           result_ref,
                                           atol=1e-2,
                                           rtol=0)

        finally:
            kv_cache_manager.shutdown()

    def test_ragged_prefill_no_kv_cache_uses_cudnn_plan(self) -> None:
        """Ragged QKV with ``kv_cache_manager=None`` plans via cuDNN (``_plan_ragged_cudnn_no_kv``)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")

        device = torch.device("cuda")
        num_heads = 8
        num_kv_heads = 8
        head_dim = 80
        hidden_size = num_heads * head_dim
        dtype = torch.bfloat16
        per_sequence_token_counts = [24, 56]
        num_context_sequences = len(per_sequence_token_counts)
        total_tokens = sum(per_sequence_token_counts)

        attn_metadata = TestingFlashInferAttentionMetadata(
            max_num_requests=max(num_context_sequences, 128),
            max_num_tokens=max(total_tokens * 2, 8192),
            kv_cache_manager=None,
        )
        attn_metadata.seq_lens = torch.tensor(
            per_sequence_token_counts,
            dtype=torch.int,
            pin_memory=prefer_pinned(),
        )
        attn_metadata.num_contexts = num_context_sequences
        attn_metadata.request_ids = list(range(1, num_context_sequences + 1))
        attn_metadata.prompt_lens = list(per_sequence_token_counts)
        attn_metadata.prepare()

        layer = FlashInferAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
        )

        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        query_states = torch.randn(
            total_tokens,
            hidden_size,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        key_states = torch.randn(
            total_tokens,
            num_kv_heads * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        value_states = torch.randn(
            total_tokens,
            num_kv_heads * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )

        attention_output = layer.forward(
            query_states,
            key_states,
            value_states,
            attn_metadata,
            attention_mask=PredefinedAttentionMask.FULL,
        )

        self.assertEqual(attention_output.shape, (total_tokens, hidden_size))
        self.assertGreaterEqual(len(attn_metadata._plan_params_to_wrappers), 1)
        # FlashInfer stores the chosen implementation on the wrapper (see
        # BatchPrefillWithRaggedKVCacheWrapper.__init__: self._backend = backend).
        # TRT-LLM no-cache ragged path passes backend="cudnn" in flashinfer.py.
        for flashinfer_wrappers in attn_metadata._plan_params_to_wrappers.values(
        ):
            ragged_wrapper = flashinfer_wrappers.ragged_prefill_wrapper
            self.assertIsNotNone(ragged_wrapper)
            self.assertEqual(
                getattr(ragged_wrapper, "_backend", None),
                "cudnn",
                msg="No-KV ragged prefill should use FlashInfer's cudnn backend",
            )

    def test_ragged_prefill_no_kv_cache_with_cuda_graphs(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")

        device = torch.device("cuda")
        num_heads = 8
        num_kv_heads = 8
        head_dim = 80
        hidden_size = num_heads * head_dim
        dtype = torch.bfloat16
        per_sequence_token_counts = [24, 56]
        num_context_sequences = len(per_sequence_token_counts)
        total_tokens = sum(per_sequence_token_counts)
        max_num_requests = 8

        seq_lens = torch.tensor(
            per_sequence_token_counts,
            dtype=torch.int,
            pin_memory=prefer_pinned(),
        )
        request_ids = list(range(1, num_context_sequences + 1))

        attn_metadata_ref = TestingFlashInferAttentionMetadata(
            seq_lens=seq_lens,
            num_contexts=num_context_sequences,
            max_num_requests=max_num_requests,
            max_num_tokens=max(total_tokens * 2, 8192),
            kv_cache_manager=None,
            request_ids=request_ids,
        )
        attn_metadata_cuda_graph = TestingFlashInferAttentionMetadata(
            seq_lens=seq_lens,
            num_contexts=num_context_sequences,
            is_cuda_graph=True,
            max_num_requests=max_num_requests,
            max_num_tokens=max(total_tokens * 2, 8192),
            kv_cache_manager=None,
            request_ids=request_ids,
        )
        attn_metadata_ref.prompt_lens = list(per_sequence_token_counts)
        attn_metadata_cuda_graph.prompt_lens = list(per_sequence_token_counts)
        attn_metadata_ref.prepare()
        attn_metadata_cuda_graph.prepare()

        layer = FlashInferAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
        )

        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        query_states = torch.randn(
            total_tokens,
            hidden_size,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        key_states = torch.randn(
            total_tokens,
            num_kv_heads * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        value_states = torch.randn(
            total_tokens,
            num_kv_heads * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )

        result_ref = layer.forward(
            query_states,
            key_states,
            value_states,
            attn_metadata_ref,
            attention_mask=PredefinedAttentionMask.FULL,
        )

        graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            layer.forward(
                query_states,
                key_states,
                value_states,
                attn_metadata_cuda_graph,
                attention_mask=PredefinedAttentionMask.FULL,
            )

        with torch.cuda.graph(graph):
            result_actual = layer.forward(
                query_states,
                key_states,
                value_states,
                attn_metadata_cuda_graph,
                attention_mask=PredefinedAttentionMask.FULL,
            )

        graph.replay()
        torch.testing.assert_close(result_actual, result_ref, atol=1e-2, rtol=0)


# --------------------------------------------------------------------------
# FlashInfer decode plan refresh under CUDA graphs
#
# Graph replay never re-enters ``forward_impl``: whatever split-KV schedule
# ``plan()`` computed at capture time is what every replay runs. A model with
# more than one decode wrapper (per-layer sliding window plus global attention)
# defers its plan to ``forward_impl``, so the recorded page tuple and
# ``_refresh_fa2_cuda_graph_plans()`` are the only things that keep a replayed
# plan current. This is plan bookkeeping rather than kernel maths, so it is
# testable without a GPU. (Relocated from test_flashinfer_plan_refresh.py.)
# --------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class _FakePlanParams:
    """Only the two fields ``_refresh_fa2_cuda_graph_plans`` looks at.

    ``eq=False`` keeps identity semantics, so two default instances are two
    distinct cache keys -- as two real per-layer plan params are.
    """

    attention_mask_data: Optional[object] = None
    multi_item_params: Optional[object] = None


class _FakeMetadata:
    """The three attributes the refresh reads, plus a recording re-plan.

    Constructing real metadata needs a KV cache manager and a device, and the
    method under test touches none of that: it reads ``num_blocks``,
    ``num_contexts`` and the plan cache, and calls ``_plan_with_params``.
    """

    def __init__(self, num_blocks, num_contexts, wrappers_by_params):
        self.num_blocks = num_blocks
        self.num_contexts = num_contexts
        self._plan_params_to_wrappers = wrappers_by_params
        self.replanned = []

    def _plan_with_params(self, plan_params):
        self.replanned.append(plan_params)
        wrappers = self._plan_params_to_wrappers[plan_params]
        wrappers.fa2_plan_num_blocks = tuple(
            self.num_blocks[self.num_contexts:])
        wrappers.is_planned = True

    refresh = FlashInferAttentionMetadata._refresh_fa2_cuda_graph_plans


def _refresh_wrappers(page_tuple):
    return FlashInferWrappers(is_planned=True, fa2_plan_num_blocks=page_tuple)


@pytest.mark.cpu_only
def test_page_table_change_replans_every_recorded_wrapper():
    """The multi-wrapper (variable sliding window) case the fix was written for.

    Every decode wrapper that was graph-captured now carries a page tuple, so a
    change to the generation page counts must re-plan all of them -- not just
    the first, and not just the tensor-core one.
    """
    windowed, global_ = _FakePlanParams(), _FakePlanParams()
    cache = {
        windowed: _refresh_wrappers((3, 3)),
        global_: _refresh_wrappers((3, 3))
    }
    # num_contexts=1: the first entry is a context request and is not part of
    # the generation page tuple.
    meta = _FakeMetadata([9, 4, 4], 1, cache)

    meta.refresh()

    assert meta.replanned == [windowed, global_]
    assert cache[windowed].fa2_plan_num_blocks == (4, 4)
    assert all(w.is_planned for w in cache.values())


@pytest.mark.cpu_only
def test_an_unchanged_page_table_does_not_replan():
    """The plan and its stream sync run only on a page-count change."""
    params = _FakePlanParams()
    cache = {params: _refresh_wrappers((4, 4))}
    meta = _FakeMetadata([4, 4], 0, cache)

    meta.refresh()

    assert meta.replanned == []
    assert cache[params].is_planned is True


@pytest.mark.cpu_only
def test_no_generations_clears_the_recorded_page_tuple():
    """A context-only step has no decode plan to keep current."""
    params = _FakePlanParams()
    cache = {params: _refresh_wrappers((4, 4))}
    meta = _FakeMetadata([7], 1, cache)

    meta.refresh()

    assert meta.replanned == []
    assert cache[params].fa2_plan_num_blocks is None


_PRIMS_ELIGIBLE = dict(num_heads=16,
                       num_kv_heads=2,
                       head_dim=256,
                       q_dtype=torch.bfloat16,
                       kv_dtype=torch.float8_e4m3fn,
                       attention_mask_type=AttentionMaskType.causal,
                       window_left=-1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "plan_overrides, expected", [
        ({}, True),
        ({
            "kv_dtype": torch.bfloat16
        }, False),
        ({
            "attention_mask_data": object()
        }, False),
        ({
            "head_dim": 80
        }, False),
        ({
            "page_size": 256
        }, False),
    ],
    ids=["fp8_kv", "bf16_kv", "custom_mask", "head_dim_80", "page_size_256"])
def test_prims_fp8_prefill_routing(monkeypatch, plan_overrides, expected):
    """FP8-KV paged prefill moves from FA2 to cute-dsl-prims only where prims
    serves the same call."""
    monkeypatch.setattr(flashinfer_backend, "_is_sm120_prims_prefill_arch",
                        lambda: True)
    overrides = dict(plan_overrides)
    page_size = overrides.pop("page_size", 32)
    plan_params = PlanParams(**{**_PRIMS_ELIGIBLE, **overrides})
    assert flashinfer_backend._use_prims_fp8_prefill(plan_params, "fa2", "HND",
                                                     page_size,
                                                     False) is expected
