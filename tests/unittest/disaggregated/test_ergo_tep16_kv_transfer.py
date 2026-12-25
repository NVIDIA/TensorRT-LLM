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
"""Ergo mixed KV from an attention-DP context worker to a TP generation worker.

A small-scale DEP8 -> TP16 transfer (4 heads, DP2 -> TP8, one head per rank pair) with Ergo's
storage: E4M3 global, BF16 sliding-window and BF16 draft layers in one native V2 cache.
"""

import contextlib
import gc
import uuid

import pytest
import torch
from test_cache_transceiver_single_process import (  # noqa: F401
    KvCacheConfigV2,
    _add_sequence,
    _get_block_data_for_layer,
    _pin_ucx_to_loopback,
    create_instance_transceivers,
    run_concurrent,
)

import tensorrt_llm
from tensorrt_llm import DisaggregatedParams, Mapping, SamplingParams
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.modeling_v2.models.ergo.cache_manager import ErgoKVCacheManager
from tensorrt_llm._torch.pyexecutor._util import mixed_draft_kv_reshards
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    Role,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

HEADS = 4
HEAD_DIM = 128
PAGE = 32
CTX_DP = 2
# Three local target layers, then a global one, as in Ergo; two drafter layers after them.
TARGET_LAYERS = 4
DRAFT_LAYERS = 2
WINDOW = 64
DRAFT_WINDOW = 96
MAX_SEQ_LEN = 512
REQUEST_LENGTHS = [70, 130, 200]


def _windows() -> list:
    target = [None if (i + 1) % 4 == 0 else WINDOW for i in range(TARGET_LAYERS)]
    return target + [DRAFT_WINDOW] * DRAFT_LAYERS


def _manager(mapping: Mapping, heads: int) -> ErgoKVCacheManager:
    specs = tuple(
        KVCacheLayerSpec(
            global_layer_id=i,
            owner=KVCacheLayerOwner.TARGET if i < TARGET_LAYERS else KVCacheLayerOwner.DRAFT,
            dtype=DataType.FP8 if window is None else DataType.BF16,
            num_kv_heads=heads,
            head_dim=HEAD_DIM,
            buffer_roles=(Role.KEY, Role.VALUE),
            sliding_window_size=window,
        )
        for i, window in enumerate(_windows())
    )
    manager = ErgoKVCacheManager(
        KvCacheConfigV2(
            max_tokens=4096,
            enable_block_reuse=False,
            max_attention_window=[w or MAX_SEQ_LEN for w in _windows()[:TARGET_LAYERS]],
        ),
        CacheTypeCpp.SELF,
        num_layers=TARGET_LAYERS,
        num_kv_heads=HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=len(REQUEST_LENGTHS),
        mapping=mapping,
        dtype=DataType.BF16,
        vocab_size=32000,
        is_disagg=True,
        layer_specs=specs,
    )
    manager.bind_unified_layer_specs()
    # The executor decides this with the same rule before it builds the transceiver.
    manager.draft_layers_reshard_across_tp = mixed_draft_kv_reshards(mapping, HEADS, HEADS, specs)
    assert manager.draft_layers_reshard_across_tp
    return manager


def _fill(manager: ErgoKVCacheManager, seed: int | None) -> None:
    """Random bytes on the context side, zeros on the generation side."""
    for group in KVRegionExtractorV1(manager).page_table.pool_groups:
        for pool in group.pools:
            pages = convert_to_torch_tensor(
                TensorWrapper(pool.base_address, torch.uint8, [pool.slot_bytes * pool.num_slots])
            )
            if seed is None:
                pages.zero_()
            else:
                gen = torch.Generator(device=pages.device).manual_seed(seed)
                pages.copy_(
                    torch.randint(
                        0, 256, pages.shape, dtype=torch.uint8, device=pages.device, generator=gen
                    )
                )


def _layer_bytes(manager, request_id: int, layer: int, valid: int | None) -> torch.Tensor:
    data = _get_block_data_for_layer(manager, request_id, layer, True, valid)
    return data.contiguous().view(torch.uint8)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("gen_tp", [8, 4], ids=["replicated_pairs", "one_head_each"])
def test_ergo_mixed_kv_reaches_every_generation_rank(gen_tp: int) -> None:
    gen_heads = max(1, HEADS // gen_tp)
    ctx_managers = [
        _manager(
            Mapping(world_size=CTX_DP, rank=r, tp_size=CTX_DP, enable_attention_dp=True), HEADS
        )
        for r in range(CTX_DP)
    ]
    gen_managers = [
        _manager(Mapping(world_size=gen_tp, rank=r, tp_size=gen_tp), gen_heads)
        for r in range(gen_tp)
    ]
    for r, manager in enumerate(ctx_managers):
        _fill(manager, 1000 + r)
    for manager in gen_managers:
        _fill(manager, None)
    config = CacheTransceiverConfig(
        backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
    )
    ctx_tcs, gen_tcs, caches = [], [], []
    try:
        ctx_tcs = create_instance_transceivers(CTX_DP, 1, True, ctx_managers, config, False)
        gen_tcs = create_instance_transceivers(gen_tp, 1, False, gen_managers, config, False)
        endpoint = ctx_tcs[0]._context_info_endpoint
        params = SamplingParams()._get_sampling_config()
        for i, length in enumerate(REQUEST_LENGTHS):
            unique = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
            ctx_rid, gen_rid, owner = 2 * i, 2 * i + 1, i % CTX_DP

            def request(rid: int, kind: LlmRequestType) -> LlmRequest:
                return LlmRequest(
                    request_id=rid,
                    max_new_tokens=1,
                    input_tokens=list(range(length)),
                    sampling_config=tensorrt_llm.bindings.SamplingConfig(params),
                    is_streaming=False,
                    llm_request_type=kind,
                )

            gen_req = request(gen_rid, LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY)
            gen_req.py_disaggregated_params = DisaggregatedParams(
                ctx_request_id=ctx_rid,
                ctx_dp_rank=owner,
                ctx_info_endpoint=endpoint,
                disagg_request_id=unique,
            )
            for manager, tc in zip(gen_managers, gen_tcs):
                caches.append(_add_sequence(manager, gen_rid, length, True, is_generation=True))
                tc.request_and_receive_async(gen_req)
            ctx_req = request(ctx_rid, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
            ctx_req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=unique)
            caches.append(_add_sequence(ctx_managers[owner], ctx_rid, length, True))
            ctx_tcs[owner].respond_and_send_async(ctx_req)

        run_concurrent(
            ctx_tcs, lambda tc: tc.check_context_transfer_status(None, mark_complete=True)
        )
        run_concurrent(gen_tcs, lambda tc: tc.check_gen_transfer_status(None))
        torch.cuda.synchronize()

        for i, length in enumerate(REQUEST_LENGTHS):
            blocks = (length + PAGE - 1) // PAGE
            for layer, window in enumerate(_windows()):
                valid = None if window is None else blocks - max(0, (length + 1 - window) // PAGE)
                # [blocks, K/V, heads, page, head_dim] bytes of the request's context owner.
                source = _layer_bytes(ctx_managers[i % CTX_DP], 2 * i, layer, valid)
                received = [_layer_bytes(m, 2 * i + 1, layer, valid) for m in gen_managers]
                for rank, data in enumerate(received):
                    first = rank * HEADS // gen_tp if gen_tp > HEADS else rank * gen_heads
                    expected = source[:, :, first : first + gen_heads]
                    assert torch.equal(data, expected), (
                        f"request {i} layer {layer}: generation rank {rank} holds other bytes"
                    )
                if gen_tp > HEADS:
                    for rank in range(0, gen_tp, gen_tp // HEADS):
                        assert torch.equal(received[rank], received[rank + 1]), (
                            f"request {i} layer {layer}: ranks {rank} and {rank + 1} differ"
                        )
    finally:
        # A failed teardown step must neither skip the agents' shutdown nor mask the test's error.
        with contextlib.suppress(Exception):
            torch.cuda.synchronize()
        for cache in caches:
            with contextlib.suppress(Exception):
                cache.close()
        for tc in ctx_tcs + gen_tcs:
            with contextlib.suppress(Exception):
                tc.shutdown()
        # Finalize the NIXL agents here rather than in the next test's setup.
        tc = ctx_tcs = gen_tcs = None
        gc.collect()
