# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated KV transfer of the Kimi K3.1 hybrid cache manager (``KimiK3DSAHybridCacheManager``) through the
V2 Python transceiver, from a TEP context server (attention TP, KDA state head-sharded) to a DEP generation server
(attention DP, each request on one rank with the whole KDA state).

Every rank of both servers lives in this process, as in the engine's hybrid-cache transfer tests: one cache manager
and one ``KvCacheTransceiverV2`` per rank, the transceivers created on threads over a barrier-based distributed
stand-in and moving bytes through real NIXL agents on one GPU (``tests/unittest/disaggregated/kv_transfer_harness.py``).
The ranks build the same transfer plans and issue the same NIXL writes as separate processes would.

The cache: the MLA latent pages in FP8 (``kv_cache_config.dtype`` ``fp8``), the DSA indexer's
FP8 keys and scales (one ``INDEX_KEY`` page per MLA layer and block) and the KDA conv / recurrent state. Each case
checks the transfer plan the context ranks build (``Sender._build_kv_write_meta``) and the receiver memory after
the writes:

* every write goes to the generation rank that owns the request, and its destinations cover the request's latent
  and indexer pages of the prompt blocks and its KDA state slot exactly once (no byte twice, none left out, none
  elsewhere); every context rank sends its KDA head shard;
* the owned bytes hold what the context ranks hold (the whole KDA state assembled from the shards) as the family's
  own views read them (``get_unique_primary_pool``, ``get_indexer_k_cache_buffers``, the KDA state views), and every
  other byte of each generation rank's pools keeps the sentinel it held before the transfer.
"""

import math
import uuid
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

import tensorrt_llm
from tensorrt_llm import DisaggregatedParams, SamplingParams
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import Sender
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.utils import get_pool_bytes
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (  # noqa: E501
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
    MambaStateConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL

from ..._k31_utils import isolate_pp_hooks  # noqa: F401

__extra_import_path__ = ["~/tests/unittest/disaggregated"]

_TOKENS_PER_BLOCK = 32
# Layers 0 and 2 are KDA, layers 1 and 3 MLA with a DSA indexer (1-indexed 2 and 4).
#: KDA heads, head width (= state width) and convolution width.
_KDA_HEADS, _KDA_HEAD_DIM, _KDA_CONV = 4, 8, 4
#: Prompt lengths: part of a block, exactly two blocks, part of a third, part of one.
_PROMPT_LENGTHS = [33, 64, 95, 17]
_DRAFT_WINDOW = 32
_SENTINEL = 0xA5
_LATENT_DTYPES = {"fp8": DataType.FP8, "auto": DataType.BF16}


def _sparse_config(indexer_k_dtype="fp8") -> DeepSeekSparseAttentionConfig:
    if (
        indexer_k_dtype == "fp4"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 10
    ):
        pytest.skip("FP4 DSA indexer keys require Blackwell (SM >= 100)")
    return DeepSeekSparseAttentionConfig(
        index_n_heads=4, index_head_dim=128, index_topk=64, indexer_k_dtype=indexer_k_dtype
    )


def _text_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        num_hidden_layers=4,
        kv_lora_rank=32,
        qk_rope_head_dim=32,
        linear_attn_config={
            "head_dim": _KDA_HEAD_DIM,
            "num_heads": _KDA_HEADS,
            "short_conv_kernel_size": _KDA_CONV,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
        dsa_config={"dsa_layers": [2, 4], "index_topk_freq": 1},
        index_topk_freq=1,
        index_skip_topk_offset=1,
        dtype=torch.bfloat16,
    )


def _manager(
    tp: int,
    rank: int,
    attention_dp: bool,
    kv_dtype: str,
    *,
    dspark: bool = False,
    kv_cache_config=None,
    max_seq_len=256,
    max_num_tokens=8192,
    max_batch_size=4,
    text_config=None,
    tokens_per_block=_TOKENS_PER_BLOCK,
    kda_midchunk_snapshots=False,
    pp=1,
    reservation_only=False,
    indexer_k_dtype=None,
) -> KimiK3DSAHybridCacheManager:
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    text = text_config or _text_config()
    kda = text.linear_attn_config
    kda_layers = set(kda["kda_layers"])
    mask = [layer in kda_layers for layer in range(1, text.num_hidden_layers + 1)]
    return KimiK3DSAHybridCacheManager(
        kda_midchunk_snapshots=kda_midchunk_snapshots,
        mamba_params=MambaKVCacheParams(
            state_size=kda["head_dim"],
            conv_kernel=kda["short_conv_kernel_size"],
            num_heads=kda["num_heads"],
            n_groups=kda["num_heads"],
            head_dim=kda["head_dim"],
            mamba_layer_mask=mask,
            target_full_attention_layer_mask=[not recurrent for recurrent in mask],
            num_mamba_layers=sum(mask),
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=kv_cache_config
        or KvCacheConfig(
            max_tokens=512,
            enable_block_reuse=False,
            event_buffer_max_size=0,
            use_kv_cache_manager_v2=True,
            dtype=kv_dtype,
        ),
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        enable_stats=kv_cache_config is not None and kv_cache_config.enable_block_reuse,
        num_kv_heads=1,
        head_dim=text.kv_lora_rank + text.qk_rope_head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        mapping=Mapping(
            world_size=tp * pp, rank=rank, tp_size=tp, pp_size=pp, enable_attention_dp=attention_dp
        ),
        dtype=_LATENT_DTYPES[kv_dtype],
        layer_mask=[not recurrent for recurrent in mask],
        sparse_attention_config=_sparse_config(indexer_k_dtype or ("fp4" if dspark else "fp8")),
        pretrained_config=text,
        draft_num_layers=5 if dspark else 2,
        draft_window_size=2048 if dspark else _DRAFT_WINDOW,
        pp_draft_reservations_only=reservation_only,
        draft_num_kv_heads=(8 if reservation_only else 16 if attention_dp else 16 // tp)
        if dspark
        else 1,
        draft_total_num_kv_heads=(8 if reservation_only else 16) if dspark else 1,
        draft_kv_factor=2 if dspark else 1,
        draft_scratch_tokens=8 if dspark else 0,
        draft_head_dim=64,
        is_disagg=True,
    )


# --- the transfer -----------------------------------------------------------------------------------------------


class _Request(NamedTuple):
    idx: int
    unique_rid: int
    ctx: LlmRequest
    gen: LlmRequest
    #: The generation rank that holds the request (attention DP).
    owner: int

    @property
    def num_blocks(self) -> int:
        return math.ceil(self.ctx.prompt_len / _TOKENS_PER_BLOCK)


class _Write(NamedTuple):
    sender: int
    receiver: int
    unique_rid: int
    dst: list
    sizes: list


class _Region(NamedTuple):
    """One cache region of a request: its view and the key of its content in the ground truth."""

    view: torch.Tensor
    key: tuple


def _bytes(view: torch.Tensor) -> torch.Tensor:
    assert view.is_contiguous()
    return view.reshape(-1).view(torch.uint8)


def _span(view: torch.Tensor) -> tuple[int, int]:
    assert view.is_contiguous()
    return view.data_ptr(), view.data_ptr() + view.nbytes


def _merge(spans) -> list[tuple[int, int]]:
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _mla_layers(manager) -> list[int]:
    return [manager.pp_layers[local] for local in manager._attention_local_layers]


def _indexer_layers(manager) -> list[int]:
    return [
        layer
        for layer, has_indexer in zip(manager.pp_layers, manager.indexer_k_cache_local_layer_mask)
        if has_indexer
    ]


def _regions(manager, request_id: int, idx: int, num_blocks: int) -> list[_Region]:
    """The request's regions the transfer moves: the latent and indexer pages of its prompt blocks (the family's
    DSA views at the block's pool slot) and its KDA conv / recurrent state slot of each KDA layer."""
    slots = manager.get_pool_block_indices(1, request_ids=[request_id])[0, :num_blocks].tolist()
    latent = manager.get_unique_primary_pool()
    regions = []
    for ordinal, layer in enumerate(_mla_layers(manager)):
        for block, slot in enumerate(slots):
            regions.append(_Region(latent[slot, ordinal], (idx, "latent", layer, block)))
    for layer in _indexer_layers(manager):
        pages = manager.get_indexer_k_cache_buffers(layer)
        for block, slot in enumerate(slots):
            page = pages[slot * manager.indexer_k_cache_page_scale]
            regions.append(_Region(page, (idx, "index_k", layer, block)))
    draft_slots = manager.get_draft_block_indices([request_id])[0]
    for layer in range(0 if manager._pp_draft_reservations_only else len(manager.draft_layer_ids)):
        pages = manager.get_draft_buffers(layer)
        for block, slot in enumerate(draft_slots[:num_blocks]):
            if slot >= 0:
                regions.append(_Region(pages[slot], (idx, "draft", layer, block)))
    state = manager._request_id_to_state_index[request_id]
    for layer in manager.mamba_layer_offsets:
        regions.append(_Region(manager.get_conv_states(layer)[state], (idx, "conv", layer)))
        regions.append(_Region(manager.get_ssm_states(layer)[state], (idx, "ssm", layer)))
    return regions


def _shard_conv(full: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """Rank ``rank``'s rows of the ``[q | k | v]`` convolution state: each section split over ``tp`` ranks."""
    section = full.shape[0] // 3
    rows = section // tp
    return torch.cat(
        [full[s * section + rank * rows : s * section + (rank + 1) * rows] for s in range(3)]
    )


def _shard_ssm(full: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """Rank ``rank``'s heads of the ``[heads, head_dim, state]`` recurrent state."""
    heads = full.shape[0] // tp
    return full[rank * heads : (rank + 1) * heads]


def _ground_truth(requests, manager) -> dict:
    """Random content of every region key, on the GPU: page bytes for the latent and indexer pages, the whole
    (unsharded) KDA states."""
    gen = torch.Generator().manual_seed(20261110)
    latent_bytes = manager.get_unique_primary_pool()[0, 0].nbytes
    index_bytes = manager.get_indexer_k_cache_buffers(_indexer_layers(manager)[0])[0].nbytes
    conv_rows = 3 * _KDA_HEADS * _KDA_HEAD_DIM
    truth = {}
    for request in requests:
        for block in range(request.num_blocks):
            for layer in _mla_layers(manager):
                key = (request.idx, "latent", layer, block)
                truth[key] = torch.randint(
                    0, 256, (latent_bytes,), generator=gen, dtype=torch.uint8
                )
            for layer in range(len(manager.draft_layer_ids)):
                key = (request.idx, "draft", layer, block)
                size = manager.get_draft_buffers(layer)[0].nbytes
                truth[key] = torch.randint(1, 256, (size,), generator=gen, dtype=torch.uint8)
            for layer in _indexer_layers(manager):
                key = (request.idx, "index_k", layer, block)
                truth[key] = torch.randint(0, 256, (index_bytes,), generator=gen, dtype=torch.uint8)
        for layer in manager.mamba_layer_offsets:
            truth[(request.idx, "conv", layer)] = torch.randn(
                conv_rows, _KDA_CONV - 1, generator=gen
            ).to(torch.bfloat16)
            truth[(request.idx, "ssm", layer)] = torch.randn(
                _KDA_HEADS, _KDA_HEAD_DIM, _KDA_HEAD_DIM, generator=gen
            )
    return {key: value.cuda() for key, value in truth.items()}


def _fill_context(manager, request: _Request, tp: int, rank: int, truth: dict) -> None:
    """The context rank's copy of the request: the replicated pages, and its head shard of the KDA state."""
    for region in _regions(manager, request.ctx.py_request_id, request.idx, request.num_blocks):
        kind = region.key[1]
        if kind == "conv":
            region.view.copy_(_shard_conv(truth[region.key], tp, rank))
        elif kind == "ssm":
            region.view.copy_(_shard_ssm(truth[region.key], tp, rank))
        elif kind == "draft" and region.view.shape[0] == 2:
            # Full BF16 HND page from the DEP receiver, sharded across TEP senders.
            full = truth[region.key].view(torch.bfloat16).view(2, -1, *region.view.shape[-2:])
            region.view.copy_(full.chunk(tp, dim=1)[rank])
        else:
            _bytes(region.view).copy_(truth[region.key])


def _expected_bytes(region: _Region, truth: dict) -> torch.Tensor:
    expected = truth[region.key]
    return expected.reshape(-1).view(torch.uint8) if expected.dtype != torch.uint8 else expected


def _pool_spans(manager) -> list[tuple[int, int]]:
    page_table = KVRegionExtractorV1(manager).page_table
    return _merge(
        (pool.base_address, pool.base_address + get_pool_bytes(pool))
        for pool_group in page_table.pool_groups
        for pool in pool_group.pools
    )


def _pool_bytes(start: int, end: int) -> torch.Tensor:
    return convert_to_torch_tensor(TensorWrapper(start, torch.uint8, [end - start]))


@pytest.fixture
def transfer_harness(monkeypatch):
    """The shared threaded NIXL harness, with its transport environment set for this test only."""
    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "1")
    monkeypatch.setenv("UCX_TLS", "^ib,gdr_copy")
    import kv_transfer_harness

    return kv_transfer_harness


def _llm_request(request_id: int, length: int, request_type, *, first_token=0) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=list(range(first_token, first_token + length)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            SamplingParams()._get_sampling_config()
        ),
        is_streaming=False,
        llm_request_type=request_type,
    )


def _requests(ctx_endpoint: str, gen_tp: int) -> list[_Request]:
    requests = []
    for idx, length in enumerate(_PROMPT_LENGTHS):
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        ctx_rid, gen_rid = 100 + 2 * idx, 101 + 2 * idx
        ctx = _llm_request(ctx_rid, length, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
        ctx.py_disaggregated_params = DisaggregatedParams(disagg_request_id=unique_rid)
        gen = _llm_request(gen_rid, length, LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY)
        # The context server runs attention TP: one DP rank.
        gen.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=ctx_rid,
            ctx_dp_rank=0,
            ctx_info_endpoint=ctx_endpoint,
            disagg_request_id=unique_rid,
        )
        requests.append(_Request(idx, unique_rid, ctx, gen, owner=idx % gen_tp))
    return requests


def _batch(requests: list[LlmRequest]) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = requests
    return batch


def _allocate(managers, batches: list[list[LlmRequest]], generation: bool) -> None:
    """Allocate each rank's requests the way the executor does: prefill (context) or disaggregated generation
    init, then the step's resources (the KDA state slots)."""
    for manager, requests in zip(managers, batches):
        if not requests:
            continue
        for request in requests:
            if generation:
                assert manager.prepare_disagg_gen_init(request)
            else:
                assert manager.prepare_context(request)
                assert manager.resize_context(request, request.context_chunk_size)
        manager.prepare_resources(_batch(requests))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dspark_window_survives_host_offload_and_prefix_reuse():
    window, prompt, chunk = 2048, 4096, 1024
    config = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        dtype="fp8",
        enable_block_reuse=True,
        avg_seq_len=150000,
        host_cache_size=512 << 20,
        max_gpu_total_bytes=160 << 20,
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0, 1024]),
    )
    manager = _manager(
        1,
        0,
        False,
        "fp8",
        dspark=True,
        kv_cache_config=config,
        max_seq_len=150000,
        max_batch_size=1,
        max_num_tokens=chunk,
    )
    context = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    block = manager.tokens_per_block
    draft_group = manager.impl.get_layer_group_id(manager.layer_offsets[manager.draft_layer_ids[0]])
    pool = manager.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)[draft_group]
    try:
        # Distinct prompts compete for the same GPU slots. The host tier retains the first turn.
        gpu_slots = manager.impl.get_storage_statistics(GPU_LEVEL)[pool].total
        turns = 2 + math.ceil(gpu_slots / (window // block))
        for turn in range(turns):
            request = _llm_request(100 + turn, prompt, context, first_token=turn * prompt)
            manager.prepare_expect_snapshot_points([request])
            for start in range(0, prompt, chunk):
                assert manager.prepare_context(request)
                assert manager.resize_context(request, chunk)
                batch = _batch([request])
                manager.prepare_resources(batch)
                indices = manager.get_draft_block_indices([request.py_request_id])[0]
                slots = indices[start // block : (start + chunk) // block]
                for layer in range(len(manager.draft_layer_ids)):
                    pages = manager.get_draft_buffers(layer)
                    for ordinal, slot in enumerate(slots, start // block):
                        assert slot >= 0
                        pages[slot].fill_(ordinal + layer + 100 * turn)
                request.context_current_position = start + chunk
                manager.set_draft_history(
                    request.py_request_id, min(window, start + chunk), start + chunk
                )
                manager.update_context_resources(batch)
            manager.free_resources(request)
        assert manager.impl.get_storage_statistics(GPU_LEVEL)[pool].evicted_blocks > 0

        next_turn = _llm_request(200, prompt + 1, context)
        manager.prepare_expect_snapshot_points([next_turn])
        assert manager.prepare_context(next_turn)
        assert next_turn.prepopulated_prompt_len == prompt
        history = manager.get_draft_history(next_turn.py_request_id)
        assert (history.valid_length, history.position) == (window, prompt)
        assert manager.impl.get_storage_statistics(GPU_LEVEL)[pool].restored_blocks > 0
        start = (prompt - window) // block
        slots = manager.get_draft_block_indices([next_turn.py_request_id])[0][
            start : prompt // block
        ]
        for layer in range(len(manager.draft_layer_ids)):
            pages = manager.get_draft_buffers(layer)[slots]
            expected = torch.arange(start, prompt // block, device=pages.device) + layer
            assert torch.equal(
                pages, expected.to(pages.dtype).view(-1, 1, 1, 1, 1).expand_as(pages)
            )
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dspark_extended_turn_keeps_its_earlier_window(monkeypatch):
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    config = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        dtype="fp8",
        enable_block_reuse=True,
        avg_seq_len=4096,
        host_cache_size=512 << 20,
        max_gpu_total_bytes=256 << 20,
        block_reuse_config={"policy": "per_conversation", "drop_extended_turns": True},
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0, 1024]),
    )
    manager = _manager(
        1, 0, False, "fp8", dspark=True, kv_cache_config=config, max_seq_len=8192, max_batch_size=1
    )
    try:
        # The new end's window overlaps the old end. Its end-minus-1024
        # checkpoint also needs pages below that overlap when the prompt returns.
        for rid, length, expected in [(1, 4096, 0), (2, 5696, 4096), (3, 5696, 4672)]:
            req = _llm_request(rid, length, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
            req.py_conversation_params = ConversationParams(conversation_id="return")
            manager.prepare_expect_snapshot_points([req])
            assert manager.prepare_context(req)
            assert req.prepopulated_prompt_len == expected
            if expected:
                history = manager.get_draft_history(rid)
                assert (history.valid_length, history.position) == (2048, expected)
                block = manager.tokens_per_block
                lo, hi = (expected - history.valid_length) // block, expected // block
                window = manager.get_draft_block_indices([rid])[0][lo:hi]
                assert len(window) == hi - lo and all(slot >= 0 for slot in window)
                for layer in range(len(manager.draft_layer_ids)):
                    pages = manager.get_draft_buffers(layer)[window]
                    values = torch.arange(lo, hi, device=pages.device) + layer
                    assert torch.equal(
                        pages, values.to(pages.dtype).view(-1, 1, 1, 1, 1).expand_as(pages)
                    )
            for end in req.expect_snapshot_points:
                if end <= req.context_current_position:
                    continue
                req.context_chunk_size = end - req.context_current_position
                assert manager.resize_context(req, req.context_chunk_size)
                batch = _batch([req])
                manager.prepare_resources(batch)
                block = manager.tokens_per_block
                start = req.context_current_position // block
                slots = manager.get_draft_block_indices([rid])[0][start : end // block]
                for layer in range(len(manager.draft_layer_ids)):
                    pages = manager.get_draft_buffers(layer)
                    for ordinal, slot in enumerate(slots, start):
                        if slot >= 0:
                            pages[slot].fill_(ordinal + layer)
                req.move_to_next_context_chunk()
                manager.update_context_resources(batch)
            manager.free_resources(req)
    finally:
        manager.shutdown()


@pytest.mark.high_cuda_memory
@pytest.mark.no_xdist
def test_dspark_dep_rank_gpu_budget(monkeypatch):
    """Compare a GB300 rank's native pool allocation to the separate manager's one-mirror floor."""
    gib = 1 << 30
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("GB300 DEP context pool sizes")
    if torch.cuda.mem_get_info()[0] < 56 * gib:
        pytest.skip("needs a 50 GiB GPU cache")
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    config = KvCacheConfig(
        dtype="fp8",
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=50 * gib,
        host_cache_size=2 * gib,
        enable_block_reuse=True,
        avg_seq_len=150000,
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0, 1024]),
    )
    text = _text_config()
    text.num_hidden_layers = 93
    text.kv_lora_rank, text.qk_rope_head_dim = 512, 64
    mla = [*range(4, 93, 4), 93]
    text.dsa_config["dsa_layers"] = mla
    text.linear_attn_config.update(
        num_heads=96,
        head_dim=128,
        full_attn_layers=mla,
        kda_layers=[i for i in range(1, 94) if i not in mla],
    )
    seq_len = 1 << 20
    manager = _manager(
        1,
        0,
        True,
        "fp8",
        dspark=True,
        text_config=text,
        kv_cache_config=config,
        max_seq_len=seq_len,
        max_batch_size=8,
        tokens_per_block=64,
    )
    try:
        draft_layers = set(manager.draft_layer_ids)
        draft_bytes = target_bytes = 0
        for group in manager.impl.pool_group_descs:
            layers = {
                int(buf.layer_id)
                for v in group.slot_desc.variants
                for buf in manager.impl.buffer_grouping[int(v.layer_group_id)]
            }
            size = group.num_slots * sum(p.slot_bytes for p in group.pools)
            if layers & draft_layers:
                assert layers == draft_layers
                draft_bytes += size
            else:
                target_bytes += size
        assert 0 < draft_bytes < 1.5 * gib

        draft = SimpleNamespace(
            is_encoder_decoder=False,
            quant_config=None,
            pretrained_config=SimpleNamespace(
                num_hidden_layers=5,
                hidden_size=7168,
                num_attention_heads=96,
                num_key_value_heads=16,
                head_dim=64,
            ),
        )
        separate_floor = KVCacheManagerV2.get_cache_quota_per_request(
            draft,
            manager.mapping,
            num_layers=5,
            tokens_per_block=64,
            max_seq_len=seq_len,
            kv_cache_config=config.model_copy(update={"dtype": "auto"}),
            is_draft=True,
        )
        assert target_bytes - (config.max_gpu_total_bytes - separate_floor) >= 19 * gib
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "ctx_tp,ctx_pp,gen_tp,kv_dtype,dspark,compact_draft",
    [
        (2, 1, 4, "fp8", False, True),
        (2, 1, 2, "fp8", True, True),
        (1, 2, 2, "fp8", True, True),
        (1, 2, 2, "fp8", True, False),
    ],
    ids=[
        "tep2_to_dep4-fp8_latent",
        "tep2_to_dep2-dspark_gqa",
        "pp2_to_dep2-dspark_owner",
        "pp2_to_dep2-dspark_noncompact_optout",
    ],
)
def test_tep_to_dep_transfer(
    transfer_harness, monkeypatch, ctx_tp, ctx_pp, gen_tp, kv_dtype, dspark, compact_draft
):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )

    if ctx_pp > 1 and not compact_draft:
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "0")
        monkeypatch.setenv("TRTLLM_K31_PP_COMPACT_DRAFT", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    harness = transfer_harness
    ctx_world = ctx_tp * ctx_pp
    indexer = "fp8" if ctx_pp > 1 else None
    ctx_managers, gen_managers = [], []
    ctx_tcs, gen_tcs = [], []
    try:
        for rank in range(ctx_world):
            ctx_managers.append(
                _manager(
                    ctx_tp,
                    rank,
                    ctx_pp > 1,
                    kv_dtype,
                    dspark=dspark,
                    pp=ctx_pp,
                    indexer_k_dtype=indexer,
                    reservation_only=compact_draft and ctx_pp > 1 and rank // ctx_tp != ctx_pp - 1,
                )
            )
        for rank in range(gen_tp):
            gen_managers.append(
                _manager(gen_tp, rank, True, kv_dtype, dspark=dspark, indexer_k_dtype=indexer)
            )
        for manager in ctx_managers + gen_managers:
            assert manager.get_draft_kv_cache_view() is manager
            if manager._pp_draft_reservations_only:
                with pytest.raises(RuntimeError, match="last PP context stage"):
                    manager.get_draft_buffers(0)
            info = RankInfo.from_kv_cache_manager("worker", manager, device_id=0)
            assert (info.num_draft_layers, info.draft_kv_dtype) == (
                5 if dspark else 2,
                DataType.BF16.name,
            )
        config = CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        )
        ctx_tcs = harness.create_instance_transceivers(
            ctx_tp, ctx_pp, ctx_pp > 1, ctx_managers, config
        )
        gen_tcs = harness.create_instance_transceivers(gen_tp, 1, True, gen_managers, config)
        requests = _requests(harness.get_ctx_info_endpoint(ctx_tcs[0]), gen_tp)
        # Every context rank holds every request (attention TP); a generation rank holds the ones it owns.
        ctx_batches = [[r.ctx for r in requests]] * ctx_world
        gen_batches = [[r.gen for r in requests if r.owner == rank] for rank in range(gen_tp)]
        _allocate(ctx_managers, ctx_batches, generation=False)
        _allocate(gen_managers, gen_batches, generation=True)
        for request in requests:
            for req in (request.ctx, request.gen):
                req.context_current_position = req.prompt_len
                req.add_new_token(req.prompt_len, 0)
        for manager, reqs in zip(ctx_managers + gen_managers, ctx_batches + gen_batches):
            if reqs:
                manager.update_resources(_batch(reqs))
        torch.cuda.synchronize()

        truth = _ground_truth(requests, gen_managers[0])
        for rank, manager in enumerate(ctx_managers):
            for request in requests:
                _fill_context(manager, request, ctx_tp, rank % ctx_tp, truth)
                if ctx_pp > 1 and not compact_draft and rank // ctx_tp != ctx_pp - 1:
                    # Non-owner PP stages never populate draft KV bytes; poison them so
                    # any stray send from stage 0 would corrupt GEN and fail verification.
                    for region in _regions(
                        manager, request.ctx.py_request_id, request.idx, request.num_blocks
                    ):
                        if region.key[1] == "draft":
                            _bytes(region.view).fill_(0x5A)
        gen_regions = {
            r.idx: _regions(gen_managers[r.owner], r.gen.py_request_id, r.idx, r.num_blocks)
            for r in requests
        }
        expected_window = 2048 if dspark else _DRAFT_WINDOW
        for r in requests:
            manager = gen_managers[r.owner]
            first_tail_block = max(0, r.ctx.prompt_len - expected_window) // _TOKENS_PER_BLOCK
            expected = {
                (r.idx, "draft", layer, block)
                for layer in range(len(manager.draft_layer_ids))
                for block in range(first_tail_block, r.num_blocks)
            }
            assert expected <= {region.key for region in gen_regions[r.idx]}
        gen_pools = [_pool_spans(manager) for manager in gen_managers]
        for spans in gen_pools:
            for start, end in spans:
                _pool_bytes(start, end).fill_(_SENTINEL)
        torch.cuda.synchronize()

        writes = []
        build_write_meta = Sender._build_kv_write_meta

        def record_write_meta(sender, task, req_info):
            meta = build_write_meta(sender, task, req_info)
            writes.append(
                _Write(
                    sender._registrar.self_rank_info.instance_rank,
                    meta.peer_rank,
                    meta.unique_rid,
                    meta.dst_ptrs.tolist(),
                    meta.sizes.tolist(),
                )
            )
            return meta

        monkeypatch.setattr(Sender, "_build_kv_write_meta", record_write_meta)
        for request in requests:
            gen_tcs[request.owner].request_and_receive_async(request.gen)
        for request in requests:
            for tc in ctx_tcs:
                tc.respond_and_send_async(request.ctx)
        harness.run_concurrent(
            ctx_tcs, lambda tc: tc.check_context_transfer_status(None, mark_complete=True)
        )
        harness.run_concurrent(gen_tcs, lambda tc: tc.check_gen_transfer_status(None))
        torch.cuda.synchronize()

        # The plan: each request's writes go to its owner and cover its regions exactly once.
        by_rid = {r.unique_rid: r for r in requests}
        assert {w.unique_rid for w in writes} == set(by_rid)
        for request in requests:
            mine = [w for w in writes if w.unique_rid == request.unique_rid]
            assert {w.receiver for w in mine} == {request.owner}
            assert {w.sender for w in mine} <= set(range(ctx_world))
            intervals = sorted(
                (dst, dst + size, w.sender)
                for w in mine
                for dst, size in zip(w.dst, w.sizes)
                if size > 0
            )
            for (_, end, _), (start, _, _) in zip(intervals, intervals[1:]):
                assert end <= start, f"request {request.idx}: a receiver byte is written twice"
            spans = [_span(region.view) for region in gen_regions[request.idx]]
            assert sum(end - start for start, end in spans) == sum(
                end - start for start, end in _merge(spans)
            )
            assert _merge((start, end) for start, end, _ in intervals) == _merge(spans), (
                f"request {request.idx}: the writes do not cover exactly its latent and indexer pages and KDA "
                "state slot"
            )
            state_spans = [
                _span(region.view)
                for region in gen_regions[request.idx]
                if region.key[1] in ("conv", "ssm")
            ]
            state_senders = {
                sender
                for start, end, sender in intervals
                if any(start < hi and lo < end for lo, hi in state_spans)
            }
            if ctx_pp > 1:
                draft_spans = [
                    _span(r.view) for r in gen_regions[request.idx] if r.key[1] == "draft"
                ]
                assert {
                    sender
                    for start, end, sender in intervals
                    if any(start < hi and lo < end for lo, hi in draft_spans)
                } == {ctx_world - 1}
            assert state_senders == set(range(ctx_world)), (
                "every context rank sends its KDA head shard"
            )

        # The bytes: the owned regions hold the context's content, nothing else changed.
        for rank, manager in enumerate(gen_managers):
            regions = [region for r in requests if r.owner == rank for region in gen_regions[r.idx]]
            for region in regions:
                assert torch.equal(_bytes(region.view), _expected_bytes(region, truth)), (
                    f"gen rank {rank}: {region.key} differs from the context's"
                )
            for start, end in gen_pools[rank]:
                pool = _pool_bytes(start, end)
                untouched = torch.ones(end - start, dtype=torch.bool, device=pool.device)
                for region in regions:
                    lo, hi = _span(region.view)
                    if start <= lo and hi <= end:
                        untouched[lo - start : hi - start] = False
                assert bool((pool[untouched] == _SENTINEL).all()), (
                    f"gen rank {rank}: bytes outside the owned regions changed"
                )
            for region in regions:
                lo, hi = _span(region.view)
                assert any(start <= lo and hi <= end for start, end in gen_pools[rank])
    finally:
        for tc in ctx_tcs + gen_tcs:
            tc.shutdown()
        for manager in ctx_managers + gen_managers:
            manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native GPU cache pools")
def test_dep_midchunk_ssm_and_unified_draft_windows(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    length, interior = 6144, [2048, 5120]
    config = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        dtype="fp8",
        enable_block_reuse=True,
        avg_seq_len=150000,
        host_cache_size=512 << 20,
        max_gpu_total_bytes=384 << 20,
        mamba_state_config=MambaStateConfig(
            additional_snapshot_offsets_from_start=[2048],
            additional_snapshot_offsets_from_end=[0, 1024],
        ),
    )
    # Real KDA head width keeps the SSM tier small enough to evict snapshots
    # while the host still holds their attention windows.
    text = _text_config()
    text.linear_attn_config["head_dim"] = 128
    manager = _manager(
        1,
        0,
        True,
        "fp8",
        dspark=True,
        kv_cache_config=config,
        max_seq_len=150000,
        tokens_per_block=64,
        max_batch_size=1,
        max_num_tokens=length,
        text_config=text,
        kda_midchunk_snapshots=True,
    )
    scheduler = KVCacheV2Scheduler(
        1,
        length,
        manager,
        CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 64),
    )
    context = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    try:
        parent = _llm_request(10, length, context)
        manager.prepare_expect_snapshot_points([parent])
        assert scheduler.schedule_request([parent], set()).context_requests == [parent]
        assert parent.context_chunk_size == length
        batch = _batch([parent])
        manager.prepare_resources(batch)
        checkpoints = manager.get_kda_midchunk_snapshots([10])
        assert [offset for _, _, offset in checkpoints] == interior
        live = manager.kv_cache_map[10].get_ssm_block_base_index(manager.ssm_layer_group_id)
        pools = [*manager.all_ssm_states, *manager.all_conv_states]
        for _, slot, point in [*checkpoints, (0, live, length)]:
            for layer, pool in enumerate(pools):
                pool[slot].fill_(point // 64 + layer)
        blocks = length // 64
        pages = torch.tensor(manager.get_draft_block_indices([10])[0][:blocks], device="cuda")
        words = torch.arange(blocks, device="cuda")
        for layer in range(len(manager.draft_layer_ids)):
            buf = manager.get_draft_buffers(layer)
            buf[pages] = (words + layer).to(buf.dtype).view(-1, 1, 1, 1, 1)
        parent.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        manager.free_resources(parent)
        # Short completed prompts displace the historical SSM pages without
        # holding active slots or exhausting the host tier's draft windows.
        ssm_group = manager.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)[
            manager.ssm_layer_group_id
        ]

        def ssm_stats():
            return manager.impl.get_storage_statistics(GPU_LEVEL)[ssm_group]

        for turn in range(ssm_stats().total + 1):
            if ssm_stats().evicted_blocks >= len(interior):
                break
            other = _llm_request(100 + turn, 64, context, first_token=length + turn * 64)
            manager.prepare_expect_snapshot_points([other])
            assert manager.prepare_context(other)
            assert manager.resize_context(other, 64)
            other_batch = _batch([other])
            manager.prepare_resources(other_batch)
            other.context_current_position = 64
            manager.update_context_resources(other_batch)
            manager.free_resources(other)
        assert ssm_stats().evicted_blocks >= len(interior)
        for rid, depth in enumerate(interior, 11):
            # Raw attention matches another 256 tokens. Only this exact state is reusable.
            child = _llm_request(rid, depth + 257, context)
            assert manager.probe_prefix_match_length(list(range(depth + 256))) == depth
            manager.prepare_expect_snapshot_points([child])
            assert manager.prepare_context(child)
            assert child.prepopulated_prompt_len == depth
            assert ssm_stats().restored_blocks >= rid - 10
            history = manager.get_draft_history(rid)
            assert (history.position, history.valid_length) == (depth, 2048)
            slot = manager.kv_cache_map[rid].get_ssm_block_base_index(manager.ssm_layer_group_id)
            for layer, pool in enumerate(pools):
                assert torch.all(pool[slot] == depth // 64 + layer)
            lo, hi = (depth - 2048) // 64, depth // 64
            window = manager.get_draft_block_indices([rid])[0][lo:hi]
            assert len(window) == hi - lo and all(slot >= 0 for slot in window)
            for layer in range(len(manager.draft_layer_ids)):
                actual = manager.get_draft_buffers(layer)[window]
                expected = (words[lo:hi] + layer).to(actual.dtype).view(-1, 1, 1, 1, 1)
                assert torch.equal(actual, expected.expand_as(actual))
            manager.free_resources(child)
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native GPU cache pools")
def test_dep_bt16_reuses_published_tile_state_before_an_unaligned_terminal(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
        ModelingV2KimiK31ProNvfp4Sm103Dep,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    manager = _manager(
        1,
        0,
        True,
        "fp8",
        dspark=True,
        indexer_k_dtype="fp8",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=True,
            dtype="fp8",
            enable_block_reuse=True,
            max_gpu_total_bytes=128 << 20,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=128, additional_snapshot_offsets_from_end=[0, 64]
            ),
        ),
        max_seq_len=512,
        max_batch_size=2,
        tokens_per_block=64,
        kda_midchunk_snapshots=True,
    )
    manager._kda_prefill_reuse_alignment = (
        ModelingV2KimiK31ProNvfp4Sm103Dep.kda_prefill_reuse_alignment
    )
    scheduler = KVCacheV2Scheduler(
        2,
        512,
        manager,
        CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 64),
    )
    context = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    parent = _llm_request(1, 255, context)
    pools = (*manager.all_ssm_states, *manager.all_conv_states)
    try:
        manager.prepare_expect_snapshot_points([parent])
        assert parent.expect_snapshot_points == [128, 176, 192, 255]
        assert scheduler.schedule_request([parent], set()).context_requests == [parent]
        assert parent.context_chunk_size == 255
        batch = _batch([parent])
        manager.prepare_resources(batch)
        snapshots = manager.get_kda_midchunk_snapshots([parent.py_request_id])
        assert [offset for _, _, offset in snapshots] == [128, 176, 192]
        for _, slot, offset in snapshots:
            for pool in pools:
                pool[slot].fill_(offset)
        terminal_slot = manager.kv_cache_map[1].get_ssm_block_base_index(manager.ssm_layer_group_id)
        for pool in pools:
            pool[terminal_slot].fill_(255)
        parent.context_current_position = 255
        manager.update_context_resources(batch)
        manager.free_resources(parent)

        assert manager.probe_prefix_match_length(list(range(255))) == 255
        for request_id, length in [(2, 255), (3, 256)]:
            child = _llm_request(request_id, length, context)
            manager.prepare_expect_snapshot_points([child])
            assert manager.prepare_context(child)
            assert child.prepopulated_prompt_len == 192
            live = manager.kv_cache_map[request_id].get_ssm_block_base_index(
                manager.ssm_layer_group_id
            )
            for pool in pools:
                assert torch.all(pool[live] == 192)
            manager.free_resources(child)
    finally:
        manager.shutdown()
