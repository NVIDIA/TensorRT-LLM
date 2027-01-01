# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5's KV cache, on real managers built from the checkpoint's own config.

The engine selects ``Step5CacheManager`` for a Step-5 config and builds it the way
``_create_kv_cache_manager`` does; every test here goes through those two engine
functions, at one KV head per rank (attention TP4) and at four (attention DP4):

* the per-layer windows come from ``layer_types``: 512 tokens on the 69 sliding
  layers, the whole ``max_seq_len`` on the 23 full-attention layers;
* the full-attention layers hold the sparse indexer's state -- bf16 ``[k | z]`` per
  token and a BF16 summary per 8-token region, one page per block -- in the slot of
  their K/V, served by slot-major views at the addresses the pools hold;
* block reuse covers both kinds: a request sharing a prefix reuses its blocks
  (``iterReusedBlocks`` moves in both windows) and, resuming mid-region and inside the
  window, sees exactly what a cold prefill computes, then finishes exactly as one;
* K/V heads use BF16, padded from 192 to 256 to match the attention kernels;


* sizing at ``kv_cache_fraction`` 0.7, ``max_batch_size`` 128, ``max_seq_len`` 9216 and
  ``max_num_tokens`` 8192 charges every pool, in the static cost model and in the pools
  V2 allocates; the split between the two life cycles comes from those limits: the
  sliding pool holds 128 windows plus one step's 8192 context tokens and no more, and
  the full-attention pool (K/V and indexer pages) the rest, unless the KV cache config
  sets a ``pool_ratio`` or ``avg_seq_len``.

A "forward" here is a stand-in that writes what a prefill writes, as a function of the
token's prefix: K/V bytes per layer, the indexer's ``[k | z]``, and
each region's summary once its last token is written, computed from the ``[k | z]``
rows in the pool (reused ones included) with the reference's compression. A cold
prefill is the same function evaluated from scratch, so a reused block is correct
exactly when it equals the cold value.

Needs the checkpoint's ``config.json``: ``STEP5_PREVIEW_CHECKPOINT``, else
``$LLM_MODELS_ROOT/Step-5-Preview-NVFP4``; skipped without one.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.cache_manager import (
    INDEX_KZ,
    Step5CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.cache_params import (
    STEP5_DEFAULT_KZ_SLIDING_WINDOW,
    step5_kz_pool_blocks,
    step5_sliding_pool_blocks,
    step5_text_config,
    step5_window_blocks,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.modeling import (
    ModelingV2Step5PreviewNvfp4Sm103Unified,
)
from tensorrt_llm._torch.pyexecutor import _util, config_utils
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    Role,
    _gpu_alloc_granularity,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL, PageIndexMode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the managers allocate their pools on the GPU"
)

# The serving envelope every gate runs.
MAX_SEQ_LEN = 9216
MAX_BATCH_SIZE = 128
MAX_NUM_TOKENS = 8192
KV_CACHE_FRACTION = 0.7
TOKENS_PER_BLOCK = 32
# The `chunked` variant's prefill chunk.
CHUNK = 512

# What the checkpoint's config.json declares, restated so the test checks the
# derivation rather than repeating it.
DECODER_LAYERS = 92
SLIDING_WINDOW = 512
FULL_LAYERS = tuple(range(3, DECODER_LAYERS, 4))
KV_HEADS, HEAD_DIM = 4, 192
# The attention kernels run on heads zero-padded to 256, so the K/V pools hold 256.
POOL_HEAD_DIM = 256
PROXY_DIM, REGION = 256, 8
# Separate compact indexer pages per block: bf16 [k | z] in a private sliding
# pool and BF16 region summaries in the full-attention pool.
KZ_PAGE = TOKENS_PER_BLOCK * 2 * PROXY_DIM * 2
SUMMARY_PAGE = TOKENS_PER_BLOCK // REGION * PROXY_DIM * 2

# (tp_size, enable_attention_dp) on a four-rank world; this process is rank 0.
LAYOUTS = {"attn_tp4": (4, False), "attn_dp4": (4, True)}


def _checkpoint_dir() -> Path | None:
    explicit = os.environ.get("STEP5_PREVIEW_CHECKPOINT")
    if explicit:
        return Path(explicit)
    root = llm_models_root()
    return None if root is None else root / "Step-5-Preview-NVFP4"


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    path = _checkpoint_dir()
    if path is None or not (path / "config.json").is_file():
        pytest.skip(
            "no Step-5-Preview-NVFP4 checkpoint: set STEP5_PREVIEW_CHECKPOINT or stage "
            "Step-5-Preview-NVFP4 under LLM_MODELS_ROOT"
        )
    return path


@pytest.fixture(scope="module")
def pretrained(checkpoint: Path):
    """The config the engine loads: the published composite, as is."""
    return config_utils.load_pretrained_config(str(checkpoint))


def _mapping(layout: str) -> Mapping:
    tp_size, attention_dp = LAYOUTS[layout]
    return Mapping(
        world_size=tp_size, rank=0, tp_size=tp_size, pp_size=1, enable_attention_dp=attention_dp
    )


def _heads_per_rank(layout: str) -> int:
    tp_size, attention_dp = LAYOUTS[layout]
    return KV_HEADS if attention_dp else KV_HEADS // tp_size


def _model_config(pretrained, layout: str) -> ModelConfig:
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=_mapping(layout),
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    )


def _build(
    model_config: ModelConfig, kv_cache_config: KvCacheConfig, *, estimating: bool = False
) -> Step5CacheManager:
    """Select and build the manager through the engine's own model-declared hook."""
    base_cls = _util.get_kv_cache_manager_cls(
        model_config, kv_cache_config, model_declares_manager=True
    )
    cls = _util.model_declared_kv_cache_manager_cls(
        SimpleNamespace(runtime_hooks=ModelingV2Step5PreviewNvfp4Sm103Unified.runtime_hooks),
        base_cls,
    )
    assert cls is Step5CacheManager
    return _util._create_kv_cache_manager(
        None,
        cls,
        model_config.mapping,
        kv_cache_config,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=MAX_NUM_TOKENS,
        max_beam_width=1,
        kv_connector_manager=None,
        enable_kv_cache_stats=True,
        model_config=model_config,
        dtype=torch.bfloat16,
        estimating_kv_cache=estimating,
    )


def _small_cache_config(**overrides) -> KvCacheConfig:
    kwargs = dict(max_tokens=64 * 1024, enable_block_reuse=True, host_cache_size=0)
    kwargs.update(overrides)
    return KvCacheConfig(**kwargs)


def _kv_page_bytes(heads: int, width: int = POOL_HEAD_DIM) -> int:
    """Size of a single BF16 key or value page on one layer."""
    return TOKENS_PER_BLOCK * heads * width * 2


def _sliding_layers() -> list[int]:
    return [layer for layer in range(DECODER_LAYERS) if layer not in FULL_LAYERS]


# ----------------------------------------------------------------------------
# (1) windows
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
def test_windows_come_from_layer_types(pretrained, layout: str) -> None:
    """The 69 sliding layers keep a 512-token window and the 23 full-attention
    layers the whole sequence, in two V2 life cycles; the MTP entries of
    ``layer_types`` (92-94) are not cache layers."""
    model_config = _model_config(pretrained, layout)
    derived = _util._derive_v2_layer_type_attention_windows(
        KvCacheConfig(), Step5CacheManager, model_config, MAX_SEQ_LEN
    )
    expected = [MAX_SEQ_LEN if layer in FULL_LAYERS else SLIDING_WINDOW for layer in range(92)]
    assert derived == expected
    assert step5_text_config(pretrained).sliding_window == SLIDING_WINDOW

    cm = _build(model_config, _small_cache_config())
    try:
        assert cm.num_local_layers == DECODER_LAYERS
        assert cm.max_attention_window_vec == [
            None if layer in FULL_LAYERS else SLIDING_WINDOW for layer in range(DECODER_LAYERS)
        ]
        assert cm.sparse_layer_ids == FULL_LAYERS
        assert cm.local_sparse_layer_ids == list(FULL_LAYERS)
        sliding_pools = {
            cm.layer_to_pool_mapping_dict[cm.layer_offsets[i]] for i in _sliding_layers()
        }
        full_pools = {cm.layer_to_pool_mapping_dict[cm.layer_offsets[i]] for i in FULL_LAYERS}
        kz_pool, _ = cm.get_block_offset_slot_scale_kz()
        assert len(sliding_pools) == len(full_pools) == 1 and sliding_pools != full_pools
        assert kz_pool not in sliding_pools and kz_pool not in full_pools
        assert cm.num_kv_heads_per_layer == [_heads_per_rank(layout)] * DECODER_LAYERS
        assert step5_text_config(pretrained).head_dim == HEAD_DIM
        assert cm.head_dim_per_layer == [
            HEAD_DIM if layer in FULL_LAYERS else POOL_HEAD_DIM for layer in range(DECODER_LAYERS)
        ]
    finally:
        cm.shutdown()


# ----------------------------------------------------------------------------
# (2) + (4) indexer pools, their accessors, and the main BF16 K/V
# ----------------------------------------------------------------------------


def _thop_addresses(cm, layer: int, slot: int, page_bytes: int) -> tuple[int, int]:
    """Byte addresses of a layer's K and V page for ``slot`` as the attention op
    forms them from the pool pointers, pool mapping and page-index scale."""

    local = cm.layer_offsets[layer]
    pool, offset = cm.kv_cache_pool_mapping[local].tolist()
    pointers = cm.kv_cache_pool_pointers
    base = int(pointers[pool, 0, 0]) if pointers.dim() == 3 else int(pointers[pool, 0])
    key_entry = int(cm.index_scales[pool]) * slot
    value_entry = key_entry + int(cm.kv_offset[pool])
    shift = offset * cm.kv_factor * page_bytes
    return base + key_entry * page_bytes + shift, base + value_entry * page_bytes + shift


def _probe_slots(num_slots: int) -> list[int]:
    return sorted({0, 1, num_slots // 2, num_slots - 1})


@pytest.mark.parametrize("layout", LAYOUTS)
def test_pools_and_views(pretrained, layout: str) -> None:
    """Every full-attention layer owns one native 192-wide K/V page and one
    summary page per block in the full-attention slot space, plus a private
    sliding-window ``[k | z]`` page. Sliding layers hold padded 256-wide K/V
    and no indexer state. All views follow HND and do not overlap."""
    heads = _heads_per_rank(layout)

    cm = _build(_model_config(pretrained, layout), _small_cache_config())
    try:
        assert cm.dtype == DataType.BF16
        assert cm.get_disagg_role_mapper_kinds()[Role.INDEX_KEY] == MapperKind.REPLICATED
        assert cm.get_disagg_role_mapper_kinds()[INDEX_KZ] == MapperKind.REPLICATED

        summary_slot_counts = set()
        kz_slot_counts = set()
        views = []
        first_full = cm.layer_offsets[FULL_LAYERS[0]]
        summary_pool_base = cm.impl.get_mem_pool_base_address(
            first_full, Role.INDEX_KEY, PageIndexMode.SHARED
        )
        summary_pool_base -= (
            int(cm.impl.get_page_index_converter(first_full, Role.INDEX_KEY).layer_offset)
            * SUMMARY_PAGE
        )
        first_kz = cm._kz_virtual_layer_by_global[FULL_LAYERS[0]]
        kz_pool_base = cm.impl.get_mem_pool_base_address(first_kz, INDEX_KZ, PageIndexMode.SHARED)
        kz_pool_base -= (
            int(cm.impl.get_page_index_converter(first_kz, INDEX_KZ).layer_offset) * KZ_PAGE
        )

        for layer in range(DECODER_LAYERS):
            local = cm.layer_offsets[layer]
            width = HEAD_DIM if layer in FULL_LAYERS else POOL_HEAD_DIM
            data_page = _kv_page_bytes(heads, width)
            kv = cm.get_kv_slot_buffers(layer, kv_layout="HND")
            assert kv is not None
            assert kv.dtype == torch.bfloat16 and kv.shape[1:] == (2, heads, 32, width)

            for slot in _probe_slots(kv.shape[0]):
                key, value = _thop_addresses(cm, layer, slot, data_page)
                assert (kv[slot, 0].data_ptr(), kv[slot, 1].data_ptr()) == (key, value), layer

            views += [kv[:, 0], kv[:, 1]]

            kz = cm.get_index_kz_buffer(layer)
            summary = cm.get_index_summary_buffer(layer)
            if layer not in FULL_LAYERS:
                assert kz is None and summary is None
                continue
            assert kz is not None and kz.dtype == torch.bfloat16
            assert kz.shape[1:] == (32, 2, PROXY_DIM)
            assert summary is not None and summary.dtype == torch.bfloat16
            assert summary.shape[1:] == (4, PROXY_DIM)
            assert summary.shape[0] == kv.shape[0]
            summary_slot_counts.add(summary.shape[0])
            kz_slot_counts.add(kz.shape[0])
            assert cm.impl.get_page_stride(local, Role.INDEX_KEY) == SUMMARY_PAGE
            assert cm.impl.get_page_index_scale(local, Role.INDEX_KEY) == len(FULL_LAYERS)
            layer_offset = int(cm.impl.get_page_index_converter(local, Role.INDEX_KEY).layer_offset)
            for slot in _probe_slots(summary.shape[0]):
                page = summary_pool_base + (len(FULL_LAYERS) * slot + layer_offset) * SUMMARY_PAGE
                assert summary[slot].data_ptr() == page, (layer, slot)

            virt_local = cm._kz_virtual_layer_by_global[layer]
            assert cm.impl.get_page_stride(virt_local, INDEX_KZ) == KZ_PAGE
            assert cm.impl.get_page_index_scale(virt_local, INDEX_KZ) == len(FULL_LAYERS)
            kz_offset = int(cm.impl.get_page_index_converter(virt_local, INDEX_KZ).layer_offset)
            for slot in _probe_slots(kz.shape[0]):
                page = kz_pool_base + (len(FULL_LAYERS) * slot + kz_offset) * KZ_PAGE
                assert kz[slot].data_ptr() == page, (layer, slot)
            views += [kz, summary]
        assert len(summary_slot_counts) == 1 and len(kz_slot_counts) == 1

        # One slot written through every view reads back unchanged through each.
        raws = [view[view.shape[0] - 1].view(torch.uint8) for view in views]
        for i, raw in enumerate(raws):
            raw.fill_(i % 251 + 1)
        torch.cuda.synchronize()
        for i, raw in enumerate(raws):
            assert bool((raw == i % 251 + 1).all()), f"view {i} was overwritten by another view"
    finally:
        cm.shutdown()


# ----------------------------------------------------------------------------
# (3) block reuse across both kinds
# ----------------------------------------------------------------------------

_HASH_MOD = 2_147_483_647


def _prefix_hashes(tokens: list[int]) -> torch.Tensor:
    """One int per token, a function of the token and everything before it: the
    only thing a forward's per-token output can depend on."""
    value, hashes = 0, []
    for token in tokens:
        value = (value * 1_000_003 + token + 1) % _HASH_MOD
        hashes.append(value)
    return torch.tensor(hashes, dtype=torch.int64, device="cuda")


def _row_bytes(hashes: torch.Tensor, salt: int, nbytes: int) -> torch.Tensor:
    """uint8 ``[tokens, nbytes]``: one token's row of a K/V page."""
    lanes = torch.arange(nbytes, device=hashes.device, dtype=torch.int64)
    return ((hashes[:, None] * (2 * salt + 1) + lanes[None, :] * 29 + salt) % 251).to(torch.uint8)


def _kz_rows(hashes: torch.Tensor, layer: int) -> torch.Tensor:
    """bf16 ``[tokens, 2, PROXY_DIM]``: each token's indexer k and z."""
    lanes = torch.arange(PROXY_DIM, device=hashes.device, dtype=torch.int64)
    planes = torch.arange(2, device=hashes.device, dtype=torch.int64) * 7919
    code = (hashes[:, None, None] * (layer + 1) + planes[None, :, None] + lanes * 13) % 1009
    return (code.to(torch.float32) / 1009 * 4 - 2).to(torch.bfloat16)


def _compress(kz: torch.Tensor) -> torch.Tensor:
    """BF16 ``[regions, PROXY_DIM]`` from bf16 ``[regions, REGION, 2, PROXY_DIM]``: the
    reference's region compression -- a per-dimension softmax over the region's z with
    one shift shared by the whole region, rounded to BF16."""
    k, z = kz[:, :, 0].float(), kz[:, :, 1].float()
    weights = torch.exp(z - z.amax(dim=(1, 2), keepdim=True))
    summary = (weights * k).sum(1) / weights.sum(1)
    return summary.to(torch.bfloat16)


class _Forward:
    """Writes what a prefill writes into the manager's pools, and reads it back."""

    def __init__(self, cm: Step5CacheManager) -> None:
        self.cm = cm
        self.tpb = cm.tokens_per_block
        self.kv = {
            layer: self._rows(cm.get_kv_slot_buffers(layer)) for layer in range(DECODER_LAYERS)
        }

        self.kz = {layer: cm.get_index_kz_buffer(layer) for layer in FULL_LAYERS}
        self.summary = {layer: cm.get_index_summary_buffer(layer) for layer in FULL_LAYERS}

    @staticmethod
    def _rows(view: torch.Tensor) -> torch.Tensor:
        """``[slots, 2, tokens_per_block, row_bytes]`` uint8 over an NHD K/V view."""
        return view.view(torch.uint8).flatten(-2)

    def _slots(self, request_id: int, layer: int, positions: torch.Tensor) -> torch.Tensor:
        table = torch.tensor(self.cm.get_slot_table([request_id], layer)[0], dtype=torch.int64)
        slots = table[(positions // self.tpb).cpu()]
        assert bool((slots >= 0).all()), f"layer {layer} holds no page for some of {positions}"
        return slots.to(positions.device)

    def _kz_slots(self, request_id: int, positions: torch.Tensor) -> torch.Tensor:
        table = torch.tensor(self.cm.get_kz_slot_table([request_id])[0], dtype=torch.int64)
        slots = table[(positions // self.tpb).cpu()]
        assert bool((slots >= 0).all()), f"kz pool holds no page for some of {positions}"
        return slots.to(positions.device)

    def check_device_block_table(self, request_id: int) -> None:
        """The engine's device block offsets give the forward the same slots: the
        K lane holds ``slot * scale`` (``get_block_offset_slot_scale`` and
        ``get_block_offset_slot_scale_kz``)."""
        cm = self.cm
        offsets = torch.zeros(
            cm.num_pools, 1, 2, cm.max_blocks_per_seq, dtype=torch.int32, device="cuda"
        )
        cm.copy_batch_block_offsets(offsets, [request_id], 1, 1, 1)
        torch.cuda.synchronize()
        for layer in (FULL_LAYERS[0], 0):
            pool, scale = cm.get_block_offset_slot_scale(layer)
            host = torch.tensor(cm.get_slot_table([request_id], layer)[0], dtype=torch.int64)
            live = host >= 0
            device = offsets[pool, 0, 0, : host.numel()].cpu().to(torch.int64)
            assert torch.equal(device[live] // scale, host[live]), layer
            assert torch.equal(device[live] % scale, torch.zeros_like(host[live])), layer
        kz_pool, kz_scale = cm.get_block_offset_slot_scale_kz()
        kz_host = torch.tensor(cm.get_kz_slot_table([request_id])[0], dtype=torch.int64)
        kz_live = kz_host >= 0
        kz_device = offsets[kz_pool, 0, 0, : kz_host.numel()].cpu().to(torch.int64)
        assert torch.equal(kz_device[kz_live] // kz_scale, kz_host[kz_live]), "kz"
        assert torch.equal(kz_device[kz_live] % kz_scale, torch.zeros_like(kz_host[kz_live])), "kz"

    def _layer_rows(self, layer: int, hashes: torch.Tensor):
        """K/V rows written by a cold prefill."""
        width = self.kv[layer].shape[-1]
        return [_row_bytes(hashes, 4 * layer + plane, width) for plane in (0, 1)]

    def write(self, request_id: int, hashes: torch.Tensor, start: int, end: int) -> None:
        positions = torch.arange(start, end, device="cuda")
        within = positions % self.tpb
        kz_slots = self._kz_slots(request_id, positions)
        for layer in range(DECODER_LAYERS):
            slots = self._slots(request_id, layer, positions)
            data = self._layer_rows(layer, hashes[start:end])
            for plane in (0, 1):
                self.kv[layer][slots, plane, within] = data[plane]

            if layer not in FULL_LAYERS:
                continue
            self.kz[layer][kz_slots, within] = _kz_rows(hashes[start:end], layer)
            # A region's summary is written by the step that writes its last token,
            # from the [k | z] rows in the private kz pool.
            regions = [
                r
                for r in range(start // REGION, end // REGION + 1)
                if start <= REGION * r + REGION - 1 < end
            ]
            if not regions:
                continue
            members = (
                torch.tensor(regions, device="cuda")[:, None] * REGION
                + torch.arange(REGION, device="cuda")[None, :]
            )
            member_kz_slots = self._kz_slots(request_id, members.flatten()).view(members.shape)
            member_full_slots = self._slots(request_id, layer, members[:, 0])
            rows = self.kz[layer][member_kz_slots, members % self.tpb]
            self.summary[layer][member_full_slots, (members[:, 0] % self.tpb) // REGION] = (
                _compress(rows)
            )

    def check(
        self,
        request_id: int,
        hashes: torch.Tensor,
        end: int,
        label: str,
        *,
        check_kz: bool = True,
    ) -> None:
        """Every page this request can read holds what a cold prefill of its first
        ``end`` tokens writes: full-history K/V and region summaries on the
        full-attention layers, active tail ``[k | z]`` rows when written, and the
        sliding window before ``end`` on the sliding layers."""
        for layer in range(DECODER_LAYERS):
            first = 0 if layer in FULL_LAYERS else max(0, end - SLIDING_WINDOW)
            positions = torch.arange(first, end, device="cuda")
            slots = self._slots(request_id, layer, positions)
            within = positions % self.tpb
            data = self._layer_rows(layer, hashes[first:end])
            for plane in (0, 1):
                assert torch.equal(self.kv[layer][slots, plane, within], data[plane]), (
                    f"{label}: layer {layer} K/V plane {plane}"
                )

            if layer not in FULL_LAYERS:
                continue
            expected_kz = _kz_rows(hashes[:end], layer)
            if check_kz:
                kz_first = max(0, end - self.cm.kz_window_size)
                kz_pos = torch.arange(kz_first, end, device="cuda")
                kz_slots = self._kz_slots(request_id, kz_pos)
                assert torch.equal(
                    self.kz[layer][kz_slots, kz_pos % self.tpb], expected_kz[kz_first:end]
                ), f"{label}: layer {layer} [k|z]"
            complete = end // REGION
            if complete == 0:
                continue
            region_starts = positions[: complete * REGION : REGION]
            got = self.summary[layer][
                slots[: complete * REGION : REGION], within[: complete * REGION : REGION] // REGION
            ]
            expected = _compress(
                expected_kz[: complete * REGION].view(complete, REGION, 2, PROXY_DIM)
            )
            assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), (
                f"{label}: layer {layer} summaries of regions {region_starts.numel()}"
            )


def _request(request_id: int, tokens: list[int]) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=8,
        input_tokens=list(tokens),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _schedule(cm: Step5CacheManager, request: LlmRequest, chunk: int) -> ScheduledRequests:
    """One scheduling pass and the batch it hands the forward, as the executor runs them."""
    assert cm.prepare_context(request)
    request.context_chunk_size = min(chunk, request.context_remaining_length)
    assert cm.resize_context(request, request.context_chunk_size)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    cm.prepare_resources(batch)
    cm.commit_scheduled_kv_cache_stats(batch)
    return batch


def _prefill(cm, forward: _Forward, request: LlmRequest, hashes, chunk: int, on_resume=None):
    """Prefill in ``chunk``-token steps; ``on_resume`` sees the cache before the first write."""
    first = True
    while request.context_remaining_length > 0:
        batch = _schedule(cm, request, chunk)
        forward.check_device_block_table(request.py_request_id)
        if first and on_resume is not None:
            on_resume(request)
        first = False
        start = request.context_current_position
        forward.write(request.py_request_id, hashes, start, start + request.context_chunk_size)
        request.move_to_next_context_chunk()
        cm.update_context_resources(batch)


def _finish(cm: Step5CacheManager, request: LlmRequest) -> None:
    request.state = LlmRequestState.GENERATION_COMPLETE
    cm.free_resources(request)


def _reused_blocks(cm: Step5CacheManager) -> dict[int, tuple[int, int]]:
    """``{window: (iterFullReusedBlocks, iterPartialReusedBlocks)}`` since the last call."""
    report = cm.get_iteration_stats()
    return {
        window: (stats.iter_full_reused_blocks, stats.iter_partial_reused_blocks)
        for window, stats in report.by_window_size.items()
    }


@pytest.mark.parametrize("layout", LAYOUTS)
def test_block_reuse_across_both_kinds(pretrained, layout: str) -> None:
    """A second request sharing a prefix reuses whole blocks in both windows,
    resuming at a whole-block (and therefore region) boundary so private ``kz``
    never reads historical donor rows; everything before and after matches a
    cold prefill."""
    cm = _build(_model_config(pretrained, layout), _small_cache_config())
    try:
        assert not cm.enable_partial_reuse
        forward = _Forward(cm)
        rng = random.Random(0)
        prompt_a = [rng.randrange(100, 120_000) for _ in range(1000)]
        shared = 803
        shared_aligned = (shared // TOKENS_PER_BLOCK) * TOKENS_PER_BLOCK
        prompt_b = prompt_a[:shared] + [rng.randrange(100, 120_000) for _ in range(397)]
        prompt_c = prompt_a + [rng.randrange(100, 120_000) for _ in range(200)]

        # A: a cold prefill in the chunked variant's 512-token chunks.
        a, hashes_a = _request(1, prompt_a), _prefix_hashes(prompt_a)
        _prefill(cm, forward, a, hashes_a, CHUNK)
        forward.check(1, hashes_a, len(prompt_a), "A after prefill")
        _finish(cm, a)
        assert _reused_blocks(cm) == {
            STEP5_DEFAULT_KZ_SLIDING_WINDOW: (0, 0),
            SLIDING_WINDOW: (0, 0),
            MAX_SEQ_LEN: (0, 0),
        }

        # B shares A's first 803 tokens: whole-block reuse aligns to token 800.
        b, hashes_b = _request(2, prompt_b), _prefix_hashes(prompt_b)
        resumed = {}

        def b_resumes(request: LlmRequest) -> None:
            resumed["at"] = request.context_current_position
            forward.check(
                2, hashes_b, request.context_current_position, "B on resume", check_kz=False
            )

        _prefill(cm, forward, b, hashes_b, MAX_NUM_TOKENS, on_resume=b_resumes)
        assert resumed["at"] == shared_aligned
        reused = _reused_blocks(cm)
        # Full-attention layers: blocks 0-24 whole, 0 partial; sliding layers:
        # only the whole blocks in the window before token 800; private kz: 0.
        assert reused[MAX_SEQ_LEN] == (shared_aligned // TOKENS_PER_BLOCK, 0), reused
        first_window_block = (shared_aligned - SLIDING_WINDOW) // TOKENS_PER_BLOCK
        assert reused[SLIDING_WINDOW] == (
            shared_aligned // TOKENS_PER_BLOCK - first_window_block,
            0,
        ), reused
        assert reused[STEP5_DEFAULT_KZ_SLIDING_WINDOW] == (0, 0), reused
        forward.check(2, hashes_b, len(prompt_b), "B after prefill")
        _finish(cm, b)

        # C extends all of A: resumes at the last complete block boundary (992).
        c, hashes_c = _request(3, prompt_c), _prefix_hashes(prompt_c)

        def c_resumes(request: LlmRequest) -> None:
            resumed["at"] = request.context_current_position
            forward.check(
                3, hashes_c, request.context_current_position, "C on resume", check_kz=False
            )

        _prefill(cm, forward, c, hashes_c, CHUNK, on_resume=c_resumes)
        assert resumed["at"] == (len(prompt_a) // TOKENS_PER_BLOCK) * TOKENS_PER_BLOCK
        reused = _reused_blocks(cm)
        assert reused[MAX_SEQ_LEN][0] > 0 and reused[SLIDING_WINDOW][0] > 0, reused
        assert reused[STEP5_DEFAULT_KZ_SLIDING_WINDOW] == (0, 0), reused
        forward.check(3, hashes_c, len(prompt_c), "C after prefill")
        _finish(cm, c)
    finally:
        cm.shutdown()


# ----------------------------------------------------------------------------
# (5) sizing
# ----------------------------------------------------------------------------


# Bytes per token of a BF16 key and value on one layer, per rank.
KV_BYTES_PER_TOKEN = {"attn_dp4": 4096, "attn_tp4": 1024}


# Slots the sliding pool needs at the engine's limits: each of max_batch_size
# requests holds its 512-token window (16 blocks, one more at an unaligned
# offset), and one step's max_num_tokens context tokens add their own blocks.
WINDOW_BLOCKS = 17
SLIDING_NEED = MAX_BATCH_SIZE * WINDOW_BLOCKS + MAX_NUM_TOKENS // TOKENS_PER_BLOCK


def _grains(slot_sizes: list[int], slots: int, grain: int) -> int:
    """Allocator grains ``slots`` slots take: each pool rounds up on its own."""
    return sum(-(-slots * size // grain) for size in slot_sizes)


def _slots_in(slot_sizes: list[int], grains: int, grain: int) -> int:
    """The most slots ``grains`` grains hold."""
    slots = min(grains * grain // size for size in slot_sizes)
    while _grains(slot_sizes, slots + 1, grain) <= grains:
        slots += 1
    while _grains(slot_sizes, slots, grain) > grains:
        slots -= 1
    return slots


def test_native_pages_keep_pool_indexed_offsets_during_profiling(pretrained):
    cm = _build(_model_config(pretrained, "attn_tp4"), _small_cache_config(), estimating=True)
    try:
        assert cm.is_estimating_kv_cache
        assert cm.num_attention_op_pools == cm.num_pools == 2
        assert set(cm.head_dim_per_layer) == {POOL_HEAD_DIM}
        assert cm.get_block_offset_slot_scale_kz()[0] != cm.get_block_offset_slot_scale(0)[0]
    finally:
        cm.shutdown()


def test_sparse_native_pages(pretrained):
    """Native full-history pages coexist with padded sliding pages and a private KZ pool."""
    config = _model_config(pretrained, "attn_tp4")
    cm = _build(config, _small_cache_config())
    try:
        for layer in range(DECODER_LAYERS):
            native = layer in FULL_LAYERS
            width = HEAD_DIM if native else POOL_HEAD_DIM
            pool = cm.get_kv_slot_buffers(layer, kv_layout="HND")
            assert pool is not None
            assert pool.dtype == torch.bfloat16
            assert pool.shape[1:] == (2, 1, TOKENS_PER_BLOCK, width)
            for slot in _probe_slots(pool.shape[0]):
                expected = _thop_addresses(cm, layer, slot, TOKENS_PER_BLOCK * width * 2)
                assert (pool[slot, 0].data_ptr(), pool[slot, 1].data_ptr()) == expected
            if native:
                summary = cm.get_index_summary_buffer(layer)
                kz = cm.get_index_kz_buffer(layer)
                assert summary is not None and summary.dtype == torch.bfloat16
                assert kz is not None and kz.dtype == torch.bfloat16
    finally:
        cm.shutdown()


def test_sliding_need_is_derived_from_the_limits() -> None:
    """The sliding pool's need is a function of max_batch_size, the window,
    max_num_tokens and tokens_per_block, and of nothing the gates served."""
    assert step5_window_blocks(SLIDING_WINDOW, TOKENS_PER_BLOCK, 1) == WINDOW_BLOCKS
    assert step5_window_blocks(SLIDING_WINDOW, 64, 1) == 9
    assert step5_window_blocks(500, TOKENS_PER_BLOCK, 1) == 17
    need = step5_sliding_pool_blocks(
        max_batch_size=MAX_BATCH_SIZE,
        window=SLIDING_WINDOW,
        chunk_tokens=MAX_NUM_TOKENS,
        tokens_per_block=TOKENS_PER_BLOCK,
        headroom=1,
    )
    assert need == SLIDING_NEED == 2432
    # A prefill chunk behind a full window, beside max_batch_size - 1 decoders.
    behind_window = step5_window_blocks(SLIDING_WINDOW + MAX_NUM_TOKENS, TOKENS_PER_BLOCK, 1)
    assert (MAX_BATCH_SIZE - 1) * WINDOW_BLOCKS + behind_window == need
    assert (
        step5_sliding_pool_blocks(
            max_batch_size=8,
            window=SLIDING_WINDOW,
            chunk_tokens=CHUNK,
            tokens_per_block=TOKENS_PER_BLOCK,
            headroom=1,
        )
        == 8 * WINDOW_BLOCKS + 16
    )


def _weights_per_rank(checkpoint: Path, world_size: int) -> int:
    """The checkpoint's bytes over the ranks: what loading leaves each GPU short of."""
    return sum(f.stat().st_size for f in checkpoint.glob("*.safetensors")) // world_size


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_static_size_counts_replicated_heads(pretrained, tp: int) -> None:
    mapping = Mapping(world_size=tp, rank=0, tp_size=tp, pp_size=1)
    model_config = ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    )
    windows = _util._derive_v2_layer_type_attention_windows(
        KvCacheConfig(), Step5CacheManager, model_config, MAX_SEQ_LEN
    )
    slope, _ = Step5CacheManager.get_cache_size_per_token(
        model_config,
        mapping,
        tokens_per_block=TOKENS_PER_BLOCK,
        kv_cache_config=KvCacheConfig(max_attention_window=windows),
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        max_num_tokens=MAX_NUM_TOKENS,
    )
    assert slope == len(FULL_LAYERS) * (2 * HEAD_DIM * 2 + SUMMARY_PAGE // TOKENS_PER_BLOCK)
    assert step5_text_config(pretrained).num_key_value_heads == KV_HEADS


@pytest.mark.parametrize("layout", LAYOUTS)
def test_sizing_charges_every_pool(checkpoint, pretrained, layout: str) -> None:
    """At ``kv_cache_fraction`` 0.7, ``max_batch_size`` 128, ``max_seq_len`` 9216 and
    ``max_num_tokens`` 8192: the static cost the creator splits the budget with
    charges native 192-wide K/V and region summaries in the full-attention slope
    and private ``kz`` windows in the fixed intercept; the 3 pools V2 allocates fit
    the budget and match the derived life-cycle split; and the quota-to-token
    conversion the scheduler admits by promises the full-attention pool's tokens.
    """
    model_config = _model_config(pretrained, layout)
    mapping = model_config.mapping
    heads = _heads_per_rank(layout)
    sliding_data_page = _kv_page_bytes(heads, POOL_HEAD_DIM)
    full_data_page = _kv_page_bytes(heads, HEAD_DIM)
    sliding_kv_per_token = 2 * sliding_data_page // TOKENS_PER_BLOCK
    full_kv_per_token = 2 * full_data_page // TOKENS_PER_BLOCK
    assert sliding_kv_per_token == KV_BYTES_PER_TOKEN[layout]

    summary_per_token = SUMMARY_PAGE // TOKENS_PER_BLOCK
    kz_per_token = KZ_PAGE // TOKENS_PER_BLOCK
    num_full, num_sliding = len(FULL_LAYERS), DECODER_LAYERS - len(FULL_LAYERS)

    windows = _util._derive_v2_layer_type_attention_windows(
        KvCacheConfig(), Step5CacheManager, model_config, MAX_SEQ_LEN
    )
    static_kwargs = dict(
        tokens_per_block=TOKENS_PER_BLOCK,
        kv_cache_config=KvCacheConfig(enable_block_reuse=True, max_attention_window=windows),
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        max_num_tokens=MAX_NUM_TOKENS,
    )
    slope, fixed = Step5CacheManager.get_cache_size_per_token(
        model_config, mapping, **static_kwargs
    )
    text_model_config = Step5CacheManager._text_model_config(model_config)
    base_slope, base_fixed = KVCacheManagerV2.get_cache_size_per_token(
        text_model_config, mapping, **static_kwargs
    )
    # Full-attention layers grow with the sequence: native 192-wide K/V plus summaries.
    assert slope == num_full * (full_kv_per_token + summary_per_token)
    assert slope - base_slope == num_full * summary_per_token
    # Sliding and private kz layers are per-request intercepts.
    kz_win_tokens = (
        step5_window_blocks(STEP5_DEFAULT_KZ_SLIDING_WINDOW, TOKENS_PER_BLOCK, 1) * TOKENS_PER_BLOCK
    )
    expected_kz_fixed = num_full * kz_per_token * (kz_win_tokens * MAX_BATCH_SIZE + MAX_NUM_TOKENS)
    assert fixed - base_fixed == expected_kz_fixed and base_fixed > 0

    free, total = torch.cuda.mem_get_info()
    peak = (total - free) + _weights_per_rank(checkpoint, mapping.world_size)
    budget = int((total - peak) * KV_CACHE_FRACTION)
    kv_cache_config = KvCacheConfig(
        free_gpu_memory_fraction=KV_CACHE_FRACTION,
        max_gpu_total_bytes=budget,
        enable_block_reuse=True,
        host_cache_size=0,
    )
    cm = _build(model_config, kv_cache_config)
    try:
        assert cm.get_cache_bytes_per_token() == (
            num_full * (full_kv_per_token + summary_per_token) + num_sliding * sliding_kv_per_token
        )
        quota = cm.impl.get_quota(GPU_LEVEL)
        assert cm.get_kv_cache_stats().allocated_bytes == quota

        groups = {window: group for group, window, _ in cm._stats_life_cycle_metadata().values()}
        stats = cm._get_storage_statistics(GPU_LEVEL)

        full_slot = [num_full * SUMMARY_PAGE, 2 * num_full * full_data_page]
        sliding_slot = [2 * num_sliding * sliding_data_page]
        kz_slot = [num_full * KZ_PAGE]

        full_stats = stats[groups[MAX_SEQ_LEN]]
        sliding_stats = stats[groups[SLIDING_WINDOW]]
        kz_stats = stats[groups[STEP5_DEFAULT_KZ_SLIDING_WINDOW]]
        assert sorted(cm._stats_slot_sizes(full_stats)) == sorted(full_slot)
        assert sorted(cm._stats_slot_sizes(sliding_stats)) == sorted(sliding_slot)
        assert sorted(cm._stats_slot_sizes(kz_stats)) == sorted(kz_slot)
        # Every pool is carved from the budget: each is a whole number of the GPU
        # allocator's chunks, so the total is the budget to within a chunk per pool.
        num_pools = sum(len(cm._stats_slot_sizes(stat)) for stat in stats)
        assert abs(quota - budget) <= num_pools * _gpu_alloc_granularity(budget)
        pool_bytes = sum(stat.total * sum(cm._stats_slot_sizes(stat)) for stat in stats)
        assert pool_bytes <= quota

        # The quota/token conversion the scheduler and the cross-rank capacity sync
        # use charges a full-attention token its native K/V and region summary.
        grown = cm._get_quota_from_max_tokens(MAX_NUM_TOKENS + 1000)
        assert grown - cm._get_quota_from_max_tokens(MAX_NUM_TOKENS) == 1000 * slope

        # The split comes from the engine's limits: sliding holds max_batch_size
        # windows plus one step, private kz holds active kz windows, and
        # full-attention takes every remaining grain.
        split = cm.step5_pool_split
        assert split is not None
        expected_kz_blocks = step5_kz_pool_blocks(
            max_batch_size=MAX_BATCH_SIZE,
            kz_window=STEP5_DEFAULT_KZ_SLIDING_WINDOW,
            chunk_tokens=MAX_NUM_TOKENS,
            tokens_per_block=TOKENS_PER_BLOCK,
            headroom=1,
        )
        assert split.sliding_blocks == {
            SLIDING_WINDOW: SLIDING_NEED,
            STEP5_DEFAULT_KZ_SLIDING_WINDOW: expected_kz_blocks,
        }
        assert split.kz_blocks == expected_kz_blocks
        grain = _gpu_alloc_granularity(budget)
        assert split.grain_bytes == grain and quota % grain == 0
        sliding_grains = _grains(sliding_slot, SLIDING_NEED, grain)
        kz_grains = _grains(kz_slot, expected_kz_blocks, grain)
        assert split.kz_grains == kz_grains
        assert split.sliding_grains == sliding_grains + kz_grains
        assert 0 <= split.sliding_grains + split.full_grains - quota // grain < num_pools
        actual_sliding = _grains(sliding_slot, sliding_stats.total, grain)
        actual_kz = _grains(kz_slot, kz_stats.total, grain)
        actual_full = _grains(full_slot, full_stats.total, grain)
        assert sliding_grains <= actual_sliding <= sliding_grains + 1
        assert kz_grains <= actual_kz <= kz_grains + 1
        assert actual_full + actual_sliding + actual_kz == quota // grain
        assert sliding_stats.total == _slots_in(sliding_slot, actual_sliding, grain)
        assert kz_stats.total == _slots_in(kz_slot, actual_kz, grain)
        assert SLIDING_NEED <= sliding_stats.total < SLIDING_NEED + MAX_BATCH_SIZE
        assert full_stats.total == _slots_in(full_slot, actual_full, grain)

        # Full-attention capacity: every token of the pool is a token the
        # scheduler's quota-to-token conversion promises, to within the grains
        # the pools round to.
        full_tokens = full_stats.total * TOKENS_PER_BLOCK
        promised = cm._get_max_tokens_from_quota(quota)
        rounding = num_pools * grain // sum(full_slot) * TOKENS_PER_BLOCK + TOKENS_PER_BLOCK
        assert abs(full_tokens - promised) <= rounding, (full_tokens, promised, rounding)
        envelope = MAX_BATCH_SIZE * MAX_SEQ_LEN
        full_need = MAX_BATCH_SIZE * -(-MAX_SEQ_LEN // TOKENS_PER_BLOCK) * sum(full_slot)
        print(
            f"\n[{layout} BF16 compact+native192] budget {budget / 2**30:.2f} GiB, "
            f"quota {quota / 2**30:.2f} GiB, pools {pool_bytes / 2**30:.2f} GiB; "
            f"sliding slots {sliding_stats.total} ({sliding_stats.total / MAX_BATCH_SIZE:.2f}/req, "
            f"need {SLIDING_NEED}), {sliding_stats.total * sum(sliding_slot) / 2**30:.2f} GiB; "
            f"kz slots {kz_stats.total}, {kz_stats.total * sum(kz_slot) / 2**30:.2f} GiB; "
            f"full-attention slots {full_stats.total} ({full_tokens} tokens, "
            f"{full_tokens / envelope:.3f}x of {MAX_BATCH_SIZE}x{MAX_SEQ_LEN}), "
            f"{full_stats.total * sum(full_slot) / 2**30:.2f} GiB of {full_need / 2**30:.2f} GiB; "
            f"quota->tokens {promised:.0f}; static slope {slope} B/token, intercept {fixed} B"
        )
    finally:
        cm.shutdown()


def _sliding_slots(cm: Step5CacheManager) -> int:
    groups = {window: group for group, window, _ in cm._stats_life_cycle_metadata().values()}
    return cm._get_storage_statistics(GPU_LEVEL)[groups[SLIDING_WINDOW]].total


def _kz_slots_total(cm: Step5CacheManager) -> int:
    groups = {window: group for group, window, _ in cm._stats_life_cycle_metadata().values()}
    return cm._get_storage_statistics(GPU_LEVEL)[groups[STEP5_DEFAULT_KZ_SLIDING_WINDOW]].total


@pytest.mark.parametrize("layout", LAYOUTS)
def test_configured_split_wins(pretrained, layout: str) -> None:
    """Without a ``pool_ratio`` or ``avg_seq_len`` the manager pins the split the
    limits derive; either one, set in the KV cache config, hands the split back
    to V2 (adapting a 2-group ``pool_ratio`` around the private ``kz`` pool)."""
    model_config = _model_config(pretrained, layout)
    data_page = _kv_page_bytes(_heads_per_rank(layout), POOL_HEAD_DIM)
    sliding_slot = [2 * (DECODER_LAYERS - len(FULL_LAYERS)) * data_page]
    kz_slot_bytes = len(FULL_LAYERS) * KZ_PAGE

    cm = _build(model_config, _small_cache_config())
    try:
        split = cm.step5_pool_split
        assert split is not None
        assert split.sliding_blocks == {
            SLIDING_WINDOW: SLIDING_NEED,
            STEP5_DEFAULT_KZ_SLIDING_WINDOW: split.kz_blocks,
        }
        grain = split.grain_bytes
        derived = _sliding_slots(cm)
        assert derived == _slots_in(sliding_slot, _grains(sliding_slot, SLIDING_NEED, grain), grain)
    finally:
        cm.shutdown()

    cm = _build(model_config, _small_cache_config(avg_seq_len=2048))
    try:
        assert cm.step5_pool_split is None
        assert _sliding_slots(cm) != derived
    finally:
        cm.shutdown()

    cm = _build(model_config, _small_cache_config(pool_ratio=[0.5, 0.5]))
    try:
        assert cm.step5_pool_split is None
        quota = cm.impl.get_quota(GPU_LEVEL)
        kz_bytes = _kz_slots_total(cm) * kz_slot_bytes
        sliding_bytes = _sliding_slots(cm) * sum(sliding_slot)
        remaining = quota - kz_bytes
        assert abs(sliding_bytes - remaining // 2) <= (
            2 * _gpu_alloc_granularity(quota) + sum(sliding_slot)
        )
    finally:
        cm.shutdown()


@pytest.mark.parametrize(("tp_size", "attention_dp", "kv_heads"), [(4, False, 1), (4, True, 4)])
def test_static_cost_charges_kv_and_indexer(pretrained, tp_size, attention_dp, kv_heads) -> None:
    """Charge native 192-wide key/value and BF16 region summaries on full layers."""
    mapping = Mapping(world_size=tp_size, rank=0, tp_size=tp_size, enable_attention_dp=attention_dp)
    model_config = ModelConfig(pretrained_config=pretrained, mapping=mapping)
    windows = _util._derive_v2_layer_type_attention_windows(
        KvCacheConfig(), Step5CacheManager, model_config, MAX_SEQ_LEN
    )
    slope, fixed = Step5CacheManager.get_cache_size_per_token(
        model_config,
        mapping,
        tokens_per_block=TOKENS_PER_BLOCK,
        kv_cache_config=KvCacheConfig(max_attention_window=windows),
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        max_num_tokens=MAX_NUM_TOKENS,
    )
    bf16_kv_per_token = 2 * kv_heads * HEAD_DIM * 2
    summary_per_token = PROXY_DIM * 2 // REGION
    assert slope == len(FULL_LAYERS) * (bf16_kv_per_token + summary_per_token)
    assert fixed > 0


def test_swa_protects_bounded_decode_without_raising_rewind_priority() -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _swa_endpoint_priority
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle

    window = AttnLifeCycle(SLIDING_WINDOW, 0)
    priority = _swa_endpoint_priority(
        2048,
        32,
        1024,
        rewind_priority=50,
        decode_tokens=Step5CacheManager._swa_protected_decode_tokens,
    )
    assert priority(16, window) == 50  # First rewind block.
    assert priority(48, window) == 70  # First block in the committed window.
    assert priority(64, window) == 70  # First decode block.
    assert priority(191, window) == 70
    assert priority(192, window) == 0  # Beyond 4096 generated tokens.
