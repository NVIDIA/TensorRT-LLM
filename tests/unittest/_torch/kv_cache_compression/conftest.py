# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared harness for KV-cache compression tests."""

import json
import os
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import torch

from tensorrt_llm._torch.kv_cache_compression.buffers import KVCCBuffers
from tensorrt_llm.mapping import Mapping


def encode_block_offsets(page_ids: torch.Tensor) -> torch.Tensor:
    """Native V2 [pool, request, K/V, block] layout: K = 2*page, V = K+1."""
    if page_ids.ndim == 2:
        page_ids = page_ids.unsqueeze(0)
    encoded = torch.empty(
        page_ids.shape[0],
        page_ids.shape[1],
        2,
        page_ids.shape[2],
        dtype=torch.int32,
        device=page_ids.device,
    )
    encoded[:, :, 0] = page_ids.to(torch.int32) * 2
    encoded[:, :, 1] = encoded[:, :, 0] + 1
    return encoded


def _write_move_offsets(compaction, offsets, moves_per_request):
    cumulative = [0]
    for count in moves_per_request:
        cumulative.append(cumulative[-1] + count)
    # Rows past the cohort are padding and contribute no moves.
    cumulative.extend(cumulative[-1:] * (compaction["request_count"] - len(moves_per_request)))
    offsets.copy_(torch.tensor(cumulative, dtype=torch.int32), non_blocking=True)


def set_protected_tails(compaction, tail_lengths, draft_tail_lengths=None):
    """Load per-request protected tails into the caller-owned move offsets."""
    if len(tail_lengths) > compaction["request_count"]:
        raise ValueError("the cohort exceeds the compaction request capacity")
    if any(tail < 0 or tail > compaction["protected_tail_capacity"] for tail in tail_lengths):
        raise ValueError("a protected tail exceeds the configured capacity")
    _write_move_offsets(
        compaction,
        compaction["dense_move_offsets"],
        [compaction["decode_keep_count"] + int(tail) for tail in tail_lengths],
    )
    if compaction["has_swa"]:
        _write_move_offsets(
            compaction,
            compaction["swa_move_offsets"],
            [compaction["swa_window"] + int(tail) for tail in tail_lengths],
        )
    if compaction["draft_move_offsets"] is not None:
        if draft_tail_lengths is None:
            draft_tail_lengths = [0] * len(tail_lengths)
        if len(draft_tail_lengths) != len(tail_lengths):
            raise ValueError("draft protected tails must match the cohort")
        if any(
            tail < 0 or tail > compaction["draft_protected_tail_capacity"]
            for tail in draft_tail_lengths
        ):
            raise ValueError("a draft protected tail exceeds the configured capacity")
        _write_move_offsets(
            compaction,
            compaction["draft_move_offsets"],
            [compaction["decode_keep_count"] + int(tail) for tail in draft_tail_lengths],
        )


def make_ramp_pools(
    count,
    *,
    num_kv_heads=2,
    pages=6,
    tokens_per_block=32,
    head_dim=64,
    layer_stride=37,
    base=0,
    device=None,
):
    """bf16 pools with a shifted ``arange % 251`` ramp: every wrong move
    lands on a different byte pattern (supported geometry defaults)."""
    return [
        (
            (
                torch.arange(
                    pages * 2 * num_kv_heads * tokens_per_block * head_dim,
                    dtype=torch.int32,
                    device=device,
                )
                + base
                + layer * layer_stride
            )
            % 251
        )
        .view(pages, 2, num_kv_heads, tokens_per_block, head_dim)
        .to(torch.bfloat16)
        for layer in range(count)
    ]


def build_compaction(**overrides):
    """``build_compaction_params`` with the suite's 2-layer defaults:
    allocates the caller-owned move-offset rows (capacity cumsum) and SWA
    destination bases, and hands the test's pre-settled
    ``kept_token_ordinals`` in as the decision rows. Returns the opaque
    ``params`` plus a test-side mirror of the caller-owned inputs."""
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import KVLayout
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.dense_kv_kernels import (
        build_compaction_params,
        reserve_move_buffers,
    )

    args = dict(
        eviction_mode="union",
        dense_layers=[0, 1],
        swa_layers=[],
        layer_group_representative={0: 0, 1: 1},
        layer_pool_ids=[0, 0],
        request_count=2,
        decode_keep_count=4,
        swa_window=None,
    )
    args.update(overrides)
    args.pop("eviction_mode")
    kept = args.pop("kept_token_ordinals")
    assert isinstance(kept, torch.Tensor)
    request_count = args["request_count"]
    keep_count = args["decode_keep_count"]
    tail = int(args.get("protected_tail_capacity", 0))
    draft_tail = int(args.get("draft_protected_tail_capacity") or 0)
    has_draft = bool(args.get("draft_layers"))
    has_swa = bool(args["swa_layers"])
    pool = args["layer_pools"][args["dense_layers"][0]]
    assert isinstance(pool, torch.Tensor)
    device = pool.device
    swa_window = int(args["swa_window"] or 0) if has_swa else 0
    swa_destination_bases = torch.empty_like(args["prompt_offsets"]) if has_swa else None

    def capacity_offsets(count):
        return torch.arange(0, (request_count + 1) * count, count, dtype=torch.int32, device=device)

    args.setdefault("dense_move_offsets", capacity_offsets(keep_count + tail))
    args.setdefault("swa_move_offsets", capacity_offsets(swa_window + tail) if has_swa else None)
    if has_draft:
        args.setdefault("draft_move_offsets", capacity_offsets(keep_count + draft_tail))
    buffers = KVCCBuffers()
    layouts = [
        KVLayout(
            tuple(args["layer_pools"]),
            tuple(args["layer_pool_ids"]),
            tuple(args["dense_layers"]),
            {swa_window: tuple(args["swa_layers"])} if has_swa else {},
        )
    ]
    if has_draft:
        layouts.append(
            KVLayout(
                tuple(args["draft_layer_pools"]),
                tuple(args["draft_layer_pool_ids"]),
                tuple(args["draft_layers"]),
            )
        )
    ordinals = kept.reshape(-1, keep_count)
    for i, (layout, protected) in enumerate(zip(layouts, (tail, draft_tail))):
        reserve_move_buffers(
            buffers,
            layout,
            request_count,
            keep_count,
            ordinals.size(0) // request_count,
            protected,
            i,
        )
    buffers.allocate(device)
    params_list = []
    for i, layout in enumerate(layouts):
        params_list.append(
            build_compaction_params(
                layout,
                buffers=buffers,
                cache_index=i,
                selected_counts=torch.full_like(args["valid_sequence_lengths"], keep_count),
                block_offsets=args["draft_kv_block_offsets" if i else "kv_block_offsets"],
                kept_ordinals=ordinals,
                source_lengths=args["valid_sequence_lengths"],
                dense_destination_bases=args["prompt_offsets"],
                dense_move_offsets=args["draft_move_offsets" if i else "dense_move_offsets"],
                protected_tail_capacity=draft_tail if i else tail,
                swa_move_offsets=args["swa_move_offsets"][None] if has_swa and not i else None,
                swa_destination_bases=swa_destination_bases[None] if has_swa and not i else None,
            )
        )
    params = tuple(params_list)
    # Opaque plans plus a test-side mirror of the caller-owned construction
    # inputs (production binds the same values as manager attributes); the
    # standalone helpers here need the move-offset rows and SWA staging back.
    return dict(
        params=params,
        prompt_offsets=args["prompt_offsets"],
        request_count=request_count,
        decode_keep_count=keep_count,
        protected_tail_capacity=tail,
        draft_protected_tail_capacity=draft_tail if has_draft else 0,
        dense_move_offsets=args["dense_move_offsets"],
        swa_move_offsets=args["swa_move_offsets"],
        draft_move_offsets=args["draft_move_offsets"] if has_draft else None,
        has_swa=has_swa,
        swa_window=swa_window,
        swa_destination_bases=swa_destination_bases,
        swa_rebase_delta=keep_count - swa_window,
    )


def run_compaction(compaction):
    """Replica of the round's move stage in production order: SWA
    destination rebase, then ``compact`` loops the opaque params (each packs
    its decision rows into move sources and fires its native moves)."""
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.dense_kv_kernels import (
        compact,
    )

    if compaction["swa_destination_bases"] is not None:
        torch.add(
            compaction["prompt_offsets"],
            compaction["swa_rebase_delta"],
            out=compaction["swa_destination_bases"],
        )
    compact(compaction["params"], compaction["request_count"])


def make_fake_v2(enable_block_reuse=False, *, is_draft=False, num_layers=1):
    """Build an unallocated V2 double with TriAttention's production contract."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    fake_v2 = KVCacheManagerV2.__new__(KVCacheManagerV2)
    fake_v2.kv_connector_manager = None
    fake_v2.is_estimating_kv_cache = False
    fake_v2.enable_block_reuse = enable_block_reuse
    fake_v2.is_draft = is_draft
    fake_v2.is_disagg = False
    fake_v2.kv_compression_manages_history = False
    fake_v2.kv_factor = 2
    fake_v2.layer_specs = None
    fake_v2._appended_draft_layer_specs = {}
    fake_v2._legacy_draft_layer_ids = set()
    fake_v2.mapping = Mapping()
    fake_v2._sparse_kv_offload = None
    fake_v2.mixed_precision_high_layers = {}
    fake_v2._use_per_layer_page_tables = False
    fake_v2._inflight_draft_lens = {}
    fake_v2._retained_generation_allocations = {}
    fake_v2._buffer_roles = set()
    fake_v2.max_beam_width = 1
    fake_v2.max_batch_size = 8
    fake_v2.num_extra_kv_tokens = 0
    fake_v2.max_draft_len = 0
    fake_v2.max_total_draft_tokens = 0
    fake_v2._generation_kv_capacity_headroom = 1
    fake_v2.max_seq_len = 65536
    fake_v2.tokens_per_block = fake_v2._ledger_tokens_per_block = 64
    fake_v2.max_blocks_per_seq = 1028
    fake_v2.get_num_available_tokens = lambda *, token_num_upper_bound, **_: token_num_upper_bound
    fake_v2.max_attention_window_vec = []
    fake_v2.kv_cache_manager_py_config = SimpleNamespace(layers=[])
    fake_v2.impl = object()
    fake_v2.index_mapper = mock.Mock()
    fake_v2.index_scales = torch.tensor([2], dtype=torch.int32)
    fake_v2.kv_offset = torch.tensor([1], dtype=torch.int32)
    fake_v2.kv_cache_map = {}
    fake_v2._stream = mock.Mock()
    fake_v2.host_kv_cache_block_offsets = torch.zeros(1, 8, 2, 8, dtype=torch.int32)
    fake_v2._page_table_materializer = SimpleNamespace(
        uses_device_expansion=False,
        uses_device_staging=False,
    )
    fake_v2.pp_layers = list(range(num_layers))
    fake_v2.layer_offsets = {i: i for i in fake_v2.pp_layers}
    fake_v2.layer_to_pool_mapping_dict = fake_v2.layer_offsets.copy()
    fake_v2.get_buffers = mock.Mock(return_value=torch.empty(1, 2, 1, 32, 64))
    return fake_v2


_TEST_MODEL_DIR: Optional[str] = None


def make_test_model_dir() -> str:
    """Create a real dense-model config for production layer partitioning."""
    global _TEST_MODEL_DIR
    if _TEST_MODEL_DIR is None:
        _TEST_MODEL_DIR = tempfile.mkdtemp(prefix="triattention_test_model_")
        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
        }
        with open(os.path.join(_TEST_MODEL_DIR, "config.json"), "w") as handle:
            json.dump(config, handle)
    return _TEST_MODEL_DIR


def make_test_calibration_pt() -> str:
    """A real on-disk flat calibration file: construction loads it for real."""
    path = os.path.join(make_test_model_dir(), "calibration.pt")
    if not os.path.exists(path):
        num_layers, num_heads, freq_count = 2, 2, 4
        torch.save(
            {
                "E_q": torch.zeros(num_layers, num_heads, freq_count, dtype=torch.complex64),
                "E_q_norm": torch.ones(num_layers, num_heads, freq_count),
                "omega": torch.ones(freq_count),
                "freq_scale_sq": torch.ones(freq_count),
            },
            path,
        )
    return path


def make_tri_config(**overrides):
    """Build a real TriAttention config with test calibration inputs."""
    from tensorrt_llm.llmapi.llm_args import TriAttentionKvCacheCompressionConfig

    options = {
        "budget": 8,
        "calibration_path": make_test_calibration_pt(),
    }
    options.update(overrides)
    return TriAttentionKvCacheCompressionConfig(**options)


def make_test_pretrained_config():
    """The test model's config, as the executor would hand it to the factory."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(make_test_model_dir())


def make_triattention(*, mapping=None, **overrides):
    """Construct a manager while isolating GPU-owned persistent state."""
    from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
        TriAttentionCompressionManager,
    )

    with mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv"):
        manager = TriAttentionCompressionManager(
            make_tri_config(**overrides),
            pretrained_config=make_test_pretrained_config(),
        )
        cache = make_fake_v2()
        if mapping is not None:
            cache.mapping = mapping
        manager.bind_kv_cache_managers(cache)
        return manager


def make_request(request_id, **overrides):
    """Build the explicit request fields consumed by TriAttention."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

    fields = {
        "py_request_id": request_id,
        "py_prompt_len": 0,
        "py_max_new_tokens": 65536,
        "py_draft_tokens": [],
        "py_num_accepted_draft_tokens": 0,
        "py_num_compressed_tokens": 0,
        "is_dummy": False,
        "state": LlmRequestState.GENERATION_IN_PROGRESS,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@contextmanager
def mocked_eviction_internals(manager, *, capacity=1):
    """Exercise scheduling, publication and resize without running CUDA."""
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import DenseKVCompaction

    moves = DenseKVCompaction.__new__(DenseKVCompaction)
    moves.last_use = None
    moves.max_requests_per_round = capacity
    moves.prepare_inputs = mock.Mock()
    moves.compact = mock.Mock()
    with (
        mock.patch.object(manager, "compaction", moves, create=True),
        mock.patch.object(manager, "_score_requests"),
        mock.patch.object(manager, "_select_kept_ordinals"),
    ):
        yield moves.prepare_inputs


def torch_tri_score_oracle(
    layer_pools,
    page_ids,
    seq_lens,
    logical_source_lengths,
    q_real,
    q_imag,
    mlr_coef,
    freq_scale_sq,
    omega,
    offsets,
    layer_indices,
):
    """Compute paged mean scores independently with Torch."""
    scores = []
    num_q_heads = int(q_real.shape[1])
    for request, seq_len in enumerate(seq_lens):
        phase = (logical_source_lengths[request] + offsets[:, None]) * omega[None, :]
        mean_cos = torch.cos(phase).mean(dim=0)
        mean_sin = torch.sin(phase).mean(dim=0)
        for layer in layer_indices:
            pool = layer_pools[layer]
            request_page_ids = (
                page_ids[layer][request] if isinstance(page_ids, dict) else page_ids[request]
            )
            keys = (
                pool.index_select(0, request_page_ids)[:, 0]
                .permute(1, 0, 2, 3)
                .reshape(pool.shape[2], -1, pool.shape[4])[:, :seq_len]
                .float()
            )
            num_kv_heads = int(keys.shape[0])
            group_size = num_q_heads // num_kv_heads
            head_scores = []
            for head in range(num_q_heads):
                key = keys[head // group_size]
                num_freqs = int(key.shape[-1]) // 2
                key_real = key[:, :num_freqs]
                key_imag = key[:, num_freqs:]
                product_real = q_real[layer, head] * key_real + q_imag[layer, head] * key_imag
                product_imag = q_imag[layer, head] * key_real - q_real[layer, head] * key_imag
                position = (
                    freq_scale_sq * (product_real * mean_cos - product_imag * mean_sin)
                ).sum(dim=-1)
                mlr = (
                    torch.sqrt(key_real.square() + key_imag.square())
                    * mlr_coef[layer, head]
                    * freq_scale_sq
                ).sum(dim=-1)
                head_scores.append(position + mlr)
            scores.append(torch.stack(head_scores))
    return scores


def make_cute_buffers(
    *,
    eviction_mode,
    layer_pools,
    max_requests,
    seq_len,
    num_q_heads,
    q_real,
    q_imag,
    mlr_coef,
    freq_scale_sq,
    omega,
    offsets,
    decode_width=None,
    keep_count=1,
    protected_tail_capacity=0,
    layer_pool_ids=None,
    normalize_scores=True,
    target=None,
):
    """Build a bare manager with a real score pipeline over test pools."""
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
        DenseKVCompaction,
        build_dense_kv_layout,
    )
    from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
        TriAttentionCompressionManager,
    )

    num_layers = len(layer_pools)
    assert int(q_real.shape[1]) == num_q_heads
    if decode_width is None:
        decode_width = seq_len
    if layer_pool_ids is None:
        layer_pool_ids = [0] * num_layers
    if target is None:
        target = make_fake_v2()
        target.max_batch_size = max_requests
        target.max_seq_len = seq_len
        target.num_pools = max(layer_pool_ids) + 1
        target.index_scales = torch.full((target.num_pools,), 2, dtype=torch.int32, pin_memory=True)
        target.kv_offset = torch.ones(target.num_pools, dtype=torch.int32, pin_memory=True)
        target._generation_kv_capacity_headroom = protected_tail_capacity
        target.tokens_per_block = target._ledger_tokens_per_block = int(layer_pools[0].shape[3])
        target.max_blocks_per_seq = target._get_max_blocks_per_seq(seq_len)
        target._stream = torch.cuda.current_stream(layer_pools[0].device)
        target.pp_layers = list(range(num_layers))
        target.layer_offsets = {i: i for i in target.pp_layers}
        target.layer_to_pool_mapping_dict = dict(enumerate(layer_pool_ids))
        target.get_buffers = lambda layer, kv_layout: layer_pools[layer]
    manager = TriAttentionCompressionManager.__new__(TriAttentionCompressionManager)
    manager._attention_windows = {}
    manager.kv_cache_manager = target
    manager.draft_kv_cache_manager = None
    manager.eviction_mode = eviction_mode
    manager.normalize_scores = normalize_scores
    manager._selection_width_capacity = decode_width
    manager._phase_omega = omega
    manager.beta = 1
    manager.budget = keep_count
    manager._freq_scale_sq = freq_scale_sq
    manager._score_q_real = q_real
    manager._score_q_imag = q_imag
    manager._score_mlr_coef = mlr_coef
    layout = build_dense_kv_layout(target)
    manager._num_layers = num_layers
    manager._num_q_heads = num_q_heads
    manager._num_kv_heads = int(layer_pools[0].shape[2])
    device = layer_pools[0].device
    manager._mean_cos = torch.empty(
        max_requests, q_real.shape[2], dtype=torch.float32, device=device
    )
    manager._mean_sin = torch.empty_like(manager._mean_cos)
    from tensorrt_llm._torch.kv_cache_compression.triattention.triattention_cute_score_fused import (
        reserve_score_buffers,
    )

    buffers = manager.buffers = KVCCBuffers()
    manager._reserve_selection(buffers, tp_size=1, request_capacity=max_requests)
    caches = [(target, layout)]
    DenseKVCompaction.reserve(
        buffers, caches, keep_count, manager._selection_rows_per_request, max_requests
    )
    reserve_score_buffers(
        buffers,
        layout,
        max_requests,
        num_q_heads,
        q_real.shape[2],
        seq_len,
        eviction_mode == "union",
    )
    buffers.allocate(device)
    manager._bind_selection(buffers)
    manager._score_freq_scale_sq = freq_scale_sq
    manager.compaction = DenseKVCompaction(buffers, caches, manager._kept_ordinal_rows)
    manager._build_score_runtime(score_token_capacity=seq_len, score_layout=layout, buffers=buffers)
    return manager


def write_block_offsets(manager, encoded):
    """Load test page offsets into the target snapshot."""
    manager.compaction.block_offsets.zero_()
    manager.compaction.block_offsets[:, : encoded.shape[1], :, : encoded.shape[-1]].copy_(encoded)


def rect_to_score_scratch(scores, num_kv_heads, padded_head_columns=8):
    """Scatter rectangular scores into the fused scorer's scratch layout."""
    request_count, num_layers, num_q_heads, width = scores.shape
    group = num_q_heads // num_kv_heads
    scratch = torch.zeros(
        num_kv_heads * padded_head_columns * request_count * num_layers * width,
        dtype=torch.float32,
        device=scores.device,
    )
    view = scratch.view(num_kv_heads, padded_head_columns, request_count, num_layers, width)
    view[:, :group] = scores.view(request_count, num_layers, num_kv_heads, group, width).permute(
        2, 3, 0, 1, 4
    )
    prompt_lengths = torch.zeros(request_count, dtype=torch.int32, device=scores.device)
    return scratch, prompt_lengths


def stage_score_metadata(manager, request_count, source_lengths, decode_lengths, prompt_lengths):
    """Stage per-round score metadata exactly as production does."""
    torch.sub(
        source_lengths[:request_count],
        prompt_lengths[:request_count],
        out=decode_lengths[:request_count],
    )
    manager.compaction.source_lengths[:request_count].copy_(source_lengths[:request_count])
    manager.compaction.prefix_lengths[:request_count].copy_(prompt_lengths[:request_count])


def launch_split_scores(
    manager, request_count, source_lengths, decode_lengths, prompt_lengths, mean_cos, mean_sin
):
    """Run the score pipeline and gather its per-head decode-window rectangle."""
    stage_score_metadata(manager, request_count, source_lengths, decode_lengths, prompt_lengths)
    manager._mean_cos[:request_count].copy_(mean_cos[:request_count])
    manager._mean_sin[:request_count].copy_(mean_sin[:request_count])
    manager._launch_score(request_count)
    score_scratch = manager._score_scratch
    score_token_capacity = manager._score_token_capacity
    num_segments = request_count * manager._num_layers
    group_size = manager._num_q_heads // manager._num_kv_heads
    source = (
        score_scratch[: manager._num_kv_heads * 8 * num_segments * score_token_capacity]
        .view(
            manager._num_kv_heads,
            8,
            request_count,
            manager._num_layers,
            score_token_capacity,
        )[:, :group_size]
        .permute(2, 3, 0, 1, 4)
    )
    columns = (prompt_lengths[:request_count] % 128).to(torch.int64).view(
        -1, 1, 1, 1, 1
    ) + torch.arange(
        manager._selection_width_capacity,
        dtype=torch.int64,
        device=score_scratch.device,
    ).view(1, 1, 1, 1, -1)
    columns = columns.clamp_(max=score_token_capacity - 1).expand(
        request_count,
        manager._num_layers,
        manager._num_kv_heads,
        group_size,
        manager._selection_width_capacity,
    )
    output = torch.full(
        (
            request_count,
            manager._num_layers,
            manager._num_q_heads,
            manager._selection_width_capacity,
        ),
        float("nan"),
        dtype=torch.float32,
        device=score_scratch.device,
    )
    torch.gather(
        source,
        4,
        columns,
        out=output.view(
            request_count,
            manager._num_layers,
            manager._num_kv_heads,
            group_size,
            manager._selection_width_capacity,
        ),
    )
    return output
