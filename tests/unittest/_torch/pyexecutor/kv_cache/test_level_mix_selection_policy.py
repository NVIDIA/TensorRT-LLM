# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, mode ``policy`` with the least-recently-selected policy and ``hot_fraction`` > 0: the selection of
sparse attention decides which blocks stay in gpu.hi.

With ``hot_fraction`` 0 the policy moves every block outside the protected head and tail, whatever was selected
(real-model run cfg-glm-lrs3): that shows the plumbing. Here a running request holds more of gpu.hi than
``hot_fraction``, so the policy moves blocks only until the level is back at that share, coldest first, and what
stays must be the blocks attention selects most.

Real managers, the real level API, the real two-level read path: every generation step runs the read path's row
gather on a real attention metadata with a scripted top-k (each block has a fixed number of selected positions
per step: 0, 1, 2 or 8), the read state counts the selection on the device, the manager's generation update
drives the policy, the policy reads the counters and moves blocks. As on the real models, almost every block
holds a selected position in every step, so "when was it last selected" is the same for all of them and the
number of selected positions is what tells hot from cold.

- GLM-5.2's manager (``DSACacheManagerV2``, ``LevelMixBatch.gather_rows``), eagerly and with the gather of
  every layer captured in a CUDA graph that is replayed for every step;
- DeepSeek-V4's manager (``DeepseekV4CacheManager``, ``Dsv4LevelMixBatch.gather_rows``: the compressed rows the
  indexer selects for the ratio-4 layer; the ratio-128 layer attends to every row and is not counted).

Every row the gather hands to attention is compared with what was written (level 0) or with its dequantized
record (the read-in-place level).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    LATENT,
    LAYERS,
    _dsa_manager,
    _finish_context_step,
    _generation_batch,
    _Pages,
    _prefill_chunk,
    _request,
    _start_generation,
)
from test_level_mix_config import _kv, needs_gpu
from test_level_mix_separate_draft import _target_expected

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.kv_cache_compression.level_policy import LeastRecentlySelectedPolicy
from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import DsaSelectionSource
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import MAX_INDEX, span_view
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

FIRST_N = LAST_N = 64
TOPK = 256
ROUND_BLOCKS = 4
HOT_FROM = 36  # GLM-5.2's manager: 40 prompt blocks; DeepSeek-V4's has 24 and no block becomes movable later


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    names = ("LEVEL_MIX_ENV", "LOW_FRACTION_ENV", "TRACE_ENV", "SHORT_SEQ_MHA_ENV", "CHECK_ENV")
    for name in (getattr(wiring, name) for name in names):
        monkeypatch.delenv(name, raising=False)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _policy(hot_fraction, first_n, last_n, **overrides):
    values = {
        "name": "least_recently_selected",
        "hot_fraction": hot_fraction,
        "period": 2,
        "sample_period": 1,
        "max_blocks_per_round": ROUND_BLOCKS,
        "protect_first_n": first_n,
        "protect_last_n": last_n,
    }
    values.update(overrides)
    return values


def _selected_per_step(block, first_never):
    """How many positions of a block the scripted top-k selects in every step: by the block's ordinal 8 (hot),
    2 (warm), 1 (cold); the cold blocks from ``first_never`` on are never selected. The last blocks of the
    prompt, which may only become movable while the request generates, are hot."""
    kind = block % 3
    if kind == 0 or block >= HOT_FROM:
        return 8
    if kind == 1:
        return 2
    return 0 if block >= first_never else 1


def _scripted_topk(num_blocks, first_never, positions_per_block, step, width):
    """One query row's selection: for every block its number of positions, at offsets that change with the
    step (the same blocks, other rows of them)."""
    selection = []
    for block in range(num_blocks):
        count = _selected_per_step(block, first_never)
        selection.extend(
            block * positions_per_block + (3 * step + 5 * index) % positions_per_block for index in range(count)
        )
    assert len(set(selection)) == len(selection) <= width
    row = np.full((1, width), -1, dtype=np.int32)
    row[0, : len(selection)] = np.random.default_rng(step).permutation(selection)
    return row


def _movable_blocks(policy, api, request, first_n, last_n, tokens_per_block):
    """The blocks a policy may move: committed full blocks outside the protected head and tail."""
    keep = max(last_n, api.rewind_tail_tokens)
    end = max(0, policy._committed_tokens(request) - keep) // tokens_per_block
    return list(range(-(-first_n // tokens_per_block), end))


def _check_kept_and_moved(levels, movable, first_never):
    """The blocks left in gpu.hi are the most selected ones: the moved blocks are exactly the coldest of the
    movable range (never selected first, then by selected positions per step, then the earliest)."""
    kept = [block for block in movable if levels[block] == "gpu.hi"]
    moved = [block for block in movable if levels[block] == "gpu.lo"]
    assert kept and moved and len(kept) + len(moved) == len(movable), (kept, moved)
    coldest_first = sorted(movable, key=lambda block: (_selected_per_step(block, first_never), block))
    assert sorted(moved) == sorted(coldest_first[: len(moved)]), (moved, coldest_first)
    assert min(_selected_per_step(block, first_never) for block in kept) >= max(
        _selected_per_step(block, first_never) for block in moved
    )
    return kept, moved


@needs_gpu
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "cuda-graph"])
def test_blocks_kept_in_gpu_hi_are_the_most_selected(graph):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    hot_fraction = 0.4
    manager = _dsa_manager(
        kv_cache_config=_kv(
            {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": _policy(hot_fraction, FIRST_N, LAST_N)},
            max_tokens=4096,
            host_bytes=0,
        ),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        policy, api = mover.policy, mover.policy.kv
        assert isinstance(policy, LeastRecentlySelectedPolicy)
        assert isinstance(mover._selection_source, DsaSelectionSource) and policy._source is mover._selection_source
        pages = _Pages(manager, 20261230)
        prompt_blocks = 40
        request = _request(1, list(range(1000, 1000 + prompt_blocks * BLOCK)), max_new_tokens=128)
        _prefill_chunk(manager, request, prompt_blocks * BLOCK)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request])
        assert api.block_levels(request)[:prompt_blocks] == ["gpu.hi"] * prompt_blocks  # nothing moves at prefill
        start = api.level_stats()["gpu.hi"].used_fraction
        assert start > hot_fraction + 0.1, f"the request holds only {start:.2f} of gpu.hi"
        first_never = 20
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        pages.write_new_blocks(1)
        cache = manager.kv_cache_map[1]
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        metadata = DSAtrtllmAttentionMetadata(
            max_num_requests=2,
            max_num_tokens=2,
            kv_cache_manager=manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([1], dtype=torch.int),
            num_contexts=0,
            request_ids=[1],
            prompt_lens=[prompt_blocks * BLOCK],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[prompt_blocks * BLOCK]),
        )
        state = metadata.level_mix
        assert state is not None and state._selection_counts is not None
        selection = torch.full((1, TOPK), -1, dtype=torch.int32, device="cuda")
        attentions = [
            SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)
            for layer in range(LAYERS)
        ]
        forward_args = [
            SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)) for _ in range(LAYERS)
        ]
        read_indices = [torch.empty((1, TOPK), dtype=torch.int32, device="cuda") for _ in range(LAYERS)]
        read_rows = [torch.empty((1, TOPK, LATENT), dtype=torch.uint8, device="cuda") for _ in range(LAYERS)]

        def gather_all_layers():
            for layer in range(LAYERS):
                indices = state.gather_rows(attentions[layer], metadata, selection, forward_args[layer], True)
                read_indices[layer].copy_(indices)
                # What attention would read for this layer, taken before the next layer reuses the scratch:
                # the rows the indices name from the base pointer (a view; only those rows are touched).
                base = forward_args[layer].sparse_runtime_params.aux_kv_cache_pool_ptr
                rows = span_view(base, MAX_INDEX * LATENT).view(-1, LATENT)
                read_rows[layer].copy_(rows[indices.long().clamp(min=0)])

        cuda_graph = None
        moved_at, level1_rows_read, replays = [], 0, 0
        for step in range(48):
            past = request.max_beam_num_tokens - 1
            metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[past])
            metadata.prepare()
            topk = _scripted_topk(prompt_blocks, first_never, BLOCK, step, TOPK)
            selection.copy_(torch.from_numpy(topk).cuda())
            if not graph or step == 0:
                gather_all_layers()  # eagerly (the first step of the graph run: as the engine's warm-up)
            else:
                if cuda_graph is None:
                    # Captured once (a capture records the kernels and runs none), replayed for every step.
                    cuda_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cuda_graph):
                        gather_all_layers()
                cuda_graph.replay()
                replays += 1
            torch.cuda.synchronize()
            # Every row attention is handed: from the level its block is in, byte for byte.
            blocks = int(cache.num_blocks)
            table0, table1 = pages.check([1], blocks)
            selected = torch.from_numpy(topk >= 0).cuda()
            for layer in range(LAYERS):
                assert bool((read_indices[layer][selected] >= 0).all()), (step, layer)
                assert bool((read_indices[layer][~selected] < 0).all()), (step, layer)
                expected = _target_expected(pages, table1, layer, blocks)[selection.long().clamp(min=0)]
                assert torch.equal(read_rows[layer][selected], expected[selected]), (step, layer)
            in_level1 = torch.from_numpy(table1[0] >= 0).cuda()
            level1_rows_read += LAYERS * int(in_level1[selection.long().clamp(min=0) // BLOCK][selected].sum())
            # The step's result, then the manager's generation update: commit, the policy's sample and round.
            assert manager.try_allocate_generation(request)  # the next step, before this one's update
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            used_before = api.level_stats()["gpu.hi"].used_fraction
            moved_before = mover.pages_moved
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
            torch.cuda.synchronize()
            if mover.pages_moved > moved_before:
                # Blocks move only in a round (every second step) that found gpu.hi above hot_fraction.
                assert used_before > hot_fraction and (step + 1) % 2 == 0, (step, used_before)
                assert mover.pages_moved - moved_before <= ROUND_BLOCKS
                moved_at.append(step)

        levels = api.block_levels(request)
        movable = _movable_blocks(policy, api, request, FIRST_N, LAST_N, BLOCK)
        kept, moved = _check_kept_and_moved(levels, movable, first_never)
        # The level is back at hot_fraction, and not further than one round's blocks below it.
        stats = api.level_stats()["gpu.hi"]
        per_block = (start - stats.used_fraction) / max(1, len(moved) - (int(cache.num_blocks) - prompt_blocks))
        assert stats.used_fraction <= hot_fraction < stats.used_fraction + (ROUND_BLOCKS + 1) * per_block
        # The protected head and tail never moved.
        assert all(levels[block] == "gpu.hi" for block in range(FIRST_N // BLOCK))
        assert all(level == "gpu.hi" for level in levels[movable[-1] + 1 : int(cache.num_blocks)])
        summary = mover.state()
        assert summary["policy"] == "least_recently_selected" and summary["pages_moved"] == len(moved)
        assert summary["policy_blocks_moved"] == len(moved) and summary["policy_blocks_kept_hot"] == len(kept)
        assert summary["policy_kept_hot_mean_heat"] > summary["policy_moved_mean_heat"]
        assert summary["policy_sampled_steps"] == 48 and summary["policy_rounds"] == 24
        assert summary["policy_selected_blocks_seen"] > 0 and summary["level0_restored_pages"] == 0
        assert level1_rows_read > 0 and (replays == 47 if graph else replays == 0)
        how = f"CUDA graph replayed {replays} times" if graph else "eager"
        print(
            f"least recently selected, hot_fraction {hot_fraction} ({how}): "
            f"gpu.hi {start:.2f} -> {stats.used_fraction:.2f} of the level; of {len(movable)} movable blocks "
            f"{len(moved)} moved {sorted(moved)} and {len(kept)} kept hot {kept}; selected positions per step of "
            f"the kept blocks {sorted({_selected_per_step(block, first_never) for block in kept})}, of the moved "
            f"{sorted({_selected_per_step(block, first_never) for block in moved})}; rounds that moved: steps "
            f"{moved_at}; {level1_rows_read} selected rows read from gpu.lo; "
            f"{ {key: value for key, value in summary.items() if key.startswith('policy')} }"
        )
        del metadata, state
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
def test_deepseek_v4_blocks_kept_in_gpu_hi_are_the_most_selected():
    from test_level_mix_modes import RATIOS, ROW, TOKENS, _dsv4_request

    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A
    from tensorrt_llm._torch.kv_cache_compression import level_mix_dsv4_record_codec as dsv4_codec
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    # The smallest GPU level this manager builds holds several requests of max_seq_len: one request is under
    # a fifth of gpu.hi, so the share to keep is set below that.
    hot_fraction = 0.1
    max_seq_len = 4096
    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=TOKENS,
        compress_ratios=RATIOS,
        index_topk=512,
        skip_indexer_for_short_seqs=False,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    manager = DeepseekV4CacheManager(
        kv_cache_config=_kv(
            {
                "mode": "policy",
                "gpu_lo_fraction": 0.5,
                "policy": _policy(hot_fraction, TOKENS, TOKENS, period=1, max_blocks_per_round=2),
            },
            max_tokens=8192,
            host_bytes=0,
            event_buffer_max_size=0,
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=max_seq_len,
        max_batch_size=2,
        max_input_len=max_seq_len,
        mapping=mapping,
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=max_seq_len + 2,
        sparse_attn_config=sparse_config,
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        enable_stats=True,
    )
    try:
        mover = manager._level_mix_mover
        policy, api = mover.policy, mover.policy.kv
        # The policy is no longer refused on DeepSeek-V4: its reader has a selection source too.
        assert isinstance(policy, LeastRecentlySelectedPolicy) and isinstance(mover.reader, lm.Dsv4LevelMixRead)
        assert isinstance(mover._selection_source, DsaSelectionSource) and policy._source is mover._selection_source
        prompt_blocks = 24
        prompt_len = prompt_blocks * TOKENS
        request = _dsv4_request(1, [1000 + token for token in range(prompt_len)])
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        torch.cuda.synchronize()
        # Known FP8 rows in every compressed row of the prompt (ratio-4 layer 1 and ratio-128 layer 2).
        generator = torch.Generator().manual_seed(20261231)
        written = {}
        for layer in (1, 2):
            ratio = RATIOS[layer]
            rows = TOKENS // ratio
            buffer = manager.get_buffers(layer, A.COMPRESS).view(torch.uint8)
            slots = manager.get_cache_indices(1, layer, A.COMPRESS)
            magnitude = torch.randint(0, 0x7F, (prompt_len // ratio, ROW), generator=generator, dtype=torch.uint8)
            sign = torch.randint(0, 2, magnitude.shape, generator=generator, dtype=torch.uint8) << 7
            data = (magnitude | sign).cuda()
            for block in range(prompt_blocks):
                buffer[slots[block]].view(rows, ROW).copy_(data[block * rows : (block + 1) * rows])
            written[layer] = data
        torch.cuda.synchronize()
        scheduled = ScheduledRequests()
        scheduled.append_context_request(request)
        request.context_current_position = prompt_len
        request.add_new_token(prompt_len, 0)
        manager.update_context_resources(scheduled)
        torch.cuda.synchronize()
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.py_num_accepted_draft_tokens = 0
        request.py_rewind_len = 0
        assert api.block_levels(request)[:prompt_blocks] == ["gpu.hi"] * prompt_blocks
        start = api.level_stats()["gpu.hi"].used_fraction
        assert start > hot_fraction + 0.05, f"the request holds only {start:.2f} of gpu.hi"

        reader = mover.reader
        tables = codec._Tables(torch.device("cuda"))
        layer_id = {layer: int(manager._layer_attn_to_layer_id[layer, A.COMPRESS]) for layer in (1, 2)}
        first_never = 12
        rows_per_block = TOKENS // 4
        moved_at, level1_rows_read = [], 0
        metadata = None
        for step in range(30):
            assert manager.try_allocate_generation(request)
            cached = request.max_beam_num_tokens - 1
            del metadata
            metadata = DeepseekV4TrtllmAttentionMetadata(
                seq_lens=torch.tensor([1], dtype=torch.int),
                request_ids=[1],
                max_num_requests=2,
                num_contexts=0,
                prompt_lens=[prompt_len],
                max_num_tokens=12,
                kv_cache_manager=manager,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
                mapping=mapping,
                sparse_attention_config=sparse_config,
            )
            metadata.max_draft_tokens = 5
            metadata.runtime_tokens_per_gen_step = 1
            metadata._create_kv_lens_2d_buffer()
            metadata.create_expanded_buffers()
            metadata.prepare()
            state = metadata.level_mix
            assert isinstance(state, lm.Dsv4LevelMixBatch) and state._selection_counts is not None
            level0 = list(manager.kv_cache_map[1].get_base_page_indices(reader.layout.layer_group_id))
            requests = torch.zeros(1, dtype=torch.int32, device="cuda")
            for layer in (1, 2):
                ratio = RATIOS[layer]
                rows = TOKENS // ratio
                if ratio == 4:
                    local = _scripted_topk(prompt_blocks, first_never, rows, step, 512)
                else:
                    local = np.arange(prompt_len // ratio, dtype=np.int32)[None, :]  # every compressed row
                width = local.shape[1]
                local_indices = torch.from_numpy(local).cuda()
                global_indices = torch.zeros((1, TOKENS + width), dtype=torch.int32, device="cuda")
                forward_args = SimpleNamespace(
                    attention_input_type=AttentionInputType.generation_only,
                    sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None),
                )
                before = state._selection_counts.clone()
                attention = SimpleNamespace(layer_idx=layer, compress_ratio=ratio)
                state.gather_rows(attention, metadata, local_indices, requests, global_indices, forward_args)
                torch.cuda.synchronize()
                if ratio != 4:
                    # A layer that attends to every row says nothing about which blocks are hot.
                    assert torch.equal(state._selection_counts, before)
                # Every row attention is handed: the bytes written (level 0) or the dequantized record.
                scratch = metadata.nvfp4_compress_fp8_scratch
                assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
                compact = global_indices[:, -width:]
                selected = local_indices >= 0
                assert bool((compact[selected] >= 0).all()) and bool((compact[~selected] < 0).all())
                read = scratch.view(torch.uint8).view(-1, ROW)[compact.long().clamp(min=0)]
                original = written[layer][local_indices.long().clamp(min=0)]
                round_trip = dsv4_codec.decode_dsv4_records(
                    dsv4_codec.encode_dsv4_records(written[layer], tables), tables
                )[local_indices.long().clamp(min=0)]
                in_level1 = torch.tensor([slot < 0 for slot in level0[:prompt_blocks]], device="cuda")
                row_in_level1 = in_level1[local_indices.long().clamp(min=0) // rows]
                expected = torch.where(row_in_level1.unsqueeze(-1), round_trip, original)
                assert torch.equal(read[selected], expected[selected]), (step, layer)
                level1_rows_read += int((row_in_level1 & selected).sum())
            request.add_new_token(9, 0)
            used_before = api.level_stats()["gpu.hi"].used_fraction
            moved_before = mover.pages_moved
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
            torch.cuda.synchronize()
            if mover.pages_moved > moved_before:
                assert used_before > hot_fraction and mover.pages_moved - moved_before <= 2, (step, used_before)
                moved_at.append(step)

        levels = api.block_levels(request)
        movable = _movable_blocks(policy, api, request, TOKENS, TOKENS, TOKENS)
        kept, moved = _check_kept_and_moved(levels, movable, first_never)
        stats = api.level_stats()["gpu.hi"]
        assert stats.used_fraction <= hot_fraction
        assert levels[0] == "gpu.hi" and all(level == "gpu.hi" for level in levels[movable[-1] + 1 : prompt_blocks])
        summary = mover.state()
        assert summary["pages_moved"] == len(moved) == summary["policy_blocks_moved"]
        assert summary["policy_blocks_kept_hot"] == len(kept)
        assert summary["policy_kept_hot_mean_heat"] > summary["policy_moved_mean_heat"]
        assert level1_rows_read > 0 and summary["level0_restored_pages"] == 0
        print(
            f"DeepSeek-V4, least recently selected, hot_fraction {hot_fraction}: gpu.hi {start:.2f} -> "
            f"{stats.used_fraction:.2f} of the level; of {len(movable)} movable blocks {len(moved)} moved "
            f"{sorted(moved)} and {len(kept)} kept hot {kept}; selected rows per step of the kept blocks "
            f"{sorted({_selected_per_step(block, first_never) for block in kept})}, of the moved "
            f"{sorted({_selected_per_step(block, first_never) for block in moved})}; steps that moved: {moved_at}; "
            f"{level1_rows_read} selected rows read from gpu.lo; "
            f"{ {key: value for key, value in summary.items() if key.startswith('policy')} }"
        )
        del metadata, state
        manager.free_resources(request)
    finally:
        manager.shutdown()
