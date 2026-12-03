# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels with one-model speculative decoding whose draft layers have a separate draft KV cache manager.

Without attention DP one-model MTP gives the draft layers their own KV cache manager, and the draft pass runs
attention on it with the TARGET's attention metadata (``prepare_attn_metadata_for_draft_replay`` rebinds the
metadata's manager and page tables). The target manager has two GPU levels, the draft manager one.

A real target ``DSACacheManagerV2`` (first-N / last-N, ``MTPDecodingConfig``) and a real draft
``DSACacheManagerV2`` are driven the way the executor drives them, with a real ``DSAtrtllmAttentionMetadata``:
prefill, then generation steps that verify three draft tokens and accept 0 to 3 of them (the rest is rewound).
Every step checks, byte for byte against what was written:

- the target's verifying rows read each selected token from the level its block is in;
- the draft forward takes main's read on the draft manager (the two-level state is hidden while the metadata is
  bound to the draft manager) and reads the draft manager's own rows;
- after the draft forward the target's two-level state is what the target's ``prepare`` left.

The metadata counts a verifying row's KV as history + 2 x (1 + draft tokens), one step more than the manager
allocated: across a block boundary that names a block the request does not have. The host check of the read
path must not ask for a page of it (``requests-to-read-path.md`` R3); the test runs with the manager's
allocation as on main (the over-allocation of ``try_allocate_generation`` switched off) and with it on.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from cache_levels_helpers import (
    BLOCK,
    FIRST_N,
    LAST_N,
    LATENT,
    LAYERS,
    _context_batch,
    _dsa_manager,
    _generation_batch,
    _layout,
    _Pages,
    _random_fp8,
    _request,
    _start_generation,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsa as lm_dsa
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import get_cache_levels_reader
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, MTPDecodingConfig

DRAFT_LEN = 3
STEP = 1 + DRAFT_LEN  # tokens of a verifying step: the target token and the draft tokens
TOPK = 256


def _rows_at(base, indices):
    """The 576 bytes of each row index, counted in rows from the address ``base`` (what attention is given)."""
    count = int(indices.max()) + 1
    rows = convert_to_torch_tensor(TensorWrapper(int(base), torch.uint8, [count, LATENT]))
    return rows[indices.long().clamp(min=0)]


@contextlib.contextmanager
def _allocation_as_on_main(manager):
    """``try_allocate_generation`` without its block for cache-levels with draft tokens (the allocation up to the
    extent the metadata counts for a verifying row, marked with run cap-glm-mtpdp-fln1)."""
    capacity, manager._cache_levels_capacity = manager._cache_levels_capacity, None
    try:
        yield
    finally:
        manager._cache_levels_capacity = capacity


class _DraftPages:
    """Known bytes in the pages of the draft manager (one GPU level, one layer)."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.group = int(manager.impl.get_layer_group_id(0))
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # block -> latent bytes of layer 0

    def write_new_blocks(self, request_id):
        cache = self.manager.kv_cache_map[request_id]
        slots = list(cache.get_base_page_indices(self.group))
        for block in range(int(cache.num_blocks)):
            if block not in self.written:
                assert slots[block] >= 0, f"draft block {block} has no page"
                latent = _random_fp8((BLOCK, LATENT), self.generator)
                self.latent[slots[block], 0, 0].view(BLOCK, LATENT).copy_(latent)
                self.written[block] = latent

    def forget_from(self, first_block):
        for block in [block for block in self.written if block >= first_block]:
            del self.written[block]

    def expected(self, num_blocks):
        return torch.cat([self.written[block] for block in range(num_blocks)])


def _target_expected(pages, table1, layer, num_blocks):
    """``[num_blocks * BLOCK, 576]``: what a reader must see of the target's blocks: the bytes written for a
    block in level 0, the dequantized record for a block in the read-in-place level."""
    rows = []
    for block in range(num_blocks):
        latent = pages.written[1, block][layer][0]
        if table1[0, block] >= 0:
            latent = codec.decode_records(codec.encode_records(latent, pages.tables), pages.tables)
        rows.append(latent)
    return torch.cat(rows)


def _selection(generator, num_rows, kv_len):
    """``[num_rows, TOPK]`` int32 on the device: distinct KV positions below ``kv_len`` per row, -1 padded."""
    topk = torch.full((num_rows, TOPK), -1, dtype=torch.int32)
    count = min(TOPK - 16, kv_len)
    for row in range(num_rows):
        topk[row, :count] = torch.randperm(kv_len, generator=generator)[:count].to(torch.int32)
    return topk.cuda()


@needs_gpu
@pytest.mark.parametrize(
    "over_allocate", [False, True], ids=["allocation-as-on-main", "over-allocation"]
)
def test_draft_forward_on_a_separate_draft_manager_reads_as_on_main(monkeypatch, over_allocate):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
        transform_local_topk_and_prepare_pool_view,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.speculative.interface import (
        prepare_attn_metadata_for_draft_replay,
        restore_attn_metadata_after_draft_replay,
    )

    for name in (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV):
        monkeypatch.delenv(name, raising=False)
    first_last_n = _layout(wiring.MODE_FIRST_LAST_N, FIRST_N, LAST_N)
    provider = codec.CacheLevelsRecordCodecProvider()
    setattr(
        provider, wiring.SEPARATE_DRAFT_ATTRIBUTE, True
    )  # what the executor leaves for this deployment
    spec_config = MTPDecodingConfig(max_draft_len=DRAFT_LEN)
    target = _dsa_manager(
        cold_page_codec_provider=provider, spec_config=spec_config, cache_levels=first_last_n
    )
    draft = None
    try:
        draft = _dsa_manager(
            cold_page_codec_provider=provider,
            spec_config=spec_config,
            is_draft=True,
            num_layers=1,
            pretrained_config=SimpleNamespace(num_hidden_layers=1),
            cache_levels=first_last_n,
        )
        mover = target._cache_levels_mover
        # The mode runs as asked: the target has its low GPU level, the draft manager one GPU level.
        assert not target._cache_levels_effective.changed and target.impl.read_in_place_level == 1
        assert draft._cache_levels_mover is None and draft.impl.read_in_place_level is None
        assert (
            get_cache_levels_reader(draft) is None
            and get_cache_levels_reader(target) is mover.reader
        )
        pages = _Pages(target, 20261220)
        draft_pages = _DraftPages(draft, 20261221)
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        generator = torch.Generator().manual_seed(7)

        # ---- prefill, on both managers ----------------------------------------------------------------------
        # Five tokens before a block boundary: the first verifying step is allocated up to the boundary and
        # counted beyond it.
        prompt_len = 12 * BLOCK - 5
        request = _request(1, list(range(4000, 4000 + prompt_len)), max_new_tokens=200)
        for manager in (target, draft):
            assert manager.prepare_context(request)
        request.context_chunk_size = prompt_len
        for manager in (target, draft):
            assert manager.resize_context(request, prompt_len)
        torch.cuda.synchronize()
        pages.write_new_blocks(1)
        draft_pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        for manager in (target, draft):
            manager.update_context_resources(_context_batch([request]))
        torch.cuda.synchronize()
        cache, draft_cache = target.kv_cache_map[1], draft.kv_cache_map[1]
        _start_generation(request)

        accepted_per_step = [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 6
        crossings, level1_rows_read, old_failure_seen = 0, 0, False
        for step_index, accepted in enumerate(accepted_per_step):
            request.py_draft_tokens = [0] * DRAFT_LEN
            past = request.max_beam_num_tokens - 1
            before = int(cache.capacity)
            with contextlib.nullcontext() if over_allocate else _allocation_as_on_main(target):
                assert target.try_allocate_generation(request)
            assert draft.try_allocate_generation(request)
            if not over_allocate:
                assert int(cache.capacity) == before + STEP
            pages.write_new_blocks(1)
            draft_pages.write_new_blocks(1)
            torch.cuda.synchronize()

            # ---- the target's verifying forward ----------------------------------------------------------------
            # One row per token of the step; the engine stages the step's tokens in the cached count AND in
            # the sequence length (engine/runners/decoder/inputs.py::_pack_verifying_prefix).
            metadata = DSAtrtllmAttentionMetadata(
                max_num_requests=2,
                max_num_tokens=2 * STEP,
                kv_cache_manager=target,
                draft_kv_cache_manager=draft,
                sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
                seq_lens=torch.tensor([STEP], dtype=torch.int),
                num_contexts=0,
                request_ids=[1],
                prompt_lens=[prompt_len],
                kv_cache_params=KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=[past + STEP]
                ),
            )
            metadata.update_spec_dec_param(
                batch_size=1,
                is_spec_decoding_enabled=False,
                is_spec_dec_tree=False,
                is_spec_dec_dynamic_tree=False,
                max_draft_len=DRAFT_LEN,
                max_total_draft_tokens=DRAFT_LEN,
            )
            state = metadata.cache_levels
            assert state is not None and lm_dsa.cache_levels_of(metadata) is state
            held = int(cache.num_blocks)
            counted = -(-(past + 2 * STEP) // BLOCK)
            if counted > held:
                crossings += 1
                if not old_failure_seen:
                    # The check as it was (every counted block must have a page) fails on such a step.
                    with monkeypatch.context() as patched:
                        patched.setattr(
                            lm_dsa.CacheLevelsBatch, "_held_blocks", lambda self, request_ids: None
                        )
                        with pytest.raises(
                            RuntimeError, match=f"block {held} of request 1 .*has no page in gpu.hi"
                        ):
                            metadata.prepare()
                    old_failure_seen = True
            metadata.prepare()
            torch.cuda.synchronize()
            table0, table1 = pages.check([1], held)
            assert state.block_table[0, :held].cpu().tolist() == table1[0].tolist()
            assert metadata.block_table[0, :held].cpu().tolist() == table0[0].tolist()
            if counted > held:
                # The block the request does not have: in neither table of the read path (main's entry).
                assert (
                    int(state.block_table[0, held]) == -1
                    and int(metadata.block_table[0, held]) >= 0
                )
            in_level1 = [block for block in range(held) if table1[0, block] >= 0]
            assert in_level1, "no block of the target is in the read-in-place level"
            kv_len = min(past + STEP, held * BLOCK)
            for layer in range(LAYERS):
                topk = _selection(generator, STEP, kv_len)
                forward_args = SimpleNamespace(
                    sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)
                )
                attention = SimpleNamespace(
                    layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer
                )
                indices = state.gather_rows(attention, metadata, topk, forward_args, True)
                torch.cuda.synchronize()
                selected = topk >= 0
                assert bool((indices[selected] >= 0).all()) and bool((indices[~selected] < 0).all())
                read = _rows_at(forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr, indices)
                expected = _target_expected(pages, table1, layer, held)[topk.long().clamp(min=0)]
                assert torch.equal(read[selected], expected[selected]), (step_index, layer)
                block_in_level1 = torch.from_numpy(table1[0] >= 0).cuda()
                level1_rows_read += int(
                    block_in_level1[topk.long().clamp(min=0) // BLOCK][selected].sum()
                )
            target_tables = (state.block_table.clone(), metadata.block_table.clone())

            # ---- the draft forward, on the separate draft manager ---------------------------------------------
            if step_index == 0:
                # What the read path did before: the two-level state followed the metadata to the draft manager.
                with monkeypatch.context() as patched:
                    patched.setattr(
                        dsa_metadata,
                        "cache_levels_of",
                        lambda metadata: getattr(metadata, "cache_levels", None),
                    )
                    try:
                        with pytest.raises(NotImplementedError, match="another KV cache manager"):
                            prepare_attn_metadata_for_draft_replay(metadata, draft)
                    finally:
                        metadata.restore_draft_swaps()
                assert metadata.kv_cache_manager is target
            saved = prepare_attn_metadata_for_draft_replay(metadata, draft)
            assert saved is not None and metadata.kv_cache_manager is draft
            assert (
                lm_dsa.cache_levels_of(metadata) is None
            )  # every hook of the read path takes main's path
            torch.cuda.synchronize()
            draft_held = int(draft_cache.num_blocks)
            draft_slots = list(draft_cache.get_base_page_indices(draft_pages.group))[:draft_held]
            assert metadata.block_table[0, :draft_held].cpu().tolist() == draft_slots
            topk = _selection(generator, STEP, min(past + STEP, draft_held * BLOCK))
            global_indices, pool = transform_local_topk_and_prepare_pool_view(
                topk, metadata, 0, is_generation=True
            )
            torch.cuda.synchronize()
            assert pool.data_ptr() == draft.get_unique_primary_pool().data_ptr()
            selected = topk >= 0
            read = pool.view(torch.uint8).view(-1, LATENT)[global_indices.long().clamp(min=0)]
            expected = draft_pages.expected(draft_held)[topk.long().clamp(min=0)]
            assert torch.equal(read[selected], expected[selected]), step_index
            restore_attn_metadata_after_draft_replay(metadata, saved)
            assert metadata.kv_cache_manager is target and lm_dsa.cache_levels_of(metadata) is state
            # The draft forward left the target's tables alone.
            assert torch.equal(state.block_table, target_tables[0])
            assert torch.equal(metadata.block_table, target_tables[1])
            del metadata, state

            # ---- the step's result: 1 + accepted tokens stay, the rest is rewound ------------------------------
            allocated = int(cache.capacity)
            for _ in range(1 + accepted):
                request.add_new_token(5, 0)
            request.py_num_accepted_draft_tokens = accepted
            request.py_rewind_len = DRAFT_LEN - accepted
            for manager in (target, draft):
                manager.update_resources(_generation_batch([request]))
            torch.cuda.synchronize()
            capacity = int(cache.capacity)
            assert capacity == allocated - (DRAFT_LEN - accepted)
            assert int(cache.num_committed_tokens) == request.max_beam_num_tokens - 1
            blocks = -(-capacity // BLOCK)
            pages.forget_from(1, blocks)
            draft_pages.forget_from(-(-int(draft_cache.capacity) // BLOCK))
            table0, table1 = pages.check([1], blocks)
            committed = int(cache.num_committed_tokens)
            in_level1 = [block for block in range(blocks) if table1[0, block] >= 0]
            assert in_level1 == list(
                range(FIRST_N // BLOCK, max(2, (committed - mover.keep_last) // BLOCK))
            )
            for block in range((committed - mover.keep_last) // BLOCK, blocks):
                assert table0[0, block] >= 0, (block, committed, capacity)

        state = mover.state()
        assert (
            level1_rows_read > 0
            and state["pages_moved"] > 0
            and state["level0_restored_pages"] == 0
        )
        if not over_allocate:
            assert crossings >= 3 and old_failure_seen
        for manager in (target, draft):
            manager.free_resources(request)
    finally:
        if draft is not None:
            draft.shutdown()
        target.shutdown()
