# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels on the GLM-5.2 sm_103 tep4 target: the target's kernels read the low-precision GPU level where it is.

The target runs on the engine's DSA attention metadata and on its own subclass of the DSA family's KV cache manager
(``cache_manager.Glm52Sm103Tep4CacheManager``), and takes, after top-k, the rows the DSA family's gather reader
prepares (``models/glm_moe_dsa/cache_levels.py``). On the REAL manager class, built from main's mixed-precision dtype
(``kv_cache_config.dtype='mixed_nvfp4_fp8'`` with ``mixed_precision_first_n`` / ``mixed_precision_last_n`` and a
``cache_levels`` share) as the executor's builder builds it, and a REAL attention metadata: every row the target's
sparse MLA kernels receive (generation rows, and context rows over a reused prefix) is the bytes written for a block in
level 0 and the decode of the stored record for a block in the low level; the indexer keys come from the level each
block is in; a block in no level is refused before anything is read. Nothing here runs an sm_103 kernel, so this
runs on any GPU of the SM100 family."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# The cache-levels test helpers of the KV cache directory (real managers, known bytes in pages).
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pyexecutor" / "kv_cache"))

import cache_levels_helpers as helpers

import tensorrt_llm  # noqa: E402, F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa import (  # noqa: E402
    cache_levels as glm_cache_levels,
)
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4 import (  # noqa: E402
    cache_manager as target_cache_manager,
)
from tensorrt_llm._torch.pyexecutor import _util as util_mod  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import (
    switch as cache_levels_switch,  # noqa: E402
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import (  # noqa: E402
    entries as old_configs,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import (
    base as cache_levels_read,  # noqa: E402
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts  # noqa: E402
from tensorrt_llm._utils import is_sm_100f  # noqa: E402
from tensorrt_llm.bindings import DataType  # noqa: E402
from tensorrt_llm.llmapi.llm_args import (  # noqa: E402
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
    TorchLlmArgs,
)

TargetManager = target_cache_manager.Glm52Sm103Tep4CacheManager
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="a CUDA GPU of the SM100 family is required",
)
BLOCK, LATENT, LAYERS = helpers.BLOCK, helpers.LATENT, helpers.LAYERS
INDEX_BYTES = helpers.INDEX_BYTES
KEY_BYTES = 128
TOPK = 256
FIRST_N = LAST_N = 64
VARIABLES = (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV)


@pytest.fixture(autouse=True)
def clean_level_state(monkeypatch):
    """Every test starts without the debug variables of the levels, and without the deployment facts and
    logged messages of an earlier executor."""
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    cache_levels_switch.new_executor()
    yield
    cache_levels_switch.new_executor()


def _facts(kv_cache_config=None, compression=None, modeling_v2_target=True):
    return CacheLevelsFacts(
        kv_cache_config=kv_cache_config or SimpleNamespace(dtype="auto"),
        kv_dtype=DataType.FP8,
        attn_backend="TRTLLM",
        modeling_v2_target=modeling_v2_target,
        compression_config=compression,
    )


# ---- the real manager ---------------------------------------------------------------------------


def _engine():
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(pretrained_config=None, quant_config=None)
        ),
    )


def _build():
    """The target's manager as the executor's builder builds it for main's mixed-precision dtype on
    the level path: the method object the dtype runs as (first N / last N with the window of the old
    fields, marked with the configuration it came from), the mode this class runs with a Modeling V2
    target selected, the family's codec provider on the method object, the manager built with it,
    and the bind of the method to the manager. Returns the manager and the method object."""
    kv_cache_config = KvCacheConfig(
        max_tokens=16384,
        enable_block_reuse=True,
        host_cache_size=0,
        use_kv_cache_manager_v2=True,
        dtype="mixed_nvfp4_fp8",
        mixed_precision_first_n=FIRST_N,
        mixed_precision_last_n=LAST_N,
        cache_levels={"gpu_lo_fraction": 0.5},
    )
    args = TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=kv_cache_config)
    decided = old_configs.route(args)
    assert decided.kind == old_configs.MIXED_DTYPE and decided.level_path, decided.reasons
    method = util_mod.KvCacheCreator._old_configuration_method(decided, _engine(), kv_cache_config)
    cache_levels_switch.new_executor()
    facts = _facts(kv_cache_config, decided.method_config)
    effective = wiring.export_effective_cache_levels(
        kv_cache_config, TargetManager, facts, method=method
    )
    assert (effective.mode, effective.low_format) == ("first_last_n", "fp8rope"), effective
    assert not effective.reasons, effective.reasons
    method.codec_provider = TargetManager.create_cache_levels_codec_provider(
        effective.low_format, _engine(), kv_cache_config
    )
    manager = TargetManager(
        **helpers._options(kv_cache_config=kv_cache_config, cold_page_codec_provider=method)
    )
    method.bind_kv_cache_managers(manager)  # create_py_executor_resources
    return manager, method


def _metadata(manager, request, new_tokens, cached, contexts):
    """A real DSA attention metadata of one step of `request`, prepared (the engine's flags of an
    MLA model with block reuse: a context step may have a cached prefix)."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=KEY_BYTES, index_topk=TOPK)
    metadata = DSAtrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=max(new_tokens, 2),
        kv_cache_manager=manager,
        sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
        runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
        enable_context_mla_with_cached_kv=True,
        seq_lens=torch.tensor([new_tokens], dtype=torch.int),
        num_contexts=contexts,
        request_ids=[int(request.py_request_id)],
        prompt_lens=[request.prompt_len],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
    )
    metadata.prepare()
    return metadata


def _selection(generator, windows):
    """`[rows, TOPK]` int32: row `r` selects distinct positions below `windows[r]`, a valid prefix
    followed by -1 (what the indexer's top-k writes)."""
    topk = torch.full((len(windows), TOPK), -1, dtype=torch.int32)
    for row, window in enumerate(windows):
        count = min(TOPK - 16, window)
        topk[row, :count] = torch.randperm(window, generator=generator)[:count].to(torch.int32)
    return topk.cuda()


def _expected_latent(pages, request_id, table1, layer, blocks):
    """The latent rows of the request's first `blocks` blocks as attention must read them: the bytes
    written for a block in level 0, the decode of its stored record for a block in the low level."""
    rows = []
    for block in range(blocks):
        latent = pages.written[request_id, block][layer][0]
        if table1[0, block] >= 0:
            latent = codec.decode_records(codec.encode_records(latent, pages.tables), pages.tables)
        rows.append(latent)
    return torch.cat(rows)


def _check_rows(pool, rows, positions, expected):
    """What the target's sparse MLA kernels are given for a selection, against the expected bytes.
    Returns the number of selected rows."""
    selected = positions >= 0
    # The kernels' operand contracts (`cute_dsl_sparse_mla_decode`, `cute_dsl_sparse_mla_prefill`).
    assert pool.is_contiguous() and pool.dtype == torch.float8_e4m3fn
    assert pool.data_ptr() % 16 == 0 and pool.numel() % LATENT == 0
    assert rows.dtype == torch.int32 and rows.is_contiguous() and rows.shape == positions.shape
    assert rows.data_ptr() % 16 == 0
    pool_rows = pool.numel() // LATENT
    # The kernels read each row's valid prefix positionally: a row index there, -1 after it.
    assert bool((rows[selected] >= 0).all()) and bool((rows[selected] < pool_rows).all())
    assert bool((rows[~selected] == -1).all())
    read = pool.view(torch.uint8).reshape(-1, LATENT)[rows.long().clamp(min=0)]
    wanted = expected[positions.long().clamp(min=0)]
    assert torch.equal(read[selected], wanted[selected])
    return int(selected.sum())


def _key_checksums(view, table, kv_len, columns):
    """`[sequences, columns]` fp32: per KV position a checksum of the key bytes and the scale bytes a
    paged scorer would read through `view` (`[pages, tokens, 1, 132]`) and `table` (`[sequences,
    blocks]`); positions at or past `kv_len` are 0."""
    out = torch.zeros((table.shape[0], columns), dtype=torch.float32, device=view.device)
    for row in range(table.shape[0]):
        for block in range(-(-kv_len // BLOCK)):
            page = view[int(table[row, block])].reshape(-1).to(torch.float32)
            keys = page[: BLOCK * KEY_BYTES].view(BLOCK, KEY_BYTES).sum(1)
            scales = page[BLOCK * KEY_BYTES :].view(BLOCK, INDEX_BYTES - KEY_BYTES).sum(1)
            out[row, block * BLOCK : (block + 1) * BLOCK] = keys + 1000.0 * scales
    out[:, kv_len:] = 0
    return out


def _expected_checksums(pages, request_id, layer, kv_len, columns):
    out = torch.zeros(columns, dtype=torch.float32, device="cuda")
    for block in range(-(-kv_len // BLOCK)):
        page = pages.written[request_id, block][layer][1].reshape(-1).to(torch.float32)
        keys = page[: BLOCK * KEY_BYTES].view(BLOCK, KEY_BYTES).sum(1)
        scales = page[BLOCK * KEY_BYTES :].view(BLOCK, INDEX_BYTES - KEY_BYTES).sum(1)
        out[block * BLOCK : (block + 1) * BLOCK] = keys + 1000.0 * scales
    out[kv_len:] = 0
    return out


class _World:
    """The target's real manager class built from the mixed-precision dtype and one request whose
    middle blocks the method moved to the low GPU level; the request is at its first generation step."""

    PROMPT_BLOCKS = 12

    def __init__(self, seed=1):
        self.generator = torch.Generator().manual_seed(seed)
        self.manager, self.method = _build()
        self.reader = cache_levels_read.get_cache_levels_reader(self.manager)
        self.pages = helpers._Pages(self.manager, 20261400 + seed)
        self.prompt = list(range(1000, 1000 + self.PROMPT_BLOCKS * BLOCK))
        self.first = helpers._request(1, self.prompt)
        self.prefill(self.first, 1)
        self.finish_context_step(self.first)
        helpers._start_generation(self.first)
        assert self.manager.try_allocate_generation(self.first)
        self.pages.write_new_blocks(1)
        torch.cuda.synchronize()

    def prefill(self, request, request_id, share_from=None):
        """One executor pass of a one-chunk prefill up to its forward: the scheduler's allocation, the
        method's step begin, then the bytes the forward writes into the new level-0 pages."""
        helpers._prefill_chunk(self.manager, request, request.prompt_len)
        self.batch = helpers._context_batch([request])
        self.method.prepare_resources(self.batch)  # resource_manager.prepare_resources
        self.pages.write_new_blocks(request_id, share_from=share_from)

    def finish_context_step(self, request):
        """The end of that pass: the manager commits, then the method's step end moves the blocks."""
        request.move_to_next_context_chunk()
        self.manager.update_context_resources(self.batch)
        self.method.update_resources(self.batch)  # resource_manager.update_resources
        torch.cuda.synchronize()


@pytest.fixture
def world():
    state = _World()
    yield state
    state.manager.shutdown()


@needs_gpu
def test_the_manager_is_built_with_a_low_gpu_level_and_the_gather_reader(world):
    manager, reader = world.manager, world.reader
    assert type(manager) is TargetManager and manager.impl.read_in_place_level == 1
    # The single-copy method of the old dtype: nothing of main's two-pool machinery.
    assert old_configs.old_configuration(world.method) == old_configs.MIXED_DTYPE
    assert manager._cache_levels.label.startswith("kv_cache_config.dtype='mixed_nvfp4_fp8'")
    assert manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
    rules = manager._cache_levels_rules
    assert (rules["manager"], rules["mode"], rules["low_format"]) == (
        "Glm52Sm103Tep4CacheManager", "first_last_n", "fp8rope",
    )  # fmt: skip
    assert rules["levels"] == ["gpu.hi", "gpu.lo"] and rules["reasons"] == []
    assert (
        type(reader) is cache_levels_read.CacheLevelsRead and reader is manager.cache_levels_reader
    )
    assert reader.kind == "gather" == TargetManager.cache_levels_modeling_v2_reader
    # The target's kernels take one pool tensor: the rows the default connection gathers.
    assert reader.connections == frozenset({"convert"})
    assert (reader.requested_read_mode, reader.read_mode) == ("convert", "convert")
    # The method moved the blocks outside the first N / last N of the prompt.
    _, table1 = world.pages.check([1], world.PROMPT_BLOCKS)
    in_low = [block for block in range(world.PROMPT_BLOCKS) if table1[0, block] >= 0]
    assert in_low == list(range(FIRST_N // BLOCK, world.PROMPT_BLOCKS - LAST_N // BLOCK))
    state = manager._cache_levels_mover.state()
    assert state["pages_moved"] == len(in_low) and state["read_kind"] == "gather"


@needs_gpu
def test_generation_rows_are_read_from_the_level_of_their_block(world):
    """One generation step: for every layer the rows the decode kernel is given, byte for byte."""
    manager, pages = world.manager, world.pages
    cached = world.first.max_beam_num_tokens - 1
    metadata = _metadata(manager, world.first, 1, cached, 0)
    state = glm_cache_levels.cache_levels_state(metadata)
    assert state is not None and state.reader is world.reader and state.mode == "convert"
    blocks = int(manager.kv_cache_map[1].num_blocks)
    _, table1 = pages.check([1], blocks)
    total = [0, 0]
    for layer in range(LAYERS):
        positions = _selection(world.generator, [cached])
        pool, rows = glm_cache_levels.selected_rows(state, metadata, layer, positions, True)
        torch.cuda.synchronize()
        assert pool is metadata.nvfp4_mla_fp8_scratch
        expected = _expected_latent(pages, 1, table1, layer, blocks)
        count = _check_rows(pool, rows, positions, expected)
        in_low = torch.from_numpy(table1[0] >= 0).cuda()[positions.long().clamp(min=0) // BLOCK]
        in_low = in_low & (positions >= 0)
        total[1] += int(in_low.sum())
        total[0] += count - int(in_low.sum())
    assert min(total) > 0
    counts = world.reader.read_counts()
    assert (counts["level0_rows"], counts["level1_rows"]) == tuple(total)
    assert world.reader.read_taken() == "convert"
    mover = manager._cache_levels_mover.state()
    assert (mover["read_kind"], mover["read_requested"], mover["read_taken"]) == (
        "gather", "convert", "convert",
    )  # fmt: skip
    # Nothing was pulled back to level 0 in order to be read.
    _, after = pages.check([1], blocks)
    assert np.array_equal(after, table1)


@needs_gpu
def test_generation_keys_are_scored_from_the_level_of_their_block(world):
    """The indexer of a generation step: the scorer is called once per level, with that level's key
    view and page table, and every position's score comes from the level its block is in."""
    manager, pages = world.manager, world.pages
    cached = world.first.max_beam_num_tokens - 1
    kv_len = cached + 1
    metadata = _metadata(manager, world.first, 1, cached, 0)
    state = glm_cache_levels.cache_levels_state(metadata)
    blocks = int(manager.kv_cache_map[1].num_blocks)
    _, table1 = pages.check([1], blocks)
    columns = blocks * BLOCK
    low_pool = world.reader.pool_bytes()
    low_span = (low_pool.data_ptr(), low_pool.data_ptr() + low_pool.numel())
    for layer in range(LAYERS):
        arena = torch.empty((1, columns), dtype=torch.float32, device="cuda")
        calls = []

        def run_logits(view, table, arena=arena, calls=calls):
            calls.append(low_span[0] <= view.data_ptr() < low_span[1])
            assert tuple(view.shape[1:]) == (BLOCK, 1, INDEX_BYTES) and table.shape[0] == 1
            # The scorer's result is a view of a shared buffer: the next call overwrites it.
            arena.copy_(_key_checksums(view, table, kv_len, columns))
            return arena

        key_pool = manager.get_indexer_k_cache_buffers(layer)
        page_table = metadata.indexer_k_cache_block_offsets[0:1]
        logits = glm_cache_levels.decode_logits(
            state, metadata, layer, run_logits, key_pool, page_table
        )
        torch.cuda.synchronize()
        # One pass through the low level's view, then one through level 0's; the result is the buffer.
        assert calls == [True, False] and logits is arena
        # The new token's block is written at level 0 by this step's forward; compare the cached part.
        expected = _expected_checksums(pages, 1, layer, cached, columns)
        assert torch.equal(logits[0, :cached], expected[:cached])
        # A scorer that read the low level's blocks through level 0's table would have scored page 0.
        wrong = _key_checksums(key_pool, page_table, kv_len, columns)
        in_low = torch.from_numpy(table1[0] >= 0).cuda().repeat_interleave(BLOCK)[:cached]
        assert not torch.equal(wrong[0, :cached][in_low], expected[:cached][in_low])


@needs_gpu
def test_a_prefill_over_a_reused_prefix_reads_both_levels(world):
    """A second request continues the first one's prompt: its prefill reuses the committed blocks where
    they are (level 0 and the low level). The context rows' selection and the prefill key gather read
    every token from the level its block is in."""
    manager, pages = world.manager, world.pages
    new_blocks = 4
    second = helpers._request(2, world.prompt + list(range(7000, 7000 + new_blocks * BLOCK)))
    world.prefill(second, 2, share_from=1)
    cached, new_tokens = second.context_current_position, second.context_chunk_size
    assert cached > 0 and cached + new_tokens == second.prompt_len
    blocks = second.prompt_len // BLOCK
    _, table1 = pages.check([2], blocks)
    reused_low = [block for block in range(blocks) if table1[0, block] >= 0]
    assert reused_low and max(reused_low) < cached // BLOCK
    metadata = _metadata(manager, second, new_tokens, cached, 1)
    state = glm_cache_levels.cache_levels_state(metadata)
    assert state is not None and state.ctx_has_level1
    assert not metadata.skip_indexer_for_ctx_reqs
    low_rows = 0
    for layer in range(LAYERS):
        # Row i is the i-th new token: it attends the cached prefix and the new tokens up to itself.
        positions = _selection(world.generator, [cached + i + 1 for i in range(new_tokens)])
        pool, rows = glm_cache_levels.selected_rows(state, metadata, layer, positions, False)
        torch.cuda.synchronize()
        assert pool is metadata.nvfp4_mla_context_fp8_scratch
        expected = _expected_latent(pages, 2, table1, layer, blocks)
        _check_rows(pool, rows, positions, expected)
        in_low = torch.from_numpy(table1[0] >= 0).cuda()[positions.long().clamp(min=0) // BLOCK]
        low_rows += int((in_low & (positions >= 0)).sum())

        # The prefill indexer's keys of every KV token of the request, in two chunks.
        key_pool = manager.get_indexer_k_cache_buffers(layer)
        total = cached + new_tokens
        keys, scales = [], []
        for start, count in ((0, 200), (200, total - 200)):
            chunk_keys, chunk_scales = glm_cache_levels.context_keys(
                state, metadata, layer, torch.ops.trtllm.indexer_k_cache_gather_op, key_pool,
                start, count, KEY_BYTES,
            )  # fmt: skip
            assert chunk_keys.dtype == torch.float8_e4m3fn and chunk_scales.shape == (count, 1)
            keys.append(chunk_keys.view(torch.uint8))
            scales.append(chunk_scales.view(torch.uint8).reshape(count, 4))
        keys, scales = torch.cat(keys), torch.cat(scales)
        for block in range(blocks):
            page = pages.written[2, block][layer][1].reshape(-1)
            span = slice(block * BLOCK, (block + 1) * BLOCK)
            assert torch.equal(keys[span].reshape(-1), page[: BLOCK * KEY_BYTES]), (layer, block)
            assert torch.equal(scales[span].reshape(-1), page[BLOCK * KEY_BYTES :]), (layer, block)
    assert low_rows > 0
    assert world.reader.read_counts()["context_level1_rows"] > 0
    manager.free_resources(second)


@needs_gpu
def test_a_block_in_no_level_is_refused_before_anything_is_read(world, monkeypatch):
    manager = world.manager
    cached = world.first.max_beam_num_tokens - 1
    real = world.reader.page_tables

    def with_a_hole(request_ids, num_blocks, layer_group_id=None):
        level0, level1 = real(request_ids, num_blocks, layer_group_id)
        level0[0, 0] = -1  # block 0 is in level 0 (the kept head): now it is in no level
        return level0, level1

    monkeypatch.setattr(world.reader, "page_tables", with_a_hole)
    with pytest.raises(RuntimeError, match="Cache levels read: block 0 of request 1"):
        _metadata(manager, world.first, 1, cached, 0)
    monkeypatch.setattr(world.reader, "page_tables", real)
    assert (
        glm_cache_levels.cache_levels_state(_metadata(manager, world.first, 1, cached, 0))
        is not None
    )
