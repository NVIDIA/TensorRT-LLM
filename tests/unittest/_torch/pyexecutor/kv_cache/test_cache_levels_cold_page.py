# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels under main's cold-page compression (``kv_cache_compression_config: quantization_for_cold_page``).

Configured alone it runs on the levels with main's codec: every page that leaves the GPU holds the bytes main's own
path writes. With its first N / last N window the levels are gpu.hi, host.hi, host.lo: under memory pressure a block
of the kept head or tail leaves the GPU as it is (gpu.hi -> host.hi), every other block is quantized (gpu.hi ->
host.lo); each block is in one level. Real ``DSACacheManagerV2`` and ``DeepseekV4CacheManager``, driven as the
executor drives them, including requests that end in their prefill pass, are suspended, share a prefix or are
cancelled. Tests that need a page's own pressure target skip on a native build without it."""

import ctypes
import hashlib
from types import SimpleNamespace

import cache_levels_compat_helpers as C
import numpy as np
import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    BLOCK,
    COLD,
    INDEX_BYTES,
    LATENT,
    LAYERS,
    _args,
    _cold_kv,
    _context_batch,
    _creator,
    _dsa_manager,
    _generation_batch,
    _levels_of,
    _model_engine,
    _prefill_chunk,
    _random_fp8,
    _request,
    _shares_of,
    _start_generation,
    _tree,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import entries as old_configs
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.cold_page import ColdPage
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import as_layout as _as_layout
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import ManagerEvents
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import dsv4_records as dsv4_codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig, KvCacheConfig
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
from tensorrt_llm.runtime import kv_cache_manager_v2 as native_kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

#: Whether the installed native manager lets a page carry its own pressure target.
NATIVE_MARKS = hasattr(kv._KVCache, "set_block_pressure_target") and hasattr(
    kv.TransitionKind, "PAGE_PRESSURE"
)
needs_marks = pytest.mark.skipif(
    not NATIVE_MARKS,
    reason="the installed native KV cache manager has no page pressure target (PAGE_PRESSURE)",
)
FIRST_N = LAST_N = 64  # two blocks of 32 tokens each
GPU_HI, HOST_HI, HOST_LO = 0, 1, 2
LEVEL_GPU, LEVEL_HOST_HI, LEVEL_HOST_LO = GPU_HI, HOST_HI, HOST_LO
COLD_PAGE = {"mode": "cold_page"}
HIGH_PAGE = (
    LAYERS * BLOCK * (LATENT + INDEX_BYTES)
)  # bytes of a block of the DSA manager in gpu.hi and host.hi
RECORD_PAGE = (
    LAYERS * BLOCK * (codec.RECORD_BYTES + INDEX_BYTES)
)  # and as fp8rope records in host.lo
#: Rows = from, columns = to: the matrix of the method with the window (T = memory pressure for a page that
#: carries that level as its own pressure target).
TABLE = [
    [".", "T pack", "P enc"],
    ["R unpack", ".", "-"],
    ["R dec", "-", "."],
]


def _kv(cache_levels=COLD_PAGE, max_tokens=1536, host_bytes=96 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _window_config(first_n=FIRST_N, last_n=LAST_N, **options):
    return ColdPageQuantizationCompressionConfig(
        mixed_precision_first_n=first_n, mixed_precision_last_n=last_n, **options
    )


def _window_method(first_n=FIRST_N, last_n=LAST_N, provider=None):
    """What the executor's builder makes of main's window on the cold-page layout: the method object, carrying
    the model family's codec provider (``KvCacheCreator._create_kv_cache_compression_manager``)."""
    method = ColdPage(_window_config(first_n, last_n))
    method.codec_provider = (
        provider if provider is not None else codec.CacheLevelsRecordCodecProvider()
    )
    return method


def _built(kv_cache_config, method, build=_dsa_manager, **options):
    """The manager built with the method as its ``cold_page_codec_provider``, then main's bind."""
    cache_levels_switch.new_executor()
    manager = build(kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **options)
    try:
        method.bind_kv_cache_managers(manager)
    except BaseException:
        manager.shutdown()
        raise
    return manager


def _pool_group(manager, level, group):
    return int(manager.impl.get_life_cycle_pool_group_indices(CacheLevel(level))[group])


def _pages(manager, level, group, field="total"):
    stats = manager.impl.get_storage_statistics(CacheLevel(level))[
        _pool_group(manager, level, group)
    ]
    return int(stats.total) - int(stats.free) if field == "in_use" else int(getattr(stats, field))


def _moved(manager, group):
    """Pages of one layer group that changed level so far: ``{(from, to, cause): pages}``."""
    moved = {}
    for src, dst, layer_group, cause, pages in manager.impl.get_level_counters()["moved"]:
        if int(layer_group) == int(group):
            key = (int(src), int(dst), str(cause))
            moved[key] = moved.get(key, 0) + int(pages)
    return moved


class _Io:
    """Writes known bytes into the level-0 pages of a DSA manager's requests and reads blocks back."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.group = int(wiring.low_level_layer_groups(manager)[0])
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # (request id, block) -> [(latent, index) per layer]

    def latent_page(self, slot, layer):
        return self.latent[slot, layer, 0].view(BLOCK, LATENT)

    def index_page(self, slot, layer):
        return self.index[layer][slot * self.index_scale].view(BLOCK, INDEX_BYTES)

    def slots(self, request_id):
        return list(self.manager.kv_cache_map[request_id].get_base_page_indices(self.group))

    def write_new(self, request_id, share_from=None):
        """Whole-page bytes for every block of the request that has no known content yet (what the forward
        would write). A block reused from another request keeps that request's content."""
        cache = self.manager.kv_cache_map[request_id]
        slots = self.slots(request_id)
        reused = int(cache.num_committed_tokens) // BLOCK
        for block in range(-(-int(cache.capacity) // BLOCK)):
            if (request_id, block) in self.written:
                continue
            if share_from is not None and (share_from, block) in self.written and block < reused:
                self.written[request_id, block] = self.written[share_from, block]
                continue
            assert slots[block] >= 0, (
                f"request {request_id} block {block} is new and has no level-0 page"
            )
            layers = []
            for layer in range(LAYERS):
                latent = _random_fp8((BLOCK, LATENT), self.generator)
                index = _random_fp8((BLOCK, INDEX_BYTES), self.generator)
                self.latent_page(slots[block], layer).copy_(latent)
                self.index_page(slots[block], layer).copy_(index)
                layers.append((latent, index))
            self.written[request_id, block] = layers

    def read(self, request_id, blocks):
        """The level-0 bytes of blocks of a running request: ``{block: [(latent, index) per layer]}``."""
        torch.cuda.synchronize()
        slots = self.slots(request_id)
        result = {}
        for block in blocks:
            assert slots[block] >= 0, f"request {request_id} block {block} is not in gpu.hi"
            result[block] = [
                (
                    self.latent_page(slots[block], layer).clone(),
                    self.index_page(slots[block], layer).clone(),
                )
                for layer in range(LAYERS)
            ]
        return result

    def round_trip(self, latent):
        """What a block holds after it was quantized into fp8rope records and decoded."""
        return codec.decode_records(codec.encode_records(latent))

    def check(self, request_id, blocks, kept):
        """Blocks of ``kept`` hold the bytes written; every other block the record codec's round trip of them
        (applied once). The indexer keys pass every conversion unchanged."""
        read = self.read(request_id, blocks)
        for block in blocks:
            for layer, (latent, index) in enumerate(self.written[request_id, block]):
                got_latent, got_index = read[block][layer]
                assert torch.equal(got_index, index), (request_id, block, layer)
                expected = latent if block in kept else self.round_trip(latent)
                assert torch.equal(got_latent, expected), (request_id, block, layer, block in kept)


def _prefill_pass(manager, method, io, request, share_from=None):
    """One executor pass of a one-chunk prefill, with the method's part of the resource cycle (none without a
    method)."""
    _prefill_chunk(manager, request, request.prompt_len)
    batch = _context_batch([request])
    if method is not None:
        method.prepare_resources(batch)
    io.write_new(request.py_request_id, share_from=share_from)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    if method is not None:
        method.update_resources(batch)
    torch.cuda.synchronize()


def _end(manager, method, request):
    if method is not None:
        method.free_resources(request)
    manager.free_resources(request)


def _fill(manager, method, io, first_id, blocks, blocks_each=12):
    """Prefill and end distinct filler requests worth at least ``blocks`` blocks: older pages leave gpu.hi.
    Returns the fillers' prompts."""
    prompts = []
    request_id = first_id
    while len(prompts) * blocks_each < blocks:
        prompt = [100000 * request_id + token for token in range(blocks_each * BLOCK)]
        filler = _request(request_id, prompt)
        _prefill_pass(manager, method, io, filler)
        _end(manager, method, filler)
        prompts.append(prompt)
        request_id += 1
    torch.cuda.synchronize()
    return prompts


def _marks(manager, request_id, group):
    return np.asarray(
        manager.kv_cache_map[request_id].get_page_info(int(group))["pressure_target"]
    ).tolist()


# ---- configuration -> the object -> the builder (no page moves) -------------------------------------------------


@needs_gpu
def test_what_stays_refused():
    # Mode cold_page with a high-precision host level and no window: nothing would ever go there.
    kv_cache_config = _kv({"mode": "cold_page", "host_lo_fraction": 0.75})
    with pytest.raises(ValueError, match="fills only with its first N / last N window"):
        _dsa_manager(
            kv_cache_config=kv_cache_config,
            cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
        )
    # A codec provider that still carries main's window (a manager built with main's provider and a level
    # layout): the levels do not know main's high layers.
    cache_levels_switch.new_executor()
    kv_cache_config = _kv()
    provider = codec.CacheLevelsRecordCodecProvider()
    provider.mixed_precision_high_window = (64, 64)
    with pytest.raises(NotImplementedError, match="mixed_precision_first_n / last_n"):
        _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=provider)
    # The method object on another layout of the levels (a low GPU level; the executor never builds this: it
    # makes the object only for the cold-page layout): its pressure cell gpu.hi -> host.lo leaves the low GPU
    # level without a behaviour that fills it, and the manager refuses the matrix.
    cache_levels_switch.new_executor()
    kv_cache_config = _kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5})
    with pytest.raises(ValueError, match="nothing fills|needs level"):
        _built(kv_cache_config, _window_method())


# ---- the levels and the matrix of a real manager ---------------------------------------------------------------


def _dsv4_manager(kv_cache_config, cold_page_codec_provider):
    """The DeepSeek-V4 manager of ``cache_levels_helpers._dsv4_layout_manager`` (three layers: a sliding-window layer,
    a ratio-4 and a ratio-128 compressed layer; blocks of 128 tokens), with a given configuration."""
    from cache_levels_helpers import RATIOS, ROW, TOKENS

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    return DeepseekV4CacheManager(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=1024,
        max_batch_size=2,
        max_input_len=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=2050,
        sparse_attn_config=DeepSeekV4SparseAttentionConfig(
            index_n_heads=64,
            index_head_dim=128,
            window_size=TOKENS,
            compress_ratios=RATIOS,
            index_topk=512,
            skip_indexer_for_short_seqs=False,
        ),
        cold_page_codec_provider=cold_page_codec_provider,
        enable_stats=True,
    )


def _dsv4_built(method, cache_levels=COLD_PAGE, max_tokens=4096, host_bytes=3 << 30):
    """A ``DeepseekV4CacheManager`` with the cold-page layout and the method as its codec provider, bound."""
    kv_cache_config = _kv(
        cache_levels, max_tokens=max_tokens, host_bytes=host_bytes, event_buffer_max_size=0
    )
    return _built(kv_cache_config, method, build=_dsv4_manager)


def _check_levels_and_matrix(manager, method):
    native = manager.impl
    mover = manager._cache_levels_mover
    assert (
        manager._level_method is method
        and mover.reader is None
        and native.read_in_place_level is None
    )
    assert mover.level_names == ("gpu.hi", "host.hi", "host.lo")
    assert [native.cache_precision(CacheLevel(level)).name for level in range(3)] == [
        "HIGH",
        "HIGH",
        "LOW",
    ]
    # The matrix of the plan, and the same matrix in the native manager, cell by cell.
    assert manager._level_plan.matrix.rows() == TABLE
    assert method.kv.matrix.rows() == TABLE
    kinds = [
        [native.transition(CacheLevel(src), CacheLevel(dst))[0].name for dst in range(3)]
        for src in range(3)
    ]
    assert kinds == [
        ["FORBIDDEN", "PAGE_PRESSURE", "PRESSURE"],
        ["RETURN", "FORBIDDEN", "FORBIDDEN"],
        ["RETURN", "FORBIDDEN", "FORBIDDEN"],
    ]
    ops = {
        (src, dst): native.transition(CacheLevel(src), CacheLevel(dst))[1].name
        for src, dst in ((0, 1), (0, 2), (1, 0), (2, 0))
    }
    assert ops == {
        (0, 1): "ENCODE_HIGH",
        (0, 2): "ENCODE_LOW",
        (1, 0): "DECODE_HIGH",
        (2, 0): "DECODE_LOW",
    }
    # The pressure successor of gpu.hi is the LOW chain; host.hi is the destination of the marked pages.
    successors = [native.eviction_successor(CacheLevel(level)) for level in range(3)]
    assert [None if level is None else int(level) for level in successors] == [HOST_LO, None, None]
    # The start-up record carries the same table.
    record = manager._cache_levels_rules
    assert record["levels"] == ["gpu.hi", "host.hi", "host.lo"] and record["mode"] == "cold_page"
    assert record["transition_matrix"]["table"] == TABLE
    # host.hi holds only the layer groups the method marks: attention with full history.
    kinds_of = {row["layer_group"]: row["kind"] for row in wiring.layer_group_kinds(manager)}
    full = sorted(group for group, kind in kinds_of.items() if kind == "full history")
    assert full and method._marked_groups == full
    for group, kind in kinds_of.items():
        assert bool(native.holds_layer_group(CacheLevel(HOST_HI), group)) == (
            kind == "full history"
        ), (group, kind)
        if kind != "state":
            assert native.holds_layer_group(CacheLevel(GPU_HI), group), (group, kind)
            assert native.holds_layer_group(CacheLevel(HOST_LO), group), (group, kind)
    # Main's bind: the executor's cycle drives the method; the manager tells it its four events only.
    assert (
        method.executor_driven
        and isinstance(mover.policy, ManagerEvents)
        and mover.policy.method is method
    )
    return full


@needs_gpu
@needs_marks
def test_the_levels_and_the_matrix_of_the_dsa_manager():
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        _check_levels_and_matrix(manager, method)
        native = manager.impl
        # The shares: the method's default, from the window and a typical request: half the longest request
        # that can be ADMITTED, in blocks of 32. The manager was built for requests of 2048 tokens, but a
        # request must fit gpu.hi, which holds the GPU KV budget of 1536 tokens: 192 kept tokens of 768: 0.25 /
        # (0.25 + 0.75 / 2) = 40 % of the host cache for host.hi.
        assert ColdPage.admitted_tokens(manager) == 1536
        default = method.high_share(BLOCK, 1536 // 2)
        assert default == pytest.approx(0.25 / 0.625)
        hi, lo = (int(native.get_quota(CacheLevel(level))) for level in (HOST_HI, HOST_LO))
        assert hi / (hi + lo) == pytest.approx(
            default, abs=0.03
        )  # the native quotas are whole slots
        assert method.default_lo_fraction == {
            "gpu": 0.0,
            "host": pytest.approx(1 - default),
            "disk": pytest.approx(1 - default),
        }
        rows = {row["level"]: row for row in manager._level_plan.share_rows()}
        assert rows["host.hi"]["share"] == pytest.approx(default, abs=1e-5)
        assert (
            rows["host.hi"]["source"]
            == rows["host.lo"]["source"]
            == "default of quantization_for_cold_page"
        )
        # Page bytes: a block is the same bytes in gpu.hi and host.hi, records in host.lo.
        group = manager._cache_levels_mover.layer_group_id
        assert [wiring._page_bytes(native, level, group) for level in range(3)] == [
            HIGH_PAGE,
            HIGH_PAGE,
            RECORD_PAGE,
        ]
    finally:
        manager.shutdown()
    # kv_cache_config.cache_levels pins the shares.
    cache_levels_switch.new_executor()
    method = _window_method()
    manager = _built(_kv({"mode": "cold_page", "host_lo_fraction": 0.75}), method)
    try:
        native = manager.impl
        hi, lo = (int(native.get_quota(CacheLevel(level))) for level in (HOST_HI, HOST_LO))
        assert hi / (hi + lo) == pytest.approx(0.25, abs=0.01)
        assert (
            method.planned_lo_fraction["host"] == 0.75
            and manager._level_plan.matrix.rows() == TABLE
        )
        rows = {row["level"]: row for row in manager._level_plan.share_rows()}
        assert rows["host.hi"]["share"] == 0.25 and rows["host.hi"]["source"] == "given"
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_the_levels_and_the_matrix_of_the_deepseek_v4_manager():
    method = _window_method(first_n=128, last_n=128)
    manager = _dsv4_built(method)
    try:
        full = _check_levels_and_matrix(manager, method)
        # The sliding-window caches and the compressor state are not attention with full history: they hold no
        # slots in host.hi, and their pages go to host.lo as they are (the codec keeps their bytes).
        kinds = {row["kind"] for row in wiring.layer_group_kinds(manager)}
        assert "sliding window" in kinds and len(full) >= 1
        assert manager._cache_levels_mover.layer_group_id in full
    finally:
        manager.shutdown()


# ---- under memory pressure, and back ---------------------------------------------------------------------------


def _two_turns(manager, method, io, extra_blocks=4):
    """A prompt of 20 blocks is computed and its request ends; fillers push it off the GPU; a second request
    reuses it and prefills ``extra_blocks`` more. Returns what a test needs of each stage."""
    group = io.group
    prompt = list(range(1000, 1000 + 20 * BLOCK))
    first = _request(1, prompt)
    _prefill_pass(manager, method, io, first)
    marks_first = _marks(manager, 1, group)[:20] if method is not None else None
    _end(manager, method, first)
    fillers = _fill(manager, method, io, 100, _pages(manager, GPU_HI, group) + 20)
    # While the prompt is off the GPU: where its pages are, what moved, and what every level holds.
    away = _tree(manager, prompt, group)
    away_moved = _moved(manager, group)
    away_levels = np.concatenate(
        [_tree(manager, tokens, group)[1]["level"] for tokens in (prompt, *fillers)]
    )
    away_in_use = [
        _pages(manager, level, group, "in_use")
        for level in range(len(manager.impl.cache_tier_list))
    ]
    mover = manager._cache_levels_mover
    away_ops = dict(mover.state()["migration_op_pages"]) if mover is not None else None
    set_before = method.stats()["cold_page_window_marks_set"] if method is not None else 0
    second = _request(2, prompt + list(range(5, 5 + extra_blocks * BLOCK)))
    _prefill_chunk(
        manager, second, second.prompt_len
    )  # the scheduler's side: the match, the return, the new blocks
    cache = manager.kv_cache_map[2]
    return SimpleNamespace(
        prompt=prompt,
        fillers=fillers,
        marks_first=marks_first,
        away=away,
        away_moved=away_moved,
        away_levels=away_levels,
        away_in_use=away_in_use,
        away_ops=away_ops,
        # Marks the method had to write when the second request arrived (its resume is a decision point).
        marks_written_at_return=(method.stats()["cold_page_window_marks_set"] - set_before)
        if method is not None
        else 0,
        second=second,
        cache=cache,
        by_level=[int(tokens) for tokens in cache.cached_tokens_by_level],
        batch=_context_batch([second]),
    )


@needs_gpu
@needs_marks
def test_kept_blocks_leave_the_gpu_as_they_are_and_the_others_are_quantized():
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        mover = manager._cache_levels_mover
        native = manager.impl
        io = _Io(manager, 20261241)
        group = io.group
        assert group == mover.layer_group_id
        high_page, low_page = (
            wiring._page_bytes(native, level, group) for level in (HOST_HI, HOST_LO)
        )
        assert (
            high_page == wiring._page_bytes(native, GPU_HI, group)
            and low_page == mover.page_bytes < high_page
        )
        kept = [0, 1, 18, 19]  # the first 64 tokens; (640 - 64) // 32 = 18: the last 64
        on_kept = [HOST_HI if block in kept else -1 for block in range(20)]
        turn = _two_turns(manager, method, io)
        # Between the steps the method wrote host.hi on the pages of the kept blocks, and nothing else.
        assert turn.marks_first == on_kept
        # Memory pressure pushed the prompt off the GPU. It decided nothing: every page followed what was
        # written on it. The kept blocks are in host.hi, as they are; the others in host.lo, as records.
        matched, away = turn.away
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [
            HOST_HI if block in kept else HOST_LO for block in range(20)
        ]
        assert away["bytes"].tolist() == [
            high_page if block in kept else low_page for block in range(20)
        ]
        assert (
            away["pressure_target"].tolist() == on_kept
        )  # a pack keeps the mark; an encode has none to keep
        moved = turn.away_moved
        assert set(moved) == {(GPU_HI, HOST_HI, "PRESSURE"), (GPU_HI, HOST_LO, "PRESSURE")}, moved
        # Nothing is stored twice: every block of every prompt that still exists has one page, in one level,
        # and the pages each level holds are exactly those blocks.
        assert (turn.away_levels >= 0).all()
        in_level = [int((turn.away_levels == level).sum()) for level in range(3)]
        assert turn.away_in_use == in_level, (turn.away_in_use, in_level)
        assert in_level[HOST_HI] == moved[GPU_HI, HOST_HI, "PRESSURE"] >= 4
        assert in_level[HOST_LO] == moved[GPU_HI, HOST_LO, "PRESSURE"] >= 16
        ops = turn.away_ops
        assert ops["ENCODE_HIGH"] == in_level[HOST_HI] and ops["ENCODE_LOW"] == in_level[HOST_LO]
        assert ops["DECODE_HIGH"] == ops["DECODE_LOW"] == ops["RAW_COPY"] == 0
        # The whole prompt was off the GPU when the second request matched it: 4 blocks in host.hi, 16 in
        # host.lo. They came back: the kept blocks by a copy, the others decoded; all 20 are in gpu.hi.
        assert turn.by_level == [0, 4 * BLOCK, 16 * BLOCK]
        assert np.asarray(turn.cache.get_page_info(group)["level"])[:20].tolist() == [GPU_HI] * 20
        back = mover.state()["migration_op_pages"]
        assert (
            back["DECODE_HIGH"] - ops["DECODE_HIGH"] == 4
            and back["DECODE_LOW"] - ops["DECODE_LOW"] == 16
        )
        returned = _moved(manager, group)
        assert (
            returned[HOST_HI, GPU_HI, "RETURN"] == 4 and returned[HOST_LO, GPU_HI, "RETURN"] == 16
        )
        # A reused prompt: the marks are on the pages. The copy from host.hi kept them, so the second request
        # has its kept blocks marked without the method writing one mark.
        assert _marks(manager, 2, group)[:20] == on_kept and turn.marks_written_at_return == 0
        method.prepare_resources(turn.batch)
        io.write_new(2, share_from=1)
        # Byte for byte what the first request wrote in the kept blocks; the record round trip in the others.
        io.check(2, range(20), kept)
        # The step begins: the request's own window. Its history is the reused prompt, so the old tail is
        # still its tail, and the new blocks are the newest.
        marks = _marks(manager, 2, group)
        assert len(marks) >= 24 and marks[:18] == on_kept[:18] and set(marks[18:]) == {HOST_HI}
        turn.second.move_to_next_context_chunk()
        manager.update_context_resources(turn.batch)
        method.update_resources(turn.batch)
        torch.cuda.synchronize()
        # The request goes on: 768 tokens; (768 - 64) // 32 = 22. Blocks 18 to 21 slid out of the tail and
        # lost the mark; the head keeps it.
        marks = _marks(manager, 2, group)
        assert marks[:22] == [HOST_HI, HOST_HI] + [-1] * 20 and set(marks[22:]) == {HOST_HI}
        io.check(2, range(24), kept + [20, 21, 22, 23])
        stats = method.stats()
        assert stats["cold_page_window_marks_cleared"] >= 4 and stats["cold_page_window"] == [
            FIRST_N,
            LAST_N,
        ]
        assert mover.state()["policy_driver"] == "executor"
        _end(manager, method, turn.second)
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_the_tail_slides_with_every_generated_block():
    method = _window_method()
    manager = _built(_kv(max_tokens=4096), method)
    try:
        io = _Io(manager, 20261243)
        group = io.group
        prompt_len = 6 * BLOCK + 5
        request = _request(1, list(range(1000, 1000 + prompt_len)), max_new_tokens=200)
        _prefill_pass(manager, method, io, request)
        cache = manager.kv_cache_map[1]
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        starts = []
        for step in range(1, 3 * BLOCK + 1):
            batch = _generation_batch([request])
            # The executor's order: the scheduler allocates the next step's tokens, then the resource managers
            # prepare (the compression manager last), then the forward; this step's update comes after it.
            assert manager.try_allocate_generation(request)
            method.prepare_resources(batch)
            # Before the forward of the step: a block the step allocated is the newest, and marked already.
            marks = _marks(manager, 1, group)
            assert marks[-1] == HOST_HI and marks[:2] == [HOST_HI, HOST_HI], (step, marks)
            request.add_new_token(9, 0)
            io.write_new(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
            torch.cuda.synchronize()
            history = max(int(cache.history_length), int(cache.num_committed_tokens))
            assert prompt_len + step - 1 <= history <= prompt_len + step + 1, (step, history)
            # Main's rule, from the history the manager holds: the head, and the blocks from (history - 64)
            # // 32 on.
            start = max(2, (history - LAST_N) // BLOCK)
            blocks = int(cache.num_blocks)
            assert _marks(manager, 1, group) == [
                HOST_HI if block < 2 or block >= start else -1 for block in range(blocks)
            ], (step, history)
            starts.append(start)
        # 96 generated tokens: the tail moved over three block boundaries, one block at a time.
        assert starts == sorted(starts) and starts[-1] - starts[0] == 3, starts
        assert set(starts) == set(range(starts[0], starts[-1] + 1))
        assert method.stats()["cold_page_window_marks_cleared"] >= 3
        _end(manager, method, request)
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_request_that_ends_in_its_prefill_pass_keeps_only_its_head_and_tail():
    """The executor's order for a request that ends in the pass that prefilled it (a prompt with one generated
    token): the manager's update of the pass, then the request is freed (the compression manager first, the KV
    cache manager after it), and only then the step end of the pass, which finds the cache closed."""
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        io = _Io(manager, 20261245)
        group = io.group
        kept = [0, 1, 18, 19]  # the first 64 tokens; (640 - 64) // 32 = 18: the last 64
        prompt = list(range(1000, 1000 + 20 * BLOCK))
        request = _request(1, prompt)
        _prefill_chunk(manager, request, request.prompt_len)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        # Before its only pass the request has no history: every block is its newest and carries the mark.
        assert _marks(manager, 1, group)[:20] == [HOST_HI] * 20
        io.write_new(1)
        request.move_to_next_context_chunk()
        request.finish_by(FinishReason.LENGTH, 0)  # the sampler: the request's one token ends it
        manager.update_context_resources(batch)
        # The method's last look (the framework's on_request_last_step, for a request that finished), then
        # the cache is closed.
        _end(manager, method, request)
        method.update_resources(
            batch
        )  # the step end of the pass: the request has no open cache any more
        torch.cuda.synchronize()
        matched, tree = _tree(manager, prompt, group)
        assert matched == 20 * BLOCK
        assert tree["pressure_target"].tolist() == [
            HOST_HI if block in kept else -1 for block in range(20)
        ]
        assert method.stats()["cold_page_window_marks_cleared"] == 16
        # Memory pressure then takes the prompt off the GPU: only the kept blocks leave it as they are.
        _fill(manager, method, io, 100, _pages(manager, GPU_HI, group) + 20)
        matched, away = _tree(manager, prompt, group)
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [
            HOST_HI if block in kept else HOST_LO for block in range(20)
        ]
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_suspended_request_keeps_its_head_and_tail_as_they_are_and_goes_on():
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        mover = manager._cache_levels_mover
        io = _Io(manager, 20261244)
        group = io.group
        prompt_len = (
            20 * BLOCK + 5
        )  # the last block is not full: it is never committed while the request runs
        request = _request(1, list(range(1000, 1000 + prompt_len)), max_new_tokens=200)
        _prefill_pass(manager, method, io, request)
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        for _ in range(3):
            batch = _generation_batch([request])
            assert manager.try_allocate_generation(request)
            method.prepare_resources(batch)
            request.add_new_token(9, 0)
            io.write_new(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
        torch.cuda.synchronize()
        cache = manager.kv_cache_map[1]
        blocks = int(cache.num_blocks)
        assert blocks == 21
        # (648 - 64) // 32 = 18: the tail is blocks 18, 19 and the block that is being written.
        kept = [0, 1, 18, 19, 20]
        assert _marks(manager, 1, group) == [
            HOST_HI if block in kept else -1 for block in range(blocks)
        ]
        manager.suspend_request(request)
        assert not manager.is_request_active(1)
        _fill(manager, method, io, 100, _pages(manager, GPU_HI, group) + blocks)
        # Its pages left the GPU under memory pressure, each where its mark said: also the page of the block
        # it was still writing.
        info = cache.get_page_info(group)
        assert np.asarray(info["level"]).tolist() == [
            HOST_HI if block in kept else HOST_LO for block in range(blocks)
        ]
        high_page, low_page = (
            wiring._page_bytes(manager.impl, level, group) for level in (HOST_HI, HOST_LO)
        )
        assert np.asarray(info["bytes"]).tolist() == [
            high_page if block in kept else low_page for block in range(blocks)
        ]
        assert set(np.asarray(info["status"]).tolist()) == {1}  # held by the suspended request
        before = mover.state()["migration_op_pages"]
        # The request comes back and goes on.
        assert manager.try_allocate_generation(request) and manager.is_request_active(1)
        after = mover.state()["migration_op_pages"]
        assert after["DECODE_HIGH"] - before["DECODE_HIGH"] == len(kept)
        assert after["DECODE_LOW"] - before["DECODE_LOW"] == blocks - len(kept)
        assert np.asarray(cache.get_page_info(group)["level"]).tolist() == [GPU_HI] * int(
            cache.num_blocks
        )
        io.check(1, range(blocks), kept)
        for _ in range(2 * BLOCK):
            batch = _generation_batch([request])
            assert manager.try_allocate_generation(request)
            method.prepare_resources(batch)
            request.add_new_token(9, 0)
            io.write_new(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
        torch.cuda.synchronize()
        history = max(int(cache.history_length), int(cache.num_committed_tokens))
        start = (history - LAST_N) // BLOCK
        assert start >= 20
        assert _marks(manager, 1, group) == [
            HOST_HI if block < 2 or block >= start else -1 for block in range(int(cache.num_blocks))
        ]
        # What it read back is still there: the kept blocks byte for byte.
        io.check(1, range(int(cache.num_blocks)), kept + list(range(21, int(cache.num_blocks))))
        _end(manager, method, request)
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_deepseek_v4_kept_blocks_and_sliding_window_caches_under_pressure():
    """DeepSeek-V4: the compressed history takes the window (its kept blocks go through host.hi and come back
    byte for byte, the others through host.lo as records); the sliding-window caches are ordinary cold pages
    (kept as they are by the codec, in host.lo) and come back byte for byte."""
    from cache_levels_helpers import (
        RATIOS,
        ROW,
        TOKENS,
        _dsv4_prefill,
        _dsv4_request,
        _dsv4_write_history,
    )

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType as A,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    method = _window_method(first_n=TOKENS, last_n=TOKENS)  # one block of 128 tokens at each end
    # The host's low level is pinned large: it also keeps the sliding-window pages of every filler (a prefix
    # whose sliding-window pages were dropped from the last level cannot be reused).
    manager = _dsv4_built(method, {"mode": "cold_page", "host_lo_fraction": 0.75})
    try:
        mover = manager._cache_levels_mover
        native = manager.impl
        group = mover.layer_group_id
        rng = np.random.default_rng(11)
        rows4 = TOKENS // RATIOS[1]

        def one_pass(request, length, write=True):
            cache = _dsv4_prefill(manager, request)
            batch = ScheduledRequests()
            batch.append_context_request(request)
            method.prepare_resources(batch)
            result = (
                _dsv4_write_history(manager, request.py_request_id, length, rng) if write else None
            )
            request.context_current_position = length
            request.add_new_token(length, 0)
            manager.update_context_resources(batch)
            method.update_resources(batch)
            torch.cuda.synchronize()
            return cache, result

        prompt = [1000 + token for token in range(700)]
        first = _dsv4_request(0, prompt)
        cache = _dsv4_prefill(manager, first)
        batch = ScheduledRequests()
        batch.append_context_request(first)
        method.prepare_resources(batch)
        written, keys = _dsv4_write_history(manager, 0, 700, rng)
        # Known bytes in the sliding-window cache of layer 0 too (the blocks the window still holds).
        swa = manager.get_buffers(0, A.SWA).view(torch.uint8)
        swa_written = {}
        for block, page in enumerate(manager.get_cache_indices(0, 0, A.SWA)[:6]):
            if page >= 0:
                data = torch.from_numpy(
                    rng.integers(0, 256, size=tuple(swa[page].shape), dtype=np.uint8)
                ).cuda()
                swa[page] = data
                swa_written[block] = data
        torch.cuda.synchronize()
        first.context_current_position = 700
        first.add_new_token(700, 0)
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
        # 700 tokens in blocks of 128: the head is block 0; (700 - 128) // 128 = 4: the tail is blocks 4, 5.
        kept = [0, 4, 5]
        blocks = int(cache.num_blocks)
        for marked_group in method._marked_groups:
            marks = _marks(manager, 0, marked_group)
            assert marks == [HOST_HI if block in kept else -1 for block in range(blocks)], (
                marked_group,
                marks,
            )
        # A sliding-window layer group carries no mark: its pages are ordinary cold pages.
        windows = [
            row["layer_group"]
            for row in wiring.layer_group_kinds(manager)
            if row["kind"] == "sliding window"
        ]
        assert windows
        for window_group in windows:
            assert set(_marks(manager, 0, window_group)) <= {-1}, window_group
        method.free_resources(first)
        manager.free_resources(first)

        # Memory pressure: distinct fillers until the history pages of the first prompt left the GPU.
        request_id, pushed_blocks = 100, 0
        while pushed_blocks < _pages(manager, GPU_HI, group) + 12:
            filler = _dsv4_request(
                request_id, [100000 * request_id + token for token in range(768)]
            )
            one_pass(filler, 768, write=False)
            method.free_resources(filler)
            manager.free_resources(filler)
            request_id += 1
            pushed_blocks += 6
        moved = _moved(manager, group)
        assert (
            moved.get((GPU_HI, HOST_HI, "PRESSURE"), 0) >= 2
            and moved.get((GPU_HI, HOST_LO, "PRESSURE"), 0) >= 3
        ), moved
        # The compressed history of the prompt: blocks 0 and 4 in host.hi as they are, blocks 1 to 3 in host.lo
        # as records (its last, partial block was never committed).
        matched, away = _tree(manager, prompt, group)
        assert matched >= 5 * TOKENS
        assert away["level"][:5].tolist() == [HOST_HI, HOST_LO, HOST_LO, HOST_LO, HOST_HI]
        assert away["pressure_target"][:5].tolist() == [HOST_HI, -1, -1, -1, HOST_HI]
        # The sliding-window caches never go to host.hi (they hold no slots there): host.lo, as they are.
        for window_group in windows:
            other = _moved(manager, window_group)
            assert other and not any(dst == HOST_HI for _, dst, _ in other), (window_group, other)
            assert wiring._page_bytes(native, HOST_LO, window_group) == wiring._page_bytes(
                native, GPU_HI, window_group
            )

        second = _dsv4_request(1, prompt + [7000 + token for token in range(100)])
        cache = _dsv4_prefill(manager, second)
        reused = int(cache.num_committed_tokens)
        assert reused >= 5 * TOKENS
        # Nothing of the prompt was left on the GPU when the second request matched it.
        assert [int(tokens) for tokens in cache.cached_tokens_by_level][GPU_HI] == 0
        buffer = manager.get_buffers(1, A.COMPRESS).view(torch.uint8)
        key_buffer = manager.get_buffers(1, A.INDEXER_COMPRESS).view(torch.uint8)
        pages = manager.get_cache_indices(1, 1, A.COMPRESS)
        key_pages = manager.get_cache_indices(1, 1, A.INDEXER_COMPRESS)
        for block in range(5):
            original = written[1][block * rows4 : (block + 1) * rows4]
            expected = (
                original
                if block in kept
                else dsv4_codec.decode_dsv4_records(dsv4_codec.encode_dsv4_records(original))
            )
            assert torch.equal(buffer[pages[block]].view(rows4, ROW), expected), block
            assert torch.equal(key_buffer[key_pages[block]], keys[block]), block
        # The sliding-window pages of the reused prefix are back in gpu.hi, byte for byte.
        new_swa_pages = manager.get_cache_indices(1, 0, A.SWA)[:6]
        for block, data in swa_written.items():
            if block < reused // TOKENS and new_swa_pages[block] >= 0:
                assert torch.equal(swa[new_swa_pages[block]], data), block
        batch = ScheduledRequests()
        batch.append_context_request(second)
        method.prepare_resources(batch)
        second.context_current_position = 800
        second.add_new_token(800, 0)
        manager.update_context_resources(batch)
        method.update_resources(batch)
        method.free_resources(second)
        manager.free_resources(second)
    finally:
        manager.shutdown()


# ---- the cold-page window: a request that ends, is suspended, shares a prefix, is cancelled -------------------


def _mains_kept(history, num_blocks, first=64, last=64, block=BLOCK):
    """Main's own rule: the blocks its high layers do NOT release at this history (the native sliding-window
    rule of a window of ``last + 1`` tokens with ``first`` sink tokens)."""
    stale = native_kv.AttnLifeCycle.make(last + 1, first, block).get_stale_range(
        int(history), block
    )
    return sorted(set(range(num_blocks)) - set(range(int(stale.beg), int(stale.end))))


def _levels_of_pages(manager, request_id, group):
    return np.asarray(manager.kv_cache_map[request_id].get_page_info(int(group))["level"]).tolist()


def _dropped(manager, level, group):
    """Pages of one layer group dropped at a level so far (the native counters)."""
    return sum(
        int(pages)
        for at, layer_group, pages in manager.impl.get_level_counters()["dropped"]
        if int(at) == level and int(layer_group) == int(group)
    )


def _prompt_that_ends(manager, method, io, request_id, blocks):
    """A prompt of whole blocks whose request ends in the pass that prefilled it (the executor's order: the
    manager's update, the request is freed, then the compression manager's step end). Returns its tokens."""
    tokens = [100000 * request_id + token for token in range(blocks * BLOCK)]
    request = _request(request_id, tokens)
    _prefill_chunk(manager, request, request.prompt_len)
    batch = _context_batch([request])
    method.prepare_resources(batch)
    io.write_new(request_id)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    request.finish_by(FinishReason.LENGTH, 0)
    method.free_resources(request)
    manager.free_resources(request)
    method.update_resources(batch)
    torch.cuda.synchronize()
    return tokens


@needs_gpu
@needs_marks
def test_the_default_split_of_the_window_is_sized_for_requests_that_can_be_admitted():
    """ONLY main's two fields and the mode (no share), on a manager built for requests of 16,384 tokens whose
    gpu.hi holds 1,536. Prompts of 24 blocks (half of what gpu.hi admits), each keeping 4 of its blocks, fill
    3 / 4 of host.lo: no kept page is dropped from host.hi while host.lo still has room, and every prompt can
    be reused whole. That holds because the typical request the split is sized for is half of what gpu.hi
    admits, not half of ``max_seq_len``."""
    method = _window_method()
    manager = _built(_kv(host_bytes=24 << 20), method, max_seq_len=16384)
    try:
        io = _Io(manager, 20261258)
        group = io.group
        slots = [_pages(manager, level, group) for level in range(3)]
        # A prompt of 24 blocks keeps blocks 0, 1 (the first 64 tokens) and 22, 23 (the last 64); 20 are
        # quantized. As many prompts as fill 3 / 4 of host.lo ...
        kept = _mains_kept(24 * BLOCK, 24)
        assert kept == [0, 1, 22, 23]
        count = (3 * slots[LEVEL_HOST_LO] // 4) // 20
        assert count >= 6, slots
        prompts = [
            _prompt_that_ends(manager, method, io, 100 + index, 24) for index in range(count)
        ]
        # ... and three more push the last of them off the GPU.
        for index in range(3):
            _prompt_that_ends(manager, method, io, 900 + index, 24)
        in_use = [_pages(manager, level, group, "in_use") for level in range(3)]
        assert _dropped(manager, LEVEL_HOST_HI, group) == 0, (
            f"{_dropped(manager, LEVEL_HOST_HI, group)} kept pages were dropped from host.hi (slots {slots}, in "
            f"use {in_use}) while host.lo had room: the default split is too small for the requests that run"
        )
        assert in_use[LEVEL_HOST_LO] < slots[LEVEL_HOST_LO]
        for tokens in prompts:
            matched, info = _tree(manager, tokens, group)
            assert matched == 24 * BLOCK
            assert info["level"].tolist() == [
                LEVEL_HOST_HI if block in kept else LEVEL_HOST_LO for block in range(24)
            ]
        # The split and what the log says of it.
        assert ColdPage.admitted_tokens(manager) == 1536
        typical = 1536 // 2
        default = method.high_share(BLOCK, typical)
        rows = {row["level"]: row for row in manager._level_plan.share_rows()}
        assert (
            rows["host.hi"]["source"]
            == rows["host.lo"]["source"]
            == "default of quantization_for_cold_page"
        )
        assert rows["host.hi"]["share"] == pytest.approx(default, abs=1e-5), rows
        # Sized for max_seq_len / 2 = 8,192 tokens it would be 4.6 % of the host.
        assert default == pytest.approx(0.4) and method.high_share(BLOCK, 16384 // 2) < 0.05
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_request_suspended_before_the_step_end_of_its_prefill_pass_keeps_its_head_and_tail():
    """The overlap loop: the scheduler of the next pass suspends a request whose prefill pass was launched and
    not yet updated (no step end of the method for it). Its blocks carry the marks of that pass's step begin:
    every block. The look at the suspension leaves main's kept set, and memory pressure then quantizes the
    rest."""
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        io = _Io(manager, 20261259)
        group = io.group
        blocks = 24
        request = _request(
            1, list(range(5000, 5000 + (blocks - 1) * BLOCK + 7)), max_new_tokens=100
        )
        _prefill_chunk(manager, request, request.prompt_len)  # the scheduler: create, allocate
        batch = _context_batch([request])
        method.prepare_resources(
            batch
        )  # the step begin of the pass: every block is the request's newest
        assert _marks(manager, 1, group) == [LEVEL_HOST_HI] * blocks
        io.write_new(1)  # the forward is launched ...
        request.move_to_next_context_chunk()  # ... and the executor advances the request (_update_request_states)
        manager.suspend_request(
            request
        )  # the next pass's scheduler, before this pass's update is delivered
        kept = _mains_kept(request.prompt_len, blocks)
        assert kept == [0, 1, 21, 22, 23]
        assert _marks(manager, 1, group) == [
            LEVEL_HOST_HI if block in kept else -1 for block in range(blocks)
        ]
        _fill(manager, method, io, 100, _pages(manager, LEVEL_GPU, group) + blocks)
        assert _levels_of_pages(manager, 1, group) == [
            LEVEL_HOST_HI if block in kept else LEVEL_HOST_LO for block in range(blocks)
        ]
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_request_that_shares_a_prefix_takes_no_mark_another_request_needs():
    """Request A (640 tokens and two generated ones) is suspended. Request B shares A's first 18 blocks,
    prefills 6 more and ends: its window moved past the shared blocks and its look clears their marks. Blocks
    16 and 17 are in A's last 100 tokens: the method puts their marks back, and under memory pressure every
    block of A's kept head and tail leaves the GPU as it is (main keeps them)."""
    method = _window_method(first_n=40, last_n=100)
    manager = _built(_kv({"mode": "cold_page", "host_lo_fraction": 0.6}), method)
    try:
        io = _Io(manager, 20261260)
        group = io.group
        prompt = list(range(5000, 5000 + 20 * BLOCK))
        a = _request(1, prompt, max_new_tokens=100)
        _prefill_pass(manager, method, io, a)
        _start_generation(a)
        assert manager.try_allocate_generation(a)
        for _ in range(2):
            batch = _generation_batch([a])
            assert manager.try_allocate_generation(a)
            method.prepare_resources(batch)
            a.add_new_token(9, 0)
            io.write_new(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
        torch.cuda.synchronize()
        cache = manager.kv_cache_map[1]
        history = max(int(cache.history_length), int(cache.num_committed_tokens))
        blocks = int(cache.num_blocks)
        kept_a = _mains_kept(history, blocks, first=40, last=100)
        assert 16 in kept_a and 17 in kept_a, (history, kept_a)
        marks_a = [LEVEL_HOST_HI if block in kept_a else -1 for block in range(blocks)]
        assert _marks(manager, 1, group) == marks_a
        manager.suspend_request(a)
        b = _request(2, prompt[: 18 * BLOCK] + list(range(70000, 70000 + 6 * BLOCK)))
        _prefill_chunk(manager, b, b.prompt_len)
        batch = _context_batch([b])
        method.prepare_resources(batch)
        io.write_new(2, share_from=1)
        b.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        b.finish_by(FinishReason.LENGTH, 0)
        method.free_resources(
            b
        )  # B's last look: its window is at its own end, blocks 2 to 19 are outside it
        manager.free_resources(b)
        method.update_resources(batch)
        assert _marks(manager, 1, group) == marks_a, "B's look took marks away that A's tail needs"
        assert method.marks_restored >= 2
        _fill(manager, method, io, 100, _pages(manager, LEVEL_GPU, group) + blocks)
        levels = _levels_of_pages(manager, 1, group)
        assert [levels[block] for block in kept_a] == [LEVEL_HOST_HI] * len(kept_a), (
            kept_a,
            levels,
        )
        assert LEVEL_HOST_LO in levels  # and the blocks outside A's window were quantized
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_the_window_at_the_commit_point_stays_kept_on_a_manager_that_commits_at_snapshot_points():
    """Kimi K3's manager class commits a prompt at its snapshot point (the prompt end); what the request
    generates afterwards is not committed, and a later request resumes at that point. Main then brings back
    the first N and the last N tokens BEFORE that point in high precision. So the blocks of that window keep
    their mark while the request's own tail slides on with the generated tokens (before: only the head and one
    block of it were still marked when the request ended, 5 blocks where main keeps 9)."""
    family = "k3"
    block = C.FAMILIES[family].block
    config = ColdPageQuantizationCompressionConfig(
        mixed_precision_first_n=256, mixed_precision_last_n=256
    )
    manager = C.build(family, "cold_page", compression_config=config)
    try:
        method = C.method_of(manager)
        assert type(method) is ColdPage and C.levels(manager) == ("gpu.hi", "host.hi", "host.lo")
        group = method._marked_groups[0]
        tokens = C.prompt(
            family, 14, extra=7
        )  # 903 tokens: 14 full blocks and a block that is being written
        one = C.request(1, tokens, max_new_tokens=600)
        C.run_prompt(manager, one)
        cache = manager.kv_cache_map[1]
        assert int(cache.num_committed_tokens) == 903
        C.start_generation(one)
        C.generate(manager, one, 240)
        assert int(cache.num_committed_tokens) == 903 and int(cache.history_length) == 903 + 240
        blocks = int(cache.num_blocks)
        # Main's kept set where a later request resumes (903 tokens): the head and the window before that point.
        resume = _mains_kept(903, 15, first=256, last=256, block=block)
        assert resume == [0, 1, 2, 3, 10, 11, 12, 13, 14]
        # The request's own tail by now: the last 256 of 1,143 tokens.
        own_tail = [
            ordinal
            for ordinal in _mains_kept(903 + 240, blocks, first=256, last=256, block=block)
            if ordinal > 3
        ]
        assert own_tail and min(own_tail) > 12
        marks = np.asarray(cache.get_page_info(group)["pressure_target"]).tolist()
        assert [ordinal for ordinal, mark in enumerate(marks) if mark == LEVEL_HOST_HI] == sorted(
            set(resume) | set(own_tail)
        )
        one.finish_by(FinishReason.LENGTH, 0)
        C.end(manager, one)
        # What a later request finds in the reuse tree: 903 tokens, the head and the window before them marked.
        matched, info = _tree(manager, tokens + [11] * 240, group)
        assert matched == 903
        marked = [
            ordinal
            for ordinal, mark in enumerate(info["pressure_target"].tolist())
            if mark == LEVEL_HOST_HI
        ]
        # (The tree's copy of the partial last block, block 14, starts without a mark: that is the native
        # manager's, see notes/last-fixes.md; every full block of main's kept set is marked.)
        assert marked in ([0, 1, 2, 3, 10, 11, 12, 13], resume), marked
    finally:
        method = C.method_of(manager)
        if method is not None:
            method.shutdown()
        manager.shutdown()


@needs_gpu
@needs_marks
def test_the_window_keeps_only_head_and_tail_of_a_prompt_that_was_cancelled_in_its_prefill_pass():
    """The cold-page window: a 20-block prompt whose request is CANCELLED in the pass that prefilled it keeps
    the mark on blocks 0, 1, 18, 19 only, as one that finished there (it kept all 20: the whole prompt would
    have left the GPU unquantized)."""
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        io = _Io(manager, 20261261)
        group = io.group
        seen = {}
        for request_id, reason in ((1, FinishReason.LENGTH), (2, FinishReason.CANCELLED)):
            tokens = [100000 * request_id + token for token in range(20 * BLOCK)]
            request = _request(request_id, tokens)
            _prefill_chunk(manager, request, request.prompt_len)
            batch = _context_batch([request])
            method.prepare_resources(batch)
            io.write_new(request_id)
            request.move_to_next_context_chunk()
            manager.update_context_resources(batch)
            request.finish_by(reason, 0)
            method.free_resources(request)
            manager.free_resources(request)
            method.update_resources(batch)
            _, info = _tree(manager, tokens, group)
            seen[reason] = [
                block
                for block, mark in enumerate(info["pressure_target"].tolist())
                if mark == LEVEL_HOST_HI
            ]
        assert seen[FinishReason.LENGTH] == [0, 1, 18, 19]
        assert seen[FinishReason.CANCELLED] == [0, 1, 18, 19], seen
        assert method.last_steps == 2
    finally:
        manager.shutdown()


# ---- main's cold-page compression configured alone: main's bytes, with and without its window ------------------


class _PagesThatLeft:
    """Records, through the callbacks of main's codec provider, every page that leaves the GPU: a digest of the
    bytes the codec wrote into the level below (the host cache, which is host memory the GPU reaches)."""

    def __init__(self, provider):
        self.digests = []  # (life cycle, sha256 of the page below the GPU), in the order they left
        self.decoded = 0
        encode, decode = provider.encode_cold_pages, provider.decode_cold_pages

        def record_encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            size = int(codec_state.lifecycle_metadata[lifecycle_index].cold_page_bytes)
            pairs = (ctypes.c_int32 * (2 * num_pages)).from_address(page_indices)
            destinations = [
                int(pairs[2 * index]) for index in range(num_pages)
            ]  # PageIndexPair: dst, src
            for destination in destinations:
                # Bytes the codec leaves untouched (padding) must not carry what the slot held before.
                ctypes.memset(cold_base + destination * size, 0, size)
            encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)
            torch.cuda.synchronize()
            for destination in destinations:
                page = ctypes.string_at(cold_base + destination * size, size)
                self.digests.append((int(lifecycle_index), hashlib.sha256(page).hexdigest()))

        def record_decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            self.decoded += int(num_pages)
            decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)

        provider.encode_cold_pages = record_encode
        provider.decode_cold_pages = record_decode


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def _cold_families():
    from cache_levels_helpers import _build_dense, _build_dsa, _dsv4_manager

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def build_dsv4(kv_cache_config, provider, dtype=DataType.FP8, **_):
        return _dsv4_manager(kv_cache_config, provider)

    # name -> (builder, manager class, level-0 dtype, the model type main's codec is built for)
    return {
        # DeepSeek-V4's class: sliding-window caches, ratio-4 and ratio-128 compressed rows, compressor state.
        "dsv4_fp8": (
            build_dsv4,
            DeepseekV4CacheManager,
            DataType.FP8,
            dict(model_type="deepseek_v4"),
        ),
        "dense_fp8": (_build_dense, KVCacheManagerV2, DataType.FP8, dict(model_type="plain")),
        "dense_bf16": (_build_dense, KVCacheManagerV2, DataType.BF16, dict(model_type="plain")),
        # GLM-5.2's class and layout: an FP8 512 + 64 MLA latent with an indexer key per token.
        "dsa_fp8": (
            _build_dsa,
            DSACacheManagerV2,
            DataType.FP8,
            dict(model_type="glm_moe_dsa", head_dim=576, kv_lora_rank=512, qk_rope_head_dim=64),
        ),
    }


def _build_cold(family, path, options=None, **kv_fields):
    """One manager of ``family`` for main's cold-page compression configured alone, on main's own code
    (``path == "main"``: the codec provider main's factory builds, handed to the manager as main's own tests do;
    no route, no method object) or on the level path (the executor's builder). Returns
    ``(manager, method or None, recorder, creator or None)``."""
    builder, cls, dtype, model = _cold_families()[family]
    kv = _cold_kv(**kv_fields)
    args = _args(kv, dict(COLD, **(options or {})))
    engine = _model_engine(**model)
    creator = None
    if path == "main":
        built = util_mod.create_kv_cache_compression_manager(
            args.kv_cache_compression_config, model_engine=engine, kv_cache_config=kv
        )
    else:
        creator = _creator(args, cls, dtype, engine)
        built = creator._create_kv_cache_compression_manager(kv)
    is_method = getattr(type(built), "is_level_method", False)
    assert is_method == (path == "level"), (family, path, type(built).__name__)
    provider = built.codec_provider if is_method else built
    recorder = _PagesThatLeft(provider)
    manager = builder(kv, built, dtype=dtype)
    if is_method:
        built.bind_kv_cache_managers(manager)
    return manager, (built if is_method else None), recorder, creator


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_bf16", "dsa_fp8", "dsv4_fp8"])
def test_cold_page_alone_leaves_the_gpu_with_mains_bytes(family):
    """Main's cold-page compression configured alone, on main's own code (main's codec provider handed to the
    manager) and on the level path, for the same scripted requests: every page that left the GPU has the same
    bytes (a digest of each), the pages come back equal, the conversions and the pages per level are counted
    the same."""
    from cache_levels_helpers import _round_trip

    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    dtype = _cold_families()[family][2]
    seen = {}
    for path in ("main", "level"):
        manager, method, recorder, creator = _build_cold(
            family,
            path,
            **(dict(max_tokens=4096, host_bytes=3 << 30) if family.startswith("dsv4") else {}),
        )
        try:
            native = manager.impl
            precisions = [native.cache_precision(CacheLevel(level)).name for level in range(2)]
            assert precisions == ["HIGH", "LOW"], (path, precisions)
            if path == "main":
                assert (
                    manager._cache_levels is None
                    and not native.has_level_table
                    and manager._level_method is None
                )
            else:
                assert native.has_level_table and manager._level_method is method
                assert type(method).__name__ == "ColdPage" and not method.has_window
                assert old_configs.old_configuration(method) == "cold_page"
                assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "host.lo"]
                assert manager._level_plan.low_format == "cold_page_blob"
                assert (
                    type(method.codec_provider).__name__ == "Nvfp4ColdPageQuantizationCompression"
                )
                assert (
                    manager._cache_levels_rules["configuration"]["old_configuration"] == "cold_page"
                )
                entries = manager._cache_levels_rules["transition_matrix"]["entries"]
                assert entries["gpu.hi->host.lo"]["kind"] == "pressure", entries
                assert entries["host.lo->gpu.hi"]["kind"] == "return", entries
            result = _round_trip(manager, dtype)
            torch.cuda.synchronize()
            seen[path] = SimpleNamespace(
                left=sorted(recorder.digests),
                decoded=recorder.decoded,
                returned={key: _digest(data) for key, data in result.returned.items()},
                written={key: _digest(data) for key, data in result.written.items()},
                ops=result.ops,
                ops_before=result.ops_before,
                fillers=result.fillers,
                by_level=result.by_level,
                reused=result.reused_blocks,
                in_use=result.in_use_before_reuse,
                tier_bytes=[
                    (str(tier.tier), int(tier.quota))
                    for tier in manager.kv_cache_manager_py_config.cache_tiers
                ],
            )
        finally:
            manager.shutdown()
        cache_levels_switch.new_executor()
    main, level = seen["main"], seen["level"]
    assert (
        main.written == level.written and len(main.written) > 0
    )  # the same script wrote the same bytes
    assert (
        len(main.left) > 0 and main.left == level.left
    )  # every page that left the GPU: the same bytes
    assert main.decoded == level.decoded > 0
    assert main.returned == level.returned and len(main.returned) > 0  # and they come back equal
    assert main.returned != main.written  # the codec really converted (NVFP4 of random numbers)
    assert (main.ops, main.ops_before, main.fillers) == (level.ops, level.ops_before, level.fillers)
    assert (main.by_level, main.reused, main.in_use) == (level.by_level, level.reused, level.in_use)
    assert (
        main.tier_bytes == level.tier_bytes
    )  # the same tiers with the same quotas, in the same order


@needs_gpu
def test_cold_page_alone_with_its_window_stores_the_window_once_with_mains_codec():
    """Main's cold-page compression with ``mixed_precision_first_n / last_n``, configured alone, on GLM-5.2's
    class: gpu.hi, host.hi, host.lo. The kept blocks leave the GPU as they are and come back byte for byte;
    every other block is quantized by MAIN'S codec; nothing is stored twice (none of main's high layers)."""

    if not NATIVE_MARKS:
        pytest.skip(
            "the installed native KV cache manager has no page pressure target (PAGE_PRESSURE)"
        )
    window = dict(mixed_precision_first_n=64, mixed_precision_last_n=64)
    manager, method, recorder, creator = _build_cold(
        "dsa_fp8", "level", options=window, max_tokens=1536, host_bytes=96 << 20
    )
    try:
        assert (
            creator._old_config_route.level_path
            and old_configs.old_configuration(method) == "cold_page"
        )
        assert method.has_window and (method.first_n, method.last_n) == (64, 64)
        provider = method.codec_provider
        assert type(provider).__name__ == "Nvfp4ColdPageQuantizationCompression"
        assert (
            provider.mixed_precision_high_window is None
        )  # the window is the method's, not the codec's
        assert (
            manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
        )
        assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "host.hi", "host.lo"]
        assert (
            manager._level_plan.matrix.rows() == TABLE
            and manager._level_plan.low_format == "cold_page_blob"
        )
        sources = {row[0]: row[2] for row in _shares_of(manager)}
        assert (
            sources["host.hi"] == sources["host.lo"] == "default of quantization_for_cold_page"
        ), sources
        io = _Io(manager, 20261203)
        kept = [0, 1, 18, 19]  # the first 64 tokens; (640 - 64) // 32 = 18: the last 64
        turn = _two_turns(manager, method, io)
        matched, away = turn.away
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [
            HOST_HI if block in kept else HOST_LO for block in range(20)
        ]
        moved = turn.away_moved
        assert set(moved) == {(GPU_HI, HOST_HI, "PRESSURE"), (GPU_HI, HOST_LO, "PRESSURE")}, moved
        # Main's codec wrote exactly the pages that went to host.lo (counted now: the second request's new
        # blocks pushed more pages out): the kept pages never passed through it.
        moved_now = _moved(manager, io.group)
        assert (
            moved[GPU_HI, HOST_LO, "PRESSURE"] >= 16 and moved[GPU_HI, HOST_HI, "PRESSURE"] >= 4
        ), moved
        assert len(recorder.digests) == moved_now[GPU_HI, HOST_LO, "PRESSURE"], (
            len(recorder.digests),
            moved_now,
        )
        assert turn.by_level == [0, 4 * BLOCK, 16 * BLOCK]
        method.prepare_resources(turn.batch)
        io.write_new(2, share_from=1)
        read = io.read(2, range(20))
        for block in range(20):
            for layer, (latent, index) in enumerate(io.written[2, block]):
                got_latent, got_index = read[block][layer]
                assert torch.equal(got_index, index), (
                    block,
                    layer,
                )  # main's codec copies the indexer keys
                # A kept block: the bytes written. Any other: quantized once by main's codec (not those bytes).
                assert torch.equal(got_latent, latent) == (block in kept), (block, layer)
        turn.second.move_to_next_context_chunk()
        manager.update_context_resources(turn.batch)
        method.update_resources(turn.batch)
        method.free_resources(turn.second)
        manager.free_resources(turn.second)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["dsv4_fp8", "dsa_fp8"])
def test_cold_page_v2_keeps_the_layer_groups_that_skip_gpu_lo_unquantized(family):
    """Main's cold page without re-quantization (``cold_page_v2``) on the level path, under memory pressure: the
    layer groups attention never reads in gpu.lo (DeepSeek-V4's sliding windows and compressor state) leave the GPU
    as they are, into host.hi, and come back by the lossless unpack with the bytes written; none of their pages is
    in host.lo, no page of any layer group is decoded from low precision, and no cell leads from a low level into
    gpu.hi. GLM-5.2's class has no such layer group: its layout stays gpu.hi, gpu.lo, host.lo."""
    from cache_levels_helpers import _round_trip

    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    dtype = _cold_families()[family][2]
    sizes = dict(max_tokens=4096, host_bytes=3 << 30) if family.startswith("dsv4") else {}
    manager, method, _, _ = _build_cold(family, "level", {"cold_page_v2": True}, **sizes)
    try:
        native = manager.impl
        groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
        unread = [group for group in groups if not native.is_read_in_place_layer_group(group)]
        names = list(manager._level_plan.names)
        table = manager._cache_levels_rules["transition_matrix"]["table"]
        assert manager._cache_levels_rules["mode"] == "no_requant_cold_page"
        assert not any(row[0].startswith(("R dec", "P dec", "A dec", "B dec")) for row in table), (
            table
        )
        if not unread:
            assert names == ["gpu.hi", "gpu.lo", "host.lo"], names
            assert method.unread_share is None
            return
        assert names == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"], names
        assert table == [
            [".", "P enc", "T pack", "-"],
            ["-", ".", "-", "P copy"],
            ["R unpack", "-", ".", "-"],
            ["-", "R copy", "-", "."],
        ], table
        share = {row["level"]: row for row in manager._cache_levels_rules["shares"]}["host.hi"]
        assert share["source"] == "default of quantization_for_cold_page", share
        assert abs(share["share"] - method.unread_share) < 1e-6, (share, method.unread_share)
        for group in groups:
            holds = [bool(native.holds_layer_group(level, group)) for level in range(4)]
            if group in unread:
                assert holds == [True, False, True, False], (group, holds)
                assert native.pressure_target(0, group) == 2
            else:
                assert holds == [True, True, False, True], (group, holds)
                assert native.pressure_target(0, group) == 1
        rows = {row["layer_group"]: row for row in manager._cache_levels_rules["life_cycles"]}
        for group in unread:
            assert [(hop["from"], hop["to"]) for hop in rows[group]["route"]][0] == (
                "gpu.hi",
                "host.hi",
            )
            assert [hop["conversion"] for hop in rows[group]["returns"]] == ["lossless unpack"]
        result = _round_trip(manager, dtype)
        torch.cuda.synchronize()
        moved = [tuple(entry) for entry in native.get_level_counters()["moved"]]
        unread_moves = [entry for entry in moved if entry[2] in unread]
        assert any(entry[:2] == (0, 2) and entry[3] == "PRESSURE" for entry in unread_moves), moved
        assert any(entry[:2] == (2, 0) and entry[3] == "RETURN" for entry in unread_moves), moved
        assert not any(3 in entry[:2] or 1 in entry[:2] for entry in unread_moves), moved
        assert not any(entry[0] in (1, 3) and entry[1] == 0 for entry in moved), moved
        assert int(native.migration_op_pages()["DECODE_LOW"]) == 0
        for group in unread:
            ops = native.migration_op_pages(group)
            assert int(ops["ENCODE_LOW"]) == 0 and int(ops["DECODE_LOW"]) == 0, (group, dict(ops))
            assert int(ops["ENCODE_HIGH"]) > 0 and int(ops["DECODE_HIGH"]) > 0, (group, dict(ops))
        back = [key for key in result.returned if key[0] in unread]
        assert back, "no page of a layer group that skips gpu.lo came back"
        for key in back:
            assert torch.equal(result.returned[key], result.written[key]), key
    finally:
        manager.shutdown()
