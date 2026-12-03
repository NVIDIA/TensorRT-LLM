# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: dense attention reads a low-precision GPU level through main's mixed-precision staging.

The read guard of the conversion kernel (a block in no level is not decoded from the page in front of the low pool);
real dense manager classes built through the configuration, whose policy moves blocks to gpu.lo and whose real
attention metadata (TRTLLM and FlashInfer) stages every full-history layer with the rows of both levels, byte for byte;
a model whose attention modules run outside the staging context gets no gpu.lo; the manager of a cross-attention
cache gets no level method."""

import pytest
import torch
from cache_levels_helpers import (
    _Dense,
    clean_level_state,  # noqa: F401  (clean_level_state: autouse)
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import staging as lms
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
    CacheLevelsReader,
    get_cache_levels_reader,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts
from tensorrt_llm.bindings import DataType

needs_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="the staging conversion kernel needs a Blackwell GPU",
)


# ---- the read guard of the conversion kernel ----------------------------------------------------------------------


@needs_blackwell
@pytest.mark.parametrize("low_dtype", ["nvfp4", "raw"])
def test_read_guard(low_dtype):
    """Kernel level, read direction: a block that is in no level (both table entries -1) is not read: its rows
    of the staging copy keep what they held (not the page in front of the low pool); the block in level 0 next
    to it is staged."""
    from cache_levels_helpers import _bytes

    from tensorrt_llm._torch.attention.kernels.blackwell import mixed_precision_kv as kernels
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import rows as row_codec

    dtype, width, heads, tokens = torch.bfloat16, 64, 2, 32
    key = DataType.NVFP4 if low_dtype == "nvfp4" else kernels.CACHE_LEVELS_RAW_ROWS
    row_bytes = row_codec.nvfp4_row_bytes(width) if low_dtype == "nvfp4" else width * 2
    generator = torch.Generator(device="cuda").manual_seed(9)
    # The staging copy of one request (two pages), holding a marker where nothing was staged.
    marker = torch.full((2, 2, tokens, heads, width), 7.0, device="cuda").to(dtype)
    pool = marker.clone()
    # Two pages of low pool with one page of another owner's memory in front: page -1 of the low pool.
    memory = torch.randint(
        1,
        120,
        (3, 2, tokens, heads, row_bytes),
        generator=generator,
        dtype=torch.uint8,
        device="cuda",
    )
    low = memory[1:]
    high = torch.randn((2, 2, tokens, heads, width), generator=generator, device="cuda").to(dtype)
    # Block 0 is in NO level; block 1 is in level 0 (high page 0). 40 cached tokens: block 0 and 8 of block 1.
    tables = torch.tensor([[[-1, -1]], [[-1, 0]]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([[40], [40]], dtype=torch.int32, device="cuda")

    kernels.convert_mixed_precision_kv(
        False, 40, pool, low, high, tables, lengths, "NHD", low_dtype=key
    )
    torch.cuda.synchronize()
    # Guarded: nothing of the block in no level was staged; the block in level 0 was.
    assert torch.equal(_bytes(pool[0]), _bytes(marker[0])), (
        "the guarded read staged a block that is in no level"
    )
    assert torch.equal(_bytes(pool[1][:, :8]), _bytes(high[0][:, :8]))
    assert torch.equal(_bytes(pool[1][:, 8:]), _bytes(marker[1][:, 8:]))


# ---- real manager classes, through the configuration --------------------------------------------------------------

# family (the builders of cache_levels_helpers.FAMILY_BUILDERS) -> the layers that are read in gpu.lo.
DENSE_FAMILIES = {
    "dense_fp8": [0, 1],  # dense K / V, FP8
    "dense_bf16": [0, 1],  # dense K / V, BF16
    "dense_fp16": [0, 1],  # dense K / V, FP16
    "dense_window": [
        1,
        3,
    ],  # layers 0 and 2 have a 64-token sliding window (the Gemma 3 / GPT-OSS shape)
    "dense_per_layer_geometry": [
        1,
        3,
    ],  # window layers with another head count and head dim (the Gemma 4 shape)
    "dense_mla_576": [0, 1],  # the dense MLA latent (DeepSeek-V3 style): key only, one head of 576
}


@needs_blackwell
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
@pytest.mark.parametrize("family", list(DENSE_FAMILIES))
def test_a_dense_family_reads_gpu_lo_through_the_configuration(family, low_format, monkeypatch):
    """The base manager class with ``cache_levels: {mode: first_last_n}`` and nothing else: it attaches the dense
    staging reader itself; the policy moves the blocks outside the first 64 and the last 64 tokens to gpu.lo;
    a generation step's real attention metadata stages every full-history layer inside main's staging context
    and each staged block holds the bytes written (gpu.hi) or what the low format holds (gpu.lo: the bytes
    written for ``raw``, an independent decode of the page for ``nvfp4_rows``). Sliding-window layers are never
    read in gpu.lo and hold no page there. Nothing is pulled back into level 0 to be read.

    With the lossless format the staged tensor is the one a manager with ONE GPU level holds for the same
    bytes."""
    import cache_levels_helpers as helpers

    read_layers = DENSE_FAMILIES[family]
    world = _Dense(monkeypatch, low_format=low_format, family=family)
    plain = None
    try:
        manager, reader = world.manager, world.reader
        native = manager.impl
        assert type(manager) is KVCacheManagerV2 and isinstance(
            reader, lms.CacheLevelsStagingReader
        )
        assert isinstance(reader, CacheLevelsReader) and get_cache_levels_reader(manager) is reader
        assert (
            manager._cache_levels_mover.reader is reader and reader.layout.low_format == low_format
        )
        assert (reader.kind, reader.read_mode, sorted(reader.connections)) == (
            "staging",
            "convert",
            ["convert"],
        )
        rules = manager._cache_levels_rules
        assert (rules["mode"], rules["low_format"], rules["reasons"]) == (
            "first_last_n",
            low_format,
            [],
        )
        assert rules["levels"] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
        # Which layers are read in gpu.lo: the full-history ones.
        layers = sorted(manager.layer_offsets)
        assert [layer for layer in layers if reader.reads_layer(layer)] == read_layers
        assert sorted(reader.layout.layers) == read_layers
        assert [manager.cache_levels_layer_has_reader(layer) for layer in layers] == [
            layer in read_layers for layer in layers
        ]
        # The blocks of the prompt (8 blocks of 32 tokens) outside the first 64 and the last 64 tokens moved.
        expected = [-1, -1, 0, 0, 0, 0, -1, -1]
        for layer in read_layers:
            assert [min(slot, 0) for slot in world.in_low(layer)] == expected, layer
        cache = manager.kv_cache_map[world.request_id]
        for layer in layers:
            if layer in read_layers:
                continue
            # A sliding-window layer: its layer group is not read in gpu.lo and no page of it is there.
            group = world.group_of(layer)
            assert group not in reader.layer_group_ids and not native.is_read_in_place_layer_group(
                group
            )
            assert all(int(slot) < 0 for slot in cache.get_in_place_page_indices(group))
        staged = {}
        level0_rows, level1_rows = world.read(staged_blocks=staged)
        assert (level0_rows, level1_rows) == (
            4 * world.block * len(read_layers),
            4 * world.block * len(read_layers),
        )
        counts = reader.read_counts()
        assert (counts["level0_rows"], counts["level1_rows"]) == (level0_rows, level1_rows)
        assert (counts["level0_blocks"], counts["level1_blocks"]) == (
            4 * len(read_layers),
            4 * len(read_layers),
        )
        ops = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
        assert (
            ops.get("DECODE_LOW", 0) == 0 and ops.get("ENCODE_LOW", 0) > 0
        )  # converted once, never pulled back
        state = manager._cache_levels_mover.state()
        assert (state["read_kind"], state["read_requested"], state["read_taken"]) == (
            "staging",
            "convert",
            "convert",
        )
        if low_format != "raw":
            return
        # The lossless format: a manager of the same class with ONE GPU level, holding the same bytes.
        plain = _Dense(monkeypatch, levels=False, family=family)
        assert plain.reader is None and plain.manager.impl.read_in_place_level is None
        for layer in read_layers:
            for index in range(8):
                page = plain.blocks.pages(plain.request_id, layer)[index]
                assert page >= 0
                plain.blocks.view(layer)[page].copy_(
                    world.blocks.written[world.request_id, layer, index]
                )
        torch.cuda.synchronize()
        for (layer, index), staged_bytes in staged.items():
            single = helpers._bytes(plain.blocks.level0(plain.request_id, layer, index)).reshape(-1)
            assert staged_bytes.shape == single.shape and torch.equal(staged_bytes, single), (
                layer,
                index,
            )
        assert len(staged) == 8 * len(read_layers)
    finally:
        if plain is not None:
            plain.close(monkeypatch)
        world.close(monkeypatch)


@needs_blackwell
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
def test_the_flashinfer_backend_reads_gpu_lo_through_the_same_reader(low_format, monkeypatch):
    """The FlashInfer attention backend on the same manager: its metadata builds main's staging copy from the
    manager's reader too, and the staged rows of both levels are the bytes written (gpu.hi) or what the low
    format holds (gpu.lo)."""
    from tensorrt_llm._torch.attention.backends.flashinfer import FlashInferAttention

    world = _Dense(monkeypatch, low_format=low_format, family="dense_fp8")
    try:
        level0_rows, level1_rows = world.read(world.metadata(FlashInferAttention))
        assert (level0_rows, level1_rows) == (4 * world.block * 2, 4 * world.block * 2)
        counts = world.reader.read_counts()
        assert (counts["level0_rows"], counts["level1_rows"]) == (level0_rows, level1_rows)
        assert world.reader.read_taken() == "convert"
    finally:
        world.close(monkeypatch)


# ---- "staged" is a fact about the attention modules ---------------------------------------------------------------


@needs_blackwell
def test_real_managers_follow_the_fact_about_the_attention_modules(monkeypatch):
    """Real base-class managers built the way the executor builds them, with the fact in the executor's
    deployment facts. No module outside the context: gpu.lo, a staging reader that says ``staged_by ==
    "executor"``. A module outside: built with main's tiers (never refused), one reason, no reader."""
    import cache_levels_helpers as families

    cache_levels = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5)

    def build(outside):
        monkeypatch.setattr(
            families,
            "CacheLevelsFacts",
            lambda **fields: CacheLevelsFacts(attention_outside_staging=outside, **fields),
        )
        return families._build("dense_fp8", cache_levels)

    active = build(())
    try:
        reader = get_cache_levels_reader(active)
        assert (
            active.impl.read_in_place_level == 1
            and reader.kind == "staging"
            and reader.staged_by == "executor"
        )
    finally:
        active.shutdown()
        cache_levels_switch.new_executor()
    inactive = build(("PrivateAttention",))
    try:
        rules = inactive._cache_levels_rules
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == (
            "first_last_n",
            "offload",
            None,
        )
        assert any("PrivateAttention" in reason for reason in rules["reasons"])
        assert rules["levels"] == ["gpu.hi", "host.hi"]
        assert inactive._cache_levels_mover is None and inactive.impl.read_in_place_level is None
        assert get_cache_levels_reader(inactive) is None and not hasattr(
            inactive, "cache_levels_reader"
        )
    finally:
        inactive.shutdown()
        cache_levels_switch.new_executor()


@needs_blackwell
def test_the_manager_of_a_cross_attention_cache_gets_no_level_method():
    """The executor builds the cross-attention cache with the model's manager class, the model's configuration
    and no codec provider. With a level method configured it keeps main's cache levels (before: refused, "no
    cold-page codec provider was passed"); the self-attention manager of the same configuration has gpu.lo."""
    import cache_levels_helpers as families

    cache_levels = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5)
    target = families._build("dense_fp8", cache_levels)
    cross = None
    try:
        assert target.impl.read_in_place_level == 1
        cross = families._build_dense(
            families._dense_kv(cache_levels), None, kv_cache_type=families.CacheType.CROSS
        )
        assert (
            cross._cache_levels is None
            and cross._cache_levels_effective is None
            and cross._cache_levels_mover is None
        )
        assert cross.impl.read_in_place_level is None and not cross.impl.has_level_table
        assert get_cache_levels_reader(cross) is None
        # The target keeps its levels and its switch.
        assert target._cache_levels.has_low_gpu_level and target._cache_levels_mover is not None
    finally:
        if cross is not None:
            cross.shutdown()
        target.shutdown()
        cache_levels_switch.new_executor()
