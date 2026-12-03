# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: dense attention reads a low-precision GPU level through the configuration.

"If it cannot read, go through our staging": the default connection of dense attention is main's mixed-precision
staging. The base manager class ``KVCacheManagerV2`` attaches the dense staging reader when a low GPU level is
built, for every family whose attention runs inside main's staging context; so a dense K / V model, a dense model
with sliding-window layers and a dense MLA model get gpu.lo by naming a level method, and nothing else.

- the read guard of the conversion kernel (``convert_paged_kv``): a block that is in no level is not decoded from
  the page in front of the low pool; with a passing and a failing control;
- real manager classes built the way the executor builds them (``kv_cache_config.level_mix``): the policy moves
  blocks to gpu.lo, the real attention metadata stages every full-history layer inside main's staging context,
  and the staged rows of both levels are checked byte for byte; with the lossless format the staged tensor is
  the one a manager with one GPU level holds; sliding-window layers are never read in gpu.lo;
- a family whose attention does not run inside that context says so in ONE place (the class attribute
  ``level_mix_attention_enters_staging``, not inherited): its method is inactive, nothing is refused;
- "this layer is staged" rests on a FACT about the model's attention modules that the executor states (every
  module that owns an attention backend is main's ``Attention`` or ``MLA``), not on the reader existing: a
  model on the base class with a module outside the context is inactive; the reader keeps what it was
  attached on, and the attention metadata's per-step check asks that; the manager of a cross-attention
  cache gets no level method.

The Kimi K3 hybrid manager (its MLA layers through the same reader, its state layers never read in gpu.lo) is
tested on its real layer layout in ``test_level_mix_kimi_k3.py``; the three readers share one contract test,
``test_level_mix_reader_interface.py``.
"""

from types import SimpleNamespace

import pytest
import torch
from test_level_mix_reader_interface import _Dense, _nobody_may_ask_the_process, forget_variables

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_staging as lms
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts, LevelMixSettings
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import LevelMixReader, get_level_mix_reader
from tensorrt_llm.bindings import DataType

needs_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="the staging conversion kernel needs a Blackwell GPU",
)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    forget_variables(
        monkeypatch,
        (
            level_mix_switch.LEVEL_MIX_ENV,
            "TRTLLM_KV_LEVEL_MIX_READ",
            "TRTLLM_KV_LEVEL_MIX_CHECK",
            "TRTLLM_KV_LEVEL_MIX_POOL_SCRATCH",
            "TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS",
            wiring.LOW_FRACTION_ENV,
            wiring.TRACE_ENV,
        ),
    )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


# ---- the read guard of the conversion kernel ----------------------------------------------------------------------


def _unguarded_read_kernel(kernels):
    """The read direction of the conversion kernel as it was before the guard: a block without a high page is
    decoded from ``low[low_page]`` without testing ``low_page``. The failing control of the guard."""
    import cutlass
    import cutlass.cute as cute

    class UnguardedRead(kernels._PagedMixedPrecisionKV):
        @cute.kernel
        def convert_paged_kv(
            self,
            pool: cute.Tensor,
            low: cute.Tensor,
            high: cute.Tensor,
            tables: cute.Tensor,
            lengths: cute.Tensor,
            capacity: cutlass.Int32,
        ):
            thread, _, _ = cute.arch.thread_idx()
            block, request, _ = cute.arch.block_idx()
            blocks, _, _ = cute.arch.grid_dim()
            request = cutlass.Int64(request)
            groups = pool.shape[4] // self.codec.group_size
            rows_per_token = pool.shape[1] * pool.shape[3]
            pages_per_request = pool.shape[0] // lengths.shape[1]
            count = lengths[0, request]
            count = cutlass.min(count, capacity)
            total = count * (rows_per_token * groups)
            stride = cutlass.Int32(blocks) * 128
            for index in cutlass.range(cutlass.Int32(block) * 128 + thread, total, stride):
                group = index % groups
                row = index // groups
                head = row % pool.shape[3]
                kv = row // pool.shape[3] % pool.shape[1]
                position = row // rows_per_token
                view_page = request * pages_per_request + position // pool.shape[2]
                view_row = pool[view_page, kv, position % pool.shape[2], head, None]
                view_tile = cute.local_tile(view_row, (self.codec.group_size,), (group,))
                page = position // low.shape[2]
                offset = position % low.shape[2]
                low_page = cutlass.Int64(tables[0, request, page])
                high_page = cutlass.Int64(tables[1, request, page])
                if high_page >= 0:
                    high_row = high[high_page, kv, offset, head, None]
                    kernels._copy_native(
                        cute.local_tile(high_row, (self.codec.group_size,), (group,)), view_tile
                    )
                else:
                    self.codec.decode(low[low_page, kv, offset, head, None], group, view_tile)

    return UnguardedRead


@needs_blackwell
@pytest.mark.parametrize("low_dtype", ["nvfp4", "raw"])
def test_read_guard_and_its_negative_control(low_dtype):
    """Kernel level, read direction: a block that is in no level (both table entries -1) is not read: its rows
    of the staging copy keep what they held. Before the guard the kernel decoded ``low[-1]`` for it: the page
    in FRONT of the low pool, another owner's bytes, handed to attention as this request's history.

    Passing control: the guarded kernel (the product's); the block in level 0 next to it is staged. Failing
    control: the same call on the kernel without the guard writes the bytes of the page in front of the pool
    into the staging copy."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.base_dsl.dsl import BaseDSL
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from test_level_mix_staging import _bytes

    from tensorrt_llm._torch.attention.kernels.blackwell import mixed_precision_kv as kernels
    from tensorrt_llm._torch.kv_cache_compression import level_mix_row_codec as row_codec

    dtype, width, heads, tokens = torch.bfloat16, 64, 2, 32
    key = DataType.NVFP4 if low_dtype == "nvfp4" else kernels.LEVEL_MIX_RAW_ROWS
    row_bytes = row_codec.nvfp4_row_bytes(width) if low_dtype == "nvfp4" else width * 2
    generator = torch.Generator(device="cuda").manual_seed(9)
    # The staging copy of one request (two pages), holding a marker where nothing was staged.
    marker = torch.full((2, 2, tokens, heads, width), 7.0, device="cuda").to(dtype)
    pool = marker.clone()
    # Two pages of low pool with one page of another owner's memory in front: page -1 of the low pool.
    memory = torch.randint(
        1, 120, (3, 2, tokens, heads, row_bytes), generator=generator, dtype=torch.uint8, device="cuda"
    )
    low = memory[1:]
    high = torch.randn((2, 2, tokens, heads, width), generator=generator, device="cuda").to(dtype)
    # Block 0 is in NO level; block 1 is in level 0 (high page 0). 40 cached tokens: block 0 and 8 of block 1.
    tables = torch.tensor([[[-1, -1]], [[-1, 0]]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([[40], [40]], dtype=torch.int32, device="cuda")

    kernels.convert_mixed_precision_kv(False, 40, pool, low, high, tables, lengths, "NHD", low_dtype=key)
    torch.cuda.synchronize()
    # Guarded: nothing of the block in no level was staged; the block in level 0 was.
    assert torch.equal(_bytes(pool[0]), _bytes(marker[0])), "the guarded read staged a block that is in no level"
    assert torch.equal(_bytes(pool[1][:, :8]), _bytes(high[0][:, :8]))
    assert torch.equal(_bytes(pool[1][:, 8:]), _bytes(marker[1][:, 8:]))

    # Failing control: the same call on the kernel without the guard.
    pool.copy_(marker)
    codec = kernels._LOW_PRECISION_CODECS[key](pool.dtype, pool.shape[-1])
    pools = (pool, low.view(torch.uint8), high)
    fake_tensors = [
        cute.runtime.make_fake_tensor(
            from_dlpack(t).element_type, (cute.sym_int64(), *t.shape[1:]), t.stride(), assumed_align=16
        )
        for t in pools
    ]
    for t in (tables, lengths):
        fake_tensors.append(
            cute.runtime.make_fake_tensor(
                from_dlpack(t).element_type,
                (t.shape[0], *(cute.sym_int64() for _ in t.shape[1:])),
                tuple(cute.sym_int64() for _ in t.stride()),
                assumed_align=t.element_size(),
            )
        )
    with BaseDSL.enable_pyir():
        unguarded = cute.compile(
            _unguarded_read_kernel(kernels)(False, codec),
            *fake_tensors,
            cutlass.Int32(40),
            cutlass.Int32(40),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    unguarded(*pools, tables, lengths, 40, 40)
    torch.cuda.synchronize()
    assert not torch.equal(_bytes(pool[0]), _bytes(marker[0])), "the negative control did not read page -1"
    if low_dtype == "raw":
        # The lossless codec copies: the staging copy now holds the bytes of the page in front of the low pool.
        assert torch.equal(_bytes(pool[0]).reshape(-1), memory[0].reshape(-1))
    assert torch.equal(_bytes(pool[1][:, :8]), _bytes(high[0][:, :8]))


# ---- real manager classes, through the configuration --------------------------------------------------------------

# family (the builders of test_level_mix_families.py) -> the layers that are read in gpu.lo.
DENSE_FAMILIES = {
    "dense_fp8": [0, 1],  # dense K / V, FP8
    "dense_bf16": [0, 1],  # dense K / V, BF16
    "dense_fp16": [0, 1],  # dense K / V, FP16
    "dense_window": [1, 3],  # layers 0 and 2 have a 64-token sliding window (the Gemma 3 / GPT-OSS shape)
    "dense_per_layer_geometry": [1, 3],  # window layers with another head count and head dim (the Gemma 4 shape)
    "dense_mla_576": [0, 1],  # the dense MLA latent (DeepSeek-V3 style): key only, one head of 576
}


@needs_blackwell
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
@pytest.mark.parametrize("family", list(DENSE_FAMILIES))
def test_a_dense_family_reads_gpu_lo_through_the_configuration(family, low_format, monkeypatch):
    """The base manager class with ``level_mix: {mode: first_last_n}`` and nothing else: it attaches the dense
    staging reader itself; the policy moves the blocks outside the first 64 and the last 64 tokens to gpu.lo;
    a generation step's real attention metadata stages every full-history layer inside main's staging context
    and each staged block holds the bytes written (gpu.hi) or what the low format holds (gpu.lo: the bytes
    written for ``raw``, an independent decode of the page for ``nvfp4_rows``). Sliding-window layers are never
    read in gpu.lo and hold no page there. Nothing is pulled back into level 0 to be read.

    With the lossless format the staged tensor is the one a manager with ONE GPU level holds for the same
    bytes."""
    import test_level_mix_staging as helpers

    read_layers = DENSE_FAMILIES[family]
    world = _Dense(monkeypatch, low_format=low_format, family=family)
    plain = None
    try:
        manager, reader = world.manager, world.reader
        native = manager.impl
        assert type(manager) is KVCacheManagerV2 and isinstance(reader, lms.LevelMixStagingReader)
        assert isinstance(reader, LevelMixReader) and get_level_mix_reader(manager) is reader
        assert manager._level_mix_mover.reader is reader and reader.layout.low_format == low_format
        assert (reader.kind, reader.read_mode, sorted(reader.connections)) == ("staging", "convert", ["convert"])
        rules = manager._level_mix_rules
        assert (rules["mode"], rules["low_format"], rules["reasons"]) == ("first_last_n", low_format, [])
        assert rules["levels"] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
        # Which layers are read in gpu.lo: the full-history ones.
        layers = sorted(manager.layer_offsets)
        assert [layer for layer in layers if reader.reads_layer(layer)] == read_layers
        assert sorted(reader.layout.layers) == read_layers
        assert [manager.level_mix_layer_has_reader(layer) for layer in layers] == [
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
            assert group not in reader.layer_group_ids and not native.is_read_in_place_layer_group(group)
            assert all(int(slot) < 0 for slot in cache.get_in_place_page_indices(group))
        staged = {}
        level0_rows, level1_rows = world.read(staged_blocks=staged)
        assert (level0_rows, level1_rows) == (4 * world.block * len(read_layers), 4 * world.block * len(read_layers))
        counts = reader.read_counts()
        assert (counts["level0_rows"], counts["level1_rows"]) == (level0_rows, level1_rows)
        assert (counts["level0_blocks"], counts["level1_blocks"]) == (4 * len(read_layers), 4 * len(read_layers))
        ops = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
        assert ops.get("DECODE_LOW", 0) == 0 and ops.get("ENCODE_LOW", 0) > 0  # converted once, never pulled back
        state = manager._level_mix_mover.state()
        assert (state["read_kind"], state["read_requested"], state["read_taken"]) == ("staging", "convert", "convert")
        if low_format != "raw":
            return
        # The lossless format: a manager of the same class with ONE GPU level, holding the same bytes.
        plain = _Dense(monkeypatch, levels=False, family=family)
        assert plain.reader is None and plain.manager.impl.read_in_place_level is None
        _nobody_may_ask_the_process(monkeypatch)
        for layer in read_layers:
            for index in range(8):
                page = plain.blocks.pages(plain.request_id, layer)[index]
                assert page >= 0
                plain.blocks.view(layer)[page].copy_(world.blocks.written[world.request_id, layer, index])
        torch.cuda.synchronize()
        for (layer, index), staged_bytes in staged.items():
            single = helpers._bytes(plain.blocks.level0(plain.request_id, layer, index)).reshape(-1)
            assert staged_bytes.shape == single.shape and torch.equal(staged_bytes, single), (layer, index)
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


# ---- a family says in ONE place whether its attention enters the staging context -----------------------------------


class _OwnAttention(KVCacheManagerV2):
    """A family that brings attention code of its own and says nothing."""


class _Declared(KVCacheManagerV2):
    """A family that says its attention layers run inside main's staging context."""

    level_mix_attention_enters_staging = True


class _InheritsOnly(_Declared):
    """A subclass of a class that declared it: the declaration is not inherited."""


class _SaysNo(KVCacheManagerV2):
    level_mix_attention_enters_staging = False


def test_a_family_says_in_one_place_whether_its_attention_enters_the_staging():
    """``level_mix_attention_enters_staging`` on the manager class, in its own body: the default connection of
    dense attention is taken by the base class and by a class that says so; any other class has no reader, and
    a method that asks for a low GPU level is then INACTIVE (it runs with high-precision levels below the GPU),
    with one reason that names the declaration. Nothing is refused."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import MiniMaxM3KVCacheManagerV2
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaHybridCacheManagerV2,
    )

    facts = LevelMixFacts(
        kv_cache_config=SimpleNamespace(dtype="auto"), kv_dtype=DataType.FP8, attn_backend="TRTLLM"
    )

    def runs(cls, mode="first_last_n"):
        effective = wiring.effective_level_mix(LevelMixSettings(mode=mode), cls, facts)
        return effective.mode, effective.low_format, effective.reasons

    for cls in (KVCacheManagerV2, _Declared, KimiK3HybridCacheManager):
        assert lms.attention_enters_staging(cls), cls.__name__
    for cls in (KVCacheManagerV2, _Declared):
        assert cls.level_mix_gpu_lo_unsupported_reasons(facts) == []
        assert runs(cls) == ("first_last_n", "nvfp4_rows", ())
        assert runs(cls, "no_requant_cold_page")[:2] == ("no_requant_cold_page", "nvfp4_rows")
        formats = {fmt.name: fmt for fmt in cls.level_mix_low_formats(facts)}
        assert formats["nvfp4_rows"].readers == formats["raw"].readers == frozenset({"convert"})
    for cls in (_OwnAttention, _InheritsOnly, _SaysNo, MiniMaxM3KVCacheManagerV2):
        assert not lms.attention_enters_staging(cls), cls.__name__
        (reason,) = cls.level_mix_gpu_lo_unsupported_reasons(facts)
        assert cls.__name__ in reason and lms.STAGING_DECLARATION in reason
        assert "has no reader for a low-precision GPU level" in reason
        mode, low_format, reasons = runs(cls)
        assert (mode, low_format) == ("offload", None) and reason in reasons[0]
        assert all(not fmt.readers for fmt in cls.level_mix_low_formats(facts))
    # The hybrid base class and a hybrid model class that has not declared it: no reader either.
    for cls in (MambaHybridCacheManagerV2, NemotronHybridCacheManager):
        assert not lms.attention_enters_staging(cls)
        assert runs(cls)[:2] == ("offload", None)
    # The declaration is not a reader by itself: an attention backend that does not run on the staging copy.
    vanilla = LevelMixFacts(
        kv_cache_config=SimpleNamespace(dtype="auto"), kv_dtype=DataType.FP8, attn_backend="VANILLA"
    )
    assert wiring.effective_level_mix(LevelMixSettings(mode="first_last_n"), _Declared, vanilla).mode == "offload"


@needs_blackwell
def test_a_family_without_the_declaration_is_built_with_its_method_inactive(monkeypatch):
    """Real managers: a subclass that has not declared that its attention enters the staging context is built
    (never refused) with main's tiers, no level table and no reader; the same layout on the base class, with
    the same configuration, has its low GPU level."""
    import test_level_mix_families as families

    level_mix = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5)
    inactive = families._build("dense_own_attention", level_mix)
    try:
        rules = inactive._level_mix_rules
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == ("first_last_n", "offload", None)
        assert any(lms.STAGING_DECLARATION in reason for reason in rules["reasons"])
        assert rules["levels"] == ["gpu.hi", "host.hi"]
        assert inactive._level_mix_mover is None and not inactive.impl.has_level_table
        assert inactive.impl.read_in_place_level is None and get_level_mix_reader(inactive) is None
        assert not hasattr(inactive, "level_mix_reader")
    finally:
        inactive.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
    active = families._build("dense_fp8", level_mix)
    try:
        rules = active._level_mix_rules
        assert (rules["mode"], rules["low_format"]) == ("first_last_n", "nvfp4_rows")
        assert active.impl.read_in_place_level == 1 and get_level_mix_reader(active).kind == "staging"
    finally:
        active.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)


# ---- "staged" is a fact about the attention modules ---------------------------------------------------------------


def _module(cls, attribute="attn"):
    """A module of class ``cls`` (built without its constructor) that owns an attention backend object."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    setattr(module, attribute, AttentionBackend(0, num_heads=2, head_dim=64))
    return module


def _model(*modules):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(modules)
    return model


def test_the_fact_about_the_attention_modules():
    """``attention_modules_outside_staging``: main's ``Attention`` and ``MLA`` (whose ``_attn_impl`` /
    ``forward_impl`` enter the staging context) are inside; a subclass that brings its own such method, cross
    attention and a model's private attention module are outside and are named; a module without an attention
    backend is not looked at; something that is not a model is not judged (None)."""
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.cross_attention import CrossAttention
    from tensorrt_llm._torch.attention.mla import MLA

    class OwnImpl(Attention):
        def _attn_impl(self, *args, **kwargs):
            raise NotImplementedError

    class OwnForward(MLA):
        def forward_impl(self, *args, **kwargs):
            raise NotImplementedError

    class KeepsMains(Attention):
        pass

    class PrivateAttention(torch.nn.Module):
        pass

    inside = _model(_module(Attention), _module(MLA, "mqa"), _module(KeepsMains), torch.nn.Linear(2, 2))
    assert lms.attention_modules_outside_staging(inside) == ()
    assert lms.attention_modules_outside_staging(torch.nn.Linear(2, 2)) == ()
    outside = _model(
        _module(Attention),
        _module(OwnImpl),
        _module(OwnForward, "mqa"),
        _module(CrossAttention),
        _module(PrivateAttention, "attn_backend"),
    )
    assert lms.attention_modules_outside_staging(outside) == (
        "CrossAttention",
        "OwnForward",
        "OwnImpl",
        "PrivateAttention",
    )
    assert lms.attention_modules_outside_staging(SimpleNamespace()) is None
    assert lms.attention_modules_outside_staging(None) is None


def test_a_model_with_attention_outside_the_staging_context_is_inactive_on_the_base_class():
    """The start-up reason: on the BASE class (dense "by definition") the executor's fact decides. With a
    module outside the context the method is inactive (high-precision levels below the GPU), one reason names
    the module classes, nothing is refused. No module outside: active. Nobody looked (a manager built
    without an executor): not judged. A class that declares it in its own body keeps its own word."""
    def facts(outside):
        return LevelMixFacts(
            kv_cache_config=SimpleNamespace(dtype="auto"),
            kv_dtype=DataType.FP8,
            attn_backend="TRTLLM",
            attention_outside_staging=outside,
        )

    def runs(cls, outside):
        effective = wiring.effective_level_mix(LevelMixSettings(mode="first_last_n"), cls, facts(outside))
        return effective.mode, effective.low_format, effective.reasons

    for outside in (None, ()):
        assert KVCacheManagerV2.level_mix_gpu_lo_unsupported_reasons(facts(outside)) == []
        assert runs(KVCacheManagerV2, outside) == ("first_last_n", "nvfp4_rows", ())
    named = ("CrossAttention", "PrivateAttention")
    (reason,) = KVCacheManagerV2.level_mix_gpu_lo_unsupported_reasons(facts(named))
    assert "outside main's mixed-precision staging context (CrossAttention, PrivateAttention)" in reason
    assert "would read a block of the low GPU level as a level-0 block" in reason
    mode, low_format, reasons = runs(KVCacheManagerV2, named)
    assert (mode, low_format) == ("offload", None) and reason in reasons[0]
    # A class that says it in its own body: its own word about its own model.
    assert _Declared.level_mix_gpu_lo_unsupported_reasons(facts(named)) == []
    assert runs(_Declared, named)[:2] == ("first_last_n", "nvfp4_rows")
    # On what the statement rests, as the reader keeps it.
    assert lms._staged_by(KVCacheManagerV2, None) == "unchecked"
    assert lms._staged_by(KVCacheManagerV2, ()) == "executor"
    assert lms._staged_by(KVCacheManagerV2, named) == ""
    assert lms._staged_by(_Declared, named) == "class" == lms._staged_by(_Declared, None)


@needs_blackwell
def test_real_managers_follow_the_fact_about_the_attention_modules(monkeypatch):
    """Real base-class managers built the way the executor builds them, with the fact in the executor's
    deployment facts. No module outside the context: gpu.lo, a staging reader that says ``staged_by ==
    "executor"``. A module outside: built with main's tiers (never refused), one reason, no reader."""
    import test_level_mix_families as families

    level_mix = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5)

    def build(outside):
        monkeypatch.setattr(
            families,
            "LevelMixFacts",
            lambda **fields: LevelMixFacts(attention_outside_staging=outside, **fields),
        )
        return families._build("dense_fp8", level_mix)

    active = build(())
    try:
        reader = get_level_mix_reader(active)
        assert active.impl.read_in_place_level == 1 and reader.kind == "staging" and reader.staged_by == "executor"
    finally:
        active.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
    inactive = build(("PrivateAttention",))
    try:
        rules = inactive._level_mix_rules
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == ("first_last_n", "offload", None)
        assert any("PrivateAttention" in reason for reason in rules["reasons"])
        assert rules["levels"] == ["gpu.hi", "host.hi"]
        assert inactive._level_mix_mover is None and inactive.impl.read_in_place_level is None
        assert get_level_mix_reader(inactive) is None and not hasattr(inactive, "level_mix_reader")
    finally:
        inactive.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)


@needs_blackwell
def test_the_step_check_asks_the_fact_the_reader_was_attached_on(monkeypatch):
    """``AttentionMetadata._check_level_mix_read``: a layer group counts as read through the staging because of
    the fact the reader was attached on (``staged_by``), not because a staging reader exists. With the fact a
    step over blocks in gpu.lo prepares; on a reader whose fact does not hold the same step is refused at its
    first block in gpu.lo, before anything is read."""
    world = _Dense(monkeypatch, seed=7)
    try:
        reader = world.reader
        assert reader.staged_by == "unchecked"  # this harness builds the manager without an executor
        level0_rows, level1_rows = world.read()
        assert level0_rows > 0 and level1_rows > 0
        reader.staged_by = ""
        with pytest.raises(RuntimeError, match="this attention path has no reader for that level"):
            world.metadata().prepare()
        reader.staged_by = "executor"
        level0_rows, level1_rows = world.read()
        assert level0_rows > 0 and level1_rows > 0
    finally:
        world.close(monkeypatch)


@needs_blackwell
def test_the_manager_of_a_cross_attention_cache_gets_no_level_method():
    """The executor builds the cross-attention cache with the model's manager class, the model's configuration
    and no codec provider. With a level method configured it keeps main's cache levels (before: refused, "no
    cold-page codec provider was passed"); the self-attention manager of the same configuration has gpu.lo."""
    import test_level_mix_families as families

    level_mix = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5)
    target = families._build("dense_fp8", level_mix)
    cross = None
    try:
        assert target.impl.read_in_place_level == 1
        cross = families._build_dense(families._kv(level_mix), None, kv_cache_type=families.CacheType.CROSS)
        assert cross._level_mix is None and cross._level_mix_effective is None and cross._level_mix_mover is None
        assert cross.impl.read_in_place_level is None and not cross.impl.has_level_table
        assert get_level_mix_reader(cross) is None
        # The target keeps its levels and its switch.
        assert level_mix_switch.low_gpu_level_requested() and target._level_mix_mover is not None
    finally:
        if cross is not None:
            cross.shutdown()
        target.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
