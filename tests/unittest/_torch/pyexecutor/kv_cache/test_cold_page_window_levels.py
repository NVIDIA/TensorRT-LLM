# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cold-page method of the cache levels with its first N / last N window, on real managers.

Main's cold-page window (``kv_cache_compression_config: {algorithm: quantization_for_cold_page,
mixed_precision_first_n, mixed_precision_last_n}``) run through the level path (``kv_cache_config.level_mix:
{mode: cold_page}``): the levels gpu.hi, host.hi, host.lo; under memory pressure a block of the kept head or
tail leaves the GPU as it is (gpu.hi -> host.hi) and every other block is quantized (gpu.hi -> host.lo); they
come back by a copy and by a decode; every block is in exactly one level. Real ``DSACacheManagerV2`` (GLM-5.2's
manager) and ``DeepseekV4CacheManager``, driven the way the executor drives them: the scheduler's side of a
step, ``method.prepare_resources``, the forward (known bytes written into the level-0 pages), the manager's own
update, ``method.update_resources``; ``method.free_resources`` before the manager frees a request.

"As it is" in host.hi is shown by where the page is (its level, the bytes of a page there, the conversion
counters: a lossless pack, no encode) and by the bytes when it is back in gpu.hi, compared with what was
written; a host level has no view to read. The rule and the matrix without a manager:
``kv_cache_compression/test_cold_page_window.py``.

The tests that need a page to carry its own pressure target are skipped on a native build without it
(``notes/cpw/feat-page-pressure-target.md``).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    INDEX_BYTES,
    LATENT,
    LAYERS,
    _context_batch,
    _dsa_manager,
    _generation_batch,
    _prefill_chunk,
    _random_fp8,
    _request,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_dsv4_record_codec as dsv4_codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods.cold_page import ColdPage
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods.level_method import ManagerEvents
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig, KvCacheConfig, TorchLlmArgs
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
#: Whether the installed native manager lets a page carry its own pressure target.
NATIVE_MARKS = hasattr(kv._KVCache, "set_block_pressure_target") and hasattr(kv.TransitionKind, "PAGE_PRESSURE")
needs_marks = pytest.mark.skipif(
    not NATIVE_MARKS, reason="the installed native KV cache manager has no page pressure target (PAGE_PRESSURE)"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
FIRST_N = LAST_N = 64  # two blocks of 32 tokens each
GPU_HI, HOST_HI, HOST_LO = 0, 1, 2
COLD_PAGE = {"mode": "cold_page"}
HIGH_PAGE = LAYERS * BLOCK * (LATENT + INDEX_BYTES)  # bytes of a block of the DSA manager in gpu.hi and host.hi
RECORD_PAGE = LAYERS * BLOCK * (codec.RECORD_BYTES + INDEX_BYTES)  # and as fp8rope records in host.lo
#: Rows = from, columns = to: the matrix of the method with the window (T = memory pressure for a page that
#: carries that level as its own pressure target).
TABLE = [
    [".", "T pack", "P enc"],
    ["R unpack", ".", "-"],
    ["R dec", "-", "."],
]


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _kv(level_mix=COLD_PAGE, max_tokens=1536, host_bytes=96 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(max_tokens=max_tokens, host_cache_size=host_bytes, level_mix=level_mix, **fields)


def _window_config(first_n=FIRST_N, last_n=LAST_N, **options):
    return ColdPageQuantizationCompressionConfig(
        mixed_precision_first_n=first_n, mixed_precision_last_n=last_n, **options
    )


def _window_method(first_n=FIRST_N, last_n=LAST_N, provider=None):
    """What the executor's builder makes of main's window on the cold-page layout: the method object, carrying
    the model family's codec provider (``KvCacheCreator._create_kv_cache_compression_manager``)."""
    method = ColdPage(_window_config(first_n, last_n))
    method.codec_provider = provider if provider is not None else codec.LevelMixRecordCodecProvider()
    return method


def _built(kv_cache_config, method, build=_dsa_manager, **options):
    """The manager built with the method as its ``cold_page_codec_provider``, then main's bind."""
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    manager = build(kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **options)
    try:
        method.bind_kv_cache_managers(manager)
    except BaseException:
        manager.shutdown()
        raise
    return manager


def _engine():
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=None, quant_config=None)),
    )


def _scope(manager):
    return kv.ReuseScope(lora_id=None, salt=manager._derive_reuse_salt(None))


def _tree(manager, tokens, group):
    """Page information of the reuse tree along the match of a prompt: ``(matched tokens, {field: array})``."""
    matched, info = manager.impl.get_reuse_page_info(_scope(manager), list(tokens), int(group))
    return int(matched), {name: np.asarray(values) for name, values in info.items()}


def _pool_group(manager, level, group):
    return int(manager.impl.get_life_cycle_pool_group_indices(CacheLevel(level))[group])


def _pages(manager, level, group, field="total"):
    stats = manager.impl.get_storage_statistics(CacheLevel(level))[_pool_group(manager, level, group)]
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
        self.tables = codec._Tables(torch.device("cuda"))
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
            assert slots[block] >= 0, f"request {request_id} block {block} is new and has no level-0 page"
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
                (self.latent_page(slots[block], layer).clone(), self.index_page(slots[block], layer).clone())
                for layer in range(LAYERS)
            ]
        return result

    def round_trip(self, latent):
        """What a block holds after it was quantized into fp8rope records and decoded."""
        return codec.decode_records(codec.encode_records(latent, self.tables), self.tables)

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
    return np.asarray(manager.kv_cache_map[request_id].get_page_info(int(group))["pressure_target"]).tolist()


# ---- configuration -> the object -> the builder (no page moves) -------------------------------------------------


def _args(compression, level_mix=COLD_PAGE):
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=_kv(level_mix, max_tokens=16384, host_bytes=1 << 20, use_kv_cache_manager_v2=True),
        kv_cache_compression_config=compression,
    )


def _creator(args, manager_cls, kv_dtype):
    """``KvCacheCreator`` as far as it decides the levels and builds the compression manager."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts

    kv_cache_config, config = args.kv_cache_config, args.kv_cache_compression_config
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)  # KvCacheCreator.__init__
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=config, attn_backend="TRTLLM")
    creator._model_engine = _engine()
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._kv_cache_manager_cls = manager_cls
    creator._level_mix_effective = None
    if level_mix_switch.level_mix_enabled():
        facts = LevelMixFacts(
            kv_cache_config=kv_cache_config, kv_dtype=kv_dtype, attn_backend="TRTLLM", compression_config=config
        )
        creator._level_mix_effective = wiring.export_effective_level_mix(kv_cache_config, manager_cls, facts)
    return creator


@needs_gpu
def test_the_builder_makes_the_cold_page_method_of_mains_window():
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.nvfp4_quantization import (
        Nvfp4ColdPageQuantizationCompression,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings import DataType

    window = {"algorithm": "quantization_for_cold_page", "mixed_precision_first_n": 64, "mixed_precision_last_n": 96}
    # Main's fields, main's class; kv_cache_config.level_mix is untouched by it.
    args = _args(window)
    config = args.kv_cache_compression_config
    assert type(config) is ColdPageQuantizationCompressionConfig and config.mixed_precision_high_window == (64, 96)
    assert args.kv_cache_config.level_mix.mode == "cold_page" and args.kv_cache_config.level_mix.policy is None

    # GLM-5.2's manager (FP8: its low-precision pages are the fp8rope records of its own codec). The window is
    # the method's; the codec is the family's.
    creator = _creator(args, DSACacheManagerV2, DataType.FP8)
    assert creator._level_mix_effective.mode == "cold_page" and creator._level_mix_effective.low_format == "fp8rope"
    method = creator._create_kv_cache_compression_manager(args.kv_cache_config)
    assert type(method) is ColdPage and method.config is config and (method.first_n, method.last_n) == (64, 96)
    family = method.codec_provider
    assert isinstance(family, codec.LevelMixRecordCodecProvider)
    assert getattr(family, "mixed_precision_high_window", None) is None and method.mixed_precision_high_window is None
    assert getattr(family, wiring.ATTN_BACKEND_ATTRIBUTE) == "TRTLLM"
    # One method object per build (the estimation one is shut down); the family's provider is built once.
    second = creator._create_kv_cache_compression_manager(args.kv_cache_config)
    assert type(second) is ColdPage and second is not method and second.codec_provider is family

    # main's routing (build_managers), with the two manager constructors replaced: handed to the target and the
    # draft manager as codec provider AND registered as the executor's compression manager.
    creator._cache_transceiver_config = None
    creator._skip_est = False
    creator._max_seq_len = 1024
    creator._kv_cache_config = args.kv_cache_config
    creator._kv_connector_manager = None
    creator._is_kv_cache_manager_v2 = True
    creator._fp8_ctx_mla_kv_len_cap = None
    creator._remote_donor = None
    creator._is_encoder_decoder = MagicMock(return_value=False)
    creator._should_create_separate_draft_kv_cache = MagicMock(return_value=True)
    creator._joint_reuse_supported = MagicMock(return_value=False)
    creator._needs_gpu_kv_cache_budget_split = MagicMock(return_value=False)
    creator._split_kv_cache_budget_for_draft = MagicMock(
        return_value=(args.kv_cache_config, args.kv_cache_config)
    )
    creator._warn_if_admitted_concurrency_outruns_graph_capture = MagicMock()
    creator._model_engine.attn_runtime_features = SimpleNamespace(chunked_prefill=False)
    creator._create_kv_cache_manager = MagicMock(return_value=SimpleNamespace())
    creator._create_one_model_draft_kv_cache_manager = MagicMock(return_value=object())
    resources = {}
    creator.build_managers(resources)
    built = resources[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER]
    assert type(built) is ColdPage and built.codec_provider is family
    assert creator._create_kv_cache_manager.call_args.kwargs["cold_page_codec_provider"] is built
    assert creator._create_one_model_draft_kv_cache_manager.call_args.kwargs["cold_page_codec_provider"] is built

    # An option of main's NVFP4 codec on a family whose levels take another codec: refused as before, with
    # and without the window.
    with pytest.raises(ValueError, match="cannot be combined with kv_cache_compression_config"):
        _creator(_args({**window, "skip_rope_quantization": True}), DSACacheManagerV2, DataType.FP8)
    with pytest.raises(ValueError, match="cannot be combined with kv_cache_compression_config"):
        _creator(
            _args({"algorithm": "quantization_for_cold_page", "skip_rope_quantization": True}),
            DSACacheManagerV2,
            DataType.FP8,
        )
    # Both window fields 0 and no option: the plain cold page, which the cold-page layout is; the pages are
    # the family's (no method object).
    creator = _creator(_args({"algorithm": "quantization_for_cold_page"}), DSACacheManagerV2, DataType.FP8)
    assert creator._level_mix_effective.mode == "cold_page" and creator._level_mix_effective.low_format == "fp8rope"
    plain = creator._create_kv_cache_compression_manager(_args({"algorithm": "quantization_for_cold_page"}).kv_cache_config)
    assert isinstance(plain, codec.LevelMixRecordCodecProvider) and not getattr(type(plain), "is_level_method", False)

    # A plain KV cache: its low-precision pages are main's NVFP4 pages, written by main's codec with the
    # user's options; the window is taken out of what the codec is built from.
    plain_args = _args({**window, "skip_rope_quantization": True})
    creator = _creator(plain_args, KVCacheManagerV2, DataType.BF16)
    assert creator._level_mix_effective.low_format == "cold_page_blob"
    method = creator._create_kv_cache_compression_manager(plain_args.kv_cache_config)
    assert type(method) is ColdPage and (method.first_n, method.last_n) == (64, 96)
    provider = method.codec_provider
    assert isinstance(provider, Nvfp4ColdPageQuantizationCompression)
    assert provider.mixed_precision_high_window is None and provider.config.skip_rope_quantization is True
    assert plain_args.kv_cache_compression_config.mixed_precision_high_window == (64, 96)  # not written

    # Without the window the cold-page layout has no method object: the codec provider, as before.
    no_window = _args({"algorithm": "quantization_for_cold_page"})
    creator = _creator(no_window, KVCacheManagerV2, DataType.BF16)
    provider = creator._create_kv_cache_compression_manager(no_window.kv_cache_config)
    assert isinstance(provider, Nvfp4ColdPageQuantizationCompression)
    assert not getattr(type(provider), "is_level_method", False)

    # NO LEVEL CONFIGURATION: main, unchanged. The provider is main's and carries the window itself, so the
    # manager builds main's high layers.
    main_args = _args(window, level_mix=None)
    assert main_args.kv_cache_config.level_mix is None
    creator = _creator(main_args, DSACacheManagerV2, DataType.FP8)
    assert not level_mix_switch.level_mix_enabled() and creator._level_mix_effective is None
    provider = creator._create_kv_cache_compression_manager(main_args.kv_cache_config)
    assert isinstance(provider, Nvfp4ColdPageQuantizationCompression) and provider.config is main_args.kv_cache_compression_config
    assert provider.mixed_precision_high_window == (64, 96) and not provider.uses_iteration_lifecycle
    assert creator._cold_page_codec_provider_built and not getattr(type(provider), "is_level_method", False)


@needs_gpu
def test_what_stays_refused():
    # Mode cold_page with a high-precision host level and no window: nothing would ever go there.
    kv_cache_config = _kv({"mode": "cold_page", "host_lo_fraction": 0.75})
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    with pytest.raises(ValueError, match="fills only with its first N / last N window"):
        _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    # A codec provider that still carries main's window (a manager built with main's provider and a level
    # layout): the levels do not know main's high layers.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    kv_cache_config = _kv()
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    provider = codec.LevelMixRecordCodecProvider()
    provider.mixed_precision_high_window = (64, 64)
    with pytest.raises(NotImplementedError, match="mixed_precision_first_n / last_n"):
        _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=provider)
    # The method object on another layout of the levels (a low GPU level; the executor never builds this: it
    # makes the object only for the cold-page layout): its pressure cell gpu.hi -> host.lo leaves the low GPU
    # level without a behaviour that fills it, and the manager refuses the matrix.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    kv_cache_config = _kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5})
    with pytest.raises(ValueError, match="no behaviour defines a move into it|needs level"):
        _built(kv_cache_config, _window_method())


# ---- the levels and the matrix of a real manager ---------------------------------------------------------------


def _dsv4_manager(kv_cache_config, cold_page_codec_provider):
    """The DeepSeek-V4 manager of ``test_level_mix_modes._dsv4_manager`` (three layers: a sliding-window layer,
    a ratio-4 and a ratio-128 compressed layer; blocks of 128 tokens), with a given configuration."""
    from test_level_mix_modes import RATIOS, ROW, TOKENS

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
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


def _dsv4_built(method, level_mix=COLD_PAGE, max_tokens=4096, host_bytes=3 << 30):
    """A ``DeepseekV4CacheManager`` with the cold-page layout and the method as its codec provider, bound."""
    kv_cache_config = _kv(level_mix, max_tokens=max_tokens, host_bytes=host_bytes, event_buffer_max_size=0)
    return _built(kv_cache_config, method, build=_dsv4_manager)


def _check_levels_and_matrix(manager, method):
    native = manager.impl
    mover = manager._level_mix_mover
    assert manager._level_method is method and mover.reader is None and native.read_in_place_level is None
    assert mover.level_names == ("gpu.hi", "host.hi", "host.lo")
    assert [native.cache_precision(CacheLevel(level)).name for level in range(3)] == ["HIGH", "HIGH", "LOW"]
    # The matrix of the plan, and the same matrix in the native manager, cell by cell.
    assert manager._level_plan.matrix.rows() == TABLE
    assert method.kv.matrix.rows() == TABLE
    kinds = [[native.transition(CacheLevel(src), CacheLevel(dst))[0].name for dst in range(3)] for src in range(3)]
    assert kinds == [
        ["FORBIDDEN", "PAGE_PRESSURE", "PRESSURE"],
        ["RETURN", "FORBIDDEN", "FORBIDDEN"],
        ["RETURN", "FORBIDDEN", "FORBIDDEN"],
    ]
    ops = {
        (src, dst): native.transition(CacheLevel(src), CacheLevel(dst))[1].name
        for src, dst in ((0, 1), (0, 2), (1, 0), (2, 0))
    }
    assert ops == {(0, 1): "ENCODE_HIGH", (0, 2): "ENCODE_LOW", (1, 0): "DECODE_HIGH", (2, 0): "DECODE_LOW"}
    # The pressure successor of gpu.hi is the LOW chain; host.hi is the destination of the marked pages.
    successors = [native.eviction_successor(CacheLevel(level)) for level in range(3)]
    assert [None if level is None else int(level) for level in successors] == [HOST_LO, None, None]
    assert [int(level) for level in native.pressure_targets(CacheLevel(0))] == [HOST_LO, HOST_HI]
    # The start-up record carries the same table.
    record = manager._level_mix_rules
    assert record["levels"] == ["gpu.hi", "host.hi", "host.lo"] and record["mode"] == "cold_page"
    assert record["transition_matrix"]["table"] == TABLE
    # host.hi holds only the layer groups the method marks: attention with full history.
    kinds_of = {row["layer_group"]: row["kind"] for row in wiring.layer_group_kinds(manager)}
    full = sorted(group for group, kind in kinds_of.items() if kind == "full history")
    assert full and method._marked_groups == full
    for group, kind in kinds_of.items():
        assert bool(native.holds_layer_group(CacheLevel(HOST_HI), group)) == (kind == "full history"), (group, kind)
        if kind != "state":
            assert native.holds_layer_group(CacheLevel(GPU_HI), group), (group, kind)
            assert native.holds_layer_group(CacheLevel(HOST_LO), group), (group, kind)
    # Main's bind: the executor's cycle drives the method; the manager tells it its four events only.
    assert method.executor_driven and isinstance(mover.policy, ManagerEvents) and mover.policy.method is method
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
        assert hi / (hi + lo) == pytest.approx(default, abs=0.03)  # the native quotas are whole slots
        assert method.default_lo_fraction == {"gpu": 0.0, "host": pytest.approx(1 - default), "disk": pytest.approx(1 - default)}
        rows = {row["level"]: row for row in manager._level_plan.share_rows()}
        assert rows["host.hi"]["share"] == pytest.approx(default, abs=1e-5)
        assert rows["host.hi"]["source"] == rows["host.lo"]["source"] == "default of quantization_for_cold_page"
        # Page bytes: a block is the same bytes in gpu.hi and host.hi, records in host.lo.
        group = manager._level_mix_mover.layer_group_id
        assert [wiring._page_bytes(native, level, group) for level in range(3)] == [HIGH_PAGE, HIGH_PAGE, RECORD_PAGE]
    finally:
        manager.shutdown()
    # kv_cache_config.level_mix pins the shares.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    method = _window_method()
    manager = _built(_kv({"mode": "cold_page", "host_lo_fraction": 0.75}), method)
    try:
        native = manager.impl
        hi, lo = (int(native.get_quota(CacheLevel(level))) for level in (HOST_HI, HOST_LO))
        assert hi / (hi + lo) == pytest.approx(0.25, abs=0.01)
        assert method.planned_lo_fraction["host"] == 0.75 and manager._level_plan.matrix.rows() == TABLE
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
        assert manager._level_mix_mover.layer_group_id in full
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
    away_levels = np.concatenate([_tree(manager, tokens, group)[1]["level"] for tokens in (prompt, *fillers)])
    away_in_use = [_pages(manager, level, group, "in_use") for level in range(len(manager.impl.cache_tier_list))]
    mover = manager._level_mix_mover
    away_ops = dict(mover.state()["migration_op_pages"]) if mover is not None else None
    set_before = method.stats()["cold_page_window_marks_set"] if method is not None else 0
    second = _request(2, prompt + list(range(5, 5 + extra_blocks * BLOCK)))
    _prefill_chunk(manager, second, second.prompt_len)  # the scheduler's side: the match, the return, the new blocks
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
        marks_written_at_return=(method.stats()["cold_page_window_marks_set"] - set_before) if method is not None else 0,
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
        mover = manager._level_mix_mover
        native = manager.impl
        io = _Io(manager, 20261241)
        group = io.group
        assert group == mover.layer_group_id
        high_page, low_page = (wiring._page_bytes(native, level, group) for level in (HOST_HI, HOST_LO))
        assert high_page == wiring._page_bytes(native, GPU_HI, group) and low_page == mover.page_bytes < high_page
        kept = [0, 1, 18, 19]  # the first 64 tokens; (640 - 64) // 32 = 18: the last 64
        on_kept = [HOST_HI if block in kept else -1 for block in range(20)]
        turn = _two_turns(manager, method, io)
        # Between the steps the method wrote host.hi on the pages of the kept blocks, and nothing else.
        assert turn.marks_first == on_kept
        # Memory pressure pushed the prompt off the GPU. It decided nothing: every page followed what was
        # written on it. The kept blocks are in host.hi, as they are; the others in host.lo, as records.
        matched, away = turn.away
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [HOST_HI if block in kept else HOST_LO for block in range(20)]
        assert away["bytes"].tolist() == [high_page if block in kept else low_page for block in range(20)]
        assert away["pressure_target"].tolist() == on_kept  # a pack keeps the mark; an encode has none to keep
        assert set(away["status"].tolist()) == {2}  # only the reuse tree has them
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
        assert back["DECODE_HIGH"] - ops["DECODE_HIGH"] == 4 and back["DECODE_LOW"] - ops["DECODE_LOW"] == 16
        returned = _moved(manager, group)
        assert returned[HOST_HI, GPU_HI, "RETURN"] == 4 and returned[HOST_LO, GPU_HI, "RETURN"] == 16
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
        assert stats["cold_page_window_marks_cleared"] >= 4 and stats["cold_page_window"] == [FIRST_N, LAST_N]
        assert mover.state()["policy_driver"] == "executor"
        _end(manager, method, turn.second)
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_with_the_lossless_low_format_every_byte_equals_the_run_without_the_method():
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_row_codec import LevelMixRawCodecProvider

    # Without the method and without levels: main's manager with a host tier.
    plain = _dsa_manager(kv_cache_config=_kv(None))
    try:
        assert plain._level_method is None and plain._level_mix is None
        io = _Io(plain, 20261242)
        turn = _two_turns(plain, None, io)
        io.write_new(2, share_from=1)
        assert turn.by_level[GPU_HI] == 0 and sum(turn.by_level) == 20 * BLOCK  # the prompt was on the host
        reference = io.read(2, range(20))
        _end(plain, None, turn.second)
    finally:
        plain.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    method = _window_method(provider=LevelMixRawCodecProvider())
    manager = _built(_kv({"mode": "cold_page", "low_format": "raw"}), method)
    try:
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "host.hi", "host.lo") and manager._level_plan.low_format == "raw"
        io = _Io(manager, 20261242)  # the same seed: the same bytes are written
        group = io.group
        turn = _two_turns(manager, method, io)
        # The same pages moved the same way as with the record format: 4 kept blocks through host.hi, 16
        # through host.lo, where the lossless format stores the level-0 bytes.
        kept = [0, 1, 18, 19]
        assert turn.away[1]["level"].tolist() == [HOST_HI if block in kept else HOST_LO for block in range(20)]
        assert turn.by_level == [0, 4 * BLOCK, 16 * BLOCK]
        ops = mover.state()["migration_op_pages"]
        assert ops["DECODE_HIGH"] == 4 and ops["DECODE_LOW"] == 16 and ops["ENCODE_LOW"] >= 16
        method.prepare_resources(turn.batch)
        io.write_new(2, share_from=1)
        got = io.read(2, range(20))
        # Every byte of the prompt, in the kept blocks and in the others, is what the run without the method
        # read, which is what was written.
        for block in range(20):
            for layer in range(LAYERS):
                for mine, theirs, wrote in zip(got[block][layer], reference[block][layer], io.written[2, block][layer]):
                    assert torch.equal(mine, theirs) and torch.equal(mine, wrote), (block, layer)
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
        method.update_resources(batch)  # the step end of the pass: the request has no open cache any more
        torch.cuda.synchronize()
        matched, tree = _tree(manager, prompt, group)
        assert matched == 20 * BLOCK
        assert tree["pressure_target"].tolist() == [HOST_HI if block in kept else -1 for block in range(20)]
        assert method.stats()["cold_page_window_marks_cleared"] == 16
        # Memory pressure then takes the prompt off the GPU: only the kept blocks leave it as they are.
        _fill(manager, method, io, 100, _pages(manager, GPU_HI, group) + 20)
        matched, away = _tree(manager, prompt, group)
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [HOST_HI if block in kept else HOST_LO for block in range(20)]
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_suspended_request_keeps_its_head_and_tail_as_they_are_and_goes_on():
    method = _window_method()
    manager = _built(_kv(), method)
    try:
        mover = manager._level_mix_mover
        io = _Io(manager, 20261244)
        group = io.group
        prompt_len = 20 * BLOCK + 5  # the last block is not full: it is never committed while the request runs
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
        assert _marks(manager, 1, group) == [HOST_HI if block in kept else -1 for block in range(blocks)]
        manager.suspend_request(request)
        assert not manager.is_request_active(1)
        _fill(manager, method, io, 100, _pages(manager, GPU_HI, group) + blocks)
        # Its pages left the GPU under memory pressure, each where its mark said: also the page of the block
        # it was still writing.
        info = cache.get_page_info(group)
        assert np.asarray(info["level"]).tolist() == [HOST_HI if block in kept else HOST_LO for block in range(blocks)]
        high_page, low_page = (wiring._page_bytes(manager.impl, level, group) for level in (HOST_HI, HOST_LO))
        assert np.asarray(info["bytes"]).tolist() == [high_page if block in kept else low_page for block in range(blocks)]
        assert set(np.asarray(info["status"]).tolist()) == {1}  # held by the suspended request
        before = mover.state()["migration_op_pages"]
        # The request comes back and goes on.
        assert manager.try_allocate_generation(request) and manager.is_request_active(1)
        after = mover.state()["migration_op_pages"]
        assert after["DECODE_HIGH"] - before["DECODE_HIGH"] == len(kept)
        assert after["DECODE_LOW"] - before["DECODE_LOW"] == blocks - len(kept)
        assert np.asarray(cache.get_page_info(group)["level"]).tolist() == [GPU_HI] * int(cache.num_blocks)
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
    from test_level_mix_modes import (
        RATIOS,
        ROW,
        TOKENS,
        _dsv4_prefill,
        _dsv4_request,
        _dsv4_write_history,
    )

    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_dsv4_read as lm_dsv4
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A
    method = _window_method(first_n=TOKENS, last_n=TOKENS)  # one block of 128 tokens at each end
    # The host's low level is pinned large: it also keeps the sliding-window pages of every filler (a prefix
    # whose sliding-window pages were dropped from the last level cannot be reused).
    manager = _dsv4_built(method, {"mode": "cold_page", "host_lo_fraction": 0.75})
    try:
        mover = manager._level_mix_mover
        native = manager.impl
        group = mover.layer_group_id
        tables = codec._Tables(torch.device("cuda"))
        rng = np.random.default_rng(11)
        rows4 = TOKENS // RATIOS[1]

        def one_pass(request, length, write=True):
            cache = _dsv4_prefill(manager, request)
            batch = ScheduledRequests()
            batch.append_context_request(request)
            method.prepare_resources(batch)
            result = _dsv4_write_history(manager, request.py_request_id, length, rng) if write else None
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
                data = torch.from_numpy(rng.integers(0, 256, size=tuple(swa[page].shape), dtype=np.uint8)).cuda()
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
            assert marks == [HOST_HI if block in kept else -1 for block in range(blocks)], (marked_group, marks)
        # A sliding-window layer group carries no mark: its pages are ordinary cold pages.
        windows = [row["layer_group"] for row in wiring.layer_group_kinds(manager) if row["kind"] == "sliding window"]
        assert windows
        for window_group in windows:
            assert set(_marks(manager, 0, window_group)) <= {-1}, window_group
        method.free_resources(first)
        manager.free_resources(first)

        # Memory pressure: distinct fillers until the history pages of the first prompt left the GPU.
        request_id, pushed_blocks = 100, 0
        while pushed_blocks < _pages(manager, GPU_HI, group) + 12:
            filler = _dsv4_request(request_id, [100000 * request_id + token for token in range(768)])
            one_pass(filler, 768, write=False)
            method.free_resources(filler)
            manager.free_resources(filler)
            request_id += 1
            pushed_blocks += 6
        moved = _moved(manager, group)
        assert moved.get((GPU_HI, HOST_HI, "PRESSURE"), 0) >= 2 and moved.get((GPU_HI, HOST_LO, "PRESSURE"), 0) >= 3, moved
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
            assert wiring._page_bytes(native, HOST_LO, window_group) == wiring._page_bytes(native, GPU_HI, window_group)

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
                else dsv4_codec.decode_dsv4_records(dsv4_codec.encode_dsv4_records(original, tables), tables)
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
