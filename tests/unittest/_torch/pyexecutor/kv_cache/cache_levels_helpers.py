# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the cache-level tests: real managers of GLM-5.2's class (``DSACacheManagerV2``), of
DeepSeek-V4's class and of the dense base class, the executor's calls that drive them, a level method built as
the executor's builder builds it, and a checker of known bytes in both GPU levels.

Every cache-level test file imports its helpers from here (or from ``cache_levels_compat_helpers``), never from
another test file."""

from types import SimpleNamespace

import cache_levels_compat_helpers as C
import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import ManagerLevelApi
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import FirstLastNLevelConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import as_layout as _as_layout
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import method_low_levels
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import rows as row_codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import (
    TensorWrapper,
    binding_to_torch_dtype,
    convert_to_torch_tensor,
    is_sm_100f,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    KvCacheConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

#: A low GPU level is read by the attention paths of the SM100 family only.
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="a CUDA GPU of the SM100 family is required",
)


@pytest.fixture(autouse=True)
def clean_level_state(monkeypatch):
    """Every test starts without the debug variables of the levels, and without the deployment facts and logged
    messages of an earlier executor (a test module that imports this fixture uses it)."""
    for name in (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV):
        monkeypatch.delenv(name, raising=False)
    cache_levels_switch.new_executor()
    yield
    cache_levels_switch.new_executor()


# ---- GLM-5.2's manager class (DSACacheManagerV2): 2 layers, FP8 latent of 576 bytes, indexer keys ---------------


BLOCK = 32


LAYERS = 2


LATENT = 576


INDEX_BYTES = 132


FIRST_N = 64


LAST_N = 64


def _options(max_tokens=16384, host_bytes=0, cache_levels=None, **overrides):
    """The constructor arguments of the DSA manager; ``cache_levels`` (a layout, see ``_layout``) goes into its
    ``kv_cache_config``, the given one or the default one."""
    options = dict(
        kv_cache_config=KvCacheConfig(
            max_tokens=max_tokens, enable_block_reuse=True, host_cache_size=host_bytes
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=LAYERS,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=BLOCK,
        max_seq_len=2048,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.FP8,
        enable_stats=True,
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
        pretrained_config=SimpleNamespace(num_hidden_layers=LAYERS),
    )
    options.update(overrides)
    if cache_levels is not None:
        options["kv_cache_config"] = _with_layout(options["kv_cache_config"], cache_levels)
    return options


def _dsa_manager(**overrides):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    return DSACacheManagerV2(**_options(**overrides))


def _layout(mode, first_n=FIRST_N, last_n=LAST_N, low_fraction=0.5):
    """The level layout of one switch mode, for ``kv_cache_config.cache_levels`` (``_with_layout``):

    - ``first_last_n``: the first N / last N policy moves the middle of every sequence to a low GPU level; every
      page below the GPU is a record page;
    - ``cold_page`` (mode ``no_requant_cold_page``): a low GPU level filled by memory pressure;
    - ``cold_page_host`` (mode ``cold_page``): no low GPU level; host and disk hold the record pages.

    ``low_fraction``: the share of the GPU KV budget the low GPU level gets.
    """
    if mode == wiring.MODE_COLD_PAGE_HOST:
        return {"mode": "cold_page"}
    if mode == wiring.MODE_COLD_PAGE:
        return {"mode": "no_requant_cold_page", "gpu_lo_fraction": low_fraction}
    assert mode == wiring.MODE_FIRST_LAST_N, mode
    return {
        "mode": "first_last_n",
        "gpu_lo_fraction": low_fraction,
        "host_lo_fraction": 1.0,
        "disk_lo_fraction": 1.0,
        "policy": {"name": "first_last_n", "first_n": first_n, "last_n": last_n},
    }


def _with_layout(kv_cache_config, cache_levels):
    """``kv_cache_config`` with ``cache_levels`` (a layout for ``as_layout``) as its level layout. The share of a
    level below the GPU this configuration has no hardware for is left out."""
    fields = dict(cache_levels)
    if kv_cache_config.host_cache_size == 0:
        fields.pop("host_lo_fraction", None)
    if not kv_cache_config.disk_cache_size:
        fields.pop("disk_lo_fraction", None)
    return kv_cache_config.model_copy(update={"cache_levels": _as_layout(fields)})


def _request(request_id, tokens, max_new_tokens=64):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _random_fp8(shape, generator):
    """Random FP8 bytes without the two NaN codes (0x7F, 0xFF), which the record codec stores as 0."""
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda()


class _Pages:
    """Writes known bytes into the level-0 pages of requests and checks every block where the manager has it."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.reader = manager.cache_levels_reader
        self.group = self.reader.layout.layer_group_id
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale
        self.tables = codec._Tables(torch.device("cuda"))
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # (request id, block) -> [(latent, index) per layer]
        self._retired = 0

    def latent_page(self, slot, layer):
        return self.latent[slot, layer, 0].view(BLOCK, LATENT)

    def index_page(self, slot, layer):
        return self.index[layer][slot * self.index_scale].view(BLOCK, INDEX_BYTES)

    def write_new_blocks(self, request_id, share_from=None):
        """Give every block of the request that has a level-0 page and no known content yet whole-page bytes
        (what the model's forward would write). A block that came from another request keeps that content."""
        cache = self.manager.kv_cache_map[request_id]
        slots = list(cache.get_base_page_indices(self.group))
        blocks = -(-int(cache.capacity) // BLOCK)
        for block in range(blocks):
            if (request_id, block) in self.written:
                continue
            if (
                share_from is not None
                and (share_from, block) in self.written
                and block < self._reused(cache)
            ):
                self.written[request_id, block] = self.written[share_from, block]
                continue
            slot = slots[block]
            assert slot >= 0, f"request {request_id} block {block} is new and has no level-0 page"
            layers = []
            for layer in range(LAYERS):
                latent = _random_fp8((BLOCK, LATENT), self.generator)
                index = _random_fp8((BLOCK, INDEX_BYTES), self.generator)
                self.latent_page(slot, layer).copy_(latent)
                self.index_page(slot, layer).copy_(index)
                layers.append((latent, index))
            self.written[request_id, block] = layers

    @staticmethod
    def _reused(cache):
        return int(cache.num_committed_tokens) // BLOCK

    def forget_from(self, request_id, first_block):
        """Blocks from ``first_block`` on were given back (a rewind): their next pages are new."""
        for key in [key for key in self.written if key[0] == request_id and key[1] >= first_block]:
            del self.written[key]

    def retire(self, request_id):
        """The request's KV cache was released to recompute it. What it wrote is kept under a new name, which
        ``write_new_blocks(request_id, share_from=<that name>)`` takes for the blocks its replay finds in the
        reuse tree (in either GPU level, with those bytes); every other block of the replay is new."""
        old = ("released", request_id, self._retired)
        self._retired += 1
        for key in [key for key in self.written if key[0] == request_id]:
            self.written[old, key[1]] = self.written.pop(key)
        return old

    def gather_level1(self, slot, layer):
        layout = self.reader.layout
        rows = torch.arange(BLOCK, dtype=torch.int32, device="cuda").view(BLOCK, 1)
        rows = rows + layout.key_row(slot, layer, 0)
        out = torch.zeros((BLOCK, 1, LATENT), dtype=torch.float8_e4m3fn, device="cuda")
        pointers, mapping = self.reader.key_pool_pointers()
        torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
            pointers,
            mapping,
            rows,
            out,
            torch.empty_like(rows),
            torch.ones(1, dtype=torch.float32, device="cuda"),
            0,
            codec.RECORD_RESIDUAL_DIM,
            layout.num_pool_rows,
        )
        return out.view(torch.uint8).view(BLOCK, LATENT)

    def check(self, request_ids, num_blocks, exact=True):
        """Every block of every request is in exactly one level and holds what was written; returns the two
        tables ``[requests, num_blocks]`` (slot in that level's pool or -1) as the readers get them.

        ``exact=False`` is for requests that were suspended under memory pressure: a page that left level 0
        before it was committed is converted on the way down and decoded when it comes back, so its 512 NoPE
        values are no longer the bytes written. The 64 RoPE bytes of every token and the indexer keys pass
        every conversion unchanged, and they are random per block: they still tell a wrong page from the
        right one."""
        torch.cuda.synchronize()
        table0, table1 = self.reader.page_tables(list(request_ids), num_blocks)
        for row, request_id in enumerate(request_ids):
            cache = self.manager.kv_cache_map[request_id]
            # The request's own tables are the rows of the batch's tables.
            own0 = list(cache.get_base_page_indices(self.group))
            own1 = list(cache.get_in_place_page_indices(self.group))
            blocks = min(num_blocks, -(-int(cache.capacity) // BLOCK))
            for block in range(blocks):
                slot0, slot1 = int(table0[row, block]), int(table1[row, block])
                assert (slot0 >= 0) != (slot1 >= 0), (request_id, block, slot0, slot1)
                assert slot0 == own0[block] and slot1 == own1[block], (request_id, block)
                if (request_id, block) not in self.written:
                    continue
                for layer, (latent, index) in enumerate(self.written[request_id, block]):
                    if slot1 >= 0:
                        expected = codec.decode_records(
                            codec.encode_records(latent, self.tables), self.tables
                        )
                        read = self.gather_level1(slot1, layer)
                        view = self.reader.buffer_view(layer, "index_key", INDEX_BYTES)
                        assert torch.equal(view[slot1].view(BLOCK, INDEX_BYTES), index), (
                            request_id,
                            block,
                        )
                    else:
                        expected = latent
                        read = self.latent_page(slot0, layer)
                        assert torch.equal(self.index_page(slot0, layer), index), (
                            request_id,
                            block,
                        )
                    if exact:
                        assert torch.equal(read, expected), (request_id, block)
                    else:
                        assert torch.equal(
                            read[:, codec.NOPE_DIM :], latent[:, codec.NOPE_DIM :]
                        ), (request_id, block)
        return table0, table1


def _context_batch(requests):
    batch = ScheduledRequests()
    for request in requests:
        batch.append_context_request(request)
    return batch


def _generation_batch(requests):
    batch = ScheduledRequests()
    for request in requests:
        batch.generation_requests.append(request)
    return batch


def _prefill_chunk(manager, request, chunk):
    """Scheduler side of one prefill chunk: create or resume the cache, allocate the chunk's tokens."""
    assert manager.prepare_context(request)
    request.context_chunk_size = min(chunk, request.prompt_len - request.context_current_position)
    assert manager.resize_context(request, request.context_chunk_size)
    torch.cuda.synchronize()  # copies of reused pages are queued on the manager's stream; the tests write after them


def _finish_context_step(manager, requests):
    """Executor side after the forward of a prefill step was launched: advance the requests, commit, move."""
    for request in requests:
        request.move_to_next_context_chunk()
    manager.update_context_resources(_context_batch(requests))
    torch.cuda.synchronize()


def _start_generation(request, token=7):
    """The request's first sampled token: it leaves prefill."""
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_token(token, 0)
    request.py_num_accepted_draft_tokens = 0
    request.py_rewind_len = 0


def _in_use(manager, level, group):
    stats = manager.impl.get_storage_statistics(CacheLevel(level))[group]
    return int(stats.total) - int(stats.free)


def _chunked_provider():
    """The record codec provider as the executor leaves it when prompts are prefilled in chunks."""
    provider = codec.CacheLevelsRecordCodecProvider()
    setattr(provider, wiring.CHUNKED_PREFILL_ATTRIBUTE, True)
    return provider


def _scheduler(manager, max_batch_size, max_num_tokens):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    return KVCacheV2Scheduler(
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, BLOCK),
    )


# ---- DeepSeek-V4 manager class (three layers, compress ratios 1 / 4 / 128) ----------------------------------------


TOKENS = 128


ROW = 512


RATIOS = [1, 4, 128]


def _dsv4_layout_manager(
    max_tokens=8192, host_bytes=0, dtype=DataType.FP8, provider=None, cache_levels=None
):
    """A DeepSeek-V4 manager (three layers, compress ratios 1 / 4 / 128); ``cache_levels`` (a layout,
    ``_layout``) goes into its ``kv_cache_config``."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )

    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=TOKENS,
        compress_ratios=RATIOS,
        index_topk=512,
        skip_indexer_for_short_seqs=False,
    )
    kv_cache_config = KvCacheConfig(
        max_tokens=max_tokens,
        enable_block_reuse=True,
        event_buffer_max_size=0,
        host_cache_size=host_bytes,
    )
    if cache_levels is not None:
        kv_cache_config = _with_layout(kv_cache_config, cache_levels)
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
        dtype=dtype,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=2050,
        sparse_attn_config=sparse_config,
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


def _dsv4_request(request_id, tokens):
    from tensorrt_llm.bindings import SamplingConfig as BindingsSamplingConfig

    return LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=tokens,
        sampling_config=BindingsSamplingConfig(),
        is_streaming=False,
    )


def _dsv4_prefill(manager, request):
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.context_chunk_size)
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _dsv4_finish_context_step(manager, request, length):
    """The manager's end of a prefill step that computed the prompt up to ``length`` tokens: commit (and move)."""
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    scheduled = ScheduledRequests()
    scheduled.append_context_request(request)
    request.context_current_position = length
    request.add_new_token(length, 0)
    manager.update_context_resources(scheduled)
    torch.cuda.synchronize()


def _dsv4_write_history(manager, request_id, length, rng):
    """Known FP8 rows in every compressed row of the request (ratio-4 and ratio-128 layers) and known indexer
    key pages; returns ``({layer: rows [count, 512] uint8}, key pages [blocks, rows, bytes] uint8)``."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType as A,
    )

    written = {}
    for layer in (1, 2):
        ratio = RATIOS[layer]
        rows = TOKENS // ratio
        buffer = manager.get_buffers(layer, A.COMPRESS).view(torch.uint8)
        pages = manager.get_cache_indices(request_id, layer, A.COMPRESS)
        count = length // ratio
        values = rng.standard_normal((count, ROW)).astype(np.float32) * np.exp2(
            rng.uniform(-6, 5, size=(count, 1))
        ).astype(np.float32)
        data = torch.from_numpy(values).cuda().to(torch.float8_e4m3fn).view(torch.uint8)
        for position in range(count):
            buffer[pages[position // rows], position % rows] = data[position]
        written[layer] = data
    key_buffer = manager.get_buffers(1, A.INDEXER_COMPRESS).view(torch.uint8)
    pages = manager.get_cache_indices(request_id, 1, A.INDEXER_COMPRESS)
    blocks = -(-length // TOKENS)
    keys = torch.from_numpy(
        rng.integers(0, 256, size=(blocks,) + tuple(key_buffer.shape[1:]), dtype=np.uint8)
    ).cuda()
    for block in range(blocks):
        key_buffer[pages[block]] = keys[block]
    torch.cuda.synchronize()
    return written, keys


def _kv(cache_levels=None, max_tokens=16384, host_bytes=64 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _first_last_n(gpu=0.5, host=1.0, **fields):
    return {
        "mode": "first_last_n",
        "gpu_lo_fraction": gpu,
        "host_lo_fraction": host,
        "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
        **fields,
    }


def _dsv4_manager(kv_cache_config, provider):
    """A DeepSeek-V4 manager (three layers, compress ratios 1 / 4 / 128) with the given KV cache configuration:
    ``_dsv4_layout_manager`` with the configuration as an argument."""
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
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


# ---- a level method built as the executor builds it, and the executor's cycle -----------------------------------


METHOD = {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}


def _engine():
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(pretrained_config=None, quant_config=None)
        ),
    )


def _method_kv(cache_levels=None, max_tokens=16384, host_bytes=0, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _args(kv_cache_config, compression=None):
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=kv_cache_config,
        kv_cache_compression_config=compression,
    )


def _levels_asked(kv_cache_config, method):
    """Whether the manager builds cache levels: the method declares a low-precision level, or cache_levels is set."""
    return (
        bool(method_low_levels(method))
        or getattr(kv_cache_config, "cache_levels", None) is not None
    )


def _built(kv_cache_config, compression, builder=_dsa_manager, provider=None, **manager_options):
    """What the executor's builder does: the method object of main's factory (first N / last N is entered by main's
    mixed dtype; it is built here from its config class), the export of its layout, the family's codec provider on
    the object, the manager built with the object as its codec provider. Returns (arguments, method, manager)."""
    if isinstance(compression, dict) and compression.get("algorithm") == "first_last_n":
        args = None
        method = util_mod.create_kv_cache_compression_manager(
            FirstLastNLevelConfig(**compression),
            model_engine=_engine(),
            kv_cache_config=kv_cache_config,
        )
    else:
        args = _args(kv_cache_config, compression)
        method = util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv_cache_config)
    if (
        method is not None
        and _levels_asked(kv_cache_config, method)
        and method.codec_provider is None
    ):
        method.codec_provider = (
            provider if provider is not None else codec.CacheLevelsRecordCodecProvider()
        )
    manager = builder(
        kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **manager_options
    )
    return args, method, manager


def _built_by_hand(kv_cache_config, method, builder=_dsa_manager, provider=None, **manager_options):
    """The same for a method object of a class outside main's union (a test-local class)."""
    if _levels_asked(kv_cache_config, method) and method.codec_provider is None:
        method.codec_provider = (
            provider if provider is not None else codec.CacheLevelsRecordCodecProvider()
        )
    return builder(
        kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **manager_options
    )


def _dsv4_builder(kv_cache_config, cold_page_codec_provider=None, **_options):
    return _dsv4_manager(kv_cache_config, cold_page_codec_provider)


def _levels_of(manager):
    """(level name, quota bytes) of every cache level of a built manager."""
    return [(info.name, int(info.quota_bytes)) for info in ManagerLevelApi(manager).levels()]


def _prefill_pass(manager, method, request, chunk, write=None):
    """One executor pass of a prefill chunk of one request, with the method's part of the resource cycle."""
    _prefill_chunk(manager, request, chunk)
    batch = _context_batch([request])
    if method is not None:
        method.prepare_resources(batch)
    if write is not None:
        write(request.py_request_id)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    if method is not None:
        method.update_resources(batch)
    torch.cuda.synchronize()


# ---- first N / last N in the executor's order of calls (the method object of main's factory) -------------------


SHARES = {"gpu_lo_fraction": 0.5}


LEVEL = {name: index for index, name in enumerate(("gpu.hi", "gpu.lo", "host.hi", "host.lo"))}


def _from_mains_factory(config):
    """A method object of main's factory for a config class of main's union."""
    return lambda engine, kv_cache_config: create_kv_cache_compression_manager(
        config, model_engine=engine, kv_cache_config=kv_cache_config
    )


def _family(family):
    """The family, the model engine the executor's builder reads, and its extra deployment facts."""
    fam = C.FAMILIES[family]
    engine, more = C._engine(), {}
    if fam.name == "k3":
        more = dict(attn_backend_cls="TrtllmAttention", chunked_prefill=True)
        engine = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: False),
            spec_config=None,
            model=SimpleNamespace(model_config=C._k3_model_config(None, None)),
        )
    return fam, engine, more


def _provider(fam, engine, more, kv_cache_config, method=None):
    """The codec provider of the family's low-precision format (``KvCacheCreator``)."""
    facts = CacheLevelsFacts(
        kv_cache_config=kv_cache_config,
        kv_dtype=fam.dtype,
        attn_backend="TRTLLM",
        compression_config=getattr(method, "config", None),
        **more,
    )
    effective = wiring.export_effective_cache_levels(kv_cache_config, fam.cls, facts, method=method)
    provider = fam.cls.create_cache_levels_codec_provider(
        effective.low_format, engine, kv_cache_config
    )
    if provider is not None:
        provider.cache_levels_attn_backend = "TRTLLM"
    return provider


def build_with_method(family, make_method, shares=SHARES, kv=None, **overrides):
    """A family's manager built the way the executor's builder builds it for a level method with
    ``kv_cache_config.cache_levels`` = the shares, then main's bind: the executor's cycle drives the object
    (``C.method_of(manager)``)."""
    fam, engine, more = _family(family)
    kv_cache_config = C.kv_config(fam, "method", cache_levels=shares, **(kv or {}))
    declared = make_method(engine, kv_cache_config)  # asked what its class declares; never bound
    provider = _provider(fam, engine, more, kv_cache_config, declared)
    handed = make_method(engine, kv_cache_config)
    if handed.codec_provider is None:
        handed.codec_provider = provider
    manager = C._construct(fam, kv_cache_config, handed, overrides)
    try:
        handed.bind_kv_cache_managers(manager)
        assert handed.executor_driven and handed.kv is not None, type(manager).__name__
    except BaseException:
        manager.shutdown()
        raise
    manager._compat_method = manager._last_step_method = (
        handed  # C.prefill / C.method_of: the cycle's object
    )
    return manager


class Bytes:
    """Known bytes in the pages of requests, and the check that every block holds them where it is.

    On the DSA class the rows of BOTH GPU levels are compared (the pages of gpu.lo through the reader's own
    gather, against the record codec's round trip of what was written); on the other classes the bytes of the
    blocks in gpu.hi are compared and the blocks in gpu.lo are counted."""

    def __init__(self, manager, family, seed):
        self.manager = manager
        self.dsa = self.generic = None
        if family == "glm52":
            self.dsa = _Pages(manager, seed)
        else:
            self.generic = C.Pages(manager, seed)

    def fill(self, request_id, share_from=None):
        if self.dsa is not None:
            self.dsa.write_new_blocks(request_id, share_from)
            torch.cuda.synchronize()
        else:
            self.generic.fill(request_id, share_from=share_from)

    def check(self, request_id):
        cache = self.manager.kv_cache_map[request_id]
        if self.dsa is not None:
            _, low = self.dsa.check([request_id], int(cache.num_blocks))  # every row of both levels
            return {"rows_compared": "gpu.hi and gpu.lo", "low": int((low[0] >= 0).sum())}
        result = self.generic.check(request_id)
        assert result["changed"] == 0, result
        return {
            "rows_compared": "gpu.hi",
            "same": result["same"],
            "low": result["low"],
            "digest": result["digest"],
        }


def _free(manager, one, pages=None):
    """``_handle_responses`` -> ``_terminate_request`` -> ``ResourceManager.free_resources``: main frees the
    compression manager first, then the KV cache manager closes the cache. Returns where the request's blocks
    are when the cache is closed (and what the byte check saw)."""
    method = C.method_of(manager)
    if method is not None:
        method.free_resources(one)
    torch.cuda.synchronize()
    cache = manager.kv_cache_map[one.py_request_id]
    where = {
        "levels": C.block_levels(manager, cache),
        "committed_tokens": int(cache.num_committed_tokens),
    }
    if pages is not None:
        where["bytes"] = pages.check(one.py_request_id)
    manager.free_resources(one)
    return where


def prefill_pass(manager, one, pages=None, ends=False):
    """One executor pass that prefills the whole prompt of ``one`` and samples its first token. ``ends``: the
    request finishes with that token (it ends in the pass that prefilled it)."""
    method = C.method_of(manager)
    C.prefill(manager, one)  # the scheduler's side; the method's prepare_resources
    batch = C.context_batch(
        [one]
    )  # the scheduled batch of the pass (the request's last prefill chunk)
    if pages is not None:
        pages.fill(one.py_request_id)  # the forward
    one.move_to_next_context_chunk()  # _update_request_states
    C.start_generation(one)  # _update_requests: the first sampled token
    one.py_decoding_iter = 1
    if ends:
        one.finish_by(FinishReason.LENGTH, 0)
    manager.update_context_resources(
        batch
    )  # the commits; a policy the manager drives has its step end here
    where = _free(manager, one, pages) if ends else None
    if method is not None:
        method.update_resources(
            batch
        )  # the step end of the pass: a request that ended is closed by now
    torch.cuda.synchronize()
    return where


def generation_pass(manager, one, pages=None, ends=False):
    """One executor pass with one generation step of ``one``. ``ends``: the request finishes with its token."""
    method = C.method_of(manager)
    assert manager.try_allocate_generation(one)
    batch = C.generation_batch([one])
    if method is not None:
        method.prepare_resources(batch)
    if pages is not None:
        pages.fill(one.py_request_id)
    one.add_new_token(11, 0)
    one.py_decoding_iter += 1
    if ends:
        one.finish_by(FinishReason.LENGTH, 0)
    metadata = SimpleNamespace()
    manager.update_resources(batch, metadata)
    where = _free(manager, one, pages) if ends else None
    if method is not None:
        method.update_resources(batch, metadata)
    torch.cuda.synchronize()
    return where


def run_request(manager, one, generation_passes, pages=None):
    """A request's whole life in the executor's order: the prefill pass, then ``generation_passes`` generation
    passes; it finishes in its last pass. Returns where its blocks are when its KV cache is closed."""
    where = prefill_pass(manager, one, pages, ends=generation_passes == 0)
    for step in range(generation_passes):
        where = generation_pass(manager, one, pages, ends=step == generation_passes - 1)
    return where


def _moved_by_cause(manager, group=None):
    """Pages that changed level so far: ``{(from, to, cause): pages}``, of one layer group or of all."""
    moved = {}
    for src, dst, layer_group, cause, pages in manager.impl.get_level_counters()["moved"]:
        if int(pages) and (group is None or int(layer_group) == int(group)):
            key = (int(src), int(dst), str(cause).rsplit(".", 1)[-1])
            moved[key] = moved.get(key, 0) + int(pages)
    return moved


def _conversions(manager, group):
    """Pages of one layer group converted so far, by operation (ENCODE_LOW, DECODE_LOW, RAW_COPY, ...)."""
    pages = manager.impl.migration_op_pages(int(group))
    return {str(name).rsplit(".", 1)[-1]: int(count) for name, count in pages.items()}


def _low_blocks(where, manager):
    """Per layer group that is read in gpu.lo: the blocks of the request that were in gpu.lo."""
    return {
        group: [block for block, level in enumerate(levels) if level == "gpu.lo"]
        for group, levels in where["levels"].items()
        if manager.impl.is_read_in_place_layer_group(group)
    }


# ---- memory pressure, cold page without re-quantization, the reuse tree ------------------------------------------


def _no_requant_manager(family, host_bytes):
    if family == "dsa":
        return _dsa_manager(
            kv_cache_config=_kv(
                {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=host_bytes
            ),
            cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
        )
    return _dsv4_manager(
        _kv(
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
            max_tokens=4096,
            host_bytes=host_bytes,
        ),
        codec.CacheLevelsRecordCodecProvider(),
    )


def _fill_until(manager, first_id, done, blocks_each=12, limit=200):
    """Prefill and end distinct filler requests (memory pressure) until ``done()`` says so."""
    request_id = first_id
    while not done():
        assert request_id - first_id < limit, "the fillers never produced the expected moves"
        _prefill_and_end(
            manager,
            request_id,
            [100000 * request_id + token for token in range(blocks_each * BLOCK)],
        )
        request_id += 1
    return request_id


def _prefill_and_end(manager, request_id, tokens):
    """One request prefills ``tokens`` in one chunk, its step ends (the method moves blocks), and it is freed."""
    request = _request(request_id, tokens)
    _prefill_chunk(manager, request, len(tokens))
    _finish_context_step(manager, [request])
    cache = manager.kv_cache_map[request_id]
    levels = [int(level) for level in cache.get_page_info(_history_group(manager))["level"]]
    manager.free_resources(request)
    return levels


def _tree(manager, tokens, group):
    """Page information of the reuse tree along the match of a prompt: ``(matched tokens, {field: array})``.

    The native manager has no read-only query of the tree's pages: a suspended cache created for the prompt holds
    the matched pages where they are (holding never moves a page), its page information is the tree's for the
    matched blocks, and it is closed again. Holding takes the pages out of the eviction queues and closing puts
    them back, so a test that looks at several prompts looks at them in the order they entered the tree."""
    impl, scope = manager.impl, _scope(manager)
    matched = int(impl.probe_reuse(scope, list(tokens)))
    cache = impl.create_kv_cache(scope, list(tokens))
    try:
        info = cache.get_page_info(int(group))
    finally:
        cache.close()
    blocks = -(-matched // int(manager.tokens_per_block))
    return matched, {name: np.asarray(values)[:blocks] for name, values in info.items()}


# ---- the other manager classes, built as the executor builds them -----------------------------------------------


FIRST_LAST_N = {
    "mode": "first_last_n",
    "policy": {"name": "first_last_n", "first_n": 64, "last_n": 64},
}


class _OwnAttentionManager(KVCacheManagerV2):
    """A model family that brings attention code of its own on top of the base manager: it has not said (in its
    own body: ``cache_levels_attention_enters_staging``) that its attention runs inside main's staging context,
    so it has no reader for a low-precision GPU level: a method that asks for one is inactive (the levels below
    the GPU hold high precision) and nothing is refused."""


def _manager_classes():
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
        Glm5NextCacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3KVCacheManagerV2,
    )
    from tensorrt_llm._torch.attention.backends.sparse.rocket.cache_manager import (
        RocketKVCacheManagerV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4.cache import (
        Inkling2KVCacheManager,
    )
    from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

    return SimpleNamespace(
        dense=KVCacheManagerV2,
        dsa=DSACacheManagerV2,
        dsv4=DeepseekV4CacheManager,
        fp4_mla=Fp4MlaKVCacheManagerV2,
        csa2=CSA2CacheManager,
        rocket=RocketKVCacheManagerV2,
        inkling2=Inkling2KVCacheManager,
        minimax_m3=MiniMaxM3KVCacheManagerV2,
        nemotron=NemotronHybridCacheManager,
        qwen35=Qwen35HybridCacheManager,
        qwen4exp=Qwen4ExpHybridCacheManager,
        kimi_k3=KimiK3HybridCacheManager,
        glm5next=Glm5NextCacheManager,
        own_attention=_OwnAttentionManager,
    )


def _codec_engine(pretrained_config=None):
    """What the cold-page codec factory reads of a model engine."""
    pretrained_config = pretrained_config or SimpleNamespace(model_type="plain", architectures=[])
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(pretrained_config=pretrained_config, quant_config=None)
        ),
    )


def _dense_kv(cache_levels=None, max_tokens=2048, host_bytes=64 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _dense_options(kv_cache_config, dtype=DataType.FP8, **overrides):
    options = dict(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=BLOCK,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=dtype,
        enable_stats=True,
    )
    options.update(overrides)
    return options


def _build_dense(kv_cache_config, provider, **overrides):
    return KVCacheManagerV2(
        **_dense_options(kv_cache_config, cold_page_codec_provider=provider, **overrides)
    )


def _build_own_attention(kv_cache_config, provider, **overrides):
    """The dense layout on a subclass that has not declared that its attention enters main's staging context."""
    return _OwnAttentionManager(
        **_dense_options(kv_cache_config, cold_page_codec_provider=provider, **overrides)
    )


def _build_own_attention_window(kv_cache_config, provider, **overrides):
    """The same subclass with two sliding-window layers and two full-history layers."""
    kv_cache_config = kv_cache_config.model_copy(
        update={"max_attention_window": [64, 1024, 64, 1024]}
    )
    return _build_own_attention(kv_cache_config, provider, num_layers=4, **overrides)


def _build_dense_window(kv_cache_config, provider, **overrides):
    """Two layers with a 64-token sliding window, two with the full history (the Gemma 3 / GPT-OSS shape)."""
    kv_cache_config = kv_cache_config.model_copy(
        update={"max_attention_window": [64, 1024, 64, 1024]}
    )
    return _build_dense(kv_cache_config, provider, num_layers=4, **overrides)


def _build_dense_geometry(kv_cache_config, provider, **overrides):
    """Per-layer KV geometry (the Gemma 4 shape): window layers with another head count and head dim."""
    kv_cache_config = kv_cache_config.model_copy(
        update={"max_attention_window": [64, 1024, 64, 1024]}
    )
    return _build_dense(
        kv_cache_config,
        provider,
        num_layers=4,
        num_kv_heads=[1, 2, 1, 2],
        head_dim=[32, 64, 32, 64],
        **overrides,
    )


def _build_dense_mla(kv_cache_config, provider, **overrides):
    """The dense MLA latent of DeepSeek-V3 / R1: key only, one head of 512 + 64."""
    return _build_dense(
        kv_cache_config,
        provider,
        kv_cache_type=CacheType.SELFKONLY,
        num_kv_heads=1,
        head_dim=576,
        **overrides,
    )


def _build_hybrid(manager_cls_name):
    def build(kv_cache_config, provider, dtype=DataType.HALF, **overrides):
        import test_mamba_cache_manager as hybrid

        cls = getattr(_manager_classes(), manager_cls_name)
        return hybrid._build_v2_hybrid_with_mamba_layer(
            kv_cache_config=kv_cache_config,
            cold_page_codec_provider=provider,
            model_manager_cls=cls,
            conv_state_layout="q_k_v" if manager_cls_name in ("qwen35", "qwen4exp") else "x_b_c",
            num_mamba_layers=2,
            num_attention_layers=2,
            dtype=dtype,
            enable_stats=True,
            **overrides,
        )

    return build


def _build_minimax_m3(kv_cache_config, provider, dtype=DataType.FP8, **overrides):
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    return _manager_classes().minimax_m3(
        kv_cache_config,
        CacheType.SELF,
        num_layers=4,
        num_kv_heads=[2, 2, 2, 2],
        head_dim=128,
        tokens_per_block=128,
        max_seq_len=1024,
        max_batch_size=2,
        max_num_tokens=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=dtype,
        vocab_size=16,
        sparse_attention_config=MiniMaxM3SparseAttentionConfig(
            implementation="msa", indexer_kv_dtype="fp8"
        ),
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_fp4_mla(kv_cache_config, provider, dtype=DataType.NVFP4, **overrides):
    return _manager_classes().fp4_mla(
        kv_cache_config.model_copy(update={"dtype": "nvfp4"}),
        CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=128,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=dtype,
        max_num_tokens=1024,
        pretrained_config=SimpleNamespace(kv_lora_rank=512),
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_dsa(kv_cache_config, provider, dtype=DataType.FP8, **overrides):
    return _dsa_manager(
        kv_cache_config=kv_cache_config, cold_page_codec_provider=provider, dtype=dtype, **overrides
    )


# name -> (builder, manager class attribute of _manager_classes(), level-0 dtype, what the family stores below
# the GPU in a mode with a low-precision level: "records" (its own record format and a reader), "rows" (the
# dense staging reader: main's cold-page pages without a low GPU level, the NVFP4 row records with one), "blob"
# (main's cold-page pages, no reader), "none" (no low-precision format: high-precision levels only))
FAMILY_BUILDERS = {
    "dense_fp8": (_build_dense, "dense", DataType.FP8, "rows"),
    "dense_bf16": (_build_dense, "dense", DataType.BF16, "rows"),
    "dense_fp16": (_build_dense, "dense", DataType.HALF, "rows"),
    "dense_window": (_build_dense_window, "dense", DataType.FP8, "rows"),
    "dense_per_layer_geometry": (_build_dense_geometry, "dense", DataType.BF16, "rows"),
    "dense_mla_576": (_build_dense_mla, "dense", DataType.FP8, "rows"),
    # A family without a reader: a subclass that has not declared that its attention enters the staging context.
    "dense_own_attention": (_build_own_attention, "own_attention", DataType.FP8, "blob"),
    "dense_own_attention_window": (
        _build_own_attention_window,
        "own_attention",
        DataType.FP8,
        "blob",
    ),
    "hybrid_nemotron": (_build_hybrid("nemotron"), "nemotron", DataType.HALF, "blob"),
    "hybrid_qwen35": (_build_hybrid("qwen35"), "qwen35", DataType.HALF, "blob"),
    # The hybrid helper's shape (dense K/V attention layers + recurrent-state layers) on the manager classes of
    # Qwen4-Exp, Kimi K3 and GLM-5.3-Flash (the last adds an index_key buffer, which main's codec copies).
    "hybrid_qwen4exp": (_build_hybrid("qwen4exp"), "qwen4exp", DataType.HALF, "blob"),
    # Kimi K3's class is built with its real layer layout, in every mode, in test_cache_levels_kimi_k3.py (it reads
    # a low-precision GPU level now, so the "blob only" expectations of this table no longer hold for it).
    "hybrid_glm5next": (_build_hybrid("glm5next"), "glm5next", DataType.HALF, "blob"),
    "minimax_m3": (_build_minimax_m3, "minimax_m3", DataType.FP8, "blob"),
    "fp4_mla": (_build_fp4_mla, "fp4_mla", DataType.NVFP4, "none"),
    "dsa_fp8": (_build_dsa, "dsa", DataType.FP8, "records"),
    "dsa_bf16": (_build_dsa, "dsa", DataType.BF16, "blob"),
}


def _build(family, cache_levels, pretrained_config=None, **kv_fields):
    """Build a family's manager the way the executor does: decide the mode of its class, create the codec
    provider the class names, then build the manager."""
    builder, cls_name, dtype, _ = FAMILY_BUILDERS[family]
    cls = getattr(_manager_classes(), cls_name)
    kv_cache_config = _dense_kv(cache_levels, **kv_fields)
    if cls_name == "rocket":
        kv_cache_config = kv_cache_config.model_copy(update={"enable_block_reuse": False})
    cache_levels_switch.new_executor()
    provider = None
    if wiring.read_cache_levels_switch(kv_cache_config) is not None:
        facts = CacheLevelsFacts(
            kv_cache_config=kv_cache_config, kv_dtype=dtype, attn_backend="TRTLLM"
        )
        effective = wiring.export_effective_cache_levels(kv_cache_config, cls, facts)
        if effective.mode != "offload":
            provider = cls.create_cache_levels_codec_provider(
                effective.low_format, _codec_engine(pretrained_config), kv_cache_config
            )
    return builder(kv_cache_config, provider, dtype=dtype)


def _one_token_request(request_id, tokens):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _prefill_prompt(manager, request):
    """Allocate the request's prompt (the reused prefix comes back to the GPU here) the way the executor does."""
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.prompt_len - request.context_current_position)
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _commit_and_end(manager, request):
    request.move_to_next_context_chunk()
    manager.update_context_resources(SimpleNamespace(context_requests=[request]))
    manager.free_resources(request)


class _Level0:
    """Byte views of the level-0 slots of every pool group, addressed by layer group and slot: the page of a
    block of a layer group is one slot of each pool of its pool group."""

    def __init__(self, manager):
        native = manager.impl
        self.views = {
            int(group.pool_group_index): [
                convert_to_torch_tensor(
                    TensorWrapper(
                        int(pool.base_address),
                        torch.uint8,
                        [int(group.num_slots), int(pool.slot_bytes)],
                    )
                )
                for pool in group.pools
            ]
            for group in native.pool_group_descs
        }
        self.pool_group = [
            int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(0))
        ]

    @property
    def layer_groups(self):
        return range(len(self.pool_group))

    def slots(self, cache, layer_group):
        """The level-0 slot of every block of a request for a layer group (negative: no page in level 0)."""
        return [int(slot) for slot in cache.get_base_page_indices(layer_group)][
            : int(cache.num_blocks)
        ]

    def read(self, layer_group, slot):
        return torch.cat([view[slot] for view in self.views[self.pool_group[layer_group]]]).clone()

    def write(self, layer_group, slot, data):
        offset = 0
        for view in self.views[self.pool_group[layer_group]]:
            view[slot] = data[offset : offset + view.shape[1]]
            offset += view.shape[1]

    def page_bytes(self, layer_group):
        return sum(int(view.shape[1]) for view in self.views[self.pool_group[layer_group]])


def _random_page(num_bytes, dtype, generator):
    """Bytes of finite numbers of the KV dtype (a quantizing codec must not meet NaN or infinity)."""
    if dtype == DataType.FP8:
        magnitude = torch.randint(0, 0x7F, (num_bytes,), generator=generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, (num_bytes,), generator=generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda()
    kind = torch.bfloat16 if dtype == DataType.BF16 else torch.float16
    values = torch.randn((num_bytes + 1) // 2, generator=generator).to(kind)
    return values.view(torch.uint8)[:num_bytes].contiguous().cuda()


def _round_trip(manager, dtype, seed=20261202, prompt_blocks=6, max_fillers=400, through_levels=1):
    """One prompt is prefilled with known bytes in every layer group and ended; distinct filler prompts push
    its pages off the GPU (out of the first ``through_levels`` levels); a second request with the same prompt
    brings them back. Returns what was written, what the second request finds in level 0, and what the
    levels counted."""
    native, level0 = manager.impl, _Level0(manager)
    generator = torch.Generator().manual_seed(seed)
    tokens = (
        prompt_blocks * BLOCK
        if int(manager.tokens_per_block) == BLOCK
        else prompt_blocks * int(manager.tokens_per_block)
    )
    prompt = [1000 + token for token in range(tokens)]
    first = _one_token_request(1, prompt)
    cache = _prefill_prompt(manager, first)
    written = {}
    for group in level0.layer_groups:
        for block, slot in enumerate(level0.slots(cache, group)):
            if slot >= 0:
                data = _random_page(level0.page_bytes(group), dtype, generator)
                level0.write(group, slot, data)
                written[(group, block)] = data
    torch.cuda.synchronize()
    _commit_and_end(manager, first)
    # Push them out: fillers until every pool group of these levels has evicted more pages than it holds.
    fillers = 0
    while fillers < max_fillers:
        if all(
            _pushed_out(native, level, level0.layer_groups, len(written))
            for level in range(through_levels)
        ):
            break
        filler = _one_token_request(
            100 + fillers, [100000 * (fillers + 1) + token for token in range(tokens)]
        )
        _prefill_prompt(manager, filler)
        _commit_and_end(manager, filler)
        fillers += 1
    torch.cuda.synchronize()
    before = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
    below = [
        [
            (int(stats.total) - int(stats.free))
            for stats in native.get_storage_statistics(CacheLevel(level))
        ]
        for level in range(len(native.cache_tier_list))
    ]
    second = _one_token_request(2, prompt + [7, 8, 9])
    cache = _prefill_prompt(manager, second)
    reused_blocks = int(cache.num_committed_tokens) // int(manager.tokens_per_block)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    returned = {}
    for group in level0.layer_groups:
        for block, slot in enumerate(level0.slots(cache, group)[:reused_blocks]):
            if slot >= 0:
                returned[(group, block)] = level0.read(group, slot)
    after = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
    _commit_and_end(manager, second)
    # What the executor reads every iteration when statistics are on (the launcher's result file).
    manager.get_kv_cache_stats()
    manager.get_iteration_stats()
    return SimpleNamespace(
        written=written,
        returned=returned,
        fillers=fillers,
        reused_blocks=reused_blocks,
        by_level=by_level,
        ops_before=before,
        ops=after,
        in_use_before_reuse=below,
        prompt_blocks=prompt_blocks,
    )


def _pushed_out(native, level, layer_groups, extra):
    """Whether the pool group of each of these layer groups at this level has evicted more pages than it holds
    (so what was written first has left the level)."""
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks)
        >= int(stats[pool_groups[group]].total) + extra
        for group in layer_groups
        if native.holds_layer_group(CacheLevel(level), group)
    )


def _same_bytes(result):
    """Every page the second request got back holds the bytes that were written."""
    wrong = [
        key for key, data in result.returned.items() if not torch.equal(data, result.written[key])
    ]
    return not wrong and len(result.returned) > 0


# ---- dense attention: known bytes, main's NVFP4 row records, the staging metadata -------------------------------


RAW, ROWS = row_codec.RAW, row_codec.NVFP4_ROWS


def _random_values(shape, dtype, generator):
    """Random KV values of the level-0 dtype (FP8: random codes without the two NaN codes)."""
    if dtype == torch.float8_e4m3fn:
        magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda().view(torch.float8_e4m3fn)
    return (torch.randn(shape, generator=generator) * 3).to(dtype).cuda()


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


class _Blocks:
    """Writes known values into the level-0 pages of requests (what the model's forward would write)."""

    def __init__(self, manager, seed=0):
        self.manager = manager
        self.dtype = binding_to_torch_dtype(manager.dtype)
        self.generator = torch.Generator().manual_seed(seed)
        self.layers = sorted(manager.layer_offsets)
        self.written = {}  # (request id, layer, block) -> [kv, tokens, heads, dim]

    def view(self, layer):
        return self.manager.get_buffers(layer, "NHD")

    def pages(self, request_id, layer):
        return self.manager.get_batch_cache_indices([request_id], layer)[0]

    def write_new_blocks(self, request_id):
        """Fill every block of the request that has a level-0 page and no known content yet."""
        cache = self.manager.kv_cache_map[request_id]
        blocks = -(-int(cache.capacity) // BLOCK)
        for layer in self.layers:
            view, pages = self.view(layer), self.pages(request_id, layer)
            for block in range(blocks):
                if (request_id, layer, block) in self.written or pages[block] < 0:
                    continue
                values = _random_values(tuple(view.shape[1:]), self.dtype, self.generator)
                view[pages[block]].copy_(values)
                self.written[request_id, layer, block] = values
        torch.cuda.synchronize()

    def level0(self, request_id, layer, block):
        page = self.pages(request_id, layer)[block]
        assert page >= 0, (request_id, layer, block)
        return self.view(layer)[page]


def _low_page(reader, group, slot):
    """The bytes of one page of gpu.lo."""
    pages = reader.layout.groups[group]
    assert 0 <= slot < pages.num_slots
    return convert_to_torch_tensor(
        TensorWrapper(pages.pool_base + slot * pages.page_bytes, torch.uint8, [pages.page_bytes])
    )


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _decode_rows(records, head_dim, dtype):
    """Independent decode of NVFP4 row records ``[..., row_bytes]`` uint8 -> ``[..., head_dim]`` of ``dtype``
    (the oracle of main's ``test_mixed_precision_backends.py``, not the kernel)."""
    packed = records[..., : head_dim // 2]
    scales = records[..., head_dim // 2 : head_dim // 2 + head_dim // 16].contiguous()
    table = torch.tensor(_E2M1, device=records.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long().flatten(-2)
    block_scales = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    factor = 1 / 6 if dtype == torch.float8_e4m3fn else 1.0
    values = table[codes] * block_scales * factor
    if dtype == torch.float8_e4m3fn:
        values = values.to(torch.bfloat16).float().clamp(-448, 448)
    return values.to(dtype)


def _encode_rows(values, dtype):
    """Reference NVFP4 records of ``[..., head_dim]`` values: ``(packed, scales)`` uint8, from FlashInfer's
    contiguous quantizer (the oracle of main's tests)."""
    from flashinfer.quantization.fp4_quantization import SfLayout, nvfp4_quantize

    width = values.shape[-1]
    scale = torch.tensor(
        [6.0 if dtype == torch.float8_e4m3fn else 1.0], dtype=torch.float32, device="cuda"
    )
    packed, scales = nvfp4_quantize(
        values.reshape(-1, width).contiguous(),
        scale,
        sfLayout=SfLayout.layout_linear,
        backend="cute-dsl",
    )
    return (
        packed.view(torch.uint8).reshape(*values.shape[:-1], width // 2),
        scales.view(torch.uint8).reshape(*values.shape[:-1], width // 16),
    )


def _expected_low_rows(reader, layer, slot, written, dtype):
    """What the staging must present for a block that sits in gpu.lo: ``[kv, tokens, heads, dim]``.

    ``raw``: the bytes written. ``nvfp4_rows``: the independent decode of the page bytes; the page bytes are
    also compared with the reference encode of the bytes written.
    """
    staged = reader.layout.layers[layer]
    page = _low_page(reader, staged.layer_group_id, slot)
    rows = staged.kv_factor * BLOCK * staged.num_kv_heads
    region = page[staged.low_offset : staged.low_offset + rows * staged.low_row_bytes]
    region = region.view(staged.kv_factor, BLOCK, staged.num_kv_heads, staged.low_row_bytes)
    if reader.layout.low_format == RAW:
        assert torch.equal(region.reshape(-1), _bytes(written).reshape(-1)), (layer, slot)
        return written
    packed, scales = _encode_rows(written, dtype)
    half, sixteenth = staged.head_dim // 2, staged.head_dim // 16
    assert torch.equal(region[..., :half], packed), (layer, slot, "packed values")
    assert torch.equal(region[..., half : half + sixteenth], scales), (layer, slot, "block scales")
    assert int(region[..., half + sixteenth :].sum()) == 0, (layer, slot, "padding")
    return _decode_rows(region, staged.head_dim, dtype)


def _metadata(backend, manager, request_ids, cached, new, context, **fields):
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.metadata import KVCacheParams

    batch = len(request_ids)
    return backend.Metadata(
        seq_lens=torch.tensor(new, dtype=torch.int32),
        num_contexts=batch if context else 0,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached)),
        max_num_requests=manager.max_batch_size,
        max_num_tokens=2048,
        kv_cache_manager=manager,
        request_ids=list(request_ids),
        prompt_lens=list(new) if context else list(cached),
        runtime_features=AttentionRuntimeFeatures(chunked_prefill=True, cache_reuse=True),
        **fields,
    )


def forget_variables(monkeypatch, names):
    """Remove variables for the length of a test, so that the end of the test puts back what was there BEFORE
    it, whatever the test writes in between. (A plain ``delenv`` of a variable that is not set records nothing;
    a ``setenv`` later in the test would then record a value written in between, and the end of the test would
    leave it in the process.)"""
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class _Dense:
    """The real base class ``KVCacheManagerV2`` built through the configuration (``kv_cache_config.cache_levels``,
    as the executor does), with one request of 8 blocks whose middle blocks are in gpu.lo."""

    name = "dense"
    reader_class = "CacheLevelsStagingReader"
    kind = "staging"
    connections = {"convert"}

    def __init__(
        self, monkeypatch, seed=1, levels=True, low_format="raw", family="dense_fp8", request_id=1
    ):
        import cache_levels_helpers as helpers  # this module: the names below are its own

        families = helpers

        self.families, self.helpers = families, helpers
        self.block = helpers.BLOCK
        cache_levels = None
        if levels:
            cache_levels = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5, low_format=low_format)
        self.low_format = low_format
        self.manager = families._build(family, cache_levels)
        self.reader = getattr(self.manager, "cache_levels_reader", None)
        self.request_id = request_id
        self.request_ids = [request_id]
        self.prompt = list(range(1000 * request_id, 1000 * request_id + 8 * self.block))
        self.blocks = helpers._Blocks(self.manager, seed=seed)
        self.request = helpers._request(request_id, self.prompt)
        helpers._prefill_chunk(self.manager, self.request, len(self.prompt))
        self.blocks.write_new_blocks(request_id)
        helpers._finish_context_step(self.manager, [self.request])
        helpers._start_generation(self.request)
        assert self.manager.try_allocate_generation(self.request)
        torch.cuda.synchronize()

    @property
    def num_blocks(self):
        return int(self.manager.kv_cache_map[self.request_id].num_blocks)

    def group_of(self, layer):
        return int(self.manager.impl.get_layer_group_id(self.manager.layer_offsets[layer]))

    def in_low(self, layer):
        """Per block of the prompt: its slot in gpu.lo, -1 when it is in gpu.hi."""
        cache = self.manager.kv_cache_map[self.request_id]
        return [
            int(slot) for slot in list(cache.get_in_place_page_indices(self.group_of(layer)))[:8]
        ]

    def metadata(self, backend=None):
        """A real attention metadata (TRTLLM by default) of one generation step of the request."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

        return self.helpers._metadata(
            backend or TrtllmAttention,
            self.manager,
            [self.request_id],
            [len(self.prompt)],
            [1],
            False,
        )

    def read(self, metadata=None, staged_blocks=None):
        """One generation step through the real attention metadata: inside main's staging context every staged
        layer presents the bytes written (a block in gpu.hi) or what the low format holds (a block in gpu.lo).
        Returns the cached rows staged from (gpu.hi, gpu.lo), per layer. ``staged_blocks``: a dict that gets
        a copy of the bytes of every staged block, ``(layer, block) -> [page bytes]`` uint8.

        Bytes are compared as they lie in a page: the staging copy runs in the backend's own layout (HND for
        TRTLLM), and the manager's pool is the same bytes under either name."""
        from tensorrt_llm._utils import binding_to_torch_dtype

        helpers, manager, reader = self.helpers, self.manager, self.reader
        metadata = metadata if metadata is not None else self.metadata()
        metadata.prepare()
        assert metadata._has_mixed_precision_staging()
        staging = metadata.mixed_precision_staging
        assert staging is not None and staging.manager is manager
        dtype = binding_to_torch_dtype(manager.dtype)
        rows = [0, 0]
        for layer in sorted(manager.layer_offsets):
            if not reader.reads_layer(layer):
                assert metadata.get_mixed_precision_kv_view(layer) is None
                continue
            in_low = self.in_low(layer)
            with metadata.mixed_precision_kv_staging(layer):
                assert (
                    metadata.kv_cache_manager is staging
                )  # the context every dense attention layer runs in
                torch.cuda.synchronize()
                pages = staging.get_buffers(layer, staging.layout)
                assert int(staging.tokens_per_block) == self.block
                for index in range(8):
                    written = self.blocks.written[self.request_id, layer, index]
                    expected = (
                        helpers._expected_low_rows(reader, layer, in_low[index], written, dtype)
                        if in_low[index] >= 0
                        else written
                    )
                    staged = helpers._bytes(pages[index]).reshape(
                        -1
                    )  # batch row 0: its pages come first
                    assert torch.equal(staged, helpers._bytes(expected).reshape(-1)), (layer, index)
                    if staged_blocks is not None:
                        staged_blocks[layer, index] = staged.clone()
                    rows[1 if in_low[index] >= 0 else 0] += self.block
            assert metadata.kv_cache_manager is manager
        torch.cuda.synchronize()
        return tuple(rows)

    def read_one_level(self, metadata=None):
        """A manager with one GPU level: no staging; the level-0 pages of the request hold the bytes written."""
        helpers, manager = self.helpers, self.manager
        metadata = metadata if metadata is not None else self.metadata()
        metadata.prepare()
        assert (
            not metadata._has_mixed_precision_staging() and metadata.mixed_precision_staging is None
        )
        rows = 0
        for layer in sorted(manager.layer_offsets):
            assert metadata.get_mixed_precision_kv_view(layer) is None
            for index in range(8):
                assert torch.equal(
                    helpers._bytes(self.blocks.level0(self.request_id, layer, index)),
                    helpers._bytes(self.blocks.written[self.request_id, layer, index]),
                ), (layer, index)
                rows += self.block
        return rows

    def close(self, monkeypatch):
        self.manager.shutdown()
        cache_levels_switch.new_executor()


# ---- Kimi K3 (its checkpoint's text config) and the executor's builder of main's configurations ------------------


NUM_LAYERS, NUM_MLA, NUM_KDA = 93, 24, 69


def k3_text_config():
    """``text_config`` of the Kimi K3 checkpoint (``config.json`` of moonshotai/Kimi-K3), as the tree's class.
    The numbers the K3 router pins (``modeling_v2/models/kimi_k3_vl/routing.py``: ``_SM107_SHAPE``) are these."""
    from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig

    full = [4 * index for index in range(1, 24)] + [93]  # 1-indexed: 4, 8, ..., 92, 93
    config = KimiLinearConfig(
        vocab_size=163840,
        hidden_size=7168,
        intermediate_size=33792,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=96,
        num_key_value_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_nope=True,
        mla_use_output_gate=True,
        num_experts=896,
        num_experts_per_token=16,
        num_shared_experts=2,
        moe_intermediate_size=3072,
        routed_expert_hidden_size=3584,
        first_k_dense_replace=1,
        max_position_embeddings=1048576,
        linear_attn_config={
            "full_attn_layers": full,
            "kda_layers": [layer for layer in range(1, NUM_LAYERS + 1) if layer not in full],
            "head_dim": 128,
            "num_heads": 96,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
        },
        torch_dtype="bfloat16",
    )
    config.architectures = ["KimiLinearForCausalLM"]
    return config


def _k3_model_config(kv_dtype, spec_config=None):
    """What ``_create_kv_cache_manager`` reads of the model config. The checkpoint declares no KV quantization
    (BF16 KV); ``fp8`` is ``kv_cache_config.dtype: fp8`` as the engine applies it to the quant config."""
    quant_config = None
    if kv_dtype == "fp8":
        quant_config = SimpleNamespace(
            quant_mode=SimpleNamespace(
                has_fp8_kv_cache=lambda: True, has_fp4_kv_cache=lambda: False
            ),
            kv_cache_quant_algo="FP8",
            mamba_ssm_cache_dtype=None,
        )
    return SimpleNamespace(
        pretrained_config=k3_text_config(),
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        quant_config=quant_config,
        sparse_attention_config=None,
        spec_config=spec_config,
        attn_backend="TRTLLM",
        extra_attrs={},
        get_num_mamba_layers=lambda: NUM_KDA,
    )


def _creator(args, manager_cls, kv_dtype, engine, **facts_fields):
    """``KvCacheCreator`` as far as it decides the route of an old configuration, the levels, and builds the
    compression manager: its own functions, in the order of its ``__init__`` (what needs a whole model engine
    is given here: the deployment facts)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts

    kv_cache_config = args.kv_cache_config
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = args
    creator._model_engine = engine
    creator._kv_cache_config = kv_cache_config
    creator._kv_cache_manager_cls = manager_cls
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._cache_levels_effective = None
    creator._old_config_route = creator._old_configuration_route(args, engine)
    creator._level_method_declarations = creator._declared_level_method(
        args, engine, kv_cache_config, creator._old_config_route
    )
    cache_levels_switch.new_executor()
    if (
        wiring.read_cache_levels_switch(kv_cache_config, creator._level_method_declarations)
        is not None
    ):
        facts = CacheLevelsFacts(
            kv_cache_config=kv_cache_config,
            kv_dtype=kv_dtype,
            attn_backend="TRTLLM",
            compression_config=creator._method_config(),
            **facts_fields,
        )
        creator._cache_levels_effective = creator._export_effective_for(facts)
    if creator._old_config_route is not None:
        creator._settle_old_configuration()
    return creator


def _model_engine(model_type="plain", **fields):
    """What main's codec factory reads of a model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(
                    model_type=model_type, architectures=[], **fields
                ),
                quant_config=None,
            )
        ),
    )


N = 64


NEW_SPELLING = {"algorithm": "first_last_n", "first_n": N, "last_n": N}


def _mixed_kv(high="fp8", max_tokens=16384, host_bytes=0, cache_levels=None, **fields):
    """Main's mixed-precision KV, as a user writes it today."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        use_kv_cache_manager_v2=True,
        dtype=f"mixed_nvfp4_{high}",
        mixed_precision_first_n=N,
        mixed_precision_last_n=N,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _fp8_kv(max_tokens=16384, host_bytes=0, cache_levels=None, dtype="fp8", **fields):
    """The same deployment in the new spelling: the KV cache in the high dtype; the method is named separately."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        use_kv_cache_manager_v2=True,
        dtype=dtype,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


COLD = {"algorithm": "quantization_for_cold_page"}


def _cold_kv(max_tokens=1024, host_bytes=64 << 20, cache_levels=None, **fields):
    """A KV cache with a host cache, as a user of main's cold-page compression writes it."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        use_kv_cache_manager_v2=True,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )


def _shares_of(manager):
    return [
        (row["level"], row["share"], row["source"], row["bytes"])
        for row in manager._cache_levels_rules["shares"]
    ]


def _history_group(manager):
    native = manager.impl
    groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
    read = [group for group in groups if native.is_read_in_place_layer_group(group)]
    return read[0] if read else 0


def _scope(manager):
    return kv.ReuseScope(lora_id=None, salt=manager._derive_reuse_salt(None))
