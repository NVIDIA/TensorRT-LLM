# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels on the Kimi K3 manager (``KimiK3HybridCacheManager``): 24 MLA layers whose latent pages a low-precision
format converts, and 69 KDA layers whose recurrent state is kept as it is at every level.

Every GPU test builds the real manager class through the executor's builder (``_create_kv_cache_manager``) with the
layer layout of the Kimi K3 checkpoint (no weights) and drives it with the executor's calls: nothing configured is
main's manager; cold page brings pages back without a low GPU level; with a low GPU level the recurrent state, its
snapshots and the regions stay in gpu.hi, the MLA pages are read in gpu.lo through the staging reader (first N /
last N after a prefill chunk, a second request reads the reused blocks where they are), and under memory pressure
they go gpu.hi -> gpu.lo -> host and return to gpu.lo without a decode; main's mixed dtype and ``cold_page_v2`` on
the class; the level rules of the layer groups."""

import math
from types import SimpleNamespace

import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    NUM_KDA,
    NUM_MLA,
    _k3_model_config,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import as_layout as _as_layout
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import binding_to_torch_dtype
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
GIB = 1 << 30
BLOCK = 64  # tokens per block of the tree's Kimi K3 recipes (tests/integration/defs/accuracy/test_kimi3.py)
PRESSURE_TOKENS = 12288  # the launcher's memory-pressure budget (kv_cache_config.max_tokens)
LATENT = 512 + 64  # kv_lora_rank + qk_rope_head_dim: one key row of an MLA layer
STATE_SLOT_BYTES = NUM_KDA * (
    96 * 128 * 128 * 4 + (3 * 96 * 128) * 3 * 2
)  # FP32 state + BF16 conv window
assert STATE_SLOT_BYTES == 449_372_160
FIRST_LAST = {"name": "first_last_n", "first_n": BLOCK, "last_n": BLOCK}


# ---- the manager the executor builds for the Kimi K3 checkpoint -------------------------------------------------


def _facts(kv_cache_config, kv_dtype="bf16", **fields):
    """The deployment facts the executor has for the built-in Kimi K3 model before a manager exists."""
    fields.setdefault("attn_backend", "TRTLLM")
    fields.setdefault("attn_backend_cls", "TrtllmAttention")
    fields.setdefault("chunked_prefill", True)
    return CacheLevelsFacts(
        kv_cache_config=kv_cache_config,
        kv_dtype=DataType.FP8 if kv_dtype == "fp8" else DataType.BF16,
        **fields,
    )


def build_k3(
    cache_levels=None,
    *,
    kv_dtype="bf16",
    provider="family",
    max_tokens=PRESSURE_TOKENS,
    host_bytes=12 * GIB,
    interval=None,
    disk=None,
    max_batch_size=2,
):
    """The manager the executor builds for the Kimi K3 checkpoint: the class from the configuration, the mode
    and the codec provider from the class, then ``_create_kv_cache_manager`` (no model engine, no weights).

    Block reuse with a recurrent-state snapshot at the prompt end (the earlier Kimi K3 harness's setting), or
    with a periodic ``interval``. ``provider``: "family" = what the executor builds for the class, "main" =
    main's own cold-page compression (``kv_cache_compression_config``, no ``cache_levels``).
    """
    from tensorrt_llm._torch.pyexecutor._util import (
        _create_kv_cache_manager,
        create_kv_cache_compression_manager,
        get_kv_cache_manager_cls,
    )
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    model_config = _k3_model_config(kv_dtype)
    state = (
        MambaStateConfig(additional_snapshot_offsets_from_end=[0])
        if interval is None
        else MambaStateConfig(periodic_snapshot_interval=interval)
    )
    fields = {}
    if disk is not None:
        fields.update(disk_cache_size=disk[0], disk_cache_path=str(disk[1]))
    kv_cache_config = KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        tokens_per_block=BLOCK,
        mamba_state_config=state,
        cache_levels=_as_layout(cache_levels),
        **fields,
    )
    cls = get_kv_cache_manager_cls(model_config, kv_cache_config)
    assert cls is KimiK3HybridCacheManager
    cache_levels_switch.new_executor()
    engine = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=model_config),
    )
    codec_provider = None
    if provider == "main":
        codec_provider = create_kv_cache_compression_manager(
            ColdPageQuantizationCompressionConfig(),
            model_engine=engine,
            kv_cache_config=kv_cache_config,
        )
    elif wiring.read_cache_levels_switch(kv_cache_config) is not None:
        effective = wiring.export_effective_cache_levels(
            kv_cache_config, cls, _facts(kv_cache_config, kv_dtype)
        )
        if effective.mode != "offload":
            codec_provider = cls.create_cache_levels_codec_provider(
                effective.low_format, engine, kv_cache_config
            )
    return _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=cls,
        mapping=model_config.mapping,
        kv_cache_config=kv_cache_config,
        tokens_per_block=BLOCK,
        max_seq_len=max_tokens,
        max_batch_size=max_batch_size,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=8192,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
        enable_kv_cache_stats=True,
        # The executor hands every manager its execution stream. (Without one the manager takes torch's
        # current stream, the legacy NULL stream, which the lossless default codec refuses when it decodes a
        # page of the low GPU level into level 0.)
        execution_stream=torch.cuda.Stream(),
        cold_page_codec_provider=codec_provider,
    )


def build_k3_from_mains_configuration(
    kv_fields=None,
    compression=None,
    *,
    cache_levels=None,
    host_bytes=12 * GIB,
    max_tokens=PRESSURE_TOKENS,
):
    """The manager and the level method the executor's builder makes of MAIN'S configuration for the Kimi K3
    checkpoint (``KvCacheCreator``: the route of the old configuration, the method object it runs as, which
    carries the family's codec provider, and the derived level layout), bound as the executor binds it.
    ``kv_fields``: main's mixed-precision dtype (``dtype``, ``mixed_precision_first_n`` / ``_last_n``);
    ``compression``: ``kv_cache_compression_config``; ``cache_levels``: the user's shares. Block reuse with a
    recurrent-state snapshot at the prompt end, as in ``build_k3``. Returns ``(manager, method)``."""
    import cache_levels_helpers as old_configs

    from tensorrt_llm._torch.pyexecutor._util import (
        _create_kv_cache_manager,
        get_kv_cache_manager_cls,
    )

    model_config = _k3_model_config("bf16")
    kv_cache_config = KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        tokens_per_block=BLOCK,
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
        cache_levels=cache_levels,
        **(kv_fields or {}),
    )
    cls = get_kv_cache_manager_cls(model_config, kv_cache_config)
    assert cls is KimiK3HybridCacheManager
    engine = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=model_config),
    )
    creator = old_configs._creator(
        old_configs._args(kv_cache_config, compression),
        cls,
        DataType.BF16,
        engine,
        attn_backend_cls="TrtllmAttention",
        chunked_prefill=True,
    )
    method = creator._create_kv_cache_compression_manager(kv_cache_config)
    assert getattr(type(method), "is_level_method", False), type(method).__name__
    manager = _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=cls,
        mapping=model_config.mapping,
        kv_cache_config=kv_cache_config,
        tokens_per_block=BLOCK,
        max_seq_len=max_tokens,
        max_batch_size=2,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=8192,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
        enable_kv_cache_stats=True,
        execution_stream=torch.cuda.Stream(),
        cold_page_codec_provider=method,
    )
    try:
        method.bind_kv_cache_managers(manager)
    except BaseException:
        manager.shutdown()
        raise
    return manager, method


def _dropped(manager):
    """Pages memory pressure dropped so far, by ``(cache level, layer group)``."""
    dropped = {}
    for level, group, pages in manager.impl.get_level_counters()["dropped"]:
        key = (int(level), int(group))
        dropped[key] = dropped.get(key, 0) + int(pages)
    return dropped


def _groups(manager):
    """``(state layer group, MLA layer group)`` of a Kimi K3 manager without speculative decoding."""
    kinds = {row["kind"]: row["layer_group"] for row in wiring.layer_group_kinds(manager)}
    assert set(kinds) == {"state", "full history"}, kinds
    assert kinds["state"] == int(manager.ssm_layer_group_id)
    return kinds["state"], kinds["full history"]


def _levels(manager):
    """Per cache level: ``(name, precision, quota, {layer group: (slots, page bytes)})``."""
    native = manager.impl
    names = (
        manager._cache_levels_rules["levels"]
        if manager._cache_levels_rules
        else wiring.level_names_of(manager)
    )
    rows = []
    for level, name in enumerate(names):
        pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
        stats = native.get_storage_statistics(CacheLevel(level))
        held = {}
        for group, pool_group in enumerate(pool_groups):
            if native.holds_layer_group(CacheLevel(level), group):
                stat = stats[int(pool_group)]
                held[group] = (int(stat.total), sum(int(size) for size in stat.slot_sizes))
        rows.append(
            (
                name,
                native.cache_precision(CacheLevel(level)),
                int(native.get_quota(CacheLevel(level))),
                held,
            )
        )
    return rows


def _ops(manager, group=None):
    native = manager.impl
    if not getattr(native, "has_level_table", False):
        return {}
    pages = native.migration_op_pages() if group is None else native.migration_op_pages(group)
    return {str(name): int(count) for name, count in pages.items()}


# ---- the executor's calls ---------------------------------------------------------------------------------------


def _request(request_id, tokens, max_new_tokens=8):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _begin_chunk(manager, request, chunk=None, method=None):
    """Scheduler and executor side of one prefill chunk, up to the forward: snapshot points, create or resume
    the cache (the reused prefix comes back to the GPU here), allocate the chunk, bind the state slot. A level
    method the executor drives (``method``) gets its ``prepare_resources``, as the executor's resource cycle
    calls it."""
    manager.prepare_expect_snapshot_points([request])
    assert manager.prepare_context(request)
    remaining = request.context_remaining_length
    request.context_chunk_size = remaining if chunk is None else min(chunk, remaining)
    assert manager.resize_context(request, request.context_chunk_size)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_resources(batch)
    if method is not None:
        method.prepare_resources(batch)
    torch.cuda.synchronize()
    return batch


def _end_chunk(manager, request, batch, method=None):
    """Executor side after the forward of a prefill chunk: advance the request, commit, drive the policy (an
    executor-driven method after the manager's update, as the resource cycle does)."""
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    if method is not None:
        method.update_resources(batch)
    torch.cuda.synchronize()


def _free(manager, request, method=None):
    """The executor frees a request: the method first, then the manager."""
    if method is not None:
        method.free_resources(request)
    manager.free_resources(request)


def _state_pattern(buffer, index, seed):
    """Small integers (exact in FP32 and BF16) that differ by position, buffer and seed."""
    count = buffer[0].numel()
    ramp = (torch.arange(count, device=buffer.device) + 7 * index + seed) % 251
    return ramp.to(buffer.dtype).view(buffer[0].shape)


def _state_buffers(manager):
    return (*manager.all_ssm_states, *manager.all_conv_states)


def _write_state(manager, request_id, seed):
    """Fill the recurrent state of a request (every KDA layer: the FP32 state and the conv window)."""
    slot = manager.get_state_indices([request_id], [False])[0]
    for index, buffer in enumerate(_state_buffers(manager)):
        buffer[slot].copy_(_state_pattern(buffer, index, seed))
    torch.cuda.synchronize()


def _state_is(manager, request_id, seed):
    """Whether the recurrent state of a request holds, bit for bit, what ``_write_state`` wrote."""
    slot = manager.get_state_indices([request_id], [False])[0]
    buffers = _state_buffers(manager)
    assert len(buffers) == 2 * NUM_KDA
    return all(
        torch.equal(buffer[slot], _state_pattern(buffer, index, seed))
        for index, buffer in enumerate(buffers)
    )


class _Mla:
    """Known values in the level-0 pages of the 24 MLA layers of one prompt (what the forward would write)."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.dtype = binding_to_torch_dtype(manager.dtype)
        self.generator = torch.Generator().manual_seed(seed)
        self.layers = [
            layer
            for layer, local in sorted(manager.layer_offsets.items())
            if not manager._is_local_mamba_layer(local)
        ]
        assert len(self.layers) == NUM_MLA
        self.written = {}  # (layer, block) -> [1, BLOCK, 1, LATENT]

    def _values(self, shape):
        if self.dtype == torch.float8_e4m3fn:  # random codes without the two NaN codes
            magnitude = torch.randint(0, 0x7F, shape, generator=self.generator, dtype=torch.uint8)
            sign = torch.randint(0, 2, shape, generator=self.generator, dtype=torch.uint8) << 7
            return (magnitude | sign).cuda().view(torch.float8_e4m3fn)
        return (torch.randn(shape, generator=self.generator) * 3).to(self.dtype).cuda()

    def pages(self, request_id, layer):
        return self.manager.get_batch_cache_indices([request_id], layer)[0]

    def write(self, request_id):
        """Fill every block of the request that has a level-0 page and no known content yet."""
        cache = self.manager.kv_cache_map[request_id]
        blocks = -(-int(cache.capacity) // BLOCK)
        for layer in self.layers:
            view, pages = self.manager.get_buffers(layer, "NHD"), self.pages(request_id, layer)
            assert tuple(view.shape[1:]) == (1, BLOCK, 1, LATENT), view.shape
            for block in range(blocks):
                if (layer, block) in self.written or pages[block] < 0:
                    continue
                values = self._values(tuple(view.shape[1:]))
                view[pages[block]].copy_(values)
                self.written[layer, block] = values
        torch.cuda.synchronize()

    def level0(self, request_id, layer, block):
        """The level-0 page of a block of a request for a layer, or None when the block is not in level 0."""
        page = self.pages(request_id, layer)[block]
        return None if page < 0 else self.manager.get_buffers(layer, "NHD")[page]

    def returned(self, request_id, blocks):
        """Level-0 bytes of the first ``blocks`` blocks of a request, by (layer, block)."""
        result = {}
        for layer in self.layers:
            for block in range(blocks):
                page = self.level0(request_id, layer, block)
                assert page is not None, (layer, block)
                result[layer, block] = page.clone()
        return result


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


def _same(returned, expected):
    """Every returned page holds, bit for bit, the expected one."""
    assert returned and set(returned) <= set(expected)
    return all(torch.equal(_bytes(page), _bytes(expected[key])) for key, page in returned.items())


def _row_decode(written, dtype):
    """What the NVFP4 row records of ``written`` decode to: the reference encode (FlashInfer's quantizer) and an
    independent decode, the oracle of main's mixed-precision tests (``cache_levels_helpers`` has both)."""
    import cache_levels_helpers as staging_tests

    packed, scales = staging_tests._encode_rows(written, dtype)
    records = torch.cat((packed, scales), dim=-1)
    return staging_tests._decode_rows(records, written.shape[-1], dtype)


def _run_prompt(manager, request, mla=None, state_seed=None, chunk=None, method=None):
    """Prefill a prompt (in chunks of ``chunk`` tokens), writing known MLA rows and recurrent state."""
    while True:
        batch = _begin_chunk(manager, request, chunk, method)
        if mla is not None:
            mla.write(request.py_request_id)
        if state_seed is not None:
            _write_state(manager, request.py_request_id, state_seed)
        _end_chunk(manager, request, batch, method)
        if request.context_remaining_length == 0:
            return


def _pushed_out(native, level, groups, extra):
    """Whether the pool group of each of these layer groups at this level has evicted more pages than it holds
    plus ``extra`` (so what was written first has left the level)."""
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks)
        >= int(stats[pool_groups[group]].total) + extra
        for group in groups
        if native.holds_layer_group(CacheLevel(level), group)
    )


def _fill_until_pushed_out(manager, leaving, first_id=100, max_fillers=24, method=None):
    """Distinct filler prompts (each ends with a state snapshot) until the pages of the first prompt have left
    the given levels: ``leaving`` is a list of ``(level, layer groups, extra pages)``. Returns the number of
    fillers. A filler is sized so that the MLA pages leave in about six of them: every filler also sends one
    449 MB state snapshot down, and the level below must still hold the first prompt's when the reuse comes."""
    native = manager.impl
    _, mla_group = _groups(manager)
    mla_pages = sum(
        _levels(manager)[level][3][mla_group][0] + extra
        for level, groups, extra in leaving
        if mla_group in groups
    )
    longest = min(8192, (int(manager.max_seq_len) // BLOCK - 1) * BLOCK)
    tokens = min(longest, max(8, -(-mla_pages // 6)) * BLOCK)
    fillers = 0
    while not all(_pushed_out(native, level, groups, extra) for level, groups, extra in leaving):
        assert fillers < max_fillers, (
            f"{fillers} fillers of {tokens} tokens did not push the prompt's pages out"
        )
        filler = _request(
            first_id + fillers, [100000 * (fillers + 1) + token for token in range(tokens)]
        )
        _run_prompt(manager, filler, state_seed=50 + fillers, method=method)
        _free(manager, filler, method)
        fillers += 1
    torch.cuda.synchronize()
    return fillers


def _reuse(manager, request_id, prompt, method=None):
    """A request that extends ``prompt`` by three tokens, up to its first forward: returns
    ``(request, batch, reused tokens, tokens by the level their coldest page was at)``."""
    probe = _request(request_id, prompt + [5, 6, 7])
    batch = _begin_chunk(manager, probe, method=method)
    cache = manager.kv_cache_map[request_id]
    return (
        probe,
        batch,
        int(probe.prepopulated_prompt_len),
        [int(count) for count in cache.cached_tokens_by_level],
    )


def _round_trip(manager, prompt_blocks=4, seed=11, tail_tokens=0, method=None):
    """One prompt (``prompt_blocks`` full blocks and ``tail_tokens`` more) with known MLA rows and recurrent
    state is prefilled and ended; fillers push its MLA pages and its state snapshot off the GPU; a request that
    extends it reuses it. Returns what the first request wrote, what the second one finds in level 0, and what
    the levels counted."""
    state_group, mla_group = _groups(manager)
    gpu_levels = int(manager._first_level_below_gpu)
    prompt = list(range(1000, 1000 + prompt_blocks * BLOCK + tail_tokens))
    mla = _Mla(manager, seed)
    first = _request(1, prompt)
    _run_prompt(manager, first, mla, state_seed=3, method=method)
    assert int(manager.kv_cache_map[1].num_committed_tokens) == len(prompt)
    _free(manager, first, method)
    pages = prompt_blocks + bool(tail_tokens)
    leaving = [(0, [state_group], 1), (0, [mla_group], pages)] + [
        (level, [mla_group], pages) for level in range(1, gpu_levels)
    ]
    fillers = _fill_until_pushed_out(manager, leaving, method=method)
    before = _ops(manager)
    restored_before = _state_restored(manager)
    probe, batch, reused, by_level = _reuse(manager, 2, prompt, method)
    result = SimpleNamespace(
        mla=mla,
        written=mla.written,
        returned=None,
        fillers=fillers,
        reused=reused,
        by_level=by_level,
        ops_before=before,
        ops=_ops(manager),
        state_ok=_state_is(manager, 2, 3),
        state_pages_restored=_state_restored(manager) - restored_before,
        probe=probe,
        batch=batch,
        prompt=prompt,
    )
    return result


def _state_restored(manager):
    """State pages that came back into GPU level 0 from a level below, so far."""
    native = manager.impl
    pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(0))[
        int(manager.ssm_layer_group_id)
    ]
    return int(native.get_storage_statistics(CacheLevel(0))[pool_group].restored_blocks)


def _finish(manager, result, method=None):
    _free(manager, result.probe, method)
    # What the executor reads every iteration when statistics are on.
    manager.get_kv_cache_stats()
    manager.get_iteration_stats()


# ---- what the manager is, and what it is with nothing configured ----------------------------------------------

# Tiers and slots of the manager on the UNMODIFIED tree (run k3u-probe1, 2026-12-02, before any edit of the hybrid
# manager), max_tokens 12,288, 8 GiB host, batch 2: (level-0 quota, MLA slots, MLA page bytes, state slots,
# host state slots, host MLA slots).
MAIN = {
    "bf16": (2_730_491_904, 270, 1_769_472, 5, 16, 790),
    "fp8": (2_545_942_528, 331, 884_736, 5, 17, 1073),
}


@needs_gpu
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_the_manager_as_the_model_builds_it_and_nothing_configured_is_main(kv_dtype):
    """The layer groups, the commit rule and the quota model of the real class; and with no ``cache_levels`` (or
    mode ``offload``) the tiers and the slot counts are those of the tree before this work."""
    quota, mla_slots, mla_page, state_slots, host_state, host_mla = MAIN[kv_dtype]
    for cache_levels in (None, {"mode": "offload"}):
        manager = build_k3(cache_levels, kv_dtype=kv_dtype, host_bytes=8 * GIB)
        try:
            assert type(manager) is KimiK3HybridCacheManager and isinstance(
                manager, MambaHybridCacheManagerV2
            )
            assert manager._cache_levels is None and manager._cache_levels_mover is None
            assert manager._cache_levels_effective is None and manager._cache_levels_rules is None
            assert not manager.impl.has_level_table and manager.impl.read_in_place_level is None
            assert manager._level_plan is None
            state_group, mla_group = _groups(manager)
            kinds = wiring.layer_group_kinds(manager)
            assert (
                len(kinds[state_group]["layers"]) == NUM_KDA
                and len(kinds[mla_group]["layers"]) == NUM_MLA
            )
            assert kinds[state_group]["roles"] == ["conv_state", "ssm_state"]
            assert (
                kinds[mla_group]["roles"] == ["key"] and kinds[mla_group]["window_tokens"] is None
            )
            # The MLA layers are the checkpoint's full_attn_layers (0-indexed 3, 7, ..., 91, 92).
            assert [manager.pp_layers[layer] for layer in kinds[mla_group]["layers"]] == [
                *range(3, 92, 4),
                92,
            ]
            assert manager.kv_factor == 1 and set(manager.head_dim_per_layer) == {LATENT}
            assert manager.dtype == (DataType.FP8 if kv_dtype == "fp8" else DataType.BF16)
            assert manager._mamba_state_bytes_per_slot() == STATE_SLOT_BYTES
            assert (
                manager.replay_layer_group_id is None
                and not manager.kv_cache_manager_py_config.regions
            )
            # Commits: the manager rewrote the reuse policy; the native manager takes snapshot commits.
            assert str(manager.block_reuse_policy) == "per_request"
            assert manager.kv_cache_manager_py_config.commit_min_snapshot
            assert manager.kv_cache_manager_py_config.cold_typical_step is None
            levels = _levels(manager)
            assert [name for name, *_ in levels] == ["gpu.hi", "host.hi"]
            assert levels[0][2] == quota and levels[1][2] == 8 * GIB
            assert levels[0][3] == {
                mla_group: (mla_slots, mla_page),
                state_group: (state_slots, STATE_SLOT_BYTES),
            }
            assert levels[1][3] == {
                mla_group: (host_mla, mla_page),
                state_group: (host_state, STATE_SLOT_BYTES),
            }
            assert int(manager.max_seq_len) == PRESSURE_TOKENS and manager.can_evict
            assert manager._first_level_below_gpu == 1
        finally:
            manager.shutdown()


# ---- K1: the modes without a low-precision GPU level -----------------------------------------------------------

COLD_PAGE = {"mode": "cold_page"}
COLD_PAGE_RAW = {"mode": "cold_page", "low_format": "raw"}
COLD_PAGE_ROWS = {"mode": "cold_page", "low_format": "nvfp4_rows"}


@needs_gpu
@pytest.mark.parametrize(
    "name,cache_levels,kv_dtype",
    [
        ("cold_page", COLD_PAGE, "bf16"),
        ("cold_page", COLD_PAGE, "fp8"),
        ("raw", COLD_PAGE_RAW, "bf16"),
        ("nvfp4_rows", COLD_PAGE_ROWS, "bf16"),
    ],
)
def test_pages_leave_the_gpu_and_come_back_without_a_low_gpu_level(name, cache_levels, kv_dtype):
    """``mode: cold_page`` with the launcher's pressure budget: MLA pages and the state snapshot leave the GPU
    for host.lo and return. The recurrent state returns bit for bit in every format. The MLA rows return as the
    codec defines: with main's cold-page codec exactly the bytes main's own cold-page compression returns
    (``kv_cache_compression_config``, no ``cache_levels``); with ``raw`` the bytes written; with the row records
    the reference decode of the reference encode."""
    manager = build_k3(cache_levels, kv_dtype=kv_dtype)
    try:
        state_group, mla_group = _groups(manager)
        levels = _levels(manager)
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("host.lo", LOW)]
        effective = manager._cache_levels_effective
        assert (effective.requested_mode, effective.mode, effective.reasons) == (
            "cold_page",
            "cold_page",
            (),
        )
        assert effective.low_format == {"cold_page": "cold_page_blob"}.get(name, name)
        # The state pages have one size at every level: the codec leaves them as they are.
        assert levels[0][3][state_group][1] == levels[1][3][state_group][1] == STATE_SLOT_BYTES
        low_page = levels[1][3][mla_group][1]
        level0_page = levels[0][3][mla_group][1]
        row = {"cold_page": LATENT // 2 + LATENT // 16, "nvfp4_rows": 328}.get(name)
        assert low_page == (level0_page if name == "raw" else NUM_MLA * BLOCK * row)
        assert (
            manager.impl.read_in_place_level is None and manager._cache_levels_mover.reader is None
        )
        result = _round_trip(manager)
        blocks = result.reused // BLOCK
        returned = result.mla.returned(2, blocks)
        ops = {key: result.ops[key] - result.ops_before[key] for key in result.ops}
        _finish(manager, result)
    finally:
        manager.shutdown()
    assert result.reused == len(result.prompt) and result.by_level == [0, len(result.prompt)]
    assert result.state_ok and result.state_pages_restored == 1
    # The reuse brought the prompt's MLA pages and the state snapshot back into level 0 (the native counters
    # name the hop of a level by its precision: the snapshot's bytes are copied), and copied the snapshot into
    # the request's state slot (RAW_COPY: a snapshot taken or restored is a plain copy inside level 0).
    assert (ops["DECODE_LOW"], ops["RAW_COPY"]) == (blocks + 1, 1), ops
    dtype = torch.float8_e4m3fn if kv_dtype == "fp8" else torch.bfloat16
    if name == "raw":
        assert _same(returned, result.written)
        return
    assert not _same(returned, result.written), "the codec did not run"
    if name == "nvfp4_rows":
        expected = {key: _row_decode(result.written[key], dtype) for key in returned}
        assert _same(returned, expected)
        return
    # Main's own path with the same data.
    cache_levels_switch.new_executor()
    manager = build_k3(None, kv_dtype=kv_dtype, provider="main")
    try:
        assert manager._cache_levels is None and not manager.impl.has_level_table
        main = _round_trip(manager)
        main_returned = main.mla.returned(2, main.reused // BLOCK)
        _finish(manager, main)
    finally:
        manager.shutdown()
    assert (main.reused, main.by_level, main.fillers) == (
        result.reused,
        result.by_level,
        result.fillers,
    )
    assert main.state_ok and _same(main.written, result.written)
    assert _same(returned, main_returned)


# ---- K2: the quota model with a low-precision GPU level -------------------------------------------------------


def _gpu_lo(mode, low_format="raw", fraction=None, **fields):
    cache_levels = {"mode": mode, "low_format": low_format, **fields}
    if mode == "first_last_n":
        cache_levels["policy"] = dict(FIRST_LAST)
    if fraction is not None:
        cache_levels["gpu_lo_fraction"] = fraction
    return cache_levels


@needs_gpu
@pytest.mark.parametrize(
    "mode,host_lo",
    [("first_last_n", None), ("no_requant_cold_page", None), ("first_last_n", 1.0)],
    ids=["first_last_n", "no_requant_cold_page", "first_last_n_host_all_low"],
)
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
def test_recurrent_state_stays_in_gpu_level_0(mode, host_lo, low_format):
    """A low-precision GPU level at the launcher's pressure budget, with the mode's own share (0.7): the manager
    builds; the state, snapshot and region bytes are in level 0 (as many state slots as on main's manager), the
    low GPU level is sized for MLA pages only and the state layer group holds no slots in it; its pages fall
    from level 0 straight to the host level. A request must fit level 0 by itself."""
    main = build_k3(None)
    try:
        main_levels = _levels(main)
        main_quota = main_levels[0][2]
    finally:
        main.shutdown()
    fields = {} if host_lo is None else {"host_lo_fraction": host_lo}
    manager = build_k3(_gpu_lo(mode, low_format, **fields))
    try:
        state_group, mla_group = _groups(manager)
        native = manager.impl
        levels = _levels(manager)
        # first_last_n keeps the precision of a page that leaves the GPU by default: a high- and a low-precision
        # host level (four levels); with host_lo_fraction 1 the host is one low-precision level.
        four_levels = mode == "first_last_n" and host_lo is None
        below = [("host.hi", HIGH), ("host.lo", LOW)] if four_levels else [("host.lo", LOW)]
        assert [(level[0], level[1]) for level in levels] == [
            ("gpu.hi", HIGH),
            ("gpu.lo", LOW),
            *below,
        ]
        effective = manager._cache_levels_effective
        assert (effective.mode, effective.low_format, effective.reasons) == (mode, low_format, ())
        assert native.read_in_place_level == 1 and manager._first_level_below_gpu == 2
        # first N / last N with a host that holds low precision only (SCOPE item 26): what memory pressure takes
        # out of gpu.hi is quantized into gpu.lo, the pressure cell of cold page without re-quantization. gpu.hi
        # no longer ends its chain in any of the three layouts.
        ends_chain = False
        assert manager.can_evict == (not ends_chain) and manager._gpu_hi_ends_chain == ends_chain
        assert [
            group
            for group in (state_group, mla_group)
            if native.is_read_in_place_layer_group(group)
        ] == [mla_group]
        # The GPU budget is main's; what only level 0 can hold was taken out before the split.
        plan_hi, plan_lo = (int(spec.quota) for spec in manager._level_plan.levels[:2])
        budget = plan_hi + plan_lo
        assert 0 <= main_quota - budget < (8 << 20), (
            main_quota,
            budget,
        )  # the native manager rounds a level up
        # The token capacity of the whole GPU budget by the hybrid quota model, and its attention pages alone.
        tokens = int(manager._max_tokens_for_gpu_quota(budget, 0.95))
        assert tokens == PRESSURE_TOKENS
        attention = math.ceil(tokens * NUM_MLA * LATENT * 2 / 0.95)
        assert plan_lo == int(attention * 0.7)
        # The native manager rounds a level to its allocation unit.
        gpu_hi, gpu_lo = levels[0][2], levels[1][2]
        assert abs(gpu_hi - plan_hi) < (8 << 20) and abs(gpu_lo - plan_lo) < (8 << 20), (
            gpu_hi,
            gpu_lo,
        )
        # Level 0 holds every state slot main's manager has, and its share of the MLA pages; the low GPU level
        # holds no state slot.
        assert levels[0][3][state_group] == main_levels[0][3][state_group]
        main_mla_slots, level0_mla_slots = (
            main_levels[0][3][mla_group][0],
            levels[0][3][mla_group][0],
        )
        # (Not 0.3 of main's 270: one fresh prefill chunk of max_num_tokens must fit level 0, 128 pages.)
        assert 8192 // BLOCK <= level0_mla_slots < 0.5 * main_mla_slots, (
            level0_mla_slots,
            main_mla_slots,
        )
        assert set(levels[1][3]) == {mla_group} and not native.holds_layer_group(
            CacheLevel(1), state_group
        )
        skipped = [
            list(groups)
            for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups
        ]
        # Four levels: the state's pages go gpu.hi -> host.hi and never reach host.lo, so it holds no slots there
        # either; host.lo is all MLA pages (the history that leaves gpu.lo).
        assert skipped == [[], [state_group]] + ([[], [state_group]] if four_levels else [[]])
        page = levels[0][3][mla_group][1] if low_format == "raw" else NUM_MLA * BLOCK * 328
        slots = levels[1][3][mla_group][0]
        assert (
            levels[1][3][mla_group][1] == page and gpu_lo // page - 8 <= slots <= gpu_lo // page
        ), slots
        assert set(levels[2][3]) == {state_group, mla_group}
        if four_levels:
            assert set(levels[3][3]) == {mla_group}
            # host.lo's bytes are all MLA pages (a pool is a whole number of allocation units).
            host_lo_slots, low_page = levels[3][3][mla_group]
            assert host_lo_slots * low_page <= levels[3][2] < (host_lo_slots + 64) * low_page, (
                levels[3]
            )
        # Where the pages go. State: gpu.hi -> the host level, passing the low GPU level by, its bytes as they
        # are. MLA: under pressure alone gpu.hi -> gpu.lo -> host.lo; with the policy the blocks it keeps in
        # gpu.hi leave for host.hi and the blocks it moved to gpu.lo leave for host.lo.
        rules = {row["layer_group"]: row for row in manager._cache_levels_rules["life_cycles"]}

        def route(group):
            return [(hop["from"], hop["to"], hop["conversion"]) for hop in rules[group]["route"]]

        assert route(state_group)[0][:2] == ("gpu.hi", "drop" if ends_chain else below[0][0])
        assert not rules[state_group]["route"][0]["changes_size"]
        assert all(entry["page_bytes"] == STATE_SLOT_BYTES for entry in rules[state_group]["holds"])
        if four_levels:
            assert route(mla_group)[:2] == [
                ("gpu.hi", "host.hi", "lossless pack"),
                ("gpu.lo", "host.lo", "plain copy"),
            ]
        else:
            # Memory pressure lowers a precision in the mode that is built on it (cold page without
            # re-quantization), and with first N / last N on a host that holds low precision only (SCOPE item
            # 26: the same pressure cell): level-0 pages are quantized into the low GPU level.
            first_hop = ("gpu.hi", "gpu.lo", "encode to low precision")
            assert route(mla_group)[:2] == [first_hop, ("gpu.lo", "host.lo", "plain copy")]
        assert rules[state_group]["read_at"] == ["gpu.hi"] and rules[mla_group]["read_at"] == [
            "gpu.hi",
            "gpu.lo",
        ]
        assert rules[mla_group]["reader"] and not rules[state_group]["reader"]
        # Admission: the longest request is what level 0 holds, as without a low GPU level.
        limit = manager.cache_levels_request_limit()
        assert limit == int(manager.max_seq_len) < PRESSURE_TOKENS
        assert limit <= levels[0][3][mla_group][0] * BLOCK
        fits = _request(1, list(range(limit - 8)))
        long = _request(2, list(range(limit + BLOCK)))
        assert manager.cache_levels_refusal(fits) is None
        assert "must fit GPU cache level 0" in manager.cache_levels_refusal(long)
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


@needs_gpu
def test_two_gpu_levels_without_a_host():
    """``first_last_n`` with no cache level below the GPU: the manager builds and the MLA pages are read in the
    low GPU level. gpu.hi ends its chain here (the method moves blocks by transfer; the transition matrix
    gives level 0 no pressure successor), so no recurrent-state page can ever get into the low GPU level: the
    state layer group holds no slots there and its pages stay in level 0, as with a host cache (the test
    above). (While memory pressure still pushed gpu.hi pages into gpu.lo, it had to keep slots there: E8c.)"""
    manager = build_k3(_gpu_lo("first_last_n"), host_bytes=0)
    try:
        state_group, mla_group = _groups(manager)
        native = manager.impl
        levels = _levels(manager)
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("gpu.lo", LOW)]
        assert native.is_read_in_place_layer_group(
            mla_group
        ) and not native.is_read_in_place_layer_group(state_group)
        assert not native.holds_layer_group(CacheLevel(1), state_group)
        assert native.eviction_successor(CacheLevel(0)) is None  # its pages stay in level 0
        assert not manager.can_evict and manager._first_level_below_gpu == 2
        assert set(levels[1][3]) == {mla_group}
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


# ---- K3: the MLA pages are read in the low-precision GPU level -------------------------------------------------


def _staged(manager, request_id, cached_tokens, name):
    """The staging copy main's attention would read for one request with ``cached_tokens`` cached tokens."""
    reader = manager._cache_levels_mover.reader
    staging = reader.create_staging(
        manager,
        Buffers(),
        rows=2,
        layout="NHD",
        pool_layout="NHD",
        tokens_per_block=BLOCK,
        name=name,
    )
    staging.update([request_id], [cached_tokens], [0], capture_graph=False)
    return staging


def _check_staged_rows(
    manager, mla, request_id, cached_tokens, name, low_format, decoded_blocks=()
):
    """Every MLA layer, every block that holds cached tokens: the staging presents the rows written (a block in
    level 0, and a block in the low GPU level under ``raw``) or the reference decode of their row records
    (``nvfp4_rows``: a block in the low GPU level, and a block of ``decoded_blocks``, which the codec decoded
    back into level 0). Returns the blocks of the request that sit in the low GPU level."""
    cache = manager.kv_cache_map[request_id]
    _, mla_group = _groups(manager)
    blocks = -(-cached_tokens // BLOCK)
    in_low = [int(slot) >= 0 for slot in list(cache.get_in_place_page_indices(mla_group))[:blocks]]
    in_level0 = [int(slot) >= 0 for slot in list(cache.get_base_page_indices(mla_group))[:blocks]]
    assert all(low != high for low, high in zip(in_low, in_level0)), (in_low, in_level0)
    staging = _staged(manager, request_id, cached_tokens, name)
    dtype = mla.dtype
    for layer in mla.layers:
        assert staging.manager is manager
        staging.convert(layer)
        torch.cuda.synchronize()
        view = staging.get_buffers(layer, "NHD")
        for block in range(blocks):
            tokens = min(BLOCK, cached_tokens - block * BLOCK)
            written = mla.written[layer, block]
            converted = low_format == "nvfp4_rows" and (in_low[block] or block in decoded_blocks)
            expected = _row_decode(written, dtype) if converted else written
            staged = view[block]
            assert torch.equal(_bytes(staged[:, :tokens]), _bytes(expected[:, :tokens])), (
                layer,
                block,
            )
            if not in_low[block]:
                level0 = mla.level0(request_id, layer, block)
                assert torch.equal(_bytes(level0[:, :tokens]), _bytes(expected[:, :tokens])), (
                    layer,
                    block,
                )
    return [block for block, low in enumerate(in_low) if low]


@needs_gpu
@pytest.mark.parametrize(
    "low_format,kv_dtype",
    [("raw", "bf16"), ("nvfp4_rows", "bf16"), ("raw", "fp8"), ("nvfp4_rows", "fp8")],
)
def test_the_policy_moves_what_is_committed_and_attention_reads_it_in_the_low_gpu_level(
    low_format, kv_dtype
):
    """``first_last_n`` through the configuration on the real manager, snapshots every 512 tokens, prefill in
    chunks of 256 tokens.

    The policy is driven after every prefill chunk (the hybrid manager's context update calls the cache-levels
    step hook). A chunk that does not end at a snapshot point commits nothing, so nothing can move; at a
    snapshot point the prompt up to it is committed and its blocks outside the first 64 and the last 64
    committed tokens go to the low GPU level. The staging presents every MLA layer's rows of both levels. A
    second request reuses the prompt: its blocks are read where they are, nothing is decoded back, the
    recurrent state comes from the snapshot. Tokens generated afterwards are not committed and stay in level 0.
    """
    manager = build_k3(_gpu_lo("first_last_n", low_format), kv_dtype=kv_dtype, interval=512)
    try:
        state_group, mla_group = _groups(manager)
        mover, native = manager._cache_levels_mover, manager.impl
        reader = mover.reader
        assert (
            reader is not None
            and reader.kind == "staging"
            and reader.layout.low_format == low_format
        )
        assert (
            reader is manager.cache_levels_reader
            and reader.read_mode == "convert" == reader.read_taken()
        )
        assert tuple(reader.layer_group_ids) == (mla_group,) and mover.layer_group_id == mla_group
        # Every MLA layer is staged, no KDA layer is.
        mla = _Mla(manager, 21)
        assert sorted(reader.layout.layers) == mla.layers
        assert all(manager.cache_levels_layer_has_reader(layer) for layer in mla.layers)
        kda = [layer for layer in manager.layer_offsets if layer not in mla.layers]
        assert len(kda) == NUM_KDA and not any(
            manager.cache_levels_layer_has_reader(layer) for layer in kda
        )
        assert mover.policy is not None and str(manager.block_reuse_policy) == "per_request"

        prompt = list(
            range(2000, 2000 + 16 * BLOCK)
        )  # 1,024 tokens: snapshot points at 512 and 1,024
        first = _request(1, prompt)
        cache = None
        moved, committed, steps = [], [], []
        for chunk in range(4):
            batch = _begin_chunk(manager, first, 4 * BLOCK)
            cache = manager.kv_cache_map[1]
            mla.write(1)
            _write_state(manager, 1, 3 + chunk)
            _end_chunk(manager, first, batch)
            committed.append(int(cache.num_committed_tokens))
            moved.append(mover.pages_moved)
            steps.append(mover.steps)
        # The hook ran after every chunk; commits happen at the snapshot points only.
        assert steps == [1, 2, 3, 4]
        assert committed == [0, 512, 512, 1024]
        # Committed 512: blocks 1..6 move (block 0 = first N, block 7 = last N). Committed 1,024: blocks 1..14.
        assert moved == [0, 6, 6, 14]
        low_blocks = _check_staged_rows(
            manager, mla, 1, len(prompt), f"k3_{low_format}_{kv_dtype}_a", low_format
        )
        assert low_blocks == list(range(1, 15))
        assert _ops(manager, mla_group)["ENCODE_LOW"] == 14 and _ops(manager)["DECODE_LOW"] == 0
        assert tuple(native.device_level_moves()) == (14, 0)
        # The state layer group moved nowhere: two snapshots were taken (plain copies inside level 0).
        state_ops = _ops(manager, state_group)
        assert state_ops.pop("RAW_COPY") == 2 and not any(state_ops.values()), state_ops
        assert _state_is(manager, 1, 6)

        # Generation: the new tokens are written into level 0 and are never committed by this manager.
        first.state = LlmRequestState.GENERATION_IN_PROGRESS
        first.add_new_token(7, 0)
        first.py_num_accepted_draft_tokens = 0
        first.py_rewind_len = 0
        for _ in range(3):
            assert manager.try_allocate_generation(first)
            generation = ScheduledRequests()
            first.add_new_token(9, 0)
            generation.generation_requests.append(first)
            manager.update_resources(generation)
        torch.cuda.synchronize()
        assert (
            int(cache.num_committed_tokens) == 1024 and mover.pages_moved == 14 and mover.steps == 7
        )
        assert (
            int(cache.get_base_page_indices(mla_group)[16]) >= 0
        )  # the generated tokens' block: level 0
        manager.free_resources(first)

        # A second request reuses the prompt: the reused blocks are read in the low GPU level.
        probe, batch, reused, by_level = _reuse(manager, 2, prompt)
        assert (
            reused == len(prompt)
            and by_level[0] + by_level[1] == len(prompt)
            and by_level[1] == 14 * BLOCK
        )
        assert _state_is(manager, 2, 6)
        low_blocks = _check_staged_rows(
            manager, mla, 2, len(prompt), f"k3_{low_format}_{kv_dtype}_b", low_format
        )
        assert low_blocks == list(range(1, 15))
        # Nothing was converted again and nothing was decoded back into level 0.
        assert _ops(manager, mla_group)["ENCODE_LOW"] == 14 and _ops(manager)["DECODE_LOW"] == 0
        counts = reader.read_counts()
        assert counts["batches"] == 2
        assert (
            counts["level1_blocks"] == 2 * 14 * NUM_MLA
            and counts["level0_blocks"] == 2 * 2 * NUM_MLA
        )
        manager.free_resources(probe)
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
def test_the_attention_metadata_stages_every_mla_layer(low_format):
    """The TRTLLM attention metadata (the backend of Kimi K3's MLA layers) on the real manager: once blocks sit
    in the low GPU level, ``prepare()`` passes the guard and builds main's staging copy from the manager's
    reader; ``mixed_precision_kv_staging(layer)``, the context ``MLA.forward_impl`` runs every layer in, hands
    the layer the staging copy with the rows of both GPU levels, for each of the 24 MLA layers. A KDA layer has
    no staging (its state is not attention KV)."""
    import cache_levels_helpers as staging_tests

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    manager = build_k3(_gpu_lo("first_last_n", low_format), interval=512)
    try:
        _, mla_group = _groups(manager)
        reader = manager._cache_levels_mover.reader
        mla = _Mla(manager, 41)
        prompt = list(range(3000, 3000 + 16 * BLOCK))
        request = _request(1, prompt)
        _run_prompt(manager, request, mla, state_seed=3, chunk=8 * BLOCK)
        cache = manager.kv_cache_map[1]
        in_low = [int(slot) >= 0 for slot in list(cache.get_in_place_page_indices(mla_group))[:16]]
        assert in_low == [False] + [True] * 14 + [False]
        # One generation step: 1,024 cached tokens, one new token.
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.add_new_token(7, 0)
        request.py_num_accepted_draft_tokens = 0
        request.py_rewind_len = 0
        assert manager.try_allocate_generation(request)
        metadata = staging_tests._metadata(
            TrtllmAttention, manager, [1], [len(prompt)], [1], False, mamba_metadata=False
        )
        metadata.prepare()
        assert metadata._has_mixed_precision_staging()
        staging = metadata.mixed_precision_staging
        assert staging is not None and staging.manager is manager
        counts = reader.read_counts()
        assert (counts["batches"], counts["level1_blocks"], counts["level0_blocks"]) == (
            1,
            14 * NUM_MLA,
            2 * NUM_MLA,
        )
        kda = [layer for layer in manager.layer_offsets if layer not in mla.layers]
        assert all(metadata.get_mixed_precision_kv_view(layer) is None for layer in kda)
        # The TRTLLM metadata stages pages of min(tokens_per_block, 32) tokens: a 64-token block of the manager
        # is two pages of the staging copy.
        page_tokens = int(staging.tokens_per_block)
        assert page_tokens == 32 and BLOCK % page_tokens == 0
        pages_per_block = BLOCK // page_tokens
        for layer in mla.layers:
            assert metadata._mixed_precision_staging_takes_layer(layer)
            assert metadata.get_mixed_precision_kv_view(layer) is staging
            with metadata.mixed_precision_kv_staging(layer):
                # Inside the context the metadata's cache manager IS the staging copy.
                assert metadata.kv_cache_manager is staging
                view = staging.get_buffers(layer, staging.layout)
                for block in range(16):
                    written = mla.written[layer, block]
                    expected = (
                        _row_decode(written, mla.dtype)
                        if in_low[block] and low_format == "nvfp4_rows"
                        else written
                    )
                    # One KV head: the token rows are in the same order in either layout.
                    staged = torch.cat(
                        [
                            view[block * pages_per_block + part].reshape(page_tokens, LATENT)
                            for part in range(pages_per_block)
                        ]
                    )
                    assert torch.equal(_bytes(staged), _bytes(expected.reshape(BLOCK, LATENT))), (
                        layer,
                        block,
                    )
            assert metadata.kv_cache_manager is manager
        torch.cuda.synchronize()
        assert _ops(manager, mla_group)["DECODE_LOW"] == 0
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize(
    "low_format,tail_tokens", [("raw", 0), ("nvfp4_rows", 0), ("raw", 17), ("nvfp4_rows", 17)]
)
def test_memory_pressure_sends_mla_pages_through_the_low_gpu_level_and_state_past_it(
    low_format, tail_tokens
):
    """``no_requant_cold_page`` (no policy): fillers push the prompt's MLA pages GPU high -> GPU low (converted
    once) -> host (plain copy) and its state snapshot GPU high -> host. The request that reuses it gets the MLA
    pages back into the low GPU level by a plain copy and reads them there, and its recurrent state from the
    snapshot, bit for bit. Not one full block is decoded into level 0; a prompt that ends inside a block has
    that one block decoded (the request goes on writing into it), which is the only decode."""
    manager = build_k3(_gpu_lo("no_requant_cold_page", low_format, fraction=0.3))
    try:
        state_group, mla_group = _groups(manager)
        native = manager.impl
        assert (
            manager._cache_levels_mover.policy is None
            and manager._cache_levels_mover.reader is not None
        )
        result = _round_trip(manager, seed=31, tail_tokens=tail_tokens)
        if tail_tokens:
            # SCOPE item 25: nothing is decoded. The prompt ends inside a block; that block is not quantized (a
            # request could still write it) and is dropped when memory pressure takes it, and the recurrent
            # state can be restored only from the snapshot the first request left at the prompt's END. So the
            # request reuses nothing and computes the prompt again. (Before: the whole prompt was reused, with
            # one decode of the block it ends in.)
            assert len(result.prompt) == 4 * BLOCK + tail_tokens
            assert (
                result.reused == 0
                and result.by_level == [0, 0, 0]
                and result.state_pages_restored == 0
            )
            assert (
                _ops(manager, mla_group)["DECODE_LOW"] == 0
                and tuple(native.device_level_moves())[1] == 0
            )
            _finish(manager, result)
            return
        blocks = result.reused // BLOCK
        assert result.reused == len(result.prompt) == 4 * BLOCK + tail_tokens
        # Every reused token came from the host level; the state snapshot came back into level 0.
        assert result.by_level == [0, 0, len(result.prompt)], result.by_level
        assert result.state_ok and result.state_pages_restored == 1
        cache = manager.kv_cache_map[2]
        assert all(
            int(slot) >= 0 for slot in list(cache.get_in_place_page_indices(mla_group))[:blocks]
        )
        low_blocks = _check_staged_rows(
            manager,
            result.mla,
            2,
            len(result.prompt),
            f"k3p_{low_format}_{tail_tokens}",
            low_format,
            decoded_blocks=(blocks,),
        )
        assert low_blocks == list(range(blocks))
        mla_ops = _ops(manager, mla_group)
        delta = {key: result.ops[key] - result.ops_before[key] for key in result.ops}
        # The reuse: plain copies host -> GPU low for the MLA pages and not one full block decoded from low
        # precision; the state snapshot's return is the one DECODE_LOW of the other layer group.
        assert mla_ops["DECODE_LOW"] == bool(tail_tokens)
        assert mla_ops["ENCODE_LOW"] >= blocks and mla_ops["RAW_COPY"] >= 2 * blocks
        assert delta["RAW_COPY"] >= blocks and delta["DECODE_LOW"] == 1 + bool(tail_tokens)
        assert tuple(native.device_level_moves())[1] == bool(tail_tokens)
        _finish(manager, result)
    finally:
        manager.shutdown()


MIXED_DTYPE = {
    "dtype": "mixed_nvfp4_bfloat16",
    "mixed_precision_first_n": BLOCK,
    "mixed_precision_last_n": BLOCK,
}
COLD_PAGE_V2 = {"algorithm": "quantization_for_cold_page", "cold_page_v2": True}


@needs_gpu
def test_mains_mixed_dtype_keeps_the_history_that_leaves_gpu_lo_in_host_lo():
    """Main's mixed-precision dtype (``mixed_nvfp4_bfloat16``, first / last 64 tokens) on the Kimi K3 class with a
    host cache, under the launcher's pressure budget, default shares (the host split like the GPU): gpu.hi,
    gpu.lo, host.hi, host.lo. The recurrent state goes gpu.hi -> host.hi and never reaches host.lo, so it holds no
    slots there: all of host.lo is MLA pages, the history the method moved to gpu.lo, which memory pressure pushes
    on to host.lo. A prompt whose history went gpu.lo -> host.lo behind fillers that pushed more pages there than
    a split sized by the typical request leaves for the history is reused whole: nothing of the history is
    dropped, the moved blocks are read in gpu.lo, the state comes back bit for bit."""
    manager, method = build_k3_from_mains_configuration(MIXED_DTYPE)
    try:
        state_group, mla_group = _groups(manager)
        levels, rules = _levels(manager), manager._cache_levels_rules
        assert [name for name, *_ in levels] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
        assert (
            rules["configuration"]["old_configuration"] == "mixed_dtype"
            and rules["mode"] == "first_last_n"
        )
        shares = {row["level"]: row for row in rules["shares"]}
        assert shares["host.lo"]["share"] == shares["gpu.lo"]["share"]
        assert "the share of gpu" in shares["host.lo"]["source"]
        skipped = [
            list(groups)
            for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups
        ]
        assert skipped == [[], [state_group], [], [state_group]]
        assert set(levels[2][3]) == {state_group, mla_group} and set(levels[3][3]) == {mla_group}
        host_lo_slots, low_page = levels[3][3][mla_group]
        assert host_lo_slots * low_page <= levels[3][2] < (host_lo_slots + 64) * low_page, levels[3]
        # What a split of host.lo by the typical request (the split host.hi has) would have left the history.
        host_hi_states, state_bytes = levels[2][3][state_group]
        host_hi_pages = levels[2][3][mla_group][0]
        split = host_hi_pages * low_page / (host_hi_pages * low_page + host_hi_states * state_bytes)
        typical_split_pages = int(levels[3][2] * split / low_page)
        assert typical_split_pages < host_lo_slots // 4, (typical_split_pages, host_lo_slots)

        prompt = list(range(5000, 5000 + 12 * BLOCK + 17))
        mla = _Mla(manager, 51)
        first = _request(1, prompt)
        _run_prompt(manager, first, mla, state_seed=7, method=method)
        cache = manager.kv_cache_map[1]
        moved = [int(slot) >= 0 for slot in list(cache.get_in_place_page_indices(mla_group))[:13]]
        assert moved == [False] + [True] * 10 + [False, False], (
            moved
        )  # the first and last 64 tokens stay
        _free(manager, first, method)
        # The prompt's 10 moved pages leave gpu.lo behind the fillers' history, and more history enters host.lo
        # after them than the typical split leaves room for.
        _fill_until_pushed_out(
            manager, [(1, [mla_group], 10 + typical_split_pages + 32)], method=method
        )
        native = manager.impl
        host_lo_in = int(
            native.get_storage_statistics(CacheLevel(1))[
                native.get_life_cycle_pool_group_indices(CacheLevel(1))[mla_group]
            ].evicted_blocks
        )
        dropped = _dropped(manager)
        probe, batch, reused, by_level = _reuse(manager, 2, prompt, method)
        assert host_lo_in > typical_split_pages + 10
        assert not dropped.get((3, mla_group)) and not dropped.get((1, mla_group))
        assert reused == len(prompt) and by_level[3] > 0, (reused, by_level)
        assert _state_is(manager, 2, 7)
        low_blocks = _check_staged_rows(
            manager, mla, 2, len(prompt), "k3_mixed_press", "nvfp4_rows"
        )
        assert low_blocks == list(range(1, 11))
        assert _ops(manager, mla_group)["DECODE_LOW"] == 0
        _free(manager, probe, method)
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("host_lo", [None, 1.0], ids=["default_shares", "host_all_low"])
def test_cold_page_v2_keeps_the_block_of_the_prompt_end_snapshot(host_lo):
    """Main's cold page without re-quantization (``cold_page_v2``) on the Kimi K3 class under the launcher's
    pressure budget, a prompt that ends inside a block. Memory pressure quantizes only full committed pages into
    gpu.lo (read there; plain copies to host.lo and back); the prompt's partly filled last block, where its only
    recurrent-state snapshot is taken, is never quantized.

    Default shares: the method builds a small host.hi for that block. The reuse tree's page of it carries host.hi
    as its own pressure target, leaves the GPU as it is (lossless pack) and comes back as it was written
    (lossless unpack); the state snapshot goes gpu.hi -> host.lo as it is. The prompt is reused whole; not one
    page is decoded from low precision, none is dropped from gpu.hi. With the host all low precision
    (``host_lo_fraction: 1``) there is no such level: memory pressure drops that page, and with it the only
    snapshot, so nothing of the prompt is reused. (gpu.lo's share pinned to 0.3, as in the pressure test above:
    at this one-GPU budget gpu.hi must keep room for the prompt next to the 449 MB state slots.)"""
    cache_levels = (
        {"gpu_lo_fraction": 0.3}
        if host_lo is None
        else {"gpu_lo_fraction": 0.3, "host_lo_fraction": host_lo}
    )
    manager, method = build_k3_from_mains_configuration(
        compression=COLD_PAGE_V2, cache_levels=cache_levels
    )
    try:
        state_group, mla_group = _groups(manager)
        levels, rules = _levels(manager), manager._cache_levels_rules
        table = rules["transition_matrix"]["table"]
        assert rules["configuration"]["old_configuration"] == "cold_page"
        assert (rules["mode"], rules["low_format"]) == ("no_requant_cold_page", "nvfp4_rows")
        names = [name for name, *_ in levels]
        skipped = [
            list(groups)
            for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups
        ]
        if host_lo is None:
            assert names == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
            # host.hi only for the pages a request can still write: no state slot, a small share of the host.
            assert skipped == [[], [state_group], [state_group], []]
            assert set(levels[2][3]) == {mla_group} and set(levels[3][3]) == {
                state_group,
                mla_group,
            }
            share = {row["level"]: row for row in rules["shares"]}["host.hi"]
            assert (
                0 < share["share"] <= 0.05
                and share["source"] == "default of quantization_for_cold_page"
            ), share
            assert table[0] == [".", "P enc", "T pack", "-"] and table[2][0] == "R unpack", table
            assert not any(cell.startswith(("R dec", "A dec", "P dec")) for cell in table[1]), table
        else:
            assert names == ["gpu.hi", "gpu.lo", "host.lo"] and skipped == [[], [state_group], []]
        result = _round_trip(manager, seed=61, tail_tokens=17, method=method)
        native = manager.impl
        mla_ops = _ops(manager, mla_group)
        dropped = _dropped(manager)
        assert len(result.prompt) == 4 * BLOCK + 17
        assert mla_ops["DECODE_LOW"] == 0 and tuple(native.device_level_moves())[1] == 0
        if host_lo is not None:
            assert result.reused == 0 and result.state_pages_restored == 0
            assert dropped.get((0, mla_group), 0) >= 1
            _finish(manager, result, method)
            return
        assert result.reused == len(result.prompt) and result.by_level[:2] == [0, 0], (
            result.by_level
        )
        assert result.state_ok and result.state_pages_restored == 1
        assert not dropped.get((0, mla_group)), dropped
        assert method.stats()["cold_page_v2_tail_marks"] > 0
        # The full blocks: quantized once into gpu.lo, plain copies through host.lo, read in gpu.lo. The tail
        # block: packed into host.hi and copied into the reusing request's own gpu.hi page, as it was written.
        assert mla_ops["ENCODE_LOW"] >= 4 and mla_ops["ENCODE_HIGH"] >= 1
        low_blocks = _check_staged_rows(
            manager, result.mla, 2, len(result.prompt), "k3_cpv2_tail", "nvfp4_rows"
        )
        assert low_blocks == [0, 1, 2, 3]
        _finish(manager, result, method)
    finally:
        manager.shutdown()


@needs_gpu
def test_the_pools_built_again_for_the_default_shares_keep_the_recurrent_state_in_gpu_hi():
    """Main's cold page without re-quantization on the Kimi K3 class at the launcher's pressure budget, default
    shares. The mode's share of gpu.lo (0.7 of the attention pages' bytes) leaves gpu.hi short of the longest
    request next to the 449 MB state slots, so the pools are built again with a smaller share
    (``levels.manager.fit_default_shares``). That build divides the GPU levels as the first one did: the states,
    their snapshots and the regions stay in gpu.hi, gpu.lo gets the new share of the attention pages' bytes (not
    of the whole GPU budget), and gpu.hi holds the longest request by itself."""
    manager, _ = build_k3_from_mains_configuration(compression=COLD_PAGE_V2)
    try:
        fit, levels = manager._cache_levels_default_fit, _levels(manager)
        assert fit["planned_gpu_lo_share"] == 0.7 and fit["rebuilds"] >= 1 and fit["fits"], fit
        assert {hardware: share for hardware, share, _ in manager._level_plan.shares}["gpu"] == fit[
            "gpu_lo_share"
        ]
        assert manager.max_seq_len == PRESSURE_TOKENS
        state_group, mla_group = _groups(manager)
        (gpu_hi, _, gpu_hi_bytes, gpu_hi_slots), (gpu_lo, _, gpu_lo_bytes, gpu_lo_slots) = levels[
            :2
        ]
        assert (gpu_hi, gpu_lo) == ("gpu.hi", "gpu.lo") and set(gpu_lo_slots) == {mla_group}
        assert gpu_lo_bytes < fit["gpu_lo_share"] * (gpu_hi_bytes + gpu_lo_bytes), levels[:2]
        assert (
            gpu_hi_slots[mla_group][0] * BLOCK >= PRESSURE_TOKENS
            and gpu_hi_slots[state_group][0] >= 2
        )
    finally:
        manager.shutdown()


# ---- K4 and the class level (no GPU) ----------------------------------------------------------------------------


@needs_gpu
def test_level_rules_of_the_kimi_k3_manager():
    """The rule table of the manager in the four-level layout (``first_last_n`` with a high-precision host
    level): which layer group is where, read where, goes where."""
    cache_levels = _gpu_lo("first_last_n", "nvfp4_rows", host_lo_fraction=0.5)
    manager = build_k3(cache_levels)
    try:
        state_group, mla_group = _groups(manager)
        rules = manager._cache_levels_rules
        assert rules["manager"] == "KimiK3HybridCacheManager" and rules["mode"] == "first_last_n"
        assert (
            rules["levels"] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
            and rules["low_format"] == "nvfp4_rows"
        )
        rows = {row["layer_group"]: row for row in rules["life_cycles"]}
        state, mla = rows[state_group], rows[mla_group]
        assert state["kind"] == "state" and len(state["layers"]) == NUM_KDA
        assert (
            mla["kind"] == "full history"
            and len(mla["layers"]) == NUM_MLA
            and mla["roles"] == ["key"]
        )
        held = lambda row: [entry["level"] for entry in row["holds"]]  # noqa: E731
        assert held(mla) == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
        assert "gpu.lo" not in held(state) and held(state)[0] == "gpu.hi"
        assert mla["read_at"] == ["gpu.hi", "gpu.lo"] and state["read_at"] == ["gpu.hi"]
        hops = lambda row, key: [(hop["from"], hop["to"], hop["conversion"]) for hop in row[key]]  # noqa: E731
        assert hops(mla, "route")[:2] == [
            ("gpu.hi", "host.hi", "lossless pack"),
            ("gpu.lo", "host.lo", "plain copy"),
        ]
        assert ("host.lo", "gpu.lo", "plain copy") in hops(mla, "returns")
        assert ("host.hi", "gpu.hi", "lossless unpack") in hops(mla, "returns")
        assert hops(state, "route")[0][:2] == ("gpu.hi", "host.hi")
        assert all(hop[1] == "gpu.hi" for hop in hops(state, "returns"))
        assert all(entry["page_bytes"] == STATE_SLOT_BYTES for entry in state["holds"])
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


# ---- Kimi K3.1 (KimiK3DSAHybridCacheManager): MLA + DSA indexer keys, as far as it builds at unit level -------
