# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix on the Kimi K3 manager (``KimiK3HybridCacheManager``): 24 MLA layers whose latent pages a
low-precision format converts, and 69 KDA layers whose recurrent state is kept as it is at every level.

Every GPU test builds the REAL manager class through the executor's builder (``_create_kv_cache_manager``) with
the layer layout of the Kimi K3 checkpoint (93 layers; MLA latent 512 + 64, key only; KDA 96 heads x 128 x 128
FP32 state), one GPU, no weights, and drives it with the executor's calls. A recurrent-state slot of this model
is 449,372,160 bytes, so the managers here hold only a few requests.

What is shown:

* with nothing configured the manager is main's (the tiers and slot counts of the unmodified tree);
* the modes without a low-precision GPU level (``cold_page`` with main's cold-page codec, the lossless ``raw``,
  the row records, a disk level): pages leave the GPU and come back; state pages byte for byte, MLA pages as the
  codec defines;
* a low-precision GPU level: the recurrent state, its snapshots and the regions stay in GPU level 0 (their bytes
  are taken out of the GPU budget before it is divided), the state layer group holds no slots in the low GPU
  level when a level is built below it, and admission is "fits level 0 by itself";
* the MLA pages are read in the low GPU level through the staging reader (``raw``, then ``nvfp4_rows``): the
  first-N / last-N policy is driven after a prefill chunk and moves what the manager has committed (the prompt up
  to the last snapshot point), a second request reads the reused blocks where they are, and under memory
  pressure pages go GPU high -> GPU low -> host and return to GPU low without a decode;
* the level rules of every layer group, also for ``KimiK3DSAHybridCacheManager`` (Kimi K3.1) as far as it is
  decided at class level.
"""

import inspect
import math
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts, LevelMixSettings
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import (
    TensorWrapper,
    binding_to_torch_dtype,
    convert_to_torch_tensor,
    is_sm_100f,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
GIB = 1 << 30
BLOCK = 64  # tokens per block of the tree's Kimi K3 recipes (tests/integration/defs/accuracy/test_kimi3.py)
PRESSURE_TOKENS = 12288  # the launcher's memory-pressure budget (kv_cache_config.max_tokens)
NUM_LAYERS, NUM_MLA, NUM_KDA = 93, 24, 69
LATENT = 512 + 64  # kv_lora_rank + qk_rope_head_dim: one key row of an MLA layer
STATE_SLOT_BYTES = NUM_KDA * (96 * 128 * 128 * 4 + (3 * 96 * 128) * 3 * 2)  # FP32 state + BF16 conv window
assert STATE_SLOT_BYTES == 449_372_160
FIRST_LAST = {"name": "first_last_n", "first_n": BLOCK, "last_n": BLOCK}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.CHECK_ENV, wiring.REUSE_WAIT_ENV,
                 "TRTLLM_KV_LEVEL_MIX_READ"):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


@pytest.fixture
def warnings(monkeypatch):
    """The warnings of the wiring module (the package's logger does not reach pytest's capture)."""
    lines = []
    monkeypatch.setattr(wiring.logger, "warning", lambda message, *args, **kwargs: lines.append(str(message)))
    return lines


# ---- the manager the executor builds for the Kimi K3 checkpoint -------------------------------------------------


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


def _model_config(kv_dtype, spec_config=None):
    """What ``_create_kv_cache_manager`` reads of the model config. The checkpoint declares no KV quantization
    (BF16 KV); ``fp8`` is ``kv_cache_config.dtype: fp8`` as the engine applies it to the quant config."""
    quant_config = None
    if kv_dtype == "fp8":
        quant_config = SimpleNamespace(
            quant_mode=SimpleNamespace(has_fp8_kv_cache=lambda: True, has_fp4_kv_cache=lambda: False),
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


def _facts(kv_cache_config, kv_dtype="bf16", **fields):
    """The deployment facts the executor has for the built-in Kimi K3 model before a manager exists."""
    fields.setdefault("attn_backend", "TRTLLM")
    fields.setdefault("attn_backend_cls", "TrtllmAttention")
    fields.setdefault("chunked_prefill", True)
    return LevelMixFacts(
        kv_cache_config=kv_cache_config,
        kv_dtype=DataType.FP8 if kv_dtype == "fp8" else DataType.BF16,
        **fields,
    )


def build_k3(
    level_mix=None,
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
    main's own cold-page compression (``kv_cache_compression_config``, no ``level_mix``).
    """
    from tensorrt_llm._torch.pyexecutor._util import (
        _create_kv_cache_manager,
        create_kv_cache_compression_manager,
        get_kv_cache_manager_cls,
    )
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    model_config = _model_config(kv_dtype)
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
        level_mix=level_mix,
        **fields,
    )
    cls = get_kv_cache_manager_cls(model_config, kv_cache_config)
    assert cls is KimiK3HybridCacheManager
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    engine = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=model_config),
    )
    codec_provider = None
    if provider == "main":
        codec_provider = create_kv_cache_compression_manager(
            ColdPageQuantizationCompressionConfig(), model_engine=engine, kv_cache_config=kv_cache_config
        )
    elif level_mix_switch.level_mix_enabled():
        effective = wiring.export_effective_level_mix(kv_cache_config, cls, _facts(kv_cache_config, kv_dtype))
        if level_mix_switch.level_mix_enabled():
            codec_provider = cls.create_level_mix_codec_provider(effective.low_format, engine, kv_cache_config)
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


def _groups(manager):
    """``(state layer group, MLA layer group)`` of a Kimi K3 manager without speculative decoding."""
    kinds = {row["kind"]: row["layer_group"] for row in wiring.layer_group_kinds(manager)}
    assert set(kinds) == {"state", "full history"}, kinds
    assert kinds["state"] == int(manager.ssm_layer_group_id)
    return kinds["state"], kinds["full history"]


def _levels(manager):
    """Per cache level: ``(name, precision, quota, {layer group: (slots, page bytes)})``."""
    native = manager.impl
    names = manager._level_mix_rules["levels"] if manager._level_mix_rules else wiring.level_names_of(manager)
    rows = []
    for level, name in enumerate(names):
        pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
        stats = native.get_storage_statistics(CacheLevel(level))
        held = {}
        for group, pool_group in enumerate(pool_groups):
            if native.holds_layer_group(CacheLevel(level), group):
                stat = stats[int(pool_group)]
                held[group] = (int(stat.total), sum(int(size) for size in stat.slot_sizes))
        rows.append((name, native.cache_precision(CacheLevel(level)), int(native.get_quota(CacheLevel(level))), held))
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


def _begin_chunk(manager, request, chunk=None):
    """Scheduler and executor side of one prefill chunk, up to the forward: snapshot points, create or resume
    the cache (the reused prefix comes back to the GPU here), allocate the chunk, bind the state slot."""
    manager.prepare_expect_snapshot_points([request])
    assert manager.prepare_context(request)
    remaining = request.context_remaining_length
    request.context_chunk_size = remaining if chunk is None else min(chunk, remaining)
    assert manager.resize_context(request, request.context_chunk_size)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_resources(batch)
    torch.cuda.synchronize()
    return batch


def _end_chunk(manager, request, batch):
    """Executor side after the forward of a prefill chunk: advance the request, commit, drive the policy."""
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    torch.cuda.synchronize()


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
        torch.equal(buffer[slot], _state_pattern(buffer, index, seed)) for index, buffer in enumerate(buffers)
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
    independent decode, the oracle of main's mixed-precision tests (``test_level_mix_staging.py`` has both)."""
    import test_level_mix_staging as staging_tests

    packed, scales = staging_tests._encode_rows(written, dtype)
    records = torch.cat((packed, scales), dim=-1)
    return staging_tests._decode_rows(records, written.shape[-1], dtype)


def _run_prompt(manager, request, mla=None, state_seed=None, chunk=None):
    """Prefill a prompt (in chunks of ``chunk`` tokens), writing known MLA rows and recurrent state."""
    while True:
        batch = _begin_chunk(manager, request, chunk)
        if mla is not None:
            mla.write(request.py_request_id)
        if state_seed is not None:
            _write_state(manager, request.py_request_id, state_seed)
        _end_chunk(manager, request, batch)
        if request.context_remaining_length == 0:
            return


def _pushed_out(native, level, groups, extra):
    """Whether the pool group of each of these layer groups at this level has evicted more pages than it holds
    plus ``extra`` (so what was written first has left the level)."""
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks) >= int(stats[pool_groups[group]].total) + extra
        for group in groups
        if native.holds_layer_group(CacheLevel(level), group)
    )


def _fill_until_pushed_out(manager, leaving, first_id=100, max_fillers=24):
    """Distinct filler prompts (each ends with a state snapshot) until the pages of the first prompt have left
    the given levels: ``leaving`` is a list of ``(level, layer groups, extra pages)``. Returns the number of
    fillers. A filler is sized so that the MLA pages leave in about six of them: every filler also sends one
    449 MB state snapshot down, and the level below must still hold the first prompt's when the reuse comes."""
    native = manager.impl
    _, mla_group = _groups(manager)
    mla_pages = sum(
        _levels(manager)[level][3][mla_group][0] + extra for level, groups, extra in leaving if mla_group in groups
    )
    longest = min(8192, (int(manager.max_seq_len) // BLOCK - 1) * BLOCK)
    tokens = min(longest, max(8, -(-mla_pages // 6)) * BLOCK)
    fillers = 0
    while not all(_pushed_out(native, level, groups, extra) for level, groups, extra in leaving):
        assert fillers < max_fillers, f"{fillers} fillers of {tokens} tokens did not push the prompt's pages out"
        filler = _request(first_id + fillers, [100000 * (fillers + 1) + token for token in range(tokens)])
        _run_prompt(manager, filler, state_seed=50 + fillers)
        manager.free_resources(filler)
        fillers += 1
    torch.cuda.synchronize()
    return fillers


def _reuse(manager, request_id, prompt):
    """A request that extends ``prompt`` by three tokens, up to its first forward: returns
    ``(request, batch, reused tokens, tokens by the level their coldest page was at)``."""
    probe = _request(request_id, prompt + [5, 6, 7])
    batch = _begin_chunk(manager, probe)
    cache = manager.kv_cache_map[request_id]
    return probe, batch, int(probe.prepopulated_prompt_len), [int(count) for count in cache.cached_tokens_by_level]


def _round_trip(manager, prompt_blocks=4, seed=11, tail_tokens=0):
    """One prompt (``prompt_blocks`` full blocks and ``tail_tokens`` more) with known MLA rows and recurrent
    state is prefilled and ended; fillers push its MLA pages and its state snapshot off the GPU; a request that
    extends it reuses it. Returns what the first request wrote, what the second one finds in level 0, and what
    the levels counted."""
    state_group, mla_group = _groups(manager)
    native = manager.impl
    gpu_levels = int(manager._first_level_below_gpu)
    prompt = list(range(1000, 1000 + prompt_blocks * BLOCK + tail_tokens))
    mla = _Mla(manager, seed)
    first = _request(1, prompt)
    _run_prompt(manager, first, mla, state_seed=3)
    assert int(manager.kv_cache_map[1].num_committed_tokens) == len(prompt)
    manager.free_resources(first)
    pages = prompt_blocks + bool(tail_tokens)
    leaving = [(0, [state_group], 1), (0, [mla_group], pages)] + [
        (level, [mla_group], pages) for level in range(1, gpu_levels)
    ]
    fillers = _fill_until_pushed_out(manager, leaving)
    before = _ops(manager)
    restored_before = _state_restored(manager)
    probe, batch, reused, by_level = _reuse(manager, 2, prompt)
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
    print(
        f"round trip: {fillers} fillers; reused {reused} of {len(prompt)} tokens, tokens by level {by_level}; "
        f"conversions before the reuse {before}, after {result.ops}; state restored from below: "
        f"{result.state_pages_restored} page(s), bit-exact {result.state_ok}"
    )
    return result


def _state_restored(manager):
    """State pages that came back into GPU level 0 from a level below, so far."""
    native = manager.impl
    pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(0))[int(manager.ssm_layer_group_id)]
    return int(native.get_storage_statistics(CacheLevel(0))[pool_group].restored_blocks)


def _finish(manager, result):
    manager.free_resources(result.probe)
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
def test_the_manager_as_the_model_builds_it_and_nothing_configured_is_main(kv_dtype, warnings):
    """The layer groups, the commit rule and the quota model of the real class; and with no ``level_mix`` (or
    mode ``offload``) the tiers and the slot counts are those of the tree before this work."""
    quota, mla_slots, mla_page, state_slots, host_state, host_mla = MAIN[kv_dtype]
    for level_mix in (None, {"mode": "offload"}):
        manager = build_k3(level_mix, kv_dtype=kv_dtype, host_bytes=8 * GIB)
        try:
            assert type(manager) is KimiK3HybridCacheManager and isinstance(manager, MambaHybridCacheManagerV2)
            assert manager._level_mix is None and manager._level_mix_mover is None
            assert manager._level_mix_effective is None and manager._level_mix_rules is None
            assert not manager.impl.has_level_table and manager.impl.read_in_place_level is None
            assert manager._level_plan is None and not level_mix_switch.level_mix_enabled()
            state_group, mla_group = _groups(manager)
            kinds = wiring.layer_group_kinds(manager)
            assert len(kinds[state_group]["layers"]) == NUM_KDA and len(kinds[mla_group]["layers"]) == NUM_MLA
            assert kinds[state_group]["roles"] == ["conv_state", "ssm_state"]
            assert kinds[mla_group]["roles"] == ["key"] and kinds[mla_group]["window_tokens"] is None
            # The MLA layers are the checkpoint's full_attn_layers (0-indexed 3, 7, ..., 91, 92).
            assert [manager.pp_layers[layer] for layer in kinds[mla_group]["layers"]] == [
                *range(3, 92, 4),
                92,
            ]
            assert manager.kv_factor == 1 and set(manager.head_dim_per_layer) == {LATENT}
            assert manager.dtype == (DataType.FP8 if kv_dtype == "fp8" else DataType.BF16)
            assert manager._mamba_state_bytes_per_slot() == STATE_SLOT_BYTES
            assert manager.replay_layer_group_id is None and not manager.kv_cache_manager_py_config.regions
            # Commits: the manager rewrote the reuse policy; the native manager takes snapshot commits.
            assert str(manager.block_reuse_policy) == "per_request"
            assert manager.kv_cache_manager_py_config.commit_min_snapshot
            assert manager.kv_cache_manager_py_config.cold_typical_step is None
            levels = _levels(manager)
            assert [name for name, *_ in levels] == ["gpu.hi", "host.hi"]
            assert levels[0][2] == quota and levels[1][2] == 8 * GIB
            assert levels[0][3] == {mla_group: (mla_slots, mla_page), state_group: (state_slots, STATE_SLOT_BYTES)}
            assert levels[1][3] == {mla_group: (host_mla, mla_page), state_group: (host_state, STATE_SLOT_BYTES)}
            assert int(manager.max_seq_len) == PRESSURE_TOKENS and manager.can_evict
            assert manager._first_level_below_gpu == 1
        finally:
            manager.shutdown()
    assert not [line for line in warnings if "Level-mix" in line]


# ---- K1: the modes without a low-precision GPU level -----------------------------------------------------------

COLD_PAGE = {"mode": "cold_page"}
COLD_PAGE_RAW = {"mode": "cold_page", "low_format": "raw"}
COLD_PAGE_ROWS = {"mode": "cold_page", "low_format": "nvfp4_rows"}


@needs_gpu
@pytest.mark.parametrize(
    "name,level_mix,kv_dtype",
    [
        ("cold_page", COLD_PAGE, "bf16"),
        ("cold_page", COLD_PAGE, "fp8"),
        ("raw", COLD_PAGE_RAW, "bf16"),
        ("nvfp4_rows", COLD_PAGE_ROWS, "bf16"),
    ],
)
def test_pages_leave_the_gpu_and_come_back_without_a_low_gpu_level(name, level_mix, kv_dtype):
    """``mode: cold_page`` with the launcher's pressure budget: MLA pages and the state snapshot leave the GPU
    for host.lo and return. The recurrent state returns bit for bit in every format. The MLA rows return as the
    codec defines: with main's cold-page codec exactly the bytes main's own cold-page compression returns
    (``kv_cache_compression_config``, no ``level_mix``); with ``raw`` the bytes written; with the row records
    the reference decode of the reference encode."""
    manager = build_k3(level_mix, kv_dtype=kv_dtype)
    try:
        state_group, mla_group = _groups(manager)
        levels = _levels(manager)
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("host.lo", LOW)]
        effective = manager._level_mix_effective
        assert (effective.requested_mode, effective.mode, effective.reasons) == ("cold_page", "cold_page", ())
        assert effective.low_format == {"cold_page": "cold_page_blob"}.get(name, name)
        # The state pages have one size at every level: the codec leaves them as they are.
        assert levels[0][3][state_group][1] == levels[1][3][state_group][1] == STATE_SLOT_BYTES
        low_page = levels[1][3][mla_group][1]
        level0_page = levels[0][3][mla_group][1]
        row = {"cold_page": LATENT // 2 + LATENT // 16, "nvfp4_rows": 328}.get(name)
        assert low_page == (level0_page if name == "raw" else NUM_MLA * BLOCK * row)
        assert manager.impl.read_in_place_level is None and manager._level_mix_mover.reader is None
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
    level_mix_switch.apply_level_mix_config(None, reset=True)
    manager = build_k3(None, kv_dtype=kv_dtype, provider="main")
    try:
        assert manager._level_mix is None and not manager.impl.has_level_table
        main = _round_trip(manager)
        main_returned = main.mla.returned(2, main.reused // BLOCK)
        _finish(manager, main)
    finally:
        manager.shutdown()
    assert (main.reused, main.by_level, main.fillers) == (result.reused, result.by_level, result.fillers)
    assert main.state_ok and _same(main.written, result.written)
    assert _same(returned, main_returned)


@needs_gpu
def test_pages_reach_a_disk_level_and_return(tmp_path):
    """gpu.hi, host.lo, disk.lo with the lossless format: with a host level of three state pages the prompt's
    MLA pages and state snapshot fall on to the disk level and come back from it, bit for bit."""
    host = 3 * STATE_SLOT_BYTES + (64 << 20)
    manager = build_k3(COLD_PAGE_RAW, host_bytes=host, disk=(12 * GIB, tmp_path))
    try:
        state_group, mla_group = _groups(manager)
        levels = _levels(manager)
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("host.lo", LOW), ("disk.lo", LOW)]
        for line in wiring.describe_life_cycle_rules(manager._level_mix_rules["life_cycles"]):
            print(line)
        prompt = list(range(1000, 1000 + 4 * BLOCK))
        mla = _Mla(manager, 13)
        first = _request(1, prompt)
        _run_prompt(manager, first, mla, state_seed=3)
        manager.free_resources(first)
        fillers = _fill_until_pushed_out(
            manager, [(0, [state_group], 1), (0, [mla_group], 4), (1, [state_group], 1), (1, [mla_group], 4)]
        )
        probe, batch, reused, by_level = _reuse(manager, 2, prompt)
        print(f"disk: {fillers} fillers; reused {reused}; tokens by level {by_level}; levels {levels}")
        assert reused == len(prompt) and by_level[2] == len(prompt), by_level
        assert _state_is(manager, 2, 3)
        assert _same(mla.returned(2, 4), mla.written)
        manager.free_resources(probe)
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


# ---- K2: the quota model with a low-precision GPU level -------------------------------------------------------


def _gpu_lo(mode, low_format="raw", fraction=None, **fields):
    level_mix = {"mode": mode, "low_format": low_format, **fields}
    if mode == "first_last_n":
        level_mix["policy"] = dict(FIRST_LAST)
    if fraction is not None:
        level_mix["gpu_lo_fraction"] = fraction
    return level_mix


@needs_gpu
@pytest.mark.parametrize(
    "mode,host_lo",
    [("first_last_n", None), ("no_requant_cold_page", None), ("first_last_n", 1.0)],
    ids=["first_last_n", "no_requant_cold_page", "first_last_n_host_all_low"],
)
@pytest.mark.parametrize("low_format", ["raw", "nvfp4_rows"])
def test_recurrent_state_stays_in_gpu_level_0(mode, host_lo, low_format, warnings):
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
        for line in wiring.describe_life_cycle_rules(manager._level_mix_rules["life_cycles"]):
            print(line)
        print(f"{mode} / {low_format}: levels {levels}; max_seq_len {manager.max_seq_len}; main {main_levels}")
        # first_last_n keeps the precision of a page that leaves the GPU by default: a high- and a low-precision
        # host level (four levels); with host_lo_fraction 1 the host is one low-precision level.
        four_levels = mode == "first_last_n" and host_lo is None
        below = [("host.hi", HIGH), ("host.lo", LOW)] if four_levels else [("host.lo", LOW)]
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("gpu.lo", LOW), *below]
        effective = manager._level_mix_effective
        assert (effective.mode, effective.low_format, effective.reasons) == (mode, low_format, ())
        assert native.read_in_place_level == 1 and manager._first_level_below_gpu == 2
        # first N / last N with a host that holds low precision only (SCOPE item 26): what memory pressure takes
        # out of gpu.hi is quantized into gpu.lo, the pressure cell of cold page without re-quantization. gpu.hi
        # no longer ends its chain in any of the three layouts.
        ends_chain = False
        assert manager.can_evict == (not ends_chain) and manager._gpu_hi_ends_chain == ends_chain
        assert [group for group in (state_group, mla_group) if native.is_read_in_place_layer_group(group)] == [
            mla_group
        ]
        # The GPU budget is main's; what only level 0 can hold was taken out before the split.
        plan_hi, plan_lo = (int(spec.quota) for spec in manager._level_plan.levels[:2])
        budget = plan_hi + plan_lo
        assert 0 <= main_quota - budget < (8 << 20), (main_quota, budget)  # the native manager rounds a level up
        # The token capacity of the whole GPU budget by the hybrid quota model, and its attention pages alone.
        tokens = int(manager._max_tokens_for_gpu_quota(budget, 0.95))
        assert tokens == PRESSURE_TOKENS
        attention = math.ceil(tokens * NUM_MLA * LATENT * 2 / 0.95)
        assert plan_lo == int(attention * 0.7)
        # The native manager rounds a level to its allocation unit.
        gpu_hi, gpu_lo = levels[0][2], levels[1][2]
        assert abs(gpu_hi - plan_hi) < (8 << 20) and abs(gpu_lo - plan_lo) < (8 << 20), (gpu_hi, gpu_lo)
        print(f"GPU budget {budget}: {tokens} tokens, attention pages {attention} bytes; planned "
              f"gpu.hi {plan_hi}, gpu.lo {plan_lo}; built {gpu_hi}, {gpu_lo}")
        # Level 0 holds every state slot main's manager has, and its share of the MLA pages; the low GPU level
        # holds no state slot.
        assert levels[0][3][state_group] == main_levels[0][3][state_group]
        main_mla_slots, level0_mla_slots = main_levels[0][3][mla_group][0], levels[0][3][mla_group][0]
        # (Not 0.3 of main's 270: one fresh prefill chunk of max_num_tokens must fit level 0, 128 pages.)
        assert 8192 // BLOCK <= level0_mla_slots < 0.5 * main_mla_slots, (level0_mla_slots, main_mla_slots)
        assert set(levels[1][3]) == {mla_group} and not native.holds_layer_group(CacheLevel(1), state_group)
        skipped = [list(groups) for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups]
        assert skipped == [[], [state_group]] + [[] for _ in below]
        page = levels[0][3][mla_group][1] if low_format == "raw" else NUM_MLA * BLOCK * 328
        slots = levels[1][3][mla_group][0]
        assert levels[1][3][mla_group][1] == page and gpu_lo // page - 8 <= slots <= gpu_lo // page, slots
        assert all(set(level[3]) == {state_group, mla_group} for level in levels[2:])
        # Where the pages go. State: gpu.hi -> the host level, passing the low GPU level by, its bytes as they
        # are. MLA: under pressure alone gpu.hi -> gpu.lo -> host.lo; with the policy the blocks it keeps in
        # gpu.hi leave for host.hi and the blocks it moved to gpu.lo leave for host.lo.
        rules = {row["layer_group"]: row for row in manager._level_mix_rules["life_cycles"]}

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
        assert rules[state_group]["read_at"] == ["gpu.hi"] and rules[mla_group]["read_at"] == ["gpu.hi", "gpu.lo"]
        assert rules[mla_group]["reader"] and not rules[state_group]["reader"]
        # One warning, and only for the layout whose gpu.hi has no pressure successor (a host of low precision
        # only): what pressure pushes out of gpu.hi is dropped and nothing of such a prompt can be reused.
        told = manager._level_mix_rules["warnings"]
        assert len(told) == (1 if ends_chain else 0), told
        assert all("is DROPPED" in line and "host_lo_fraction below 1" in line for line in told)
        assert "must fit gpu.hi by itself" in manager._level_mix_rules["admission"]
        # Admission: the longest request is what level 0 holds, as without a low GPU level.
        limit = manager.level_mix_request_limit()
        assert limit == int(manager.max_seq_len) < PRESSURE_TOKENS
        assert limit <= levels[0][3][mla_group][0] * BLOCK
        fits = _request(1, list(range(limit - 8)))
        long = _request(2, list(range(limit + BLOCK)))
        assert manager.level_mix_refusal(fits) is None
        assert "must fit GPU cache level 0" in manager.level_mix_refusal(long)
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()
    # The log: no level-mix warning, except the one of the layout whose gpu.hi has no pressure successor.
    logged = [line for line in warnings if "Level-mix" in line]
    assert len(logged) == (1 if ends_chain else 0) and all("is DROPPED" in line for line in logged), warnings


@needs_gpu
def test_two_gpu_levels_without_a_host(warnings):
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
        print(f"no host: levels {levels}; warnings {manager._level_mix_rules['warnings']}")
        assert [(level[0], level[1]) for level in levels] == [("gpu.hi", HIGH), ("gpu.lo", LOW)]
        assert native.is_read_in_place_layer_group(mla_group) and not native.is_read_in_place_layer_group(state_group)
        assert not native.holds_layer_group(CacheLevel(1), state_group)
        assert native.pressure_target(CacheLevel(0), state_group) is None  # its pages stay in level 0
        assert not manager.can_evict and manager._first_level_below_gpu == 2
        told = " ".join(manager._level_mix_rules["warnings"]) + " ".join(warnings)
        assert "no level below it" in told and "never read in the low GPU level" not in told
        assert "no cache level is built below the low-precision GPU level" not in told
        assert set(levels[1][3]) == {mla_group}
        print(f"no host: the low GPU level holds {levels[1][3][mla_group][0]} MLA page(s) and no state slot")
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()


# ---- K3: the MLA pages are read in the low-precision GPU level -------------------------------------------------


def _staged(manager, request_id, cached_tokens, name):
    """The staging copy main's attention would read for one request with ``cached_tokens`` cached tokens."""
    reader = manager._level_mix_mover.reader
    staging = reader.create_staging(
        manager, Buffers(), rows=2, layout="NHD", pool_layout="NHD", tokens_per_block=BLOCK, name=name
    )
    staging.update([request_id], [cached_tokens], [0], capture_graph=False)
    return staging


def _check_staged_rows(manager, mla, request_id, cached_tokens, name, low_format, decoded_blocks=()):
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
            assert torch.equal(_bytes(staged[:, :tokens]), _bytes(expected[:, :tokens])), (layer, block)
            if not in_low[block]:
                level0 = mla.level0(request_id, layer, block)
                assert torch.equal(_bytes(level0[:, :tokens]), _bytes(expected[:, :tokens])), (layer, block)
    return [block for block, low in enumerate(in_low) if low]


@needs_gpu
@pytest.mark.parametrize(
    "low_format,kv_dtype", [("raw", "bf16"), ("nvfp4_rows", "bf16"), ("raw", "fp8"), ("nvfp4_rows", "fp8")]
)
def test_the_policy_moves_what_is_committed_and_attention_reads_it_in_the_low_gpu_level(low_format, kv_dtype):
    """``first_last_n`` through the configuration on the real manager, snapshots every 512 tokens, prefill in
    chunks of 256 tokens.

    The policy is driven after every prefill chunk (the hybrid manager's context update calls the level-mix
    step hook). A chunk that does not end at a snapshot point commits nothing, so nothing can move; at a
    snapshot point the prompt up to it is committed and its blocks outside the first 64 and the last 64
    committed tokens go to the low GPU level. The staging presents every MLA layer's rows of both levels. A
    second request reuses the prompt: its blocks are read where they are, nothing is decoded back, the
    recurrent state comes from the snapshot. Tokens generated afterwards are not committed and stay in level 0.
    """
    manager = build_k3(_gpu_lo("first_last_n", low_format), kv_dtype=kv_dtype, interval=512)
    try:
        state_group, mla_group = _groups(manager)
        mover, native = manager._level_mix_mover, manager.impl
        reader = mover.reader
        assert reader is not None and reader.kind == "staging" and reader.layout.low_format == low_format
        assert reader is manager.level_mix_reader and reader.read_mode == "convert" == reader.read_taken()
        assert tuple(reader.layer_group_ids) == (mla_group,) and mover.layer_group_id == mla_group
        # Every MLA layer is staged, no KDA layer is.
        mla = _Mla(manager, 21)
        assert sorted(reader.layout.layers) == mla.layers
        assert all(manager.level_mix_layer_has_reader(layer) for layer in mla.layers)
        kda = [layer for layer in manager.layer_offsets if layer not in mla.layers]
        assert len(kda) == NUM_KDA and not any(manager.level_mix_layer_has_reader(layer) for layer in kda)
        assert mover.policy is not None and str(manager.block_reuse_policy) == "per_request"

        prompt = list(range(2000, 2000 + 16 * BLOCK))  # 1,024 tokens: snapshot points at 512 and 1,024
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
        low_blocks = _check_staged_rows(manager, mla, 1, len(prompt), f"k3_{low_format}_{kv_dtype}_a", low_format)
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
        assert int(cache.num_committed_tokens) == 1024 and mover.pages_moved == 14 and mover.steps == 7
        assert int(cache.get_base_page_indices(mla_group)[16]) >= 0  # the generated tokens' block: level 0
        manager.free_resources(first)

        # A second request reuses the prompt: the reused blocks are read in the low GPU level.
        probe, batch, reused, by_level = _reuse(manager, 2, prompt)
        print(
            f"{low_format} {kv_dtype}: reused {reused}, tokens by level {by_level}, reads {reader.read_counts()}, "
            f"conversions {_ops(manager)}, state {mover.state()['migration_op_pages']}"
        )
        assert reused == len(prompt) and by_level[0] + by_level[1] == len(prompt) and by_level[1] == 14 * BLOCK
        assert _state_is(manager, 2, 6)
        low_blocks = _check_staged_rows(manager, mla, 2, len(prompt), f"k3_{low_format}_{kv_dtype}_b", low_format)
        assert low_blocks == list(range(1, 15))
        # Nothing was converted again and nothing was decoded back into level 0.
        assert _ops(manager, mla_group)["ENCODE_LOW"] == 14 and _ops(manager)["DECODE_LOW"] == 0
        counts = reader.read_counts()
        assert counts["batches"] == 2
        assert counts["level1_blocks"] == 2 * 14 * NUM_MLA and counts["level0_blocks"] == 2 * 2 * NUM_MLA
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
    import test_level_mix_staging as staging_tests

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    manager = build_k3(_gpu_lo("first_last_n", low_format), interval=512)
    try:
        _, mla_group = _groups(manager)
        reader = manager._level_mix_mover.reader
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
        assert (counts["batches"], counts["level1_blocks"], counts["level0_blocks"]) == (1, 14 * NUM_MLA, 2 * NUM_MLA)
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
                    assert torch.equal(_bytes(staged), _bytes(expected.reshape(BLOCK, LATENT))), (layer, block)
            assert metadata.kv_cache_manager is manager
        torch.cuda.synchronize()
        assert _ops(manager, mla_group)["DECODE_LOW"] == 0
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("low_format,tail_tokens", [("raw", 0), ("nvfp4_rows", 0), ("raw", 17), ("nvfp4_rows", 17)])
def test_memory_pressure_sends_mla_pages_through_the_low_gpu_level_and_state_past_it(low_format, tail_tokens):
    """``no_requant_cold_page`` (no policy): fillers push the prompt's MLA pages GPU high -> GPU low (converted
    once) -> host (plain copy) and its state snapshot GPU high -> host. The request that reuses it gets the MLA
    pages back into the low GPU level by a plain copy and reads them there, and its recurrent state from the
    snapshot, bit for bit. Not one full block is decoded into level 0; a prompt that ends inside a block has
    that one block decoded (the request goes on writing into it), which is the only decode."""
    manager = build_k3(_gpu_lo("no_requant_cold_page", low_format, fraction=0.3))
    try:
        state_group, mla_group = _groups(manager)
        native = manager.impl
        assert manager._level_mix_mover.policy is None and manager._level_mix_mover.reader is not None
        result = _round_trip(manager, seed=31, tail_tokens=tail_tokens)
        if tail_tokens:
            # SCOPE item 25: nothing is decoded. The prompt ends inside a block; that block is not quantized (a
            # request could still write it) and is dropped when memory pressure takes it, and the recurrent
            # state can be restored only from the snapshot the first request left at the prompt's END. So the
            # request reuses nothing and computes the prompt again. (Before: the whole prompt was reused, with
            # one decode of the block it ends in.)
            assert len(result.prompt) == 4 * BLOCK + tail_tokens
            assert result.reused == 0 and result.by_level == [0, 0, 0] and result.state_pages_restored == 0
            assert _ops(manager, mla_group)["DECODE_LOW"] == 0 and tuple(native.device_level_moves())[1] == 0
            _finish(manager, result)
            return
        blocks = result.reused // BLOCK
        assert result.reused == len(result.prompt) == 4 * BLOCK + tail_tokens
        # Every reused token came from the host level; the state snapshot came back into level 0.
        assert result.by_level == [0, 0, len(result.prompt)], result.by_level
        assert result.state_ok and result.state_pages_restored == 1
        cache = manager.kv_cache_map[2]
        assert all(int(slot) >= 0 for slot in list(cache.get_in_place_page_indices(mla_group))[:blocks])
        low_blocks = _check_staged_rows(
            manager, result.mla, 2, len(result.prompt), f"k3p_{low_format}_{tail_tokens}", low_format,
            decoded_blocks=(blocks,),
        )
        assert low_blocks == list(range(blocks))
        mla_ops = _ops(manager, mla_group)
        delta = {key: result.ops[key] - result.ops_before[key] for key in result.ops}
        print(f"{low_format} tail {tail_tokens}: MLA conversions {mla_ops}; the reuse added {delta} (all layer "
              f"groups); levels {_levels(manager)}")
        # The reuse: plain copies host -> GPU low for the MLA pages and not one full block decoded from low
        # precision; the state snapshot's return is the one DECODE_LOW of the other layer group.
        assert mla_ops["DECODE_LOW"] == bool(tail_tokens)
        assert mla_ops["ENCODE_LOW"] >= blocks and mla_ops["RAW_COPY"] >= 2 * blocks
        assert delta["RAW_COPY"] >= blocks and delta["DECODE_LOW"] == 1 + bool(tail_tokens)
        assert tuple(native.device_level_moves())[1] == bool(tail_tokens)
        _finish(manager, result)
    finally:
        manager.shutdown()


# ---- K4 and the class level (no GPU) ----------------------------------------------------------------------------


def _effective(cls, level_mix, kv_dtype="bf16", **facts):
    kv_cache_config = KvCacheConfig(
        max_tokens=PRESSURE_TOKENS, host_cache_size=GIB, enable_block_reuse=True, level_mix=level_mix
    )
    settings = wiring.read_level_mix_switch(kv_cache_config).plan_settings()
    assert isinstance(settings, LevelMixSettings)
    return wiring.effective_level_mix(settings, cls, _facts(kv_cache_config, kv_dtype, **facts))


@pytest.mark.skipif(not is_sm_100f(), reason="main's NVFP4 cold-page codec is declared on the SM100 family only")
def test_what_the_kimi_k3_classes_declare():
    """The mode each class runs, decided before a manager exists: the built-in Kimi K3 model's manager reads a
    low-precision GPU level (BF16 or FP8 level 0); what it cannot, with the reason; subclasses and the other
    hybrid classes do not inherit the declaration."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        KimiK3DSAHybridCacheManager,
    )
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager

    first_last = {"mode": "first_last_n"}
    for kv_dtype in ("bf16", "fp8"):
        effective = _effective(KimiK3HybridCacheManager, first_last, kv_dtype)
        assert (effective.mode, effective.low_format, effective.reasons) == ("first_last_n", "nvfp4_rows", ())
        effective = _effective(KimiK3HybridCacheManager, {"mode": "no_requant_cold_page"}, kv_dtype)
        assert (effective.mode, effective.low_format) == ("no_requant_cold_page", "nvfp4_rows")
        effective = _effective(KimiK3HybridCacheManager, {"mode": "first_last_n", "low_format": "raw"}, kv_dtype)
        assert (effective.mode, effective.low_format) == ("first_last_n", "raw")
        # Without a low GPU level ``auto`` stays main's cold-page pages.
        effective = _effective(KimiK3HybridCacheManager, {"mode": "cold_page"}, kv_dtype)
        assert (effective.mode, effective.low_format) == ("cold_page", "cold_page_blob")
    formats = {fmt.name: fmt for fmt in KimiK3HybridCacheManager.level_mix_low_formats(_facts(None))}
    assert list(formats) == ["nvfp4_rows", "cold_page_blob", "raw"]
    # Connection names only: the staging reader's connection is the default one (its piece is reader.kind).
    assert formats["nvfp4_rows"].readers == formats["raw"].readers == frozenset({"convert"})
    assert not formats["cold_page_blob"].readers and formats["raw"].by_name and not formats["nvfp4_rows"].by_name

    def narrowed(cls, why, mode="first_last_n", runs="offload", kv_dtype="bf16", **facts):
        effective = _effective(cls, {"mode": mode}, kv_dtype, **facts)
        assert effective.mode == runs and why in " ".join(effective.reasons), effective

    # What drops the low GPU level on the Kimi K3 class, each with its reason.
    narrowed(KimiK3HybridCacheManager, "a Modeling V2 target was selected", modeling_v2_target=True)
    narrowed(KimiK3HybridCacheManager, "attention backend", attn_backend="VANILLA", attn_backend_cls="VanillaAttention")
    narrowed(KimiK3HybridCacheManager, "HELIX", cp_helix=True)
    narrowed(KimiK3HybridCacheManager, "sparse attention", sparse_attention_config=SimpleNamespace(algorithm="dsa"))
    narrowed(
        KimiK3HybridCacheManager,
        "speculative decoding",
        spec_config=SimpleNamespace(
            spec_dec_mode=SimpleNamespace(
                is_mtp_eagle_one_model=lambda: False, is_eagle3_one_model=lambda: False, name="SA"
            )
        ),
    )
    narrowed(KimiK3HybridCacheManager, "a low-precision GPU level", mode="no_requant_cold_page", runs="cold_page",
             attn_backend="VANILLA", attn_backend_cls="VanillaAttention")
    # NVFP4 level 0 (the FP4 MLA layout): nothing is lower.
    kv_cache_config = KvCacheConfig(max_tokens=PRESSURE_TOKENS, host_cache_size=GIB, level_mix=first_last)
    settings = wiring.read_level_mix_switch(kv_cache_config).plan_settings()
    facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=DataType.NVFP4, attn_backend="TRTLLM")
    effective = wiring.effective_level_mix(settings, KimiK3HybridCacheManager, facts)
    assert effective.mode == "offload" and "no lower" in " ".join(effective.reasons)

    # Not inherited: a subclass and the other hybrid classes say it themselves.
    class Subclass(KimiK3HybridCacheManager):
        pass

    for cls in (Subclass, KimiK3DSAHybridCacheManager, NemotronHybridCacheManager, MambaHybridCacheManagerV2):
        assert not cls._level_mix_staging_declared()
        narrowed(cls, "has not declared")
        narrowed(cls, "has not declared", mode="no_requant_cold_page", runs="cold_page")
        assert all(not fmt.readers for fmt in cls.level_mix_low_formats(_facts(None)))
    assert KimiK3HybridCacheManager._level_mix_staging_declared()
    # A policy mode under the reuse policy the hybrid manager rewrites to.
    assert MambaHybridCacheManagerV2.level_mix_policy_reuse_policies == ("all_reusable", "per_request")


def test_the_built_in_kimi_k3_attention_enters_mains_staging_context():
    """What the declaration of the manager class rests on, read off the code: the MLA layers of the built-in
    model are ``KimiK3MLAAttention``, which takes ``forward_impl`` from main's ``MLA``, and that method runs the
    layer inside ``attn_metadata.mixed_precision_kv_staging(self.layer_idx)``. The Modeling V2 targets of Kimi K3
    on SM100 do not enter it: for them the wiring drops the low GPU level (a Modeling V2 target was selected)."""
    from pathlib import Path

    import tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl as kimi_k3_vl
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.models import modeling_kimi_linear
    from tensorrt_llm._torch.modules.kimi_k3_mla import KimiK3MLAAttention

    assert issubclass(KimiK3MLAAttention, MLA)
    assert "forward_impl" not in vars(KimiK3MLAAttention) and "_forward_impl" not in vars(KimiK3MLAAttention)
    assert "forward" not in vars(KimiK3MLAAttention)
    source = inspect.getsource(MLA.forward_impl)
    assert "attn_metadata.mixed_precision_kv_staging(self.layer_idx)" in source
    # The staging context wraps the one call of the layer's attention.
    assert source.index("mixed_precision_kv_staging") < source.index("self._forward_impl(")
    runtime = inspect.getsource(modeling_kimi_linear.KimiMLARuntime)
    assert "KimiK3MLAAttention(" in runtime and "self.mixer(None, hidden_states, attn_metadata)" in runtime
    root = Path(kimi_k3_vl.__file__).parent
    entering = sorted(
        path.parent.name
        for path in root.glob("kimi_k3_*/modeling.py")
        if "mixed_precision_kv_staging" in path.read_text()
    )
    targets = sorted(path.parent.name for path in root.glob("kimi_k3_*/modeling.py"))
    assert [name for name in targets if "sm_100" in name] and not [name for name in entering if "sm_100" in name]
    print(f"Kimi K3 Modeling V2 targets: {targets}; entering the staging context: {entering}")


@needs_gpu
def test_level_rules_of_the_kimi_k3_manager():
    """The rule table of the manager in the four-level layout (``first_last_n`` with a high-precision host
    level): which layer group is where, read where, goes where."""
    level_mix = _gpu_lo("first_last_n", "nvfp4_rows", host_lo_fraction=0.5)
    manager = build_k3(level_mix)
    try:
        state_group, mla_group = _groups(manager)
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        print(f"warnings: {rules['warnings']}")
        assert rules["manager"] == "KimiK3HybridCacheManager" and rules["mode"] == "first_last_n"
        assert rules["levels"] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"] and rules["low_format"] == "nvfp4_rows"
        rows = {row["layer_group"]: row for row in rules["life_cycles"]}
        state, mla = rows[state_group], rows[mla_group]
        assert state["kind"] == "state" and len(state["layers"]) == NUM_KDA
        assert mla["kind"] == "full history" and len(mla["layers"]) == NUM_MLA and mla["roles"] == ["key"]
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


def _build_k31(level_mix, layers=3, kda_layers=2):
    """A ``KimiK3DSAHybridCacheManager`` built as its own unit tests build it (a synthetic layout: MLA layers of
    576 with an FP8 indexer key each, then KDA layers), through the level-mix path of the executor. Kimi K3.1 is
    a Modeling V2 family, so the deployment facts say that a Modeling V2 target was selected."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        KimiK3DSAHybridCacheManager,
    )
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

    cls = KimiK3DSAHybridCacheManager
    sparse = DeepSeekSparseAttentionConfig(
        index_head_dim=128, index_n_heads=32, index_topk=2048, indexer_k_dtype="fp8"
    )
    kv_cache_config = KvCacheConfig(
        max_tokens=4096,
        host_cache_size=GIB,
        enable_block_reuse=True,
        tokens_per_block=BLOCK,
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
        level_mix=level_mix,
    )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    provider = None
    if level_mix_switch.level_mix_enabled():
        facts = _facts(kv_cache_config, modeling_v2_target=True, sparse_attention_config=sparse)
        effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts)
        if level_mix_switch.level_mix_enabled():
            engine = SimpleNamespace(
                mapping=SimpleNamespace(has_cp_helix=lambda: False),
                spec_config=None,
                model=SimpleNamespace(
                    model_config=SimpleNamespace(
                        pretrained_config=SimpleNamespace(model_type="kimi_k31", architectures=[]),
                        quant_config=None,
                    )
                ),
            )
            provider = cls.create_level_mix_codec_provider(effective.low_format, engine, kv_cache_config)
    return cls(
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=4,
        mamba_head_dim=8,
        mamba_num_layers=kda_layers,
        mamba_layer_mask=[False] * layers + [True] * kda_layers,
        mamba_cache_dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.float32,
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=layers,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=BLOCK,
        max_seq_len=2048,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.BF16,
        layer_mask=[True] * layers + [False] * kda_layers,
        sparse_attention_config=sparse,
        pretrained_config=None,
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


@needs_gpu
@pytest.mark.parametrize(
    "name,level_mix",
    [
        ("cold_page", COLD_PAGE),
        ("raw", COLD_PAGE_RAW),
        ("no_requant_cold_page", {"mode": "no_requant_cold_page"}),
        ("first_last_n", {"mode": "first_last_n"}),
    ],
)
def test_level_rules_of_the_kimi_k31_dsa_manager(name, level_mix, warnings):
    """``KimiK3DSAHybridCacheManager`` (Kimi K3.1: every MLA layer has a DSA indexer key beside its latent): the
    modes without a low-precision GPU level build; the indexer keys are in the layer group of the latent pages
    and move with them; a mode with a low GPU level runs without it and says why (nothing reads the latent and
    the indexer keys of this family in a low GPU level yet)."""
    manager = _build_k31(level_mix)
    try:
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        print(f"Kimi K3.1 / {name}: runs {rules['mode']!r}, levels {rules['levels']}, format "
              f"{rules['low_format']!r}; reasons {rules['reasons']}; warnings {rules['warnings']}")
        rows = {row["kind"]: row for row in rules["life_cycles"]}
        assert set(rows) == {"state", "full history"}
        assert rows["full history"]["roles"] == ["index_key", "key"] and len(rows["full history"]["layers"]) == 3
        assert all(row["read_at"] == ["gpu.hi"] for row in rules["life_cycles"])
        assert manager.impl.read_in_place_level is None
        expected = {
            "cold_page": ("cold_page", ["gpu.hi", "host.lo"], "cold_page_blob"),
            "raw": ("cold_page", ["gpu.hi", "host.lo"], "raw"),
            "no_requant_cold_page": ("cold_page", ["gpu.hi", "host.lo"], "cold_page_blob"),
            "first_last_n": ("offload", ["gpu.hi", "host.hi"], None),
        }[name]
        assert (rules["mode"], rules["levels"], rules["low_format"]) == expected
        if name in ("no_requant_cold_page", "first_last_n"):
            why = " ".join(rules["reasons"])
            assert "has no reader for a low-precision GPU level" in why and "Modeling V2 target" in why
            assert "sparse" not in why  # the class is asked first: it has not declared a reader at all
        else:
            assert rules["reasons"] == []
        manager.get_kv_cache_stats()
        manager.get_iteration_stats()
    finally:
        manager.shutdown()
