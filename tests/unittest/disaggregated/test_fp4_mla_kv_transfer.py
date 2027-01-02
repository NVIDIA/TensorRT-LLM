# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FP4 MLA (NVFP4 KV cache) disaggregated KV transfer tests.

This drives the shared threaded NIXL harness (``kv_transfer_harness``) with
``Fp4MlaKVCacheManagerV2``. The transfer carries the native K, K-scale, and
BF16 HP-tail roles. The V-scale and packed-V sidecars are local-only: the
generation side must not receive them and rebuilds them from the imported K
and K scales, which must reproduce what the context side derives from the same
cache.
"""

import math
from collections.abc import Sequence
from types import SimpleNamespace

import kv_transfer_harness as transfer_harness
import pytest
import torch

from tensorrt_llm import Mapping
from tensorrt_llm._torch.attention.backends.fp4_mla import (
    FP4_MLA_ATTENTION_BACKEND_ENV,
    _cutedsl_backend_available,
)
from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
from tensorrt_llm._torch.kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KDAReplayLayerCache,
    KimiK3HybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.fp4_mla_layout_hooks import Fp4MlaLayoutHooks
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import LayerId

NUM_LAYERS = 4
HEAD_DIM = 576
KV_LORA_RANK = 512
MAX_DRAFT_LEN = 3
MAX_TOKENS = 4096
TOKENS_PER_BLOCK = transfer_harness.TOKENS_PER_BLOCK


def _requires_fp4_mla_backend(backend: str) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("FP4 MLA (NVFP4 KV cache) requires Blackwell or newer")
    if backend == "cutedsl" and (
        torch.cuda.get_device_capability() != (10, 7) or not _cutedsl_backend_available()
    ):
        pytest.skip("The CuTeDSL FP4 MLA backend requires SM107 and nvidia-cutlass-dsl")


def _create_managers(
    tp: int,
    pp: int,
    enable_dp: bool,
    *,
    speculative: bool = True,
    max_draft_len: int = MAX_DRAFT_LEN,
) -> list[Fp4MlaKVCacheManagerV2]:
    return [
        Fp4MlaKVCacheManagerV2(
            KvCacheConfig(
                max_tokens=MAX_TOKENS,
                dtype="nvfp4",
                enable_block_reuse=False,
                host_cache_size=0,
            ),
            CacheTypeCpp.SELFKONLY,
            num_layers=NUM_LAYERS,
            num_kv_heads=1,
            head_dim=HEAD_DIM,
            tokens_per_block=TOKENS_PER_BLOCK,
            max_seq_len=transfer_harness.MAX_SEQ_LEN,
            max_batch_size=transfer_harness.MAX_BATCH_SIZE,
            mapping=Mapping(
                world_size=tp * pp,
                rank=rank,
                tp_size=tp,
                pp_size=pp,
                enable_attention_dp=enable_dp,
            ),
            dtype=DataType.NVFP4,
            spec_config=MTPDecodingConfig(max_draft_len=max_draft_len) if speculative else None,
            max_num_tokens=MAX_TOKENS,
            pretrained_config=SimpleNamespace(kv_lora_rank=KV_LORA_RANK),
            is_disagg=True,
        )
        for rank in range(tp * pp)
    ]


# Kimi K3 layer pattern: KDA layers 0 and 2, MLA layers 1 and 3. Kimi K3 keeps its last MLA layer in
# the FP8 fallback, so layer 1 is NVFP4 and layer 3 FP8.
K3_MAMBA_LAYER_MASK = [True, False, True, False]


def _create_k3_managers(
    tp: int, pp: int, enable_dp: bool, *, speculative: bool = True, draft_records: bool = False
) -> list[KimiK3HybridCacheManager]:
    """Kimi K3 hybrid managers, which store the MLA state in the FP4 MLA layout's regions."""
    return [
        KimiK3HybridCacheManager(
            mamba_params=MambaKVCacheParams(
                state_size=32,
                conv_kernel=4,
                num_heads=4,
                n_groups=4,
                head_dim=32,
                num_mamba_layers=sum(K3_MAMBA_LAYER_MASK),
                num_draft_layers=0,
                mamba_layer_mask=K3_MAMBA_LAYER_MASK,
                target_full_attention_layer_mask=[not value for value in K3_MAMBA_LAYER_MASK],
                dtype=torch.bfloat16,
                mamba_ssm_cache_dtype=torch.float32,
            ),
            kv_cache_config=KvCacheConfig(
                max_tokens=MAX_TOKENS,
                dtype="nvfp4",
                enable_block_reuse=False,
                host_cache_size=0,
            ),
            kv_cache_type=CacheTypeCpp.SELFKONLY,
            layer_mask=[not is_mamba for is_mamba in K3_MAMBA_LAYER_MASK],
            num_kv_heads=1,
            head_dim=HEAD_DIM,
            tokens_per_block=TOKENS_PER_BLOCK,
            max_seq_len=transfer_harness.MAX_SEQ_LEN,
            max_batch_size=transfer_harness.MAX_BATCH_SIZE,
            mapping=Mapping(
                world_size=tp * pp,
                rank=rank,
                tp_size=tp,
                pp_size=pp,
                enable_attention_dp=enable_dp,
            ),
            dtype=DataType.NVFP4,
            spec_config=MTPDecodingConfig(max_draft_len=MAX_DRAFT_LEN) if speculative else None,
            # The small test heads need an explicit replay width to allocate draft records.
            kda_replay_num_spec=MAX_DRAFT_LEN if draft_records else None,
            kda_draft_records=draft_records,
            max_num_tokens=MAX_TOKENS,
            pretrained_config=SimpleNamespace(
                model_type="kimi_linear",
                num_hidden_layers=len(K3_MAMBA_LAYER_MASK),
                kv_lora_rank=KV_LORA_RANK,
                qk_rope_head_dim=HEAD_DIM - KV_LORA_RANK,
                linear_attn_config={"full_attn_layers": [2, 4], "kda_layers": [1, 3]},
            ),
            is_disagg=True,
        )
        for rank in range(tp * pp)
    ]


def _context_without_speculation() -> transfer_harness.ManagerFactory:
    """Build the context side without speculative decoding, the generation side with it.

    The harness creates the context managers first. Without draft tokens the
    context worker keeps a 16-slot HP ring, while the generation worker reserves
    ``MAX_DRAFT_LEN`` more slots for rewind.
    """
    calls = []

    def factory(tp: int, pp: int, enable_dp: bool) -> list[Fp4MlaKVCacheManagerV2]:
        calls.append((tp, pp, enable_dp))
        return _create_managers(tp, pp, enable_dp, speculative=len(calls) > 1)

    return factory


def _initialize_cache(
    managers: Sequence[Fp4MlaLayoutHooks],
    _tp: int,
    seed_base: int = 0,
    fill_random: bool = True,
) -> None:
    """Fill every physical pool, including the local-only sidecars.

    Context sidecars get nonzero bytes so a transfer that leaked them into
    the generation side is visible. Bytes stay below 0x7F so no K scale is
    an FP8 NaN.
    """
    for manager in managers:
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed_base + manager.mapping.pp_rank)
        for pool in manager.fp4_mla_layout._iter_fp4_mla_physical_pool_views():
            pool_bytes = pool.view(torch.uint8)
            if fill_random:
                pool_bytes.copy_(
                    torch.randint(
                        1,
                        0x7F,
                        pool_bytes.shape,
                        dtype=torch.uint8,
                        device=pool_bytes.device,
                        generator=generator,
                    )
                )
            else:
                pool_bytes.zero_()
    torch.cuda.synchronize()


def _initialize_kda_state(manager: KimiK3HybridCacheManager, request_ids: list[int]) -> None:
    """Give each request, layer and head distinct values after the manager binds the slots."""
    assert not manager.uses_replay_slots
    assert set(manager.mamba_layer_offsets) == {0, 2}
    generator = torch.Generator(device="cuda").manual_seed(42)
    slots = manager.get_state_indices(request_ids)
    for layer in manager.mamba_layer_offsets:
        for slot in slots:
            manager.get_conv_states(layer)[slot].normal_(generator=generator)
            manager.get_ssm_states(layer)[slot].normal_(generator=generator)
    torch.cuda.synchronize()


def _verify_kda_transfer(
    ctx: KimiK3HybridCacheManager,
    gen: KimiK3HybridCacheManager,
    ctx_request_ids: list[int],
    gen_request_ids: list[int],
) -> None:
    """Check the state each GEN rank received from TP1 and the private replay windows it seeds."""
    assert gen.uses_replay_slots
    ctx_slots = ctx.get_state_indices(ctx_request_ids)
    gen_slots = gen.get_state_indices(gen_request_ids)
    replay_slots = gen.get_replay_state_indices(gen_request_ids)
    tp, rank = gen.mapping.tp_size, gen.mapping.tp_rank
    caches: list[KDAReplayLayerCache] = []
    for layer in ctx.mamba_layer_offsets:
        cache = gen.mamba_layer_cache(layer)
        assert isinstance(cache, KDAReplayLayerCache)
        assert cache.kda_state_tok is not None
        # Split the SSM matrix by head and each convolution section independently.
        ssm = ctx.get_ssm_states(layer)[ctx_slots]
        sections = ctx.get_conv_states(layer)[ctx_slots].chunk(3, dim=1)
        conv = torch.cat([section.chunk(tp, dim=1)[rank] for section in sections], dim=1)
        assert torch.equal(cache.temporal[gen_slots], ssm.chunk(tp, dim=1)[rank])
        assert torch.equal(cache.conv[gen_slots], conv)
        # Stale values must disappear even if the destination slot was initially empty.
        for window in (cache.kda_conv_q, cache.kda_conv_k, cache.kda_conv_v):
            assert window is not None
            window[replay_slots] = -1
        assert cache.prev_num_accepted_tokens is not None
        cache.prev_num_accepted_tokens[replay_slots] = 1
        caches.append(cache)

    gen.on_state_transfer_complete(gen_request_ids)
    for cache in caches:
        assert cache.prev_num_accepted_tokens is not None
        assert not cache.prev_num_accepted_tokens[replay_slots].any()
        windows = (cache.kda_conv_q, cache.kda_conv_k, cache.kda_conv_v)
        for window, section in zip(windows, cache.conv[gen_slots].chunk(3, dim=1), strict=True):
            assert window is not None
            expected = torch.nn.functional.pad(section, (0, MAX_DRAFT_LEN))
            assert torch.equal(window[replay_slots], expected)


def _compact_layer(manager: Fp4MlaLayoutHooks, layer_idx: int) -> int:
    return manager.fp4_mla_layout._fp4_mla_compact_layer_idx(manager.layer_offsets[layer_idx])


def _prompt_pages(
    manager: Fp4MlaLayoutHooks, request_id: int, layer_idx: int, prompt_len: int
) -> list[int]:
    num_blocks = math.ceil(prompt_len / TOKENS_PER_BLOCK)
    pages = manager.get_batch_cache_indices([request_id], layer_idx)[0][:num_blocks]
    assert len(pages) == num_blocks and all(page >= 0 for page in pages), pages
    return pages


def _hp_pages(manager: Fp4MlaLayoutHooks, request_id: int, prompt_len: int) -> list[int]:
    """HP-tail page per prompt block ordinal, negative outside the HP window."""
    num_blocks = math.ceil(prompt_len / TOKENS_PER_BLOCK)
    hp_pool_id = manager.fp4_mla_layout.get_fp4_mla_page_table_spec().hp_pool_id
    pages = manager._get_batch_cache_indices_by_pool_id(
        [request_id], pool_id=hp_pool_id, is_kv_aggregate=False
    )[0][:num_blocks]
    return list(pages) + [-1] * (num_blocks - len(pages))


def _hp_rows(
    manager: Fp4MlaLayoutHooks, compact_layer: int, pages: list[int], positions: range
) -> torch.Tensor:
    """Read each position from its block's HP page and this worker's ring slot."""
    page_ids = [pages[p // TOKENS_PER_BLOCK] for p in positions]
    assert all(page >= 0 for page in page_ids), (positions, pages)
    slots = manager.fp4_mla_layout.fp4_mla_hp_pool_size
    pool = manager.fp4_mla_layout.get_fp4_mla_hp_pool().view(torch.uint8)
    rings = pool[:, compact_layer, 0].view(pool.shape[0], slots, -1)
    return rings[page_ids, [p % slots for p in positions]]


def _v_scale_pages(
    manager: Fp4MlaLayoutHooks, compact_layer: int, pages: list[int]
) -> torch.Tensor:
    return manager.fp4_mla_layout.get_mla_v_scale_pool().view(torch.uint8)[compact_layer][pages]


def _v_packed_pages(
    manager: Fp4MlaLayoutHooks, compact_layer: int, pages: list[int]
) -> torch.Tensor | None:
    pool = manager.fp4_mla_layout.get_mla_v_packed_pool(compact_layer)
    if pool is None:
        return None
    return pool.view(-1, manager.fp4_mla_layout.mla_v_head_dim, TOKENS_PER_BLOCK // 2)[pages]


def _fp4_layers(manager) -> set[int]:
    """Global ids of the manager's NVFP4 MLA layers."""
    return {
        manager.pp_layers[local_layer]
        for local_layer in manager.fp4_mla_layout._fp4_mla_compact_to_local
    }


def _fp8_layers(manager) -> set[int]:
    """Global ids of the manager's FP8 fallback MLA layers."""
    return {
        manager.pp_layers[int(layer_id)]
        for layer_id in manager.fp4_mla_layout._fp8_mla_manager_layer_ids
    }


def _handles_request(manager, tp: int, enable_dp: bool, req_idx: int) -> bool:
    return not enable_dp or req_idx % tp == manager.mapping.tp_rank


def _find_ctx_manager(
    ctx_managers: Sequence[Fp4MlaLayoutHooks],
    *,
    ctx_tp: int,
    ctx_enable_dp: bool,
    req_idx: int,
    layer_idx: int,
) -> Fp4MlaLayoutHooks:
    for manager in ctx_managers:
        if layer_idx in manager.pp_layers and _handles_request(
            manager, ctx_tp, ctx_enable_dp, req_idx
        ):
            return manager
    raise AssertionError(f"missing context source for request={req_idx}, layer={layer_idx}")


def _verify_cache(
    *,
    request_lengths: list[int],
    ctx_managers: Sequence[Fp4MlaLayoutHooks],
    gen_managers: Sequence[Fp4MlaLayoutHooks],
    ctx_tp: int,
    ctx_pp: int,
    gen_tp: int,
    gen_pp: int,
    ctx_enable_dp: bool,
    gen_enable_dp: bool,
    ctx_request_ids: list[int],
    gen_request_ids: list[int],
) -> None:
    del ctx_pp, gen_pp
    torch.cuda.synchronize()
    ctx = ctx_managers[0]
    if isinstance(ctx, KimiK3HybridCacheManager) and ctx.fp4_mla_context_only_cache:
        for gen in gen_managers:
            assert isinstance(gen, KimiK3HybridCacheManager)
            _verify_kda_transfer(ctx, gen, ctx_request_ids, gen_request_ids)

    # A generation worker with MTP also caches the draft layers, which a
    # context worker without speculation neither holds nor sends.
    ctx_layers = {layer_idx for manager in ctx_managers for layer_idx in manager.pp_layers}

    # FP8 fallback layers arrive byte-exact too.
    for req_idx, prompt_len in enumerate(request_lengths):
        for gen_manager in gen_managers:
            if not _handles_request(gen_manager, gen_tp, gen_enable_dp, req_idx):
                continue
            for layer_idx in _fp8_layers(gen_manager) & ctx_layers:
                ctx_manager = _find_ctx_manager(
                    ctx_managers,
                    ctx_tp=ctx_tp,
                    ctx_enable_dp=ctx_enable_dp,
                    req_idx=req_idx,
                    layer_idx=layer_idx,
                )
                gen_pages = _prompt_pages(
                    gen_manager, gen_request_ids[req_idx], layer_idx, prompt_len
                )
                ctx_pages = _prompt_pages(
                    ctx_manager, ctx_request_ids[req_idx], layer_idx, prompt_len
                )
                assert torch.equal(
                    gen_manager.get_buffers(layer_idx)[gen_pages],
                    ctx_manager.get_buffers(layer_idx)[ctx_pages],
                )

    # Transferred roles arrive byte-exact; derived sidecars stay local.
    for req_idx, prompt_len in enumerate(request_lengths):
        for gen_manager in gen_managers:
            if not _handles_request(gen_manager, gen_tp, gen_enable_dp, req_idx):
                continue
            gen_hp_pages = _hp_pages(gen_manager, gen_request_ids[req_idx], prompt_len)
            for layer_idx in sorted(_fp4_layers(gen_manager) & ctx_layers):
                ctx_manager = _find_ctx_manager(
                    ctx_managers,
                    ctx_tp=ctx_tp,
                    ctx_enable_dp=ctx_enable_dp,
                    req_idx=req_idx,
                    layer_idx=layer_idx,
                )
                gen_pages = _prompt_pages(
                    gen_manager, gen_request_ids[req_idx], layer_idx, prompt_len
                )
                ctx_pages = _prompt_pages(
                    ctx_manager, ctx_request_ids[req_idx], layer_idx, prompt_len
                )
                gen_kv, gen_sf = gen_manager.fp4_mla_layout.get_fp4_mla_cache_buffers(layer_idx)
                ctx_kv, ctx_sf = ctx_manager.fp4_mla_layout.get_fp4_mla_cache_buffers(layer_idx)
                assert torch.equal(gen_kv[gen_pages], ctx_kv[ctx_pages])
                assert torch.equal(gen_sf[gen_pages], ctx_sf[ctx_pages])

                gen_layer = _compact_layer(gen_manager, layer_idx)
                ctx_layer = _compact_layer(ctx_manager, layer_idx)
                assert not _v_scale_pages(gen_manager, gen_layer, gen_pages).any()
                gen_v_packed = _v_packed_pages(gen_manager, gen_layer, gen_pages)
                if gen_v_packed is not None:
                    assert not gen_v_packed.any()

                ctx_hp_pages = _hp_pages(ctx_manager, ctx_request_ids[req_idx], prompt_len)
                # The positions both workers retain can span two HP pages.
                gen_slots = gen_manager.fp4_mla_layout.fp4_mla_hp_pool_size
                ctx_slots = ctx_manager.fp4_mla_layout.fp4_mla_hp_pool_size
                retained = range(max(0, prompt_len - min(gen_slots, ctx_slots)), prompt_len)
                assert len(retained) > 0
                assert torch.equal(
                    _hp_rows(gen_manager, gen_layer, gen_hp_pages, retained),
                    _hp_rows(ctx_manager, ctx_layer, ctx_hp_pages, retained),
                )

    # Rebuilding the sidecars from the imported K and K scales reproduces what
    # the context side derives from its own cache. A single-copy context
    # cache keeps no sidecars, so only the generation side rebuilds them, from
    # the canonical bytes checked above.
    ctx_context_only = any(manager.fp4_mla_context_only_cache for manager in ctx_managers)
    for managers, tp, enable_dp, request_ids in (
        (ctx_managers, ctx_tp, ctx_enable_dp, ctx_request_ids),
        (gen_managers, gen_tp, gen_enable_dp, gen_request_ids),
    ):
        if ctx_context_only and managers is ctx_managers:
            for manager in managers:
                assert manager.fp4_mla_layout.get_mla_v_scale_pool_base() is None
                assert manager.fp4_mla_layout.get_mla_v_packed_pool_base() is None
            continue
        for manager in managers:
            manager.fp4_mla_layout.get_mla_v_scale_pool_base().zero_()
            v_packed_base = manager.fp4_mla_layout.get_mla_v_packed_pool_base()
            if v_packed_base is not None:
                v_packed_base.zero_()
            manager.rebuild_disagg_imported_cache(
                [
                    SimpleNamespace(py_request_id=request_ids[req_idx], prompt_len=prompt_len)
                    for req_idx, prompt_len in enumerate(request_lengths)
                    if _handles_request(manager, tp, enable_dp, req_idx)
                ]
            )
    torch.cuda.synchronize()

    for req_idx, prompt_len in enumerate(request_lengths):
        for gen_manager in gen_managers:
            if not _handles_request(gen_manager, gen_tp, gen_enable_dp, req_idx):
                continue
            for layer_idx in sorted(_fp4_layers(gen_manager) & ctx_layers):
                ctx_manager = _find_ctx_manager(
                    ctx_managers,
                    ctx_tp=ctx_tp,
                    ctx_enable_dp=ctx_enable_dp,
                    req_idx=req_idx,
                    layer_idx=layer_idx,
                )
                gen_pages = _prompt_pages(
                    gen_manager, gen_request_ids[req_idx], layer_idx, prompt_len
                )
                ctx_pages = _prompt_pages(
                    ctx_manager, ctx_request_ids[req_idx], layer_idx, prompt_len
                )
                gen_layer = _compact_layer(gen_manager, layer_idx)
                ctx_layer = _compact_layer(ctx_manager, layer_idx)
                gen_v_scale = _v_scale_pages(gen_manager, gen_layer, gen_pages)
                assert gen_v_scale.any()
                gen_v_packed = _v_packed_pages(gen_manager, gen_layer, gen_pages)
                if gen_v_packed is not None:
                    assert gen_v_packed.any()
                if ctx_context_only:
                    continue
                assert torch.equal(gen_v_scale, _v_scale_pages(ctx_manager, ctx_layer, ctx_pages))
                ctx_v_packed = _v_packed_pages(ctx_manager, ctx_layer, ctx_pages)
                assert (gen_v_packed is None) == (ctx_v_packed is None)
                if gen_v_packed is not None:
                    assert torch.equal(gen_v_packed, ctx_v_packed)


# Production pairs a DEP context with a larger DEP generation instance; the
# remaining cases cover MLA TP replication and per-PP-stage layer subsets.
TOPOLOGIES = [
    (1, 1, False, 1, 1, False, "tp1_to_tp1"),
    (2, 1, True, 2, 1, True, "dep2_to_dep2"),
    (2, 1, True, 4, 1, True, "dep2_to_dep4"),
    (1, 1, False, 2, 1, False, "tp1_to_tep2"),
    (1, 2, False, 1, 1, True, "tp1pp2_to_dep1"),
    (1, 1, True, 1, 2, False, "dep1_to_tp1pp2"),
]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "ctx_tp,ctx_pp,ctx_enable_dp,gen_tp,gen_pp,gen_enable_dp",
    [topology[:6] for topology in TOPOLOGIES[2:3]],
    ids=[topology[6] for topology in TOPOLOGIES[2:3]],
)
def test_fp4_mla_kv_transfer_into_a_larger_hp_ring(
    monkeypatch,
    ctx_tp: int,
    ctx_pp: int,
    ctx_enable_dp: bool,
    gen_tp: int,
    gen_pp: int,
    gen_enable_dp: bool,
) -> None:
    """A context worker without speculation feeds a generation worker with it.

    The rings differ in size (16 vs ``16 + MAX_DRAFT_LEN`` slots), so the HP
    tail has to move position by position instead of as one region.
    """
    _requires_fp4_mla_backend("triton")
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    transfer_harness.run_kv_transfer_test(
        ctx_tp=ctx_tp,
        ctx_pp=ctx_pp,
        gen_tp=gen_tp,
        gen_pp=gen_pp,
        ctx_enable_dp=ctx_enable_dp,
        gen_enable_dp=gen_enable_dp,
        update_before_transfer=True,
        manager_factory=_context_without_speculation(),
        init_fn=_initialize_cache,
        verify_fn=_verify_cache,
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("backend", ["triton", "cutedsl"])
@pytest.mark.parametrize(
    "ctx_tp,ctx_pp,ctx_enable_dp,gen_tp,gen_pp,gen_enable_dp",
    [topology[:6] for topology in TOPOLOGIES],
    ids=[topology[6] for topology in TOPOLOGIES],
)
@pytest.mark.parametrize(
    "update_before_transfer",
    [True, False],
    ids=["update_before", "update_after"],
)
def test_fp4_mla_kv_transfer(
    monkeypatch,
    backend: str,
    ctx_tp: int,
    ctx_pp: int,
    ctx_enable_dp: bool,
    gen_tp: int,
    gen_pp: int,
    gen_enable_dp: bool,
    update_before_transfer: bool,
) -> None:
    _requires_fp4_mla_backend(backend)
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, backend)
    transfer_harness.run_kv_transfer_test(
        ctx_tp=ctx_tp,
        ctx_pp=ctx_pp,
        gen_tp=gen_tp,
        gen_pp=gen_pp,
        ctx_enable_dp=ctx_enable_dp,
        gen_enable_dp=gen_enable_dp,
        update_before_transfer=update_before_transfer,
        manager_factory=_create_managers,
        init_fn=_initialize_cache,
        verify_fn=_verify_cache,
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("backend", ["triton", "cutedsl"])
@pytest.mark.parametrize(
    "ctx_tp,ctx_pp,ctx_enable_dp,gen_tp,gen_pp,gen_enable_dp",
    [topology[:6] for topology in TOPOLOGIES],
    ids=[topology[6] for topology in TOPOLOGIES],
)
def test_fp4_mla_kv_transfer_from_context_only_cache(
    monkeypatch,
    backend: str,
    ctx_tp: int,
    ctx_pp: int,
    ctx_enable_dp: bool,
    gen_tp: int,
    gen_pp: int,
    gen_enable_dp: bool,
) -> None:
    """A single-copy context cache with a one-token MTP drafter sends what a decoding cache sends.

    A context worker drafts one token, so its drafter never decodes on the
    single-copy cache. Its draft layer shares the one lifecycle of the target
    layers, as on the generation worker, which drafts ``MAX_DRAFT_LEN``
    tokens and so keeps a larger HP ring.
    """
    _requires_fp4_mla_backend(backend)
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, backend)
    created_sides = []

    def create_managers(tp: int, pp: int, enable_dp: bool) -> list[Fp4MlaKVCacheManagerV2]:
        # The harness creates the context side first, then the generation side.
        context_side = not created_sides
        created_sides.append(context_side)
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context" if context_side else "generation")
        managers = _create_managers(
            tp, pp, enable_dp, max_draft_len=1 if context_side else MAX_DRAFT_LEN
        )
        assert all(manager.fp4_mla_context_only_cache == context_side for manager in managers)
        return managers

    transfer_harness.run_kv_transfer_test(
        ctx_tp=ctx_tp,
        ctx_pp=ctx_pp,
        gen_tp=gen_tp,
        gen_pp=gen_pp,
        ctx_enable_dp=ctx_enable_dp,
        gen_enable_dp=gen_enable_dp,
        update_before_transfer=True,
        manager_factory=create_managers,
        init_fn=_initialize_cache,
        verify_fn=_verify_cache,
    )
    assert created_sides == [True, False]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "ctx_speculative", [False, True], ids=["ctx_without_spec", "ctx_with_spec"]
)
def test_k3_mla_regions_kv_transfer(monkeypatch, ctx_speculative: bool) -> None:
    """Kimi K3 keeps its MLA state in token-block regions, the HP ring on the FP4 layer itself.

    The generation worker receives FP4 and FP8 latents and HP positions for aligned and unaligned prompts.
    Without context speculation, two generation ranks receive KDA shards and seed their private replay windows.
    With speculation on both sides, the test compares the V scales that both workers rebuild.
    """
    _requires_fp4_mla_backend("triton")
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.delenv(KIMI_K3_FP8_KV_LAYERS_ENV, raising=False)
    # The harness builds the context managers first.
    roles = iter(("context", "generation"))

    def factory(tp: int, pp: int, enable_dp: bool) -> list[KimiK3HybridCacheManager]:
        role = next(roles)
        if ctx_speculative:
            monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        else:
            monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
        managers = _create_k3_managers(
            tp,
            pp,
            enable_dp,
            speculative=ctx_speculative or role == "generation",
            draft_records=not ctx_speculative and role == "generation",
        )
        for manager in managers:
            assert manager.fp4_mla_context_only_cache == (role == "context" and not ctx_speculative)
            assert manager.fp4_mla_layout._hp_manager_layer_ids == [LayerId(1)]
            assert _fp8_layers(manager) == {3}
        return managers

    transfer_harness.run_kv_transfer_test(
        ctx_tp=1,
        ctx_pp=1,
        gen_tp=1 if ctx_speculative else 2,
        gen_pp=1,
        ctx_enable_dp=False,
        gen_enable_dp=False,
        update_before_transfer=True,
        manager_factory=factory,
        init_fn=_initialize_cache,
        verify_fn=_verify_cache,
        prepare_resources=True,
        init_ctx_state=None if ctx_speculative else _initialize_kda_state,
    )
