# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels under main's cold-page compression with TurboQuant pages (``quant: turboquant``).

TurboQuant is another page format of main's cold-page compression. Configured alone it runs on the levels as the
NVFP4 cold page does (gpu.hi + host.lo, the cold-page method), and the codec of host.lo is main's TurboQuant codec,
built by main's factory from the user's options. For the same scripted requests on main's own code (main's codec
provider handed to the manager, as main's own tests do) and on the level path (the executor's builder), every page
that leaves the GPU has the same bytes and comes back the same. An NVFP4 KV cache keeps main's code (main's TurboQuant
codec refuses it); ``cold_page_v2`` with TurboQuant stays refused (its low-precision GPU level is read in place in the
model's own format)."""

import ctypes
import hashlib
from types import SimpleNamespace

import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    COLD,
    _args,
    _build_dense,
    _build_dsa,
    _cold_kv,
    _creator,
    _dsv4_manager,
    _levels_of,
    _model_engine,
    _round_trip,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import entries as old_configs
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

TURBOQUANT = dict(COLD, quant="turboquant")
PROVIDER = "TurboQuantColdPageQuantizationCompression"


# ---- the route: no CUDA needed ----------------------------------------------------------------------------------


def test_turboquant_alone_takes_the_level_path():
    args = _args(_cold_kv(), TURBOQUANT)
    decided = old_configs.route(args, None)
    assert decided.kind == old_configs.COLD_PAGE and decided.level_path and decided.reasons == ()
    assert decided.method_config.quant == "turboquant"
    assert old_configs.cold_page_reasons(args, None) == []
    # The page format is the layout's "main's cold-page page"; its codec follows quant.
    layout = old_configs.cold_page_layout(args.kv_cache_config, args.kv_cache_compression_config)
    assert (layout.mode, layout.low_format) == ("cold_page", "cold_page_blob")


def test_an_nvfp4_kv_cache_keeps_mains_code_for_turboquant():
    """Main's TurboQuant codec takes an FP16, BF16 or FP8 KV cache only: main's own code (main's factory refuses
    it there). The NVFP4 cold page keeps its own reason (main passes no codec)."""
    nvfp4 = SimpleNamespace(quant_config=SimpleNamespace(kv_cache_quant_algo="NVFP4"))
    kept = old_configs.route(_args(_cold_kv(), TURBOQUANT), nvfp4)
    assert not kept.level_path and kept.reasons == (
        "the KV cache is NVFP4: main's 'turboquant' cold-page codec takes an FP16, BF16 or FP8 KV cache "
        "only (main's own factory refuses this deployment)",
    ), kept.reasons
    kept = old_configs.route(_args(_cold_kv(), COLD), nvfp4)
    assert kept.reasons == (
        "the KV cache is already NVFP4: main passes no codec (traditional offloading)",
    )


def test_cold_page_v2_with_turboquant_is_refused_with_the_reason():
    expected = (
        r"cold_page_v2 cannot be combined with quant='turboquant': attention reads its low-precision GPU cache "
        r"level in place, in the model's own low-precision format, .* would quantize it a second time\. Use "
        r"cold_page_v2 with quant='nvfp4', or quant='turboquant' without cold_page_v2"
    )
    with pytest.raises(ValueError, match=expected):
        ColdPageQuantizationCompressionConfig(cold_page_v2=True, quant="turboquant")
    with pytest.raises(ValueError, match="cold_page_v2 cannot be combined with quant='turboquant'"):
        _args(_cold_kv(), dict(TURBOQUANT, cold_page_v2=True))


# ---- main's bytes on the level path -------------------------------------------------------------------------------


class _DeviceInts:
    """``count`` int32 at a device address, for ``torch.as_tensor`` (the CUDA array interface)."""

    def __init__(self, address: int, count: int):
        self.__cuda_array_interface__ = {
            "shape": (int(count),),
            "typestr": "<i4",
            "data": (int(address), False),
            "version": 3,
        }


class _PagesThatLeft:
    """Records, through the callbacks of main's codec provider, every page that leaves the GPU: a digest of the
    bytes the codec wrote into the host cache. TurboQuant places the page-index pairs (destination, source) in
    device memory, the NVFP4 codec in host memory."""

    def __init__(self, provider):
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        self.digests = []  # (life cycle, sha256 of the page below the GPU), in the order they left
        self.decoded = 0
        on_device = provider._page_index_location(native) == native.ColdPageIndexLocation.DEVICE
        encode, decode = provider.encode_cold_pages, provider.decode_cold_pages

        def destinations(page_indices, num_pages):
            count = 2 * int(num_pages)
            if on_device:
                torch.cuda.synchronize()
                pairs = torch.as_tensor(_DeviceInts(page_indices, count), device="cuda")
                pairs = pairs.cpu().tolist()
            else:
                pairs = list((ctypes.c_int32 * count).from_address(page_indices))
            return [int(index) for index in pairs[0::2]]

        def record_encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            size = int(codec_state.lifecycle_metadata[lifecycle_index].cold_page_bytes)
            written_to = destinations(page_indices, num_pages)
            for destination in written_to:
                # Bytes the codec leaves untouched (padding) must not carry what the slot held before.
                ctypes.memset(cold_base + destination * size, 0, size)
            encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)
            torch.cuda.synchronize()
            for destination in written_to:
                page = ctypes.string_at(cold_base + destination * size, size)
                self.digests.append((int(lifecycle_index), hashlib.sha256(page).hexdigest()))

        def record_decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            self.decoded += int(num_pages)
            decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)

        provider.encode_cold_pages = record_encode
        provider.decode_cold_pages = record_decode


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def _families():
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def build_dsv4(kv_cache_config, provider, dtype=DataType.FP8, **_):
        return _dsv4_manager(kv_cache_config, provider)

    # name -> (builder, manager class, level-0 dtype, the model main's codec is built for)
    return {
        "dense_fp8": (_build_dense, KVCacheManagerV2, DataType.FP8, dict(model_type="plain")),
        "dense_bf16": (_build_dense, KVCacheManagerV2, DataType.BF16, dict(model_type="plain")),
        # GLM-5.2's class and layout: an FP8 512 + 64 MLA latent with an indexer key per token.
        "dsa_fp8": (
            _build_dsa,
            DSACacheManagerV2,
            DataType.FP8,
            dict(model_type="glm_moe_dsa", head_dim=576, kv_lora_rank=512, qk_rope_head_dim=64),
        ),
        # DeepSeek-V4's class: sliding-window caches, ratio-4 and ratio-128 compressed rows, compressor state.
        "dsv4_fp8": (
            build_dsv4,
            DeepseekV4CacheManager,
            DataType.FP8,
            dict(model_type="deepseek_v4"),
        ),
    }


def _build(family, path, **kv_fields):
    """One manager of ``family`` for main's TurboQuant cold page configured alone: on main's own code
    (``path == "main"``: the provider main's factory builds, handed to the manager; no route, no method object) or
    on the level path (the executor's builder). Returns ``(manager, method or None, provider, recorder, creator)``."""
    builder, cls, dtype, model = _families()[family]
    kv = _cold_kv(**kv_fields)
    args = _args(kv, TURBOQUANT)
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
    return manager, (built if is_method else None), provider, recorder, creator


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_bf16", "dsa_fp8", "dsv4_fp8"])
def test_turboquant_alone_leaves_the_gpu_with_mains_bytes(family):
    """Main's TurboQuant cold page configured alone, on main's own code and on the level path, for the same
    scripted requests: the level path builds gpu.hi + host.lo with main's TurboQuant codec in the low seat; every
    page that left the GPU has the same bytes (a digest of each), the pages come back equal, the conversions and the
    pages per level are counted the same."""
    dtype = _families()[family][2]
    kv_fields = dict(max_tokens=4096, host_bytes=3 << 30) if family.startswith("dsv4") else {}
    seen = {}
    for path in ("main", "level"):
        manager, method, provider, recorder, creator = _build(family, path, **kv_fields)
        try:
            assert type(provider).__name__ == PROVIDER and provider.config.quant == "turboquant"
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
                decided = creator._old_config_route
                assert decided.level_path and decided.reasons == (), decided
                assert native.has_level_table and manager._level_method is method
                assert type(method).__name__ == "ColdPage" and not method.has_window
                assert old_configs.old_configuration(method) == "cold_page"
                assert method.codec_provider is provider
                assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "host.lo"]
                assert manager._level_plan.low_format == "cold_page_blob"
                rules = manager._cache_levels_rules
                assert rules["configuration"]["old_configuration"] == "cold_page"
                entries = rules["transition_matrix"]["entries"]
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
    assert main.written == level.written and main.written  # the same script wrote the same bytes
    assert main.left and main.left == level.left  # every page that left the GPU: the same bytes
    assert main.decoded == level.decoded > 0
    assert main.returned == level.returned and main.returned  # and they come back equal
    # The codec really converted (TurboQuant of random numbers).
    assert main.returned != main.written
    assert (main.ops, main.ops_before, main.fillers) == (level.ops, level.ops_before, level.fillers)
    assert (main.by_level, main.reused, main.in_use) == (level.by_level, level.reused, level.in_use)
    # The same tiers with the same quotas, in the same order.
    assert main.tier_bytes == level.tier_bytes
