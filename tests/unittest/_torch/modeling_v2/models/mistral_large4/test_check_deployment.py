# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU deployment-check and runtime-hooks tests for all six Mistral Large 4 ModelCores."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import runtime_hooks as rh
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
    MistralLarge4SteadyDSABackend,
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
    fused_spec_offsets_op,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig, TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_DUMMY_MODEL = "/tmp/dummy_ml4_model"
_PKG = "tensorrt_llm._torch.modeling_v2.models.mistral_large4"

_CORES = {
    "sm103_tep": ("mistral_large_4_nvfp4__sm_103__tep", "ModelingV2MistralLarge4Nvfp4Sm103Tep"),
    "sm103_dep": ("mistral_large_4_nvfp4__sm_103__dep", "ModelingV2MistralLarge4Nvfp4Sm103Dep"),
    "sm103_tp": ("mistral_large_4_nvfp4__sm_103__tp", "ModelingV2MistralLarge4Nvfp4Sm103Tp"),
    "sm107_tep": ("mistral_large_4_nvfp4__sm_107__tep", "ModelingV2MistralLarge4Nvfp4Sm107Tep"),
    "sm107_dep": ("mistral_large_4_nvfp4__sm_107__dep", "ModelingV2MistralLarge4Nvfp4Sm107Dep"),
    "sm107_tp": ("mistral_large_4_nvfp4__sm_107__tp", "ModelingV2MistralLarge4Nvfp4Sm107Tp"),
}


def _core_cls(key: str):
    subdir, cls_name = _CORES[key]
    mod = importlib.import_module(f"{_PKG}.{subdir}.modeling")
    return getattr(mod, cls_name)


def _mapping(layout: str, world: int, **extra) -> Mapping:
    base = dict(world_size=world, tp_size=world, gpus_per_node=min(world, 4))
    if layout == "tep":
        base.update(moe_ep_size=world, moe_tp_size=1, enable_attention_dp=False)
    elif layout == "dep":
        base.update(moe_ep_size=world, moe_tp_size=1, enable_attention_dp=True)
    elif layout == "tp":
        base.update(moe_ep_size=1, moe_tp_size=world, enable_attention_dp=False)
    else:
        raise ValueError(layout)
    base.update(extra)
    return Mapping(**base)


def _model_cfg(mapping: Mapping, *, spec_config=None, kv_algo=QuantAlgo.FP8) -> ModelConfig:
    pretrained = PretrainedConfig(
        architectures=["MistralLarge4ForCausalLM"],
        num_hidden_layers=72,
        hidden_size=6144,
        num_attention_heads=64,
        n_routed_experts=128,
        n_shared_experts=1,
        moe_intermediate_size=6144,
        intermediate_size=24576,
        vocab_size=204800,
    )
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_algo),
    )


def _llm_args(*, use_v2_kv: bool = True, kv_dtype: str = "auto", tpb: int = 32) -> TorchLlmArgs:
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_v2_kv, dtype=kv_dtype, tokens_per_block=tpb
        ),
    )


@pytest.mark.parametrize(
    "core_key, sm, mapping_spec, llm_kw, spec_cfg, match",
    [
        # Accepted deployments across all 6 ModelCores (including SM107 TP16).
        ("sm103_tep", (10, 3), ("tep", 4, {}), {}, None, None),
        ("sm103_tep", (10, 3), ("tep", 8, {}), {}, None, None),
        ("sm103_dep", (10, 3), ("dep", 4, {}), {}, None, None),
        ("sm103_dep", (10, 3), ("dep", 8, {}), {}, None, None),
        ("sm103_tp", (10, 3), ("tp", 4, {}), {}, None, None),
        ("sm103_tp", (10, 3), ("tp", 8, {}), {}, None, None),
        ("sm107_tep", (10, 7), ("tep", 4, {}), {}, None, None),
        ("sm107_tep", (10, 7), ("tep", 8, {}), {}, None, None),
        ("sm107_dep", (10, 7), ("dep", 4, {}), {}, None, None),
        ("sm107_dep", (10, 7), ("dep", 8, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 8, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 16, {}), {}, None, None),
        # Rejected deployments: SM mismatch, unsupported world/layout, KV cache, spec.
        ("sm107_tp", (10, 3), ("tp", 4, {}), {}, None, "sm_107"),
        ("sm103_tp", (10, 3), ("tp", 16, {}), {}, None, r"world_size=16"),
        ("sm107_dep", (10, 7), ("dep", 16, {}), {}, None, r"world_size=16"),
        ("sm107_tep", (10, 7), ("tep", 16, {}), {}, None, r"world_size=16"),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {"enable_lm_head_tp_in_adp": True}),
            {},
            None,
            "lm_head_tp_in_adp",
        ),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 4, {"pp_size": 2, "world_size": 8, "tp_size": 4, "moe_tp_size": 4}),
            {},
            None,
            "pp=2",
        ),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {}),
            {"use_v2_kv": False},
            None,
            "use_kv_cache_manager_v2",
        ),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {"kv_dtype": "bfloat16"}, None, "fp8_ds_mla"),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 4, {}),
            {},
            MTPDecodingConfig(max_draft_len=1),
            "speculative decoding MTP",
        ),
    ],
)
def test_check_deployment_matrix(core_key, sm, mapping_spec, llm_kw, spec_cfg, match) -> None:
    """Every ModelCore's `check_deployment` accepts its supported matrix and refuses near-misses."""
    cls = _core_cls(core_key)
    layout, world, extra = mapping_spec
    m = _mapping(layout, world, **extra)
    mc = _model_cfg(m, spec_config=spec_cfg)
    args = _llm_args(**llm_kw)
    if match is None:
        assert cls.check_deployment(mc, args, sm) is None
    else:
        with pytest.raises(NoTarget, match=match):
            cls.check_deployment(mc, args, sm)


def test_runtime_hooks_builders_preserve_cache_manager() -> None:
    """Family runtime-hooks builders wire `MistralLarge4CacheManager` (or its perf subclass),
    fused spec-offset op, steady-decode backend, and eager-worker GC preservation."""
    mapping = SimpleNamespace(local_rank=1, enable_attention_dp=True)

    dep_graph = build_dep_runtime_hooks(mapping, use_cuda_graph=True)
    assert dep_graph.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    assert issubclass(dep_graph.kv_cache_manager_cls, MistralLarge4CacheManager)
    assert dep_graph.attention_backend_cls is None
    assert dep_graph.steady_decode_prepare is False
    assert dep_graph.spec_offsets_op is fused_spec_offsets_op
    assert dep_graph.executor_events.disable_gc is True

    dep_eager = build_dep_runtime_hooks(mapping, use_cuda_graph=False)
    assert dep_eager.kv_cache_manager_cls is MistralLarge4CacheManager
    assert dep_eager.pack_step_inputs is False
    assert dep_eager.skip_unchanged_h2d is False
    assert dep_eager.executor_events.disable_gc is False

    for builder in (build_tp_runtime_hooks, build_tep_runtime_hooks):
        hooks = builder(SimpleNamespace(local_rank=0), use_cuda_graph=True)
        assert hooks.kv_cache_manager_cls is MistralLarge4PerfCacheManager
        assert issubclass(hooks.kv_cache_manager_cls, MistralLarge4CacheManager)
        assert hooks.attention_backend_cls is MistralLarge4SteadyDSABackend
        assert hooks.steady_decode_prepare is True
        assert hooks.spec_offsets_op is fused_spec_offsets_op


def test_runtime_hooks_numa_fallback_helpers() -> None:
    """NUMA helper fallbacks remain usable when optional NUMA pinning helpers are absent."""
    assert rh.gpu_numa_node() is None or isinstance(rh.gpu_numa_node(), int)
    assert rh.numa_node_cpus(0) is None or isinstance(rh.numa_node_cpus(0), set)
    buf = rh.numa_pinned_empty(16, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False)
    assert buf.shape == (16,)
    assert buf.dtype == torch.int32
    assert buf.device.type == "cpu"
    assert not buf.is_pinned()
    picked = rh.pin_executor_cpu({0, 1, 2, 3}, gpu_index=1)
    assert picked in {1, 2, 3}


@pytest.mark.parametrize("mode", ["no_current", "no_generation", "with_generation"])
def test_perf_cache_manager_block_offset_patcher_gating(monkeypatch, mode: str) -> None:
    """Incremental block-offset patching activates only when H2DSkipCache exposes generation."""
    mgr = object.__new__(MistralLarge4PerfCacheManager)
    mgr.max_copy_beam_width = 1
    mgr.kv_cache_type = None
    mgr._use_per_layer_page_tables = False
    mgr._page_table_materializer = SimpleNamespace(uses_device_expansion=False)
    mgr.index_mapper = SimpleNamespace(
        get_copy_index=lambda req_ids, num_ctx, beam, is_cross: torch.tensor([0], dtype=torch.int32)
    )
    mgr.host_kv_cache_block_offsets = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    mgr._index_scale_ints = [1]
    mgr._kv_offset_ints = [0]
    mgr.index_scales = torch.tensor([1], dtype=torch.int32)
    mgr.kv_offset = torch.tensor([0], dtype=torch.int32)
    mgr._stream = SimpleNamespace(cuda_stream=0)
    mgr._uncached_block_offset_gen = 0

    patch_calls: list[tuple] = []
    full_calls: list[int] = []
    mgr._block_offset_patcher = SimpleNamespace(
        copy_block_offsets=lambda *args, **kwargs: patch_calls.append(kwargs["cache_key"])
    )
    monkeypatch.setattr(
        rh,
        "copy_batch_block_offsets_to_device",
        lambda *args, **kwargs: full_calls.append(len(args)),
    )

    if mode == "no_current":
        monkeypatch.setattr(rh, "h2d_cache", SimpleNamespace())
    elif mode == "no_generation":
        cache_obj = SimpleNamespace()
        monkeypatch.setattr(rh, "h2d_cache", SimpleNamespace(current=lambda: cache_obj))
    else:
        cache_obj = SimpleNamespace(generation=7)
        monkeypatch.setattr(rh, "h2d_cache", SimpleNamespace(current=lambda: cache_obj))

    dst = torch.zeros(1, 1, 2, 4, dtype=torch.int32)
    mgr.copy_batch_block_offsets(dst, [42], beam_width=1, num_contexts=0, num_seqs=1)

    if mode == "with_generation":
        assert len(patch_calls) == 1
        assert patch_calls[0][1] == 7
        assert full_calls == []
        assert mgr._uncached_block_offset_gen == 0
    else:
        assert patch_calls == []
        assert len(full_calls) == 1
        assert mgr._uncached_block_offset_gen == 1


def test_block_offset_patcher_fences_staging_slots() -> None:
    """Reusing a staging ring slot waits on its recorded completion event."""
    patcher = rh._IncrementalBlockOffsetPatcher()
    synced: list[int] = []

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.done = False

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            synced.append(self.idx)
            self.done = True

    slot0, _ = patcher._get_stage(4, torch.device("cpu"))
    assert slot0 == 0
    patcher._stage_events[0] = _FakeEvent(0)
    for expected in (1, 2, 3):
        slot, _ = patcher._get_stage(4, torch.device("cpu"))
        assert slot == expected
    assert synced == []
    reused, _ = patcher._get_stage(4, torch.device("cpu"))
    assert reused == 0
    assert synced == [0]


def test_dspark_worker_keeps_pending_projection_on_embedding_error(monkeypatch) -> None:
    """An exception in `_draft_block_embedding` leaves `_pending_ctx_projection` for cleanup."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import worker as wmod

    waited: list[object] = []

    class _FakeStream:
        def wait_event(self, ev) -> None:
            waited.append(ev)

    fake_ev = object()
    worker = object.__new__(wmod.MistralLarge4DSparkWorker)
    worker.__dict__.update(
        _pending_ctx_projection={"ev": fake_ev, "k": None, "v": None, "keep": ()},
        _batch_to_slot_buffer=SimpleNamespace(tensor=torch.zeros(2, dtype=torch.int32)),
        _ctx_len=torch.zeros(2, dtype=torch.int32),
        _ctx_base_pages=torch.zeros(2, dtype=torch.int32),
        _ctx_block_counts=torch.zeros(2, dtype=torch.int32),
        _ctx_block_tables=torch.zeros(2, 2, dtype=torch.int32),
        _dummy_slot=1,
        _max_ctx=16,
        _ctx_page_size=32,
    )
    monkeypatch.setattr(wmod.MistralLarge4DSparkWorker, "_draft_tokens_per_req", 4, raising=False)
    monkeypatch.setattr(wmod.MistralLarge4DSparkWorker, "_compute_block_size", 4, raising=False)

    monkeypatch.setattr(
        wmod,
        "dflash_paged_latent_prepare",
        lambda *args, **kwargs: SimpleNamespace(bonus=torch.zeros(1, dtype=torch.int32)),
    )
    monkeypatch.setattr(
        worker,
        "_draft_block_embedding",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: _FakeStream())

    md = SimpleNamespace(
        num_contexts=0,
        num_seqs=1,
        _seq_lens_cuda=torch.ones(1, dtype=torch.int32),
        _seq_lens=torch.ones(1, dtype=torch.int32),
    )
    with pytest.raises(RuntimeError, match="boom"):
        worker._prepare_paged_latent_gen_inputs(
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            md,
            SimpleNamespace(),
            SimpleNamespace(),
            4,
            0,
            None,
        )
    assert worker._pending_ctx_projection is not None
    worker._drain_pending_ctx_projection()
    assert waited == [fake_ev]
    assert worker._pending_ctx_projection is None


def test_moe_dispatch_handles_zero_local_rows(monkeypatch) -> None:
    """Large-step MoE dispatch handles a zero-row local DEP rank without `view(0, -1)` failure."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        moe_dispatch as md_mod,
    )

    seen_shapes: list[tuple[int, ...]] = []

    def _fake_allgather(tensors, sizes, dp_group, dp_pg):
        seen_shapes.extend(tuple(t.shape) for t in tensors)
        return list(tensors)

    monkeypatch.setattr(md_mod, "allgather_list", _fake_allgather)
    codes = torch.empty((0, 3072), dtype=torch.uint8)
    scales = torch.empty((0,), dtype=torch.uint8)
    ids = torch.empty((0, 4), dtype=torch.int32)
    weights = torch.empty((0, 4), dtype=torch.bfloat16)
    comm = SimpleNamespace(
        one_shot_max_rows=512, a2a=None, dp_group=[0, 1], dp_pg=None, lamport=None
    )
    out = md_mod.moe_dispatch(codes, scales, ids, weights, [0, 600], comm)
    assert seen_shapes == [(0, 3072), (0, 384), (0, 4), (0, 4)]
    assert out[1].shape == (0,)


def test_ml4_ix_q_fused_waits_before_run_in_external_kw_mode(monkeypatch) -> None:
    """External `kw_w` mode waits on `keys_ready` before `_run`; inline `wp` waits after."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm import (  # noqa: E501
        ml4_ix_q_fused as ix_mod,
    )

    order: list[str] = []

    class _FakeCudaTensor:
        is_cuda = True
        shape = (4, 6144)

    class _FakeEvent:
        def wait(self) -> None:
            order.append("wait")

    monkeypatch.setattr(ix_mod, "serves", lambda *a, **kw: True)
    monkeypatch.setattr(ix_mod, "_run", lambda *a, **kw: (order.append("run"), True)[1])

    order.clear()
    ix_mod.ml4_ix_q_fused(
        _FakeCudaTensor(),
        None,
        None,
        1e-6,
        None,
        None,
        None,
        None,
        None,
        None,
        1.0,
        None,
        None,
        wp=None,
        kw_w=object(),
        keys_ready=_FakeEvent(),
    )
    assert order == ["wait", "run"]

    order.clear()
    ix_mod.ml4_ix_q_fused(
        _FakeCudaTensor(),
        None,
        None,
        1e-6,
        None,
        None,
        None,
        None,
        None,
        None,
        1.0,
        None,
        None,
        wp=object(),
        kw_w=None,
        keys_ready=_FakeEvent(),
    )
    assert order == ["run", "wait"]


def test_ml4_mx_gemv_rejects_unsupported_ar_split() -> None:
    """Passing a fused all-reduce descriptor with split > 4 raises ValueError."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm import (  # noqa: E501
        ml4_mx_gemv as gemv_mod,
    )

    x = torch.empty((4, 6144), dtype=torch.bfloat16)
    w = torch.empty((512, 6144), dtype=torch.float8_e4m3fn)
    ws = torch.empty((512 * 6144 // 32,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="split <= 4"):
        gemv_mod._run(x, w, ws, cfg=(8, 3, False, 1), ar=(0, 0, 0, 16, 8, 1))


def test_auto_ugpu_placement_degrades_gracefully_on_unsupported_device(monkeypatch) -> None:
    """`moe_locality_mode='auto'` skips placement on devices without locality support."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        weights as tp_weights,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm import (  # noqa: E501
        locality as loc_mod,
    )

    layer = SimpleNamespace(
        wq=SimpleNamespace(device=torch.device("cuda:0")),
        moe=SimpleNamespace(fc1_w=SimpleNamespace(shape=(128, 1536, 6144))),
    )
    monkeypatch.setattr(
        loc_mod.LocalityMap,
        "get",
        classmethod(lambda cls, dev: (_ for _ in ()).throw(RuntimeError("no locality"))),
    )
    assert (
        tp_weights.place_target_ugpu_weights(
            [layer],
            moe_locality_mode="auto",
            gemv_ugpu=False,
            device=torch.device("cuda:0"),
            max_batch_size=4,
            use_cuda_graph=True,
        )
        is None
    )
    with pytest.raises(RuntimeError, match="no locality"):
        tp_weights.place_target_ugpu_weights(
            [layer],
            moe_locality_mode="n_split",
            gemv_ugpu=False,
            device=torch.device("cuda:0"),
            max_batch_size=4,
            use_cuda_graph=True,
        )
