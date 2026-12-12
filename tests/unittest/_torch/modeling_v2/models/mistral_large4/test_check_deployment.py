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
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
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
        # Coverage not duplicated in test_modeling_v2_routing.py: dep16, KV cache V2, bf16 KV.
        ("sm107_dep", (10, 7), ("dep", 16, {}), {}, None, r"world_size=16"),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {}),
            {"use_v2_kv": False},
            None,
            "use_kv_cache_manager_v2",
        ),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {"kv_dtype": "bfloat16"}, None, "fp8_ds_mla"),
    ],
)
def test_check_deployment_matrix(core_key, sm, mapping_spec, llm_kw, spec_cfg, match) -> None:
    """`check_deployment` rejects unsupported world/KV-cache settings before weight loading."""
    cls = _core_cls(core_key)
    layout, world, extra = mapping_spec
    m = _mapping(layout, world, **extra)
    mc = _model_cfg(m, spec_config=spec_cfg)
    args = _llm_args(**llm_kw)
    with pytest.raises(NoTarget, match=match):
        cls.check_deployment(mc, args, sm)


def test_runtime_hooks_builders_preserve_cache_manager() -> None:
    """Family runtime-hooks builders wire `MistralLarge4CacheManager` (or its perf subclass),
    fused spec-offset op, steady-decode backend, and keep cyclic GC under framework control."""
    mapping = SimpleNamespace(local_rank=1, enable_attention_dp=True)

    dep_graph = build_dep_runtime_hooks(mapping, use_cuda_graph=True)
    assert dep_graph.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    assert issubclass(dep_graph.kv_cache_manager_cls, MistralLarge4CacheManager)
    assert dep_graph.attention_backend_cls is None
    assert dep_graph.steady_decode_prepare is False
    assert dep_graph.spec_offsets_op is fused_spec_offsets_op
    assert not hasattr(dep_graph.executor_events, "disable_gc")

    dep_eager = build_dep_runtime_hooks(mapping, use_cuda_graph=False)
    assert dep_eager.kv_cache_manager_cls is MistralLarge4CacheManager
    assert dep_eager.pack_step_inputs is False
    assert dep_eager.skip_unchanged_h2d is False
    assert not hasattr(dep_eager.executor_events, "disable_gc")

    for builder in (build_tp_runtime_hooks, build_tep_runtime_hooks):
        hooks = builder(SimpleNamespace(local_rank=0), use_cuda_graph=True)
        assert hooks.kv_cache_manager_cls is MistralLarge4PerfCacheManager
        assert issubclass(hooks.kv_cache_manager_cls, MistralLarge4CacheManager)
        assert hooks.attention_backend_cls is MistralLarge4SteadyDSABackend
        assert hooks.steady_decode_prepare is True
        assert hooks.spec_offsets_op is fused_spec_offsets_op


def test_runtime_hooks_numa_fallback_helpers(monkeypatch) -> None:
    """NUMA helper fallbacks and executor thread pinning honor opt-out, core bounds, and restore."""
    assert rh.gpu_numa_node() is None or isinstance(rh.gpu_numa_node(), int)
    assert rh.numa_node_cpus(0) is None or isinstance(rh.numa_node_cpus(0), set)
    buf = rh.numa_pinned_empty(16, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False)
    assert buf.shape == (16,)
    assert buf.dtype == torch.int32
    assert buf.device.type == "cpu"
    assert not buf.is_pinned()

    monkeypatch.setattr(rh, "smt_siblings", lambda cpu: {cpu})
    assert rh.pin_executor_cpu({0, 1, 2, 3}, gpu_index=1, numa_cpus=set()) == 2
    # 4-core mask with CPU 0 skipped leaves 3 cores {1, 16, 17}; gpu_index=3 must not collide.
    assert rh.pin_executor_cpu({0, 1, 16, 17}, gpu_index=3, numa_cpus=set()) is None
    # Single non-CPU-0 core leaves no CPU outside its SMT group -> must not pin.
    assert rh.pin_executor_cpu({5}, gpu_index=0, numa_cpus=set()) is None

    # TLLM_NUMA_AWARE_WORKER_AFFINITY=0 disables ExecutorThreadPin.create completely.
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
    assert rh.ExecutorThreadPin.create(gpu_index=0, available={0, 1, 2, 3}) is None

    # UUID CUDA_VISIBLE_DEVICES falling back to local rank must not pin.
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-uuid-0,GPU-uuid-1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert rh.pin_executor_cpu({0, 1, 2, 3}, fallback_local_rank=0, numa_cpus=set()) is None

    # refresh() moves a thread that inherited the reserved core, and restore() puts masks back.
    masks: dict[int, set[int]] = {100: {0, 1, 2, 3}, 101: {0, 1, 2, 3}, 102: {1}}
    monkeypatch.setattr(rh.threading, "get_native_id", lambda: 100)
    monkeypatch.setattr(rh.os, "listdir", lambda path: [str(t) for t in masks])
    monkeypatch.setattr(
        rh.os, "sched_getaffinity", lambda tid: set(masks[100 if tid == 0 else tid])
    )
    monkeypatch.setattr(
        rh.os,
        "sched_setaffinity",
        lambda tid, mask: masks.__setitem__(100 if tid == 0 else tid, set(mask)),
    )
    monkeypatch.setattr(rh, "_resolve_gpu_numa_cpus", lambda numa_node=None: (None, None))
    pin = rh.ExecutorThreadPin.create(gpu_index=0, available={0, 1, 2, 3})
    assert pin is not None and pin.cpu == 1
    assert masks[100] == {1}
    assert masks[101] == {0, 2, 3}
    assert masks[102] == {0, 2, 3}
    pin.restore()
    assert masks[100] == {0, 1, 2, 3}
    assert masks[101] == {0, 1, 2, 3}
    assert masks[102] == {0, 1, 2, 3}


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


def test_decode_target_ugpu_gate_reads_model_config(monkeypatch) -> None:
    """`DecodeTarget.__init__` reads every uGPU gate input from ModelConfig, not the inner core."""
    from dataclasses import replace as dc_replace

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )

    dspark3 = SimpleNamespace(max_draft_len=3)
    mapping = _mapping("tp", 8)
    mc = dc_replace(_model_cfg(mapping, spec_config=dspark3), max_batch_size=2, use_cuda_graph=True)
    core = SimpleNamespace(
        model_config=mc,
        w={
            "embed": SimpleNamespace(device=torch.device("cuda:0")),
            "l0_attn_norm": SimpleNamespace(device=torch.device("cuda:0")),
        },
    )
    placed: list[dict] = []
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    monkeypatch.setattr(tp_mod.torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(tp_mod.torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(tp_mod, "_layer_views", lambda _core: [])
    monkeypatch.setattr(tp_mod, "_precompile_target_gemv", lambda _core, _layers: None)
    monkeypatch.setattr(tp_mod, "_build_moe_engines", lambda _core, _layers, _dev, _mode: ({}, {}))
    monkeypatch.setattr(tp_mod, "step_contract_enabled", lambda: False)
    monkeypatch.setattr(
        tp_mod._weights,
        "place_target_ugpu_weights",
        lambda _layers, **kw: placed.append(kw) or None,
    )
    tp_mod.DecodeTarget(core)
    assert len(placed) == 1
    assert placed[0]["moe_locality_mode"] == "auto"
    assert placed[0]["max_decode_rows"] == 8
    assert placed[0]["use_cuda_graph"] is True


def test_auto_ugpu_placement_degrades_gracefully_on_unsupported_device(monkeypatch) -> None:
    """`moe_locality_mode='auto'` respects DISABLE_LOCALITY_DOMAINS, AttributeError, and gate."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        weights as tp_weights,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm import (  # noqa: E501
        locality as loc_mod,
    )

    # Gate helper tests (decode rows = max_batch_size * tokens_per_gen_step, graphs, disagg role).
    dspark3 = SimpleNamespace(max_draft_len=3)
    cases = [
        (SimpleNamespace(max_batch_size=16, use_cuda_graph=True, spec_config=None), None, "none"),
        (
            SimpleNamespace(max_batch_size=2, use_cuda_graph=True, spec_config=dspark3),
            None,
            "n_split",
        ),
        (SimpleNamespace(max_batch_size=8, use_cuda_graph=True, spec_config=dspark3), None, "none"),
        (
            SimpleNamespace(max_batch_size=2, use_cuda_graph=False, spec_config=dspark3),
            None,
            "none",
        ),
        (
            SimpleNamespace(max_batch_size=2, use_cuda_graph=True, spec_config=dspark3),
            "context",
            "none",
        ),
        (
            SimpleNamespace(max_batch_size=None, use_cuda_graph=True, spec_config=dspark3),
            None,
            "none",
        ),
    ]
    for cfg, role, expected in cases:
        if role is None:
            monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        req, max_rows, use_cg = tp_mod._resolve_tp_ugpu_gate(cfg, disagg_role=role)
        mode, _ = loc_mod.resolve_moe_locality_mode(
            req, 768, 128, max_decode_rows=max_rows, use_cuda_graph=use_cg
        )
        assert mode == expected

    layer = SimpleNamespace(
        wq=SimpleNamespace(device=torch.device("cuda:0")),
        moe=SimpleNamespace(fc1_w=SimpleNamespace(shape=(128, 1536, 6144))),
    )
    # DISABLE_LOCALITY_DOMAINS=1 skips before probing LocalityMap.
    monkeypatch.setattr(tp_weights, "is_locality_domain_enabled", lambda: False)
    monkeypatch.setattr(
        loc_mod.LocalityMap,
        "get",
        classmethod(lambda cls, dev: (_ for _ in ()).throw(AssertionError("should not probe"))),
    )
    assert (
        tp_weights.place_target_ugpu_weights(
            [layer],
            moe_locality_mode="auto",
            gemv_ugpu=False,
            device=torch.device("cuda:0"),
            max_decode_rows=4,
            use_cuda_graph=True,
        )
        is None
    )

    # AttributeError (missing cuda-python attribute) degrades gracefully under auto, raises explicit.
    monkeypatch.setattr(tp_weights, "is_locality_domain_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        loc_mod.LocalityMap,
        "get",
        classmethod(lambda cls, dev: (_ for _ in ()).throw(AttributeError("no attr"))),
    )
    ok, why = loc_mod.LocalityMap.is_available(torch.device("cuda:0"))
    assert ok is False and "no attr" in why
    assert (
        tp_weights.place_target_ugpu_weights(
            [layer],
            moe_locality_mode="auto",
            gemv_ugpu=False,
            device=torch.device("cuda:0"),
            max_decode_rows=4,
            use_cuda_graph=True,
        )
        is None
    )
    with pytest.raises(AttributeError, match="no attr"):
        tp_weights.place_target_ugpu_weights(
            [layer],
            moe_locality_mode="n_split",
            gemv_ugpu=False,
            device=torch.device("cuda:0"),
            max_decode_rows=4,
            use_cuda_graph=True,
        )


def test_moe_dispatch_c10d_ragged_uses_per_tensor_allgather(monkeypatch) -> None:
    """DEP ragged NCCL dispatch with a boxed c10d process group uses catalog per-tensor allgather."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        moe_dispatch as md_mod,
    )

    calls: list[tuple[tuple[int, ...], list[int] | None, list[int], object]] = []
    valid_calls: list[tuple[tuple[int, ...], list[int] | None]] = []

    class _FakeAllgather:
        def __call__(self, tensor, sizes, group, pg):
            calls.append((tuple(tensor.shape), sizes, list(group), pg))
            return tensor

        def is_valid(self, tensor, sizes, group, pg):
            del group, pg
            valid_calls.append((tuple(tensor.shape), sizes))

    monkeypatch.setattr(md_mod, "allgather", _FakeAllgather())
    monkeypatch.setattr(
        md_mod,
        "allgather_list",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call allgather_list")),
    )
    comm = SimpleNamespace(
        one_shot_max_rows=512,
        lamport=None,
        a2a=None,
        dp_group=[0, 1, 2, 3],
        dp_pg=object(),
    )
    codes = torch.zeros(600, 3072, dtype=torch.uint8)
    scales = torch.zeros(600 * 384, dtype=torch.uint8)
    ids = torch.zeros(600, 4, dtype=torch.int32)
    weights = torch.zeros(600, 4, dtype=torch.bfloat16)
    counts = [600, 513, 128, 16]
    md_mod.moe_dispatch.is_valid(codes, scales, ids, weights, counts, comm)
    assert len(valid_calls) == 4
    out_c, out_s, out_i, out_w = md_mod.moe_dispatch(codes, scales, ids, weights, counts, comm)
    assert len(calls) == 4
    assert all(c[1] == counts and c[3] is comm.dp_pg for c in calls)
    assert out_c.shape == (600, 3072) and out_s.shape == (600 * 384,)
    assert out_i.shape == (600, 4) and out_w.shape == (600, 4)


def test_tp_ctx_workspace_clamps_to_allocated_buffer(monkeypatch) -> None:
    """`PrefillTarget._ctx_workspace` bounds `room` by the already-allocated `_ws_buf` height."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )

    monkeypatch.setattr(tp_mod, "get_mla_metadata", lambda: ("sched", None))
    target = object.__new__(tp_mod.PrefillTarget)
    target.core = SimpleNamespace(ctx_workspace_rows=4096, lat_dim=576)
    target._ws_buf = torch.empty(1024, 576, dtype=torch.bfloat16)
    step = {"num_contexts": 1, "host_cu_ctx_kv": [0, 2048]}
    ws = target._ctx_workspace(step, tc=64, dev=torch.device("cpu"))
    # total_kv=2048 fits ctx_workspace_rows=4096 but exceeds held _ws_buf=1024 -> fallback path.
    assert ws.ws_buf is None and ws.sub_batches == [(0, 64)]


def test_build_moe_engines_shares_pretiled_shared_cache(monkeypatch) -> None:
    """All 8 row-count `Ml4MoeState` engines share one pretiled shared-expert image per MoE layer."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )

    pretile_calls: list[tuple] = []

    class _FakeState:
        def __init__(
            self,
            dev,
            *,
            num_tokens,
            inter,
            shared_inter,
            shared,
            locality_mode,
            pretiled=None,
        ):
            del dev, inter, shared, locality_mode
            self.m = num_tokens
            self.shared_inter = shared_inter
            self._pretiled = {} if pretiled is None else pretiled

        def layer(
            self,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            out1_gate,
            out1,
            out2,
            router_raw,
            gscale,
            shared_weights=None,
            **_kw,
        ):
            del fc1_w, fc1_s, fc2_w, fc2_s, out1_gate, out1, out2, router_raw, gscale
            gu, gu_s, dn, dn_s = shared_weights
            key = (
                self.shared_inter,
                gu.data_ptr(),
                gu_s.data_ptr(),
                dn.data_ptr(),
                dn_s.data_ptr(),
            )
            pt = self._pretiled.get(key)
            if pt is None:
                pretile_calls.append(key)
                pt = self._pretiled[key] = torch.empty(4, dtype=torch.uint8)
            return SimpleNamespace(sh_pretiled=pt)

        def precompile(self, handle):
            del handle

    monkeypatch.setattr(tp_mod, "Ml4MoeState", _FakeState)
    core = SimpleNamespace(
        moe_inter=768, local_experts=128, num_experts=128, expert_offset=0, max_num_tokens=16
    )

    def _make_moe_layer(idx: int):
        return SimpleNamespace(
            index=idx,
            moe=SimpleNamespace(
                fc1_w=None,
                fc1_s=None,
                fc2_w=None,
                fc2_s=None,
                out1_gate=None,
                out1=None,
                out2=None,
                router_raw=None,
                gscale=None,
                placed_fc1_w=None,
                placed_fc1_s=None,
                placed_fc2_w=None,
                placed_fc2_s=None,
            ),
            mlp_gu=torch.empty(4, dtype=torch.uint8),
            mlp_gu_s=torch.empty(4, dtype=torch.uint8),
            mlp_dn=torch.empty(4, dtype=torch.uint8),
            mlp_dn_s=torch.empty(4, dtype=torch.uint8),
        )

    layers = [SimpleNamespace(index=0, moe=None), _make_moe_layer(1), _make_moe_layer(2)]
    states, bound = tp_mod._build_moe_engines(core, layers, torch.device("cuda:0"), "none")
    assert set(states) == set(range(1, 9))
    assert len(pretile_calls) == 2
    for layer_idx in (1, 2):
        ref = bound[1][layer_idx].sh_pretiled
        assert all(bound[r][layer_idx].sh_pretiled is ref for r in range(2, 9))


def test_a2a_workspace_nvfp4_sizing_and_timeout_proxy(monkeypatch) -> None:
    """DEP MNNVL AlltoAll sizes dispatch for NVFP4 payloads and forwards timeout guard updates."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        _moe_workspace as ws_mod,
    )

    recorded_layout: list[tuple[int, int]] = []
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_a2a_get_workspace_layout",
        lambda ep, max_tok, top_k, dispatch_bytes, combine_bytes, extra: (
            recorded_layout.append((dispatch_bytes, combine_bytes))
            or torch.zeros(1, dtype=torch.int64)
        ),
        raising=False,
    )
    ws_mod._plan_a2a_workspace_layout(4, 4, 32768, 6144, torch.bfloat16)
    dispatch_bytes, combine_bytes = recorded_layout[0]
    tokens = 4 * 32768
    expected_dispatch = tokens * (6144 // 2 + 6144 // 16 + 4 * 4 + 4 * 2)
    assert dispatch_bytes == expected_dispatch
    assert combine_bytes == tokens * 6144 * 2

    timeouts: list[int] = []
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_a2a_set_timeout",
        lambda sec: timeouts.append(sec),
        raising=False,
    )
    ws_mod._A2A_TIMEOUT_PROXY.set_timeout_seconds(1800)
    ws_mod._A2A_TIMEOUT_PROXY.set_timeout_seconds(None)
    assert timeouts == [1800, 0]


def test_single_radix_topk_requires_eight_aligned_width_and_stride(monkeypatch) -> None:
    """`dsa_indexer_topk_decode` falls back off single-token radix on unaligned widths/strides
    consistently across `__call__`, `reference`, and `is_valid`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
        dsa_indexer_topk_decode as topk_mod,
    )

    sel = topk_mod.CompiledDecodeTopkSelector(top_k=2048, single_compiled=object())
    aligned = torch.empty((2, 32768), dtype=torch.float32)
    unaligned_width = torch.empty((2, 32769), dtype=torch.float32)
    unaligned_stride = torch.empty((2, 32770), dtype=torch.float32)[:, :32768]
    assert topk_mod._uses_single_radix(aligned, 1, sel) is (aligned.data_ptr() % 32 == 0)
    assert topk_mod._uses_single_radix(unaligned_width, 1, sel) is False
    assert topk_mod._uses_single_radix(unaligned_stride, 1, sel) is False
    assert topk_mod._uses_single_radix(aligned, 4, sel) is False

    # Verify `is_valid` dispatches through `_uses_single_radix(logits, next_n, selector)` without
    # TypeError in both the single-token radix and fallback branches.
    calls: list[str] = []
    monkeypatch.setattr(
        topk_mod.cute_dsl_radix_topk_decode,
        "is_valid",
        lambda *a, **kw: calls.append("radix"),
    )
    monkeypatch.setattr(
        topk_mod.indexer_topk_decode,
        "is_valid",
        lambda *a, **kw: calls.append("fallback"),
    )
    kv_lens = torch.tensor([32768, 32768], dtype=torch.int32)
    indices = torch.empty((2, 2048), dtype=torch.int32)
    aux_i = torch.empty((2, 16), dtype=torch.int32)
    aux_l = torch.empty((2, 16), dtype=torch.float32)
    topk_mod.dsa_indexer_topk_decode.is_valid(
        aligned, kv_lens, indices, 1, aux_i, aux_l, selector=sel
    )
    topk_mod.dsa_indexer_topk_decode.is_valid(
        unaligned_width, kv_lens, indices, 1, aux_i, aux_l, selector=sel
    )
    assert calls == ["radix" if aligned.data_ptr() % 32 == 0 else "fallback", "fallback"]


def test_steady_dsa_metadata_checks_base_config_gate() -> None:
    """`MistralLarge4SteadyDSAMetadata.supports_steady_decode_step` honors base config support."""
    md = object.__new__(rh.MistralLarge4SteadyDSAMetadata)
    md._ml4_steady_dsa_snapshot = object()
    md._steady_decode_config_supported = lambda: False
    assert md.supports_steady_decode_step is False
    md._steady_decode_config_supported = lambda: True
    assert md.supports_steady_decode_step is True
    md._ml4_steady_dsa_snapshot = None
    assert md.supports_steady_decode_step is False


def test_dspark_worker_clears_ctx_kv_ptrs_on_manager_rebind(monkeypatch) -> None:
    """Rebinding the draft KV cache manager clears cached `_ctx_kv_ptrs` and `_ctx_batch_arange`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import worker as wmod

    worker = object.__new__(wmod.MistralLarge4DSparkWorker)
    mgr_old = object()
    mgr_new = object()
    worker._ctx_buf_inited = True
    worker._ctx_kv_manager = mgr_old
    worker._ctx_kv_ptrs = torch.tensor([123], dtype=torch.int64)
    worker._ctx_batch_arange = torch.arange(4)
    worker._ctx_len = None

    seen: list[object] = []

    def fake_super_init(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        seen.append(self._ctx_kv_ptrs)
        self._ctx_kv_manager = draft_kv_cache_manager

    monkeypatch.setattr(wmod.DSparkWorker, "_lazy_init_ctx_buffers", fake_super_init)
    worker._lazy_init_ctx_buffers(None, None, None, draft_kv_cache_manager=mgr_new)
    assert seen == [None]
    assert worker._ctx_kv_ptrs is None
    assert worker._ctx_batch_arange is None


def test_sm107_modelcore_post_load_weights_is_idempotent(monkeypatch) -> None:
    """Calling `post_load_weights()` twice builds kernels/workspaces/targets only once."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )

    core = object.__new__(tp_mod.MistralLarge4TpModelingV2)
    core._prefill = object()
    calls: list[int] = []
    monkeypatch.setattr(
        tp_mod.torch.cuda,
        "current_device",
        lambda: calls.append(1) or 0,
    )
    core.post_load_weights()
    assert calls == []


def test_sm107_symm_workspaces_run_fabric_preflight_before_rendezvous(monkeypatch) -> None:
    """DEP MoE and TP logits symmetric-memory workspaces run `check_lamport_topology` before
    allocating the full peer buffer or entering `symm_mem.rendezvous`, and DEP tears down a
    self-created process group if preflight fails."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        _moe_workspace as dep_ws,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.comm import (  # noqa: E501
        symm_logits_gather as tp_ws,
    )

    events: list[str] = []
    pg_up = [False]

    def fake_ensure(_rank, _world):
        pg_up[0] = True
        events.append("ensure")

    def fake_destroy():
        pg_up[0] = False
        events.append("destroy")

    def fake_empty(shape, *, dtype, device):
        del device
        events.append(f"empty:{tuple(shape)}")
        return torch.empty(shape, dtype=dtype, device="cpu")

    def fake_fail_topology(_buf, _world):
        events.append("preflight")
        raise RuntimeError("fabric unavailable")

    monkeypatch.setattr(dist, "is_initialized", lambda: pg_up[0])
    monkeypatch.setattr(dist, "destroy_process_group", fake_destroy)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(
        symm_mem,
        "rendezvous",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("rendezvous must not run")),
    )

    # 1. DEP build_moe_comm_workspace: fails during probe preflight, never allocates full buffer
    # or enters rendezvous, and destroys the temporary process group it created.
    monkeypatch.setattr(dep_ws, "ensure_process_group", fake_ensure)
    monkeypatch.setattr(dep_ws, "check_lamport_topology", fake_fail_topology)
    with pytest.raises(RuntimeError, match="fabric unavailable"):
        dep_ws.build_moe_comm_workspace(hidden=6144, max_rows=512, rank=0, world=8)
    assert events == ["ensure", "empty:(1,)", "preflight", "destroy"]

    # 2. TP symm_logits_gather.build_workspace: fails during probe preflight before full buffer
    # allocation or rendezvous.
    events.clear()
    pg_up[0] = True
    monkeypatch.setattr(tp_ws, "ensure_process_group", fake_ensure)
    monkeypatch.setattr(tp_ws, "check_lamport_topology", fake_fail_topology)
    with pytest.raises(RuntimeError, match="fabric unavailable"):
        tp_ws.build_workspace(rows=16, shard=12800, rank=0, world=16)
    assert events == ["ensure", "empty:(1,)", "preflight"]
