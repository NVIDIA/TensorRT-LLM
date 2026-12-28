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
        # Accepted deployments across all 6 ModelCores (including SM103 DEP16 and SM103/SM107 TP16).
        ("sm103_tep", (10, 3), ("tep", 4, {}), {}, None, None),
        ("sm103_tep", (10, 3), ("tep", 8, {}), {}, None, None),
        ("sm103_dep", (10, 3), ("dep", 4, {}), {}, None, None),
        ("sm103_dep", (10, 3), ("dep", 8, {}), {}, None, None),
        ("sm103_dep", (10, 3), ("dep", 16, {}), {}, None, None),
        ("sm103_tp", (10, 3), ("tp", 4, {}), {}, None, None),
        ("sm103_tp", (10, 3), ("tp", 8, {}), {}, None, None),
        ("sm103_tp", (10, 3), ("tp", 16, {}), {}, None, None),
        ("sm107_tep", (10, 7), ("tep", 4, {}), {}, None, None),
        ("sm107_tep", (10, 7), ("tep", 8, {}), {}, None, None),
        ("sm107_dep", (10, 7), ("dep", 4, {}), {}, None, None),
        ("sm107_dep", (10, 7), ("dep", 8, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 8, {}), {}, None, None),
        ("sm107_tp", (10, 7), ("tp", 16, {}), {}, None, None),
        # Rejected deployments: SM mismatch, unsupported world/layout, KV cache, spec.
        ("sm107_tp", (10, 3), ("tp", 4, {}), {}, None, "sm_107"),
        ("sm103_tep", (10, 3), ("tep", 16, {}), {}, None, r"world_size=16"),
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
    """`check_deployment` accepts valid deployments and rejects unsupported settings before weight loading."""
    cls = _core_cls(core_key)
    layout, world, extra = mapping_spec
    m = _mapping(layout, world, **extra)
    mc = _model_cfg(m, spec_config=spec_cfg)
    args = _llm_args(**llm_kw)
    if match is None:
        cls.check_deployment(mc, args, sm)
    else:
        with pytest.raises(NoTarget, match=match):
            cls.check_deployment(mc, args, sm)


def test_runtime_hooks_builders_preserve_cache_manager() -> None:
    """Family runtime-hooks builders wire `MistralLarge4CacheManager` by default and enable
    `MistralLarge4PerfCacheManager` + steady decode hooks when `perf_hooks=True`."""
    mapping = SimpleNamespace(local_rank=1, enable_attention_dp=True)

    for hooks in (
        build_dep_runtime_hooks(mapping, use_cuda_graph=True),
        build_dep_runtime_hooks(mapping, use_cuda_graph=False),
        build_tp_runtime_hooks(SimpleNamespace(local_rank=0), use_cuda_graph=True),
        build_tep_runtime_hooks(SimpleNamespace(local_rank=0), use_cuda_graph=True),
    ):
        assert hooks.kv_cache_manager_cls is MistralLarge4CacheManager
        assert hooks.attention_backend_cls is None
        assert hooks.executor_thread_pin_cores == 1
        assert hooks.spec_offsets_op is fused_spec_offsets_op
        assert hooks.kv_lens_update_once is True
        assert hooks.loop_on_execution_stream is True
        assert hooks.iteration_timing_one_event is True
        assert hooks.perf_metrics_timing_side_stream is True
        assert hooks.pack_step_inputs is False
        assert hooks.pack_parallel_scatter is False
        assert hooks.pack_in_graph is False
        assert hooks.pack_early_copy is False
        assert hooks.skip_unchanged_h2d is False
        assert hooks.h2d_changed_span is False
        assert hooks.steady_decode_prepare is False
        assert hooks.pack_spec_rng_uploads is False
        assert hooks.executor_events._disable_gc is False
        assert not hasattr(hooks.executor_events, "pin")

    dep_graph = build_dep_runtime_hooks(mapping, use_cuda_graph=True, perf_hooks=True)
    assert dep_graph.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    assert issubclass(dep_graph.kv_cache_manager_cls, MistralLarge4CacheManager)
    assert dep_graph.attention_backend_cls is MistralLarge4SteadyDSABackend
    assert dep_graph.executor_thread_pin_cores == 1
    assert dep_graph.steady_decode_prepare is True
    assert dep_graph.pack_spec_rng_uploads is True
    assert dep_graph.spec_offsets_op is fused_spec_offsets_op
    assert dep_graph.executor_events._disable_gc is False
    assert not hasattr(dep_graph.executor_events, "pin")

    dep_eager = build_dep_runtime_hooks(mapping, use_cuda_graph=False, perf_hooks=True)
    assert dep_eager.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    assert issubclass(dep_eager.kv_cache_manager_cls, MistralLarge4CacheManager)
    assert dep_eager.attention_backend_cls is None
    assert dep_eager.executor_thread_pin_cores == 1
    assert dep_eager.steady_decode_prepare is False
    assert dep_eager.pack_spec_rng_uploads is False
    assert dep_eager.pack_step_inputs is False
    assert dep_eager.skip_unchanged_h2d is False
    assert dep_eager.executor_events._disable_gc is False

    for builder in (build_tp_runtime_hooks, build_tep_runtime_hooks):
        hooks = builder(SimpleNamespace(local_rank=0), use_cuda_graph=True, perf_hooks=True)
        assert hooks.kv_cache_manager_cls is MistralLarge4PerfCacheManager
        assert issubclass(hooks.kv_cache_manager_cls, MistralLarge4CacheManager)
        assert hooks.attention_backend_cls is MistralLarge4SteadyDSABackend
        assert hooks.executor_thread_pin_cores == 1
        assert hooks.steady_decode_prepare is True
        assert hooks.spec_offsets_op is fused_spec_offsets_op


def test_ml4_executor_events_gil_lifecycle() -> None:
    """`Ml4ExecutorEvents` sets the GIL switch interval on loop entry and restores it on shutdown
    without modifying process or thread CPU affinity."""
    import sys

    prev = sys.getswitchinterval()
    events = rh.Ml4ExecutorEvents(gil_switch_us=250.0)
    try:
        events.after_warmup()
        assert sys.getswitchinterval() == prev
        events.before_overlap_loop()
        assert sys.getswitchinterval() == pytest.approx(250.0 / 1_000_000)
        events.on_iteration(512)
        events.at_shutdown()
        assert sys.getswitchinterval() == pytest.approx(prev)
        # Idempotent second shutdown does not alter the interval.
        events.at_shutdown()
        assert sys.getswitchinterval() == pytest.approx(prev)
    finally:
        sys.setswitchinterval(prev)


def test_runtime_hooks_numa_fallback_helpers() -> None:
    """NUMA pinned staging helpers return valid fallback shapes/values on CPU."""
    assert rh.gpu_numa_node() is None or isinstance(rh.gpu_numa_node(), int)
    assert rh.numa_node_cpus(0) is None or isinstance(rh.numa_node_cpus(0), set)
    buf = rh.numa_pinned_empty(16, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False)
    assert buf.shape == (16,)
    assert buf.dtype == torch.int32
    assert buf.device.type == "cpu"
    assert not buf.is_pinned()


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


def test_lamport_moe_dispatch_and_combine_is_valid_guards() -> None:
    """`lamport_moe_dispatch` / `lamport_moe_combine` enforce positive counts, width alignment,
    and workspace hidden bounds, and accept a zero-row local rank when peers carry rows."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.lamport_moe_combine import (  # noqa: E501
        lamport_moe_combine,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.lamport_moe_dispatch import (  # noqa: E501
        lamport_moe_dispatch,
    )

    ws = SimpleNamespace(rank=0, world=4, hidden=6144, max_rows=512, programs=148)
    # Local rank has 0 rows while peer 1 has 4 rows -> valid.
    codes0 = torch.empty((0, 3072), dtype=torch.uint8)
    scales0 = torch.empty((0,), dtype=torch.uint8)
    ids0 = torch.empty((0, 4), dtype=torch.int32)
    weights0 = torch.empty((0, 4), dtype=torch.bfloat16)
    lamport_moe_dispatch.is_valid(codes0, scales0, ids0, weights0, (0, 4, 0, 0), ws)

    # All-zero counts rejected on both dispatch and combine.
    with pytest.raises(AssertionError, match="at least one rank"):
        lamport_moe_dispatch.is_valid(codes0, scales0, ids0, weights0, (0, 0, 0, 0), ws)
    with pytest.raises(AssertionError, match="at least one rank"):
        lamport_moe_combine.is_valid(
            torch.empty((0, 6144), dtype=torch.bfloat16),
            torch.empty((0, 6144), dtype=torch.bfloat16),
            None,
            None,
            1e-5,
            (0, 0, 0, 0),
            ws,
        )

    # Codes width not divisible by 16 bytes rejected.
    with pytest.raises(AssertionError, match="multiple of 16"):
        lamport_moe_dispatch.is_valid(
            torch.empty((1, 24), dtype=torch.uint8),
            torch.empty((3,), dtype=torch.uint8),
            torch.empty((1, 4), dtype=torch.int32),
            torch.empty((1, 4), dtype=torch.bfloat16),
            (1, 0, 0, 0),
            ws,
        )

    # Packed row wider than workspace.hidden rejected.
    small_ws = SimpleNamespace(rank=0, world=4, hidden=128, max_rows=512, programs=148)
    with pytest.raises(AssertionError, match="exceeds workspace hidden"):
        lamport_moe_dispatch.is_valid(
            torch.empty((1, 3072), dtype=torch.uint8),
            torch.empty((384,), dtype=torch.uint8),
            torch.empty((1, 4), dtype=torch.int32),
            torch.empty((1, 4), dtype=torch.bfloat16),
            (1, 0, 0, 0),
            small_ws,
        )


def test_dspark_worker_gates_and_drains_aux_projection(monkeypatch) -> None:
    """`sample_and_accept_draft_tokens` gates `_launch_gen_ctx_projection` on
    `_fused_gen_prepare_applies`, and `_launch_gen_ctx_projection` joins `aux` if an
    exception fires mid-projection."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import worker as wmod

    worker = object.__new__(wmod.MistralLarge4DSparkWorker)
    torch.nn.Module.__init__(worker)
    real_draft = torch.nn.Linear(4, 4)
    worker._step_draft_holder = [real_draft]
    worker._step_total_target_tokens = 4
    worker._pending_ctx_projection = None
    worker.guided_decoder = None

    launched: list[object] = []
    monkeypatch.setattr(worker, "_fused_gen_prepare_applies", lambda _sm: False)
    monkeypatch.setattr(
        worker,
        "_launch_gen_ctx_projection",
        lambda dm, *args, **kwargs: launched.append(dm) or {"ev": None},
    )
    monkeypatch.setattr(
        wmod.DSparkWorker,
        "sample_and_accept_draft_tokens",
        lambda self, logits, am, sm: "base_result",
    )
    am = SimpleNamespace(num_contexts=0, num_seqs=2)
    sm = SimpleNamespace(runtime_draft_len=3)
    assert worker.sample_and_accept_draft_tokens(None, am, sm) == "base_result"
    assert launched == []

    # When `_fused_gen_prepare_applies` is True and `draft_model` is a real `nn.Module`,
    # `_step_draft_holder` delivers it cleanly (no nn.Module class-default shadowing).
    monkeypatch.setattr(worker, "_fused_gen_prepare_applies", lambda _sm: True)
    assert worker.sample_and_accept_draft_tokens(None, am, sm) == "base_result"
    assert launched == [real_draft]

    # Now verify aux stream is joined on exception mid-projection (use a fresh worker so the
    # earlier monkeypatch on `_launch_gen_ctx_projection` does not shadow the real method).
    worker = object.__new__(wmod.MistralLarge4DSparkWorker)
    events: list[str] = []

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream) -> None:
            events.append(f"record:{self.name}:{stream.name}")

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.device = torch.device("cpu")

        def wait_event(self, ev) -> None:
            events.append(f"wait:{self.name}:{ev.name}")

    class _StreamCtx:
        def __init__(self, stream) -> None:
            self.stream = stream

        def __enter__(self):
            return self.stream

        def __exit__(self, *args):
            return False

    main_s = _FakeStream("main")
    aux_s = _FakeStream("aux")
    worker._ctx_buf_inited = True
    worker._ctx_paged = True
    worker._ctx_kv_buf = [torch.empty(1, dtype=torch.bfloat16)]
    worker._ctx_projection_stream = aux_s
    worker._ctx_proj_fork_event = _FakeEvent("fork")
    worker._ctx_proj_join_event = _FakeEvent("join")
    worker._batch_to_slot_buffer = SimpleNamespace(tensor=torch.zeros(4, dtype=torch.int32))
    worker._ctx_len = torch.zeros(4, dtype=torch.int32)
    monkeypatch.setattr(wmod.MistralLarge4DSparkWorker, "_draft_tokens_per_req", 4, raising=False)
    monkeypatch.setattr(wmod.torch.cuda, "current_stream", lambda: main_s)
    monkeypatch.setattr(wmod.torch.cuda, "stream", lambda s: _StreamCtx(s))
    monkeypatch.setattr(
        wmod,
        "compute_gen_ctx_positions",
        lambda slots, ctx_len, width: torch.zeros(slots.shape[0] * width, dtype=torch.int64),
    )

    class _FakeCudaTensor:
        is_cuda = True

        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def __getitem__(self, item):
            return self._t[item]

    class _FailingDraftModel:
        def project_target_hidden(self, hs):
            return hs

        def precompute_context_kv(self, proj, pos):
            raise RuntimeError("simulated OOM")

    hs = _FakeCudaTensor(torch.zeros((8, 64), dtype=torch.bfloat16))
    spec_md = SimpleNamespace(get_hidden_states=lambda _n: hs)
    attn_md = SimpleNamespace(num_ctx_tokens=0)
    with pytest.raises(RuntimeError, match="simulated OOM"):
        worker._launch_gen_ctx_projection(_FailingDraftModel(), spec_md, attn_md, 8, 2, 3)
    assert events == [
        "record:fork:main",
        "wait:aux:fork",
        "record:join:aux",
        "wait:main:join",
    ]


def test_sm107_weight_manifests_tp_and_dep() -> None:
    """Custom SM107 TP (TP4/TP8/TP16) and DEP weight manifests expose `draft_w13`,
    K-sharded `draft_target_projection`, and vocab-sharded `draft_markov_output`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.weights import (  # noqa: E501
        MODEL_WEIGHTS as DEP_WEIGHTS,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.weights import (  # noqa: E501
        MistralLarge4Sm107TpWeights,
    )

    tp_weights = MistralLarge4Sm107TpWeights()
    tp_names = {entry.name for entry in tp_weights.DRAFT_WEIGHTS}
    assert {"draft_w13", "draft_target_projection", "draft_markov_output"} <= tp_names
    assert "draft_w1" not in tp_names and "draft_w3" not in tp_names

    dep_names = {entry.name for entry in DEP_WEIGHTS.DRAFT_WEIGHTS}
    assert "draft_w13" in dep_names
    assert "draft_w1" not in dep_names and "draft_w3" not in dep_names

    for world in (4, 8, 16):
        pretrained = SimpleNamespace(
            num_hidden_layers=72,
            hidden_size=6144,
            num_attention_heads=64,
            n_routed_experts=128,
            n_shared_experts=1,
            moe_intermediate_size=6144,
            intermediate_size=24576,
            vocab_size=204800,
            kv_lora_rank=512,
            q_lora_rank=1536,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            index_n_heads=64,
            index_head_dim=128,
            index_topk=2048,
            first_k_dense_replace=1,
            nope_layer_flags=[False] * 72,
            kv_source_layers=list(range(72)),
            index_sharing=["full"] * 72,
            vision_config=None,
        )
        spec_cfg = SimpleNamespace(
            _draft_model_config={
                "n_layers": 3,
                "depth": 3,
                "dspark": {"markov_rank": 512},
            },
            target_layer_ids=[23, 47, 71],
        )
        core = SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=pretrained,
                mapping=_mapping("tp", world),
                spec_config=spec_cfg,
                torch_dtype=torch.bfloat16,
            ),
        )
        d = tp_weights.dims(core)
        assert d.draft_split_target_proj is True
        assert d.draft_target_proj_k == (6144 * 3) // world
        assert d.draft_shard_markov_out is True
        assert d.draft_markov_out_vocab == 204800 // world


def test_op_wrapper_contract_guards_and_signatures(monkeypatch) -> None:
    """Verify OpWrapper bounds/signature contracts for decode top-k, V-up decode, and V-up linear."""
    import inspect

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
        mla_v_up_fp8_block_scale_linear,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
        cute_dsl_ds_mla_sparse_decode as mla_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
        dsa_indexer_topk_decode as topk_mod,
    )

    # 1. DsaIndexerTopkDecode single-radix envelope: top_k == TOP_K, rows > 0, 4096 <= cols <= 65536.
    built: list[int] = []
    monkeypatch.setattr(
        topk_mod,
        "build_radix_topk_decode",
        lambda dev, next_n=1: built.append(dev) or object(),
    )
    sel_wrong_k = topk_mod.build_decode_topk_selector(0, max_ctx_len=32768, top_k=1024)
    assert sel_wrong_k.single_compiled is None and built == []
    sel_ok = topk_mod.build_decode_topk_selector(0, max_ctx_len=32768, top_k=topk_mod.TOP_K)
    assert sel_ok.single_compiled is not None and built == [0]

    assert (
        topk_mod._uses_single_radix(torch.empty((0, 8192), dtype=torch.float32), 1, sel_ok) is False
    )
    assert (
        topk_mod._uses_single_radix(torch.empty((2, 2048), dtype=torch.float32), 1, sel_ok) is False
    )
    assert (
        topk_mod._uses_single_radix(torch.empty((2, 65544), dtype=torch.float32), 1, sel_ok)
        is False
    )
    sel_bad_k = topk_mod.CompiledDecodeTopkSelector(top_k=1024, single_compiled=object())
    assert (
        topk_mod._uses_single_radix(torch.empty((2, 8192), dtype=torch.float32), 1, sel_bad_k)
        is False
    )

    # 2. CuteDslDsMlaSparseDecodeVUp.reference accepts lat_out and v_b_t kwargs like __call__.
    ref_params = inspect.signature(mla_mod.cute_dsl_ds_mla_sparse_decode_vup.reference).parameters
    assert "lat_out" in ref_params and "v_b_t" in ref_params

    # 3. MlaVUpFp8BlockScaleLinear.is_valid rejects latent width not divisible by 128.
    lat_bad = torch.empty((2, 4, 192), dtype=torch.bfloat16)
    v_b_t_bad = torch.empty((4, 192, 128), dtype=torch.bfloat16)
    weight = torch.empty((6144, 4 * 128), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty((1,), dtype=torch.uint8)
    with pytest.raises(AssertionError, match="multiple of 128"):
        mla_v_up_fp8_block_scale_linear.is_valid(lat_bad, v_b_t_bad, weight, weight_scale)


def test_dspark_worker_caps_sharded_logits_for_target_logprobs(monkeypatch) -> None:
    """When `SoftcapVocabParallelHead` keeps logits vocabulary-sharded on a logprob-eligible step,
    `_forward_impl` replaces `sharded.local` and `outputs['logits']` with a soft-capped FP32 copy
    so `publish_target_logprobs` scores the soft-capped distribution without gathering."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import vp_markov as vpm
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import worker as wmod

    head = object.__new__(vpm.SoftcapVocabParallelHead)
    head.softcap = 30.0
    head._last_local_hidden = None

    raw = torch.tensor([[60.0, -60.0, 0.0, 15.0]], dtype=torch.bfloat16)
    sharded = vpm.VocabShardedLogits(head, raw)

    worker = object.__new__(wmod.MistralLarge4DSparkWorker)
    worker._vocab_parallel = SimpleNamespace(head=head, samples=True)
    worker._pending_ctx_projection = None

    seen_during_super: list[torch.Tensor] = []

    def fake_super_forward(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        # Verification / drafting sees the raw shard, unmodified.
        seen_during_super.append(logits.local)
        return {"logits": logits.local, "logits_vocab_shard": True}

    monkeypatch.setattr(wmod.DSparkWorker, "_forward_impl", fake_super_forward)

    # 1. Step with a logprob request -> .local and outputs['logits'] become soft-capped FP32.
    sm_logprob = SimpleNamespace(
        runtime_draft_len=3,
        is_all_greedy_sample=True,
        seeds=None,
        offsets=None,
        request_logprob_divisors=torch.ones(1),
        can_hold_logprob_request=True,
        is_cuda_graph=False,
        has_logprob_request=True,
    )
    out = worker._forward_impl(
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, 4),
        sharded,
        SimpleNamespace(num_contexts=0, num_seqs=1),
        sm_logprob,
        draft_model=None,
    )
    assert seen_during_super == [raw]
    expected = torch.tanh(raw.float() / 30.0) * 30.0
    assert out["logits_vocab_shard"] is True
    assert sharded.local is out["logits"]
    assert sharded.local.dtype == torch.float32
    torch.testing.assert_close(sharded.local, expected)
    # Original raw tensor was not mutated in place.
    assert float(raw[0, 0]) == 60.0

    # 2. Step without logprobs -> raw shard is untouched (no extra cap work).
    sharded2 = vpm.VocabShardedLogits(head, raw)
    sm_no_logprob = SimpleNamespace(
        runtime_draft_len=3,
        is_all_greedy_sample=True,
        seeds=None,
        offsets=None,
        request_logprob_divisors=torch.ones(1),
        can_hold_logprob_request=True,
        is_cuda_graph=False,
        has_logprob_request=False,
    )
    out2 = worker._forward_impl(
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, 4),
        sharded2,
        SimpleNamespace(num_contexts=0, num_seqs=1),
        sm_no_logprob,
        draft_model=None,
    )
    assert sharded2.local is raw
    assert out2["logits"] is raw


def test_possible_blocker_hardening_guards() -> None:
    """CPU checks for PB#11 (sparse ctx ref NaN safety), PB#21/23 (`ml4_mx_gemv` alignment &
    ar_mode), and PB#24 (`ds_mla_dequant_gather_tiled` unit-stride guard)."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.attention.flash_mla_sparse_ctx import (  # noqa: E501
        flash_mla_sparse_ctx as dep_ctx_op,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention.flash_mla_sparse_ctx import (  # noqa: E501
        flash_mla_sparse_ctx as tp_ctx_op,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm import (  # noqa: E501
        ml4_mx_gemv as gemv_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather_tiled import (  # noqa: E501
        ds_mla_dequant_gather_tiled as gather_op,
    )

    # PB#23: serves() enforces N and K multiples of 128 even when cfg is explicit.
    assert gemv_mod.serves(130, 6144, 1, cfg=(2, 2)) is False
    assert gemv_mod.serves(6144, 130, 1, cfg=(2, 2)) is False
    assert gemv_mod.serves(6144, 6144, 1, cfg=(2, 2)) is True

    # PB#21: ar_mode != 0 is rejected before compilation.
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    ws = torch.zeros((128,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="unsupported fused allreduce mode"):
        gemv_mod._run(x, w, ws, cfg=(1, 1), ar=(0, 0, 0, 4, 8, 1, 1))

    # PB#24: non-unit-stride inputs rejected at __call__ boundary.
    pool = torch.zeros((2, 1, 32, 656), dtype=torch.uint8)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    out = torch.zeros((2, 576), dtype=torch.bfloat16)
    strided_req = torch.zeros((4,), dtype=torch.int32)[::2]
    pos = torch.zeros((2,), dtype=torch.int32)
    with pytest.raises(ValueError, match="unit last-dimension stride"):
        gather_op(pool, 0, strided_req, pos, bt, out)

    # PB#11: DEP and TP sparse-ctx reference ignore NaNs in unselected slot 0 and handle all-pad rows.
    pool_nan = torch.zeros((1, 1, 4, 656), dtype=torch.uint8)
    # Poison slot 0's fp32 scale bytes [512:528] with NaN (0xFF bytes).
    pool_nan[0, 0, 0, 512:528] = 0xFF
    # Slot 1 has finite codes=1.0 (e4m3 0x38) and scale=1.0 (fp32 0x3f800000).
    pool_nan[0, 0, 1, :512] = 0x38
    pool_nan[0, 0, 1, 512:528].view(torch.float32).fill_(1.0)
    fused_q = torch.ones((2, 2, 576), dtype=torch.bfloat16)
    bt1 = torch.zeros((1, 1), dtype=torch.int32)
    req1 = torch.zeros((2,), dtype=torch.int32)
    # Row 0 selects only slot 1 (slot 0 unselected); Row 1 is all -1 padding.
    sel = torch.tensor([[1, -1], [-1, -1]], dtype=torch.int32)
    dep_ref = dep_ctx_op.reference(
        fused_q,
        pool_nan,
        torch.empty(0),
        bt1,
        req1,
        sel,
        softmax_scale=1.0 / (576**0.5),
        group=SimpleNamespace(),
        ws_rows=torch.empty(0),
        sched={},
        pool_row=0,
        tokens_per_block=4,
        stride_factor=4,
        idx_topk=2,
        recompute_idx=False,
    )
    assert bool(torch.isfinite(dep_ref).all())
    assert bool((dep_ref[1] == 0).all())
    lat_out = torch.empty((2, 2, 512), dtype=torch.bfloat16)
    tp_ref = tp_ctx_op.reference(
        fused_q,
        pool_nan,
        torch.empty(0),
        bt1,
        req1,
        sel,
        softmax_scale=1.0 / (576**0.5),
        lat_out=lat_out,
        ctx=SimpleNamespace(),
        kv_source=0,
        shared_source=False,
        pool_row=0,
        tokens_per_block=4,
        stride_factor=4,
        idx_topk=2,
    )
    assert bool(torch.isfinite(tp_ref).all())
    assert bool((tp_ref[1] == 0).all())


def test_sm107_tp_logits_gather_checks_lm_head_output_dtype(monkeypatch) -> None:
    """`ModelingV2MistralLarge4Nvfp4Sm107Tp.post_load_weights` builds the BF16 symmetric
    logits gather when `lm_head.output_dtype` is None (auto) and skips it for float32."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling as tp_mod,
    )

    built_calls: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(
        tp_mod,
        "build_logits_gather",
        lambda rows, shard, rank, world: built_calls.append((rows, shard, rank, world))
        or SimpleNamespace(rows=rows),
    )
    monkeypatch.setattr(tp_mod.DecoderModelForCausalLM, "post_load_weights", lambda self: None)

    for output_dtype, expect_built in ((None, True), (torch.float32, False)):
        built_calls.clear()
        shell = object.__new__(tp_mod.ModelingV2MistralLarge4Nvfp4Sm107Tp)
        shell.__dict__.update(
            model=SimpleNamespace(post_load_weights=lambda: None),
            draft_model=None,
            spec_worker=SimpleNamespace(post_load_weights=lambda: None),
            model_config=SimpleNamespace(
                mapping=_mapping("tp", 4),
                pretrained_config=SimpleNamespace(vision_config=None),
            ),
            lm_head=SimpleNamespace(
                tp_mode="column",
                gather_output=True,
                padding_size=0,
                dtype=torch.bfloat16,
                output_dtype=output_dtype,
                weight=torch.empty((51200, 6144), dtype=torch.bfloat16),
            ),
        )
        shell.post_load_weights()
        if expect_built:
            assert shell._logits_gather is not None
            assert len(built_calls) == 1
        else:
            assert shell._logits_gather is None
            assert built_calls == []


def test_block_offset_patcher_span_128_and_slot_shadow_reuse() -> None:
    """`_IncrementalBlockOffsetPatcher` allows spans up to 128 and reuses surviving slot shadows."""
    import numpy as np

    patcher = rh._IncrementalBlockOffsetPatcher()
    assert patcher.BLOCK_OFFSET_MAX_SPAN == 128

    src = np.full((1, 4, 1, 256), -1, dtype=np.int32)
    src[0, 0, 0, :10] = np.arange(10, dtype=np.int32)
    src[0, 1, 0, :20] = np.arange(20, 40, dtype=np.int32)
    src[0, 2, 0, :5] = np.arange(50, 55, dtype=np.int32)
    src[0, 3, 0, :12] = np.arange(70, 82, dtype=np.int32)

    snap0, tails0 = patcher._build_snapshot(src, (0, 1, 2), 1, 3, -1)
    assert tails0 == [[10, 20, 5]]

    # Replace slot 1 with slot 3 while slots 0 and 2 survive unchanged.
    snap1, tails1 = patcher._build_snapshot(
        src, (0, 3, 2), 1, 3, -1, prev_slots=(0, 1, 2), prev_snap=snap0, prev_tails=tails0
    )
    assert tails1 == [[10, 12, 5]]
    assert np.array_equal(snap1[0, 0], src[0, 0, 0])
    assert np.array_equal(snap1[0, 1], src[0, 3, 0])
    assert np.array_equal(snap1[0, 2], src[0, 2, 0])


def test_steady_dsa_metadata_partial_churn_and_prompt_lens(monkeypatch) -> None:
    """`MistralLarge4SteadyDSAMetadata` patches partial request-set churn without full `prepare()`."""
    import numpy as np

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

    md = object.__new__(rh.MistralLarge4SteadyDSAMetadata)
    n_cols = 32
    host_kv = torch.full((1, 6, 1, n_cols), -1, dtype=torch.int32)
    host_kv[0, 0, 0, :3] = torch.tensor([10, 11, 12], dtype=torch.int32)
    host_kv[0, 1, 0, :2] = torch.tensor([20, 21], dtype=torch.int32)
    host_kv[0, 2, 0, :4] = torch.tensor([30, 31, 32, 33], dtype=torch.int32)
    host_kv[0, 3, 0, :3] = torch.tensor([40, 41, 42], dtype=torch.int32)
    host_kv[0, 4, 0, :5] = torch.tensor([50, 51, 52, 53, 54], dtype=torch.int32)

    slot_map = {100: 0, 101: 1, 102: 2, 103: 3, 104: 4}

    class _FakeMapper:
        def get_copy_index(self, req_ids, _num_ctx, _beam):
            return torch.tensor([slot_map[r] for r in req_ids], dtype=torch.int32)

    kv_copy_reqs: list[list[int]] = []

    class _FakeCacheMgr:
        host_kv_cache_block_offsets = host_kv
        index_mapper = _FakeMapper()
        tokens_per_block = 64
        max_seq_len = 2048
        num_blocks = 128
        indexer_k_cache_page_scale = 2

        def copy_batch_block_offsets(self, _dst, req_ids, *_args, **_kw):
            kv_copy_reqs.append(list(req_ids))

    raw_init = np.stack(
        [host_kv.numpy()[0, slot_map[r], 0, :] for r in (100, 101, 102, 103)], axis=0
    ).copy()
    md.__dict__.update(
        _ml4_steady_dsa_snapshot=rh._SteadyDsaSnapshot(
            request_ids=(100, 101, 102, 103),
            raw_blocks=raw_init,
            num_blocks=[3, 2, 4, 3],
            max_blocks=4,
            tokens_per_step=4,
        ),
        _ml4_bt_stage_ring=[],
        _ml4_bt_stage_events=[],
        _ml4_bt_stage_idx=0,
        _ml4_bt_stage_cap=0,
        kv_cache_manager=_FakeCacheMgr(),
        draft_kv_cache_manager=None,
        _num_contexts=0,
        _num_generations=4,
        _seq_lens=torch.ones(4, dtype=torch.int32),
        sparse_offload_state=None,
        request_ids=[100, 104, 102, 103],
        kv_cache_params=SimpleNamespace(num_extra_kv_tokens=0),
        enable_indexer_skip=False,
        num_sparse_topk=2048,
        enable_context_mla_with_cached_kv=False,
        kv_lens=torch.zeros(4, dtype=torch.int32),
        kv_lens_cuda=torch.zeros(4, dtype=torch.int32),
        prompt_lens_cpu=torch.zeros(4, dtype=torch.int32),
        prompt_lens_cuda=torch.zeros(4, dtype=torch.int32),
        host_total_kv_lens=torch.zeros(2, dtype=torch.int64),
        host_request_types=torch.zeros(4, dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 4, 2, n_cols), dtype=torch.int32),
        host_indexer_k_cache_block_offsets=torch.zeros((4, n_cols), dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros((4, n_cols), dtype=torch.int32),
        block_table=torch.full((4, n_cols), -1, dtype=torch.int32),
        _steady_block_table_keys=(None, None),
    )
    # Pre-populate surviving rows to verify they stay intact while row 0 grows 1 block and row 1 churns.
    for s, rid in enumerate((100, 101, 102, 103)):
        row_vals = host_kv[0, slot_map[rid], 0].clamp(0, 127)
        md.host_indexer_k_cache_block_offsets[s] = row_vals * 2
        md.indexer_k_cache_block_offsets[s] = row_vals * 2
        nb = [3, 2, 4, 3][s]
        md.block_table[s, :nb] = row_vals[:nb]

    # Surviving row 0 grows by 1 block; row 1 replaced by req 104 (5 blocks).
    host_kv[0, 0, 0, 3] = 13

    monkeypatch.setattr(AttentionMetadata, "prepare", lambda _self: None)
    monkeypatch.setattr(md, "_invalidate_mla_scheduler_buffers", lambda: None)
    monkeypatch.setattr(md, "_invalidate_pool_view_cache", lambda: None)
    monkeypatch.setattr(md, "_bind_runtime_views", lambda **_kw: None)
    monkeypatch.setattr(rh, "get_model_extra_attrs", lambda: object())
    monkeypatch.setattr(rh.h2d_cache, "forget", lambda _t: None)
    monkeypatch.setattr(rh.step_inputs, "is_open", lambda: False)
    monkeypatch.setattr(rh.step_inputs, "copy_", lambda dst, src: dst.copy_(src))
    monkeypatch.setattr(rh, "maybe_pin_memory", lambda t: t)
    monkeypatch.setattr(
        md,
        "prepare",
        lambda: (_ for _ in ()).throw(AssertionError("should not fall back to full prepare()")),
    )

    md.prepare_steady_decode_step([256, 320, 256, 192], prompt_lens=[200, 300, 210, 150])
    assert md._ml4_steady_dsa_snapshot.request_ids == (100, 104, 102, 103)
    assert md._ml4_steady_dsa_snapshot.max_blocks == 5
    assert md.prompt_lens_cpu.tolist() == [200, 300, 210, 150]
    assert kv_copy_reqs == [[100, 104, 102, 103]]
    # Row 0 got its 4th block patched; column 4 padded to -1 because max_blocks grew 4 -> 5.
    assert md.indexer_k_cache_block_offsets[0, :4].tolist() == [20, 22, 24, 26]
    assert md.block_table[0, :5].tolist() == [10, 11, 12, 13, -1]
    # Row 1 got full req 104 blocks [50..54] (scaled x2 for indexer).
    assert md.indexer_k_cache_block_offsets[1, :5].tolist() == [100, 102, 104, 106, 108]
    assert md.block_table[1, :5].tolist() == [50, 51, 52, 53, 54]
    # Surviving rows 2 & 3 kept their blocks and got column 4 padded to -1.
    assert md.block_table[2, :5].tolist() == [30, 31, 32, 33, -1]
    assert md.block_table[3, :5].tolist() == [40, 41, 42, -1, -1]

    # Replacing all 4 requests must reject partial churn and return False.
    md.request_ids = [200, 201, 202, 203]
    assert md._try_prepare_steady_dsa([128, 128, 128, 128]) is False

    # Missing `sparse_offload_state` attribute (e.g. partial __dict__ fixture) must not AttributeError.
    del md.__dict__["sparse_offload_state"]
    md.request_ids = [100, 104, 102, 103]
    assert md._try_prepare_steady_dsa([256, 320, 256, 192]) is True


def test_steady_dsa_metadata_b1_single_slot_churn_and_shrink(monkeypatch) -> None:
    """`MistralLarge4SteadyDSAMetadata` fast-paths b=1 request swaps, shrinks max_blocks, and honors safety guards."""
    import numpy as np

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

    md = object.__new__(rh.MistralLarge4SteadyDSAMetadata)
    n_cols = 32
    host_kv = torch.full((1, 4, 1, n_cols), -1, dtype=torch.int32)
    host_kv[0, 0, 0, :5] = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32)
    host_kv[0, 1, 0, :2] = torch.tensor([40, 41], dtype=torch.int32)
    slot_map = {100: 0, 104: 1}

    class _FakeMapper:
        def get_copy_index(self, req_ids, _num_ctx, _beam):
            return torch.tensor([slot_map[r] for r in req_ids], dtype=torch.int32)

    class _FakeCacheMgr:
        host_kv_cache_block_offsets = host_kv
        index_mapper = _FakeMapper()
        tokens_per_block = 64
        max_seq_len = 2048
        num_blocks = 128
        indexer_k_cache_page_scale = 2

        def copy_batch_block_offsets(self, *_args, **_kw):
            return None

    raw_init = np.stack([host_kv.numpy()[0, slot_map[100], 0, :]], axis=0).copy()
    md.__dict__.update(
        _ml4_steady_dsa_snapshot=rh._SteadyDsaSnapshot(
            request_ids=(100,),
            raw_blocks=raw_init,
            num_blocks=[5],
            max_blocks=5,
            tokens_per_step=4,
        ),
        _ml4_bt_stage_ring=[],
        _ml4_bt_stage_events=[],
        _ml4_bt_stage_idx=0,
        _ml4_bt_stage_cap=0,
        kv_cache_manager=_FakeCacheMgr(),
        draft_kv_cache_manager=None,
        _num_contexts=0,
        _num_generations=1,
        _seq_lens=torch.ones(1, dtype=torch.int32),
        sparse_offload_state=None,
        request_ids=[104],
        kv_cache_params=SimpleNamespace(num_extra_kv_tokens=0),
        enable_indexer_skip=False,
        num_sparse_topk=2048,
        enable_context_mla_with_cached_kv=False,
        kv_lens=torch.zeros(1, dtype=torch.int32),
        kv_lens_cuda=torch.zeros(1, dtype=torch.int32),
        prompt_lens_cpu=torch.zeros(1, dtype=torch.int32),
        prompt_lens_cuda=torch.zeros(1, dtype=torch.int32),
        host_total_kv_lens=torch.zeros(2, dtype=torch.int64),
        host_request_types=torch.zeros(1, dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 1, 2, n_cols), dtype=torch.int32),
        host_indexer_k_cache_block_offsets=torch.zeros((1, n_cols), dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros((1, n_cols), dtype=torch.int32),
        block_table=torch.full((1, n_cols), -1, dtype=torch.int32),
        _steady_block_table_keys=(None, None),
    )
    md.block_table[0, :5] = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32)

    monkeypatch.setattr(AttentionMetadata, "prepare", lambda _self: None)
    monkeypatch.setattr(md, "_invalidate_mla_scheduler_buffers", lambda: None)
    monkeypatch.setattr(md, "_invalidate_pool_view_cache", lambda: None)
    monkeypatch.setattr(md, "_bind_runtime_views", lambda **_kw: None)
    monkeypatch.setattr(rh, "get_model_extra_attrs", lambda: object())
    monkeypatch.setattr(rh.h2d_cache, "forget", lambda _t: None)
    monkeypatch.setattr(rh.step_inputs, "is_open", lambda: False)
    monkeypatch.setattr(rh.step_inputs, "copy_", lambda dst, src: dst.copy_(src))
    monkeypatch.setattr(rh, "maybe_pin_memory", lambda t: t)
    monkeypatch.setattr(
        md,
        "prepare",
        lambda: (_ for _ in ()).throw(AssertionError("should not fall back to full prepare()")),
    )

    # b=1 shrink swap: 100 (5 blocks) -> 104 (2 blocks) writes -1 across [2:5] and shrinks max_blocks 5 -> 2.
    md.prepare_steady_decode_step([128], prompt_lens=[120])
    assert md._ml4_steady_dsa_snapshot.request_ids == (104,)
    assert md._ml4_steady_dsa_snapshot.max_blocks == 2
    assert md.prompt_lens_cpu.tolist() == [120]
    assert md.indexer_k_cache_block_offsets[0, :2].tolist() == [80, 82]
    assert md.block_table[0, :5].tolist() == [40, 41, -1, -1, -1]

    # b=1 growth swap: 104 (2 blocks) -> 100 (5 blocks) restores all 5 blocks and grows max_blocks 2 -> 5.
    md.request_ids = [100]
    md.prepare_steady_decode_step([320], prompt_lens=[300])
    assert md._ml4_steady_dsa_snapshot.request_ids == (100,)
    assert md._ml4_steady_dsa_snapshot.max_blocks == 5
    assert md.block_table[0, :5].tolist() == [10, 11, 12, 13, 14]
    assert md.indexer_k_cache_block_offsets[0, :5].tolist() == [20, 22, 24, 26, 28]

    # Safety guards: expanded buffers / DSL expansion / draft indexer table must reject steady fast path.
    md.expand_for_dsl = True
    assert md._try_prepare_steady_dsa([320]) is False
    md.expand_for_dsl = False
    md.use_expanded_buffers_for_mtp = True
    assert md._try_prepare_steady_dsa([320]) is False
    md.use_expanded_buffers_for_mtp = False
    md.draft_indexer_k_cache_block_offsets = torch.zeros((1, n_cols), dtype=torch.int32)
    assert md._try_prepare_steady_dsa([320]) is False
    md.draft_indexer_k_cache_block_offsets = None

    # `_ml4_ix_row_event` is synchronized before mutating `host_indexer_k_cache_block_offsets`
    # in both `ix_patches` and `super().prepare()` fallback paths.
    order: list[str] = []

    class _FakeIxEvent:
        def __init__(self, done: bool = False) -> None:
            self.done = done
            self.syncs = 0
            self.records = 0

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.syncs += 1
            order.append("sync")
            self.done = True

        def record(self, _stream=None) -> None:
            self.records += 1
            order.append("record")
            self.done = False

    class _HostRowSpy:
        def __init__(self, buf: torch.Tensor, ev_ref: list[_FakeIxEvent]) -> None:
            self._buf, self._ev = buf, ev_ref

        def __getitem__(self, key):
            view, ev = self._buf[key], self._ev[0]

            def _copy(src: torch.Tensor) -> torch.Tensor:
                assert ev.done is True
                order.append("write_host")
                return view.copy_(src)

            return SimpleNamespace(_view=view, copy_=_copy)

    class _FakeCudaIx:
        is_cuda = True
        device = torch.device("cpu")

        def __getitem__(self, key):
            return dev_ix[key]

    ev1 = _FakeIxEvent(done=False)
    ev_ref = [ev1]
    dev_ix = torch.zeros((1, n_cols), dtype=torch.int32)
    md._ml4_ix_row_event = ev1
    md.host_indexer_k_cache_block_offsets = _HostRowSpy(
        torch.zeros((1, n_cols), dtype=torch.int32), ev_ref
    )
    md.indexer_k_cache_block_offsets = _FakeCudaIx()
    monkeypatch.setattr(
        rh.step_inputs, "copy_", lambda dst, src: dst.copy_(getattr(src, "_view", src))
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: None)
    host_kv[0, 0, 0, 5] = 15
    assert md._try_prepare_steady_dsa([384]) is True
    assert (
        order == ["sync", "write_host", "record"]
        and ev1.syncs == 1
        and ev1.records == 1
        and dev_ix[0, 5].item() == 30
    )

    order.clear()
    host_kv[0, 0, 0, 6] = 16
    assert md._try_prepare_steady_dsa([448]) is True
    assert order == ["sync", "write_host", "record"] and ev1.syncs == 2 and ev1.records == 2

    ev2 = _FakeIxEvent(done=False)
    ev_ref[0] = md._ml4_ix_row_event = ev2
    order.clear()
    monkeypatch.delattr(md, "prepare")

    def _fake_super_prepare(_self) -> None:
        assert ev2.done is True
        order.append("super_prepare")

    monkeypatch.setattr(rh.DSAtrtllmAttentionMetadata, "prepare", _fake_super_prepare)
    monkeypatch.setattr(md, "_can_snapshot_steady_dsa", lambda: False)
    md.expand_for_dsl = True
    md.prepare_steady_decode_step([448])
    assert order == ["sync", "super_prepare"] and ev2.syncs == 1

    ev3 = _FakeIxEvent(done=False)
    md._ml4_ix_row_event = ev3
    md.indexer_k_cache_block_offsets = dev_ix
    md._wait_ix_row_event()
    assert ev3.syncs == 0 and ev3.done is False


def test_ml4_executor_events_gc_lifecycle_and_retention_priority_clamp() -> None:
    """`Ml4ExecutorEvents` freezes/disables GC on SM103 TP/TEP (not DEP), restores cleanly, and elevates keep_prio."""
    import gc

    tp_hooks = rh.build_tp_runtime_hooks(SimpleNamespace(local_rank=0), perf_hooks=True)
    dep_hooks = rh.build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True), perf_hooks=True
    )
    assert tp_hooks.executor_events._disable_gc is True
    assert dep_hooks.executor_events._disable_gc is False

    was_enabled = gc.isenabled()
    gc.enable()
    events = rh.Ml4ExecutorEvents(freeze_gc=True, disable_gc=True)
    try:
        events.after_warmup()
        assert gc.isenabled() is False
        # Idempotent second call keeps previous enabled state intact for restore.
        events.after_warmup()
        assert gc.isenabled() is False
        events.at_shutdown()
        assert gc.isenabled() is True
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()

    # Keep priority tracks cold_tier_offload_min_priority up to 100.
    mgr = object.__new__(rh.MistralLarge4PerfCacheManager)
    mgr.enable_block_reuse = True
    mgr.is_draft = False
    mgr.is_estimating_kv_cache = False
    mgr._ml4_seen_conv_ids = {}
    req = SimpleNamespace(
        is_dummy=False,
        prompt_len=32768,
        py_conversation_params=SimpleNamespace(conversation_id="conv-nb4"),
        py_retention_config=None,
        kv_cache_retention_config=None,
    )
    mgr._ml4_cold_tier_offload_min_priority = 90
    cfg90 = mgr._retention_config_for_request(req)
    assert cfg90 is not None
    assert cfg90.decode_retention_priority == 90
    assert cfg90.token_range_retention_configs[0].priority == 90

    mgr._ml4_cold_tier_offload_min_priority = 120
    cfg100 = mgr._retention_config_for_request(req)
    assert cfg100 is not None
    assert cfg100.decode_retention_priority == 100
    assert cfg100.token_range_retention_configs[0].priority == 100
