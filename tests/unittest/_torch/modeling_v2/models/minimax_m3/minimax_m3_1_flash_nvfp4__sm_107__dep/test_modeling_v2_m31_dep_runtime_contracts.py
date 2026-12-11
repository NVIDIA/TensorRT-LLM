# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The interfaces main's runtime calls on the DEP core's family objects, checked against main's own classes.

Main's runtime drives the family objects through the same calls it makes on its stock classes: the MoE scheduler,
ConfigurableMoE and the backend factory on the MegaMoE local leaf (the family fork), the engine and main's attention
layers on the family MSA backend, its step metadata and KV cache manager, and the step loop on the callable runtime
hooks. Each test binds main's call shapes to the family signatures (or compares them with the stock class's), so a
drift in main's runtime interface fails here instead of in a served startup.
"""

import inspect

import pytest
import torch


def _params(fn):
    return inspect.signature(fn).parameters


def _accepts(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)


# Names main's MoE runtime (moe_scheduler, configurable_moe, interface, create_moe, model_loader) reads on a backend.
_MOE_RUNTIME_CALLS = (
    "cache_derived_state",
    "create_weights",
    "load_weights",
    "pre_reload_weights",
    "quantize_input",
    "run_moe",
    "set_adaptive_launch_tokens",
    "transform_weights",
    "validate_configurable_moe",
    "experts_of_slots",
    "slots_of_experts",
    "maps_expert_slots",
)


def _leaf_and_stock():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_impl
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl

    return local_impl.TrtllmCutedslMegaMoeLocalNvfp4Impl, MegaMoECuteDsl


@pytest.mark.parametrize("name", _MOE_RUNTIME_CALLS)
def test_megamoe_leaf_methods_take_main_runtime_calls(name):
    leaf, stock = _leaf_and_stock()
    ours, theirs = getattr(leaf, name), getattr(stock, name)
    if not callable(theirs):
        assert type(ours) is type(theirs), name
        return
    # Every parameter main's runtime may pass to the stock leaf is one the family leaf takes.
    ours_p = _params(ours)
    var_kw = any(p.kind is p.VAR_KEYWORD for p in ours_p.values())
    for pname, p in _params(theirs).items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        assert pname in ours_p or var_kw, f"{name}: main's {pname!r} not taken"


def test_megamoe_leaf_fused_route_quant_contract():
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEFusedRouteQuant

    leaf, _ = _leaf_and_stock()
    # moe_scheduler._try_fused_route_quant: (x, router_logits), and with route_counters only when counts_routes.
    _accepts(leaf.try_fused_route_quant, object(), None, None)
    assert leaf.counts_routes is False
    assert "MoEFusedRouteQuant" in str(
        inspect.signature(leaf.try_fused_route_quant).return_annotation
    )
    assert MoEFusedRouteQuant.__dataclass_fields__.keys() >= {
        "token_selected_experts",
        "token_final_scales",
        "x",
        "x_sf",
    }
    # A call that hands counters is declined without touching the leaf's state.
    assert (
        leaf.try_fused_route_quant(object.__new__(leaf), None, None, route_counters=object())
        is None
    )
    # The Fp4QuantizedTensor path: the base's decline.
    assert leaf.try_fused_route(object.__new__(leaf), None, None) is None


def test_megamoe_leaf_scheduler_flags_match_main_expectations():
    from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind

    leaf, stock = _leaf_and_stock()
    assert leaf.scheduler_kind == stock.scheduler_kind == MoESchedulerKind.FUSED_COMM
    assert leaf.fused_route_quant_enabled is True
    # The base's default: the scheduler routes whole logits for this leaf.
    assert leaf.takes_router_logit_partials(object.__new__(leaf)) is False


def _overrides(family_cls, main_cls):
    out = []
    for name, ours in vars(family_cls).items():
        theirs = getattr(main_cls, name, None)
        if callable(ours) and callable(theirs) and not name.startswith("__"):
            out.append((name, ours, theirs))
    return out


def _main_params_taken(name, ours, theirs):
    ours_p = _params(ours)
    var_pos = any(p.kind is p.VAR_POSITIONAL for p in ours_p.values())
    var_kw = any(p.kind is p.VAR_KEYWORD for p in ours_p.values())
    for pname, p in _params(theirs).items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.kind is p.KEYWORD_ONLY:
            assert pname in ours_p or var_kw, f"{name}: main's keyword {pname!r} not taken"
        else:
            assert pname in ours_p or var_pos or var_kw, f"{name}: main's {pname!r} not taken"


def test_family_msa_classes_take_main_calls():
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3KVCacheManagerV2,
    )
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
        MiniMaxM3MsaSparseAttention,
        MiniMaxM3MsaSparseAttentionMetadata,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.cache_manager import (
        MiniMaxM31KVCacheManagerV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
        MiniMaxM31MsaSparseAttention,
        MiniMaxM31MsaSparseAttentionMetadata,
    )

    pairs = (
        (MiniMaxM31MsaSparseAttention, MiniMaxM3MsaSparseAttention),
        (MiniMaxM31MsaSparseAttentionMetadata, MiniMaxM3MsaSparseAttentionMetadata),
        (MiniMaxM31KVCacheManagerV2, MiniMaxM3KVCacheManagerV2),
    )
    checked = 0
    for family_cls, main_cls in pairs:
        assert issubclass(family_cls, main_cls)
        for cls in family_cls.__mro__:
            if cls is main_cls or not cls.__module__.startswith(
                "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
            ):
                break
            for name, ours, theirs in _overrides(cls, main_cls):
                _main_params_taken(name, ours, theirs)
                checked += 1
    assert checked > 0
    # The engine builds the step metadata from the backend's Metadata, which the family layers read.
    assert MiniMaxM31MsaSparseAttention.Metadata is MiniMaxM31MsaSparseAttentionMetadata


def test_main_attention_calls_on_the_family_backend():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
        MiniMaxM31MsaSparseAttention,
    )

    # modeling_minimaxm3._msa_attention_core / _forward_attention_core call shapes.
    _accepts(
        MiniMaxM31MsaSparseAttention.run_indexer, None, None, None, None, idx_k_prewritten=True
    )
    _accepts(
        MiniMaxM31MsaSparseAttention.write_layer_caches,
        None,
        None,
        None,
        None,
        None,
        kv_scale_orig_quant=None,
    )
    _accepts(MiniMaxM31MsaSparseAttention.forward, None, None, None, None, None, forward_args=None)


def test_callable_runtime_hooks_take_the_step_loop_calls():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        modeling,
    )

    hooks = modeling.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep.runtime_hooks
    assert hooks is not None
    if hooks.pack_prologue_op is not None:
        # StepInputPack's prologue: (window, epoch, max_desc).
        _accepts(hooks.pack_prologue_op, torch.empty(0), None, 1)
    if hooks.sparse_attention is not None:
        sa = hooks.sparse_attention
        if sa.warmup_scope is not None:
            _accepts(sa.warmup_scope, None)
        if sa.indexer_prewarm is not None:
            _accepts(sa.indexer_prewarm, None, None)


def test_family_calls_only_registered_trtllm_ops():
    # A family op called in the engine namespace (torch.ops.trtllm) must be registered there; ops the family library
    # registers are reached through family_ops() (mv2_minimax_m3).
    import os
    import re

    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers the trtllm ops)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import __file__ as family_init

    root = os.path.dirname(family_init)
    call = re.compile(r"torch\.ops\.trtllm\.([A-Za-z_0-9]+)\(")
    missing = set()
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith(".py"):
                with open(os.path.join(dirpath, name), encoding="utf-8") as fh:
                    for op in call.findall(fh.read()):
                        if not hasattr(torch.ops.trtllm, op):
                            missing.add(
                                f"{os.path.relpath(os.path.join(dirpath, name), root)}: {op}"
                            )
    assert not missing, sorted(missing)


@pytest.mark.parametrize(
    "target, class_name",
    [
        ("dep", "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep"),
        ("dep2ctx", "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep2ctx"),
    ],
)
def test_targets_keep_a_separate_draft_kv_pool(target, class_name, monkeypatch):
    # The DSpark drafter keeps its own BF16 KV pool (and the disaggregated draft-window transfer, which needs that
    # pool) unless TRTLLM_DISAGG_SHARED_DRAFT_KV is set; main's default would put the draft layers in the target's
    # manager, which turns off the fused drafter advance.
    import importlib

    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    module = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__{target}.modeling"
    )
    cls = getattr(module, class_name)
    assert cls.shares_draft_kv_by_default is False
    creator = KvCacheCreator.__new__(KvCacheCreator)
    creator._model_engine = type("_Engine", (), {"model": object.__new__(cls)})()
    monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
    assert creator._model_keeps_separate_draft_kv() is True
    assert creator._shared_draft_kv_setting("auto") == "0"
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "auto")
    assert creator._model_keeps_separate_draft_kv() is False
    assert creator._shared_draft_kv_setting(None) == "auto"


def test_dep2ctx_balances_its_context_steps_and_builds_the_k64_scorer():
    # DEP2CTX_ADP_BALANCE is on with no environment: the target's hooks carry the context step cost model, on the 1K
    # prefill graph grid. DEP2CTX_IDX_SCORER_K64: importing the target requests the K = 64 scorer build.
    import importlib
    import os

    from tensorrt_llm._torch.pyexecutor.scheduler.adp_ctx_balance import ContextStepCostModel

    module = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx.modeling"
    )
    cost = module.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep2ctx.runtime_hooks.adp_ctx_step_cost
    assert isinstance(cost, ContextStepCostModel)
    assert cost.token_grain == 1024 and cost.max_trim_fraction == 0.5
    assert os.environ.get("TRTLLM_M31_IDX_SCORER_MMA_K") == "64"


def test_every_target_builds_on_cpu():
    # Each target's modeling module imports (module-level switch reads, hook construction) without a GPU, so a target
    # that would raise while the server builds the model fails here instead.
    import importlib

    for target in ("dep", "dep2ctx", "tp2", "tp4", "tp8", "tp2ctx"):
        module = importlib.import_module(
            f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__{target}.modeling"
        )
        classes = [
            v
            for k, v in vars(module).items()
            if k.startswith("ModelingV2MiniMaxM31") and isinstance(v, type)
        ]
        assert len(classes) == 1, target
        assert classes[0].shares_draft_kv_by_default is False, target


@pytest.mark.parametrize("cls", ["dspark", "dflash"])
def test_dep_tail_capture_slot_is_the_layer_column_of_a_bf16_capture(cls):
    # DEP_TAIL_CAPTURE: the tail kernel stores into the layer's column slice of a DFlash / DSpark BF16 capture buffer;
    # a capture it cannot serve is False (built-in forward_MoE), no buffer this step is None.
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (
        tail,
    )
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata

    hidden = 64
    spec = object.__new__(DSparkSpecMetadata if cls == "dspark" else DFlashSpecMetadata)
    spec.layers_to_capture = [5, 9, 40]
    spec.captured_hidden_states = torch.zeros(8, 3 * hidden, dtype=torch.bfloat16)
    assert tail.capture_slot(spec, 9, hidden)[1] == hidden
    assert tail.capture_slot(spec, 40, hidden)[1] == 2 * hidden
    assert tail.capture_slot(spec, 7, hidden) is False
    spec.captured_hidden_states = torch.zeros(8, 3 * hidden, dtype=torch.float32)
    assert tail.capture_slot(spec, 9, hidden) is False
    spec.captured_hidden_states = None
    assert tail.capture_slot(spec, 9, hidden) is None
    assert tail.capture_slot(object(), 9, hidden) is False
