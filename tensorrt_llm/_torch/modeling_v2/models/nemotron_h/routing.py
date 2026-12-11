# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a NemotronHForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployments the targets below were written for. When none
fits it raises ``NoTarget`` stating those facts. In ``auto`` the engine then
uses the built-in NemotronH implementation; in ``require`` it raises that
error. The targets are opt-in (``disable_v2_by_default``): with ``modeling_v2``
unset the engine keeps the built-in model.

The order is: the checkpoint and the GPU, then the parallel layout, then the
engine choices. A NemotronH checkpoint that is not Nemotron-3 Ultra (Nano,
Super) is declined on its shape before any engine choice is read.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# The block kinds the Ultra targets implement. A NemotronH checkpoint with a
# dense-MLP block ("mlp") is a different forward, not a different depth.
_ULTRA_BLOCK_KINDS = frozenset({"mamba", "attention", "moe"})

# Nemotron-3 Ultra 550B-A55B's per-layer geometry: hidden, mamba heads, mamba
# head dim, groups, state size, attention heads, kv heads, head dim, routed
# experts, top-k, expert intermediate, latent width, shared-expert intermediate.
_ULTRA_SHAPE = (8192, 256, 64, 8, 128, 64, 2, 128, 512, 22, 5120, 2048, 10240)

# The BF16 release declares no weight quantization.
_BF16_QUANT = (None, None)
_BF16_CAPABILITIES = {(10, 0), (10, 3), (10, 7)}

# A parallel layout, as (world_size, attention_dp, moe_tp, moe_ep). A layout is
# admitted only once it has been measured. The BF16 checkpoint is 1.1 TB, so on 8
# ranks it takes tensor-parallel attention and mamba: replicating the non-expert
# weights (attention DP) would put about 63 GiB of them on every rank beside 120 GiB
# of experts.
_BF16_TEP8 = (8, False, 1, 8)  # routed experts in eight 64-expert windows
# The same 8 ranks with the routed experts in two 256-expert windows, each expert's
# intermediate width split over the 4 ranks of its window: a different expert layout,
# hence a different target.
_BF16_TP8EP2 = (8, False, 4, 2)
# 16 ranks (four trays) halve the experts to 60 GiB a rank, which leaves room for the
# replicated 63 GiB: attention data parallel, the routed experts in sixteen 32-expert
# windows. The layout of the disaggregated serving tiers (context and generation), measured
# there with the built-in implementation.
_BF16_DEP16 = (16, True, 1, 16)
# 32 ranks (eight trays): the same attention data parallel, the routed experts in thirty-two
# 16-expert windows. Every non-expert shape a rank runs is dep16's; only the expert window
# differs, which is a weight layout, hence its own target. The disaggregated context tier's
# layout when it runs at DEP32 beside generation tiers at dep16. Gated on eight trays in one
# NVLink domain.
_BF16_DEP32 = (32, True, 1, 32)

# Block reuse on dep16, opt-in and not gated yet: the disaggregated context tier reuses each
# conversation's prefix, its Mamba state restored from the prompt-end snapshots the cache
# manager takes (`kv_cache_config.mamba_state_config`). The manager takes and restores the
# snapshots in the state pools; the target's prefill seeds the scan and the conv window from
# the slot wherever `has_initial_states` says so, as Modeling V1's Mamba2 mixer does.
BF16_DEP16_BLOCK_REUSE_ENV = "TRTLLM_NEMOTRON_ULTRA_DEP16_BLOCK_REUSE"
# The same opt-in for dep32, with its own switch: a context tier at DEP32 and generation tiers at
# dep16 decide reuse independently.
BF16_DEP32_BLOCK_REUSE_ENV = "TRTLLM_NEMOTRON_ULTRA_DEP32_BLOCK_REUSE"
# The layouts that run block reuse when asked for, and the switch that asks.
_BF16_BLOCK_REUSE_ENVS = {
    _BF16_DEP16: ("dep16", BF16_DEP16_BLOCK_REUSE_ENV),
    _BF16_DEP32: ("dep32", BF16_DEP32_BLOCK_REUSE_ENV),
}
# The layouts whose targets take an in-flight weight update (bucketed partial loads into their own
# tensors, derived copies refreshed in place), and the MoE backends whose leaf takes one in place:
# CUTLASS (AUTO resolves to it) and MegaMoE, and TRTLLM where its BF16 leaf refits in place
# (_trtllm_bf16_refits_in_place). The other layouts load a whole checkpoint only.
_BF16_REFIT_MOE_BACKENDS = {
    _BF16_DEP16: frozenset({"AUTO", "CUTLASS", "MEGAMOE_CUTEDSL"}),
    _BF16_DEP32: frozenset({"AUTO", "CUTLASS", "MEGAMOE_CUTEDSL"}),
}


def _trtllm_bf16_refits_in_place() -> bool:
    """Whether the engine's TRTLLM-Gen BF16 MoE leaf takes an in-flight weight update in place.

    A leaf with ``_use_inplace_refit`` writes each delivered expert of a non-gated layer (Ultra's
    Relu2) straight into the kernel-layout tensors it keeps, and an expert the update does not
    feed keeps its weights. An older leaf re-registers every routed expert in its load layout at
    ``pre_reload_weights``: a second copy of this rank's experts (about 60 GiB per rank on dep16,
    30 GiB on dep32) and, after the update, uninitialized values for an expert it did not feed.
    The targets' ``pre_reload_weights`` asks each MoE layer's leaf again before anything moves.
    """
    from tensorrt_llm._torch.moe.fused_moe.quantization import BF16TRTLLMGenFusedMoEMethod

    return hasattr(BF16TRTLLMGenFusedMoEMethod, "_use_inplace_refit")


# The KV cache algorithms each BF16 layout was gated with (None: the checkpoint's bf16).
_BF16_KV_ALGOS = {
    _BF16_TEP8: (None,),
    # tp8ep2 also binds an fp8-e4m3 pool at unit kv scales (`kv_cache_config.dtype: fp8`).
    _BF16_TP8EP2: (None, QuantAlgo.FP8),
    _BF16_DEP16: (None,),
    _BF16_DEP32: (None,),
}

# The MoE backends each BF16 layout stands for. On tep8 and tp8ep2, AUTO and CUTLASS run the
# target's own expert path (fused_moe); tep8 also runs its routed experts in the engine's MoE
# layer when MEGAMOE_CUTEDSL (CuTe DSL MegaMoE, BF16 Relu2 leaf) or TRTLLM (FlashInfer's
# TRTLLM-Gen BF16 MoE) is asked for by name. dep16 and dep32 run every request in the engine's MoE
# layer, whose exchange between ranks they need: AUTO and CUTLASS on the CUTLASS leaf. A request
# the leaf declines fails at construction.
_BF16_MOE_BACKENDS = {
    _BF16_TEP8: frozenset({"AUTO", "CUTLASS", "MEGAMOE_CUTEDSL", "TRTLLM"}),
    _BF16_TP8EP2: frozenset({"AUTO", "CUTLASS"}),
    _BF16_DEP16: frozenset({"AUTO", "CUTLASS", "MEGAMOE_CUTEDSL", "TRTLLM"}),
    _BF16_DEP32: frozenset({"AUTO", "CUTLASS", "MEGAMOE_CUTEDSL", "TRTLLM"}),
}
# Why a layout refuses a backend another BF16 layout takes, by backend.
_BF16_MOE_REFUSALS = {
    _BF16_TP8EP2: {
        "MEGAMOE_CUTEDSL": (
            "MegaMoE is expert-parallel only (moe_tp 1) and tp8ep2 splits each expert over "
            "moe_tp 4; tep8 (moe_ep 8, moe_tp 1) and dep16 (moe_ep 16) run it"
        ),
        "TRTLLM": (
            "tp8ep2 runs its experts on fused_moe only; tep8 (moe_ep 8) and dep16 (moe_ep 16) "
            "run TRTLLM"
        ),
    },
}

# The NVFP4 release: MIXED_PRECISION weights and an 8-bit (FP8) KV cache, gated on
# sm_107 (Rubin) with 4 ranks. tep4: attention and mamba heads tensor-parallel over
# the 4 ranks. dep4: attention data-parallel, everything but the routed experts whole
# on every rank. Both put the routed experts expert-parallel over the same 4 ranks --
# a weight-layout difference, which is why each is a target rather than a branch.
_NVFP4_QUANT = ("MIXED_PRECISION", 8)
_NVFP4_SM = (10, 7)
_NVFP4_TEP4 = (4, False, 1, 4)
_NVFP4_DEP4 = (4, True, 1, 4)
_NVFP4_LAYOUTS = frozenset({_NVFP4_TEP4, _NVFP4_DEP4})
# The NVFP4 targets run their routed experts on the trtllm-gen fp4 runner.
_NVFP4_MOE_BACKENDS = frozenset({"AUTO", "TRTLLM"})


def _block_kinds(pretrained_config: Any) -> frozenset:
    """The set of block kinds the config stacks, from either spelling the config carries."""
    kinds = getattr(pretrained_config, "layers_block_type", None)
    if kinds:
        return frozenset(kinds)
    pattern = getattr(pretrained_config, "hybrid_override_pattern", "") or ""
    names = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
    return frozenset(names.get(ch, ch) for ch in pattern)


def _quantization(pretrained_config: Any) -> Tuple[Optional[str], Optional[int]]:
    """(quantization algorithm, kv-cache bits) as the checkpoint's config.json declares them.

    The algorithm is the engine's own `quant_algo` key (what the NVIDIA checkpoints' quantization
    config carries) or, failing that, a Hugging Face native `quant_method`: any declared
    quantization is something other than (None, None), so an unquantized target never claims it.
    """
    qc = getattr(pretrained_config, "quantization_config", None)
    if qc is None:
        return None, None
    get = qc.get if isinstance(qc, dict) else lambda k, d=None: getattr(qc, k, d)
    kv = get("kv_cache_scheme", None) or {}
    kv_bits = kv.get("num_bits") if isinstance(kv, dict) else getattr(kv, "num_bits", None)
    return get("quant_algo", None) or get("quant_method", None), kv_bits


def _shape(cfg: Any) -> tuple:
    """The checkpoint's per-layer geometry. Depth is deliberately not in it: every weight shape
    the targets declare is per layer and the stack is built from the config's own block list, so
    a checkpoint that keeps a prefix of the layers runs the same code. The accuracy gate pins the
    identity of the full checkpoint."""
    return (
        cfg.hidden_size,
        getattr(cfg, "mamba_num_heads", None),
        getattr(cfg, "mamba_head_dim", None),
        getattr(cfg, "n_groups", None),
        getattr(cfg, "ssm_state_size", None),
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        getattr(cfg, "head_dim", None),
        getattr(cfg, "n_routed_experts", None),
        getattr(cfg, "num_experts_per_tok", None),
        getattr(cfg, "moe_intermediate_size", None),
        getattr(cfg, "moe_latent_size", None),
        getattr(cfg, "moe_shared_expert_intermediate_size", None),
    )


def _check_bf16_kernels(
    capability: tuple[int, int],
    layout: tuple[int, bool, int, int],
    backend: str,
    tokens_per_block: int,
    *,
    paged_context: bool,
) -> None:
    # Native KV-cache V2 computes page indices with shifts and masks.
    if tokens_per_block <= 0 or tokens_per_block & (tokens_per_block - 1):
        raise NoTarget(f"tokens_per_block={tokens_per_block} must be a positive power of two")
    if capability == (10, 0):
        return
    if paged_context:
        # Native H128 context uses 32-token cubins. On SM107 NVRTC can also
        # compile 128-token pages for BF16 or E4M3 Q/K/V with BF16 output.
        page_sizes = (32, 128) if capability == (10, 7) else (32,)
        if tokens_per_block not in page_sizes:
            raise NoTarget(
                f"tokens_per_block={tokens_per_block} has no native paged-context attention kernel "
                f"on SM{capability[0]}{capability[1]} for this KV dtype; supported page sizes: "
                + ", ".join(str(size) for size in page_sizes)
            )
    if capability == (10, 7) and backend == "MEGAMOE_CUTEDSL":
        raise NoTarget(
            "BF16 MEGAMOE_CUTEDSL supports SM100 and SM103; the Rubin MegaMoE kernel "
            "requires block-scaled weights. Use CUTLASS or TRTLLM for BF16 on SM107."
        )
    if layout in (_BF16_DEP16, _BF16_DEP32):
        # Only the attention-DP ModelCores expose these GB200 decode kernels.
        for suffix in ("LOWM_MAX_ROWS", "SPLITK_MAX_ROWS", "FI_SSU_MIN_ROWS"):
            name = f"TRTLLM_NEMOTRON_ULTRA_DEP{layout[0]}_{suffix}"
            if os.environ.get(name, "").strip() not in ("", "0"):
                raise NoTarget(
                    f"{name} selects a decode kernel enabled only on SM100; unset {name} "
                    f"for BF16 on SM{capability[0]}{capability[1]}"
                )


@routes("NemotronHForCausalLM")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each target is imported where it is returned, so declining costs no import
    of modeling code.
    """
    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config

    # The checkpoint and the GPU.
    shape = _shape(cfg)
    kinds = _block_kinds(cfg)
    quant = _quantization(cfg)
    if shape != _ULTRA_SHAPE or kinds != _ULTRA_BLOCK_KINDS:
        raise NoTarget(
            f"config shape {shape}, block kinds {sorted(kinds)}; the nemotron_h targets are "
            "Nemotron-3 Ultra 550B-A55B (mamba, attention and moe blocks)"
        )
    if quant not in (_BF16_QUANT, _NVFP4_QUANT):
        raise NoTarget(
            f"quantization {quant}; the nemotron_h targets run the BF16 release (no "
            "quantization) or the NVFP4 one (MIXED_PRECISION, FP8 KV)"
        )
    nvfp4 = quant == _NVFP4_QUANT
    if nvfp4 and compute_capability != _NVFP4_SM:
        raise NoTarget(
            f"compute capability {compute_capability}, quantization {quant}; NVFP4 requires SM107"
        )
    if not nvfp4 and compute_capability not in _BF16_CAPABILITIES:
        raise NoTarget(
            f"compute capability {compute_capability}; BF16 supports SM100, SM103 and SM107"
        )

    # The parallel layout.
    layout = (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    split = (
        f"world_size={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} "
        f"cp={mapping.cp_size} attention_dp={mapping.enable_attention_dp} "
        f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size} "
        f"moe_cluster={mapping.moe_cluster_size}"
    )
    if mapping.pp_size != 1 or mapping.cp_size != 1 or mapping.moe_cluster_size != 1:
        raise NoTarget(
            f"parallel layout {split}; no nemotron_h target implements pipeline, context or "
            "MoE-cluster parallelism"
        )
    if mapping.tp_size != mapping.world_size:
        raise NoTarget(f"parallel layout {split}; the targets put every rank in one TP group")
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        raise NoTarget(
            f"parallel layout {split} with enable_lm_head_tp_in_adp; the targets keep "
            "lm_head whole under attention DP"
        )
    if not mapping.enable_attention_dp and mapping.attn_tp_size != mapping.tp_size:
        raise NoTarget(
            f"parallel layout {split} with attn_tp_size={mapping.attn_tp_size}; the targets "
            "split the heads over the whole TP group"
        )
    if nvfp4 and layout not in _NVFP4_LAYOUTS:
        raise NoTarget(
            f"parallel layout {split}; the NVFP4 targets are gated on 4 ranks with the routed "
            "experts expert-parallel over them, either tep4 (tensor-parallel attention and "
            "mamba) or dep4 (attention data parallel)"
        )
    if not nvfp4 and layout not in _BF16_KV_ALGOS:
        raise NoTarget(
            f"parallel layout {split}; the BF16 targets are gated on tp8 with the routed "
            "experts expert-parallel over the 8 ranks (tep8: moe_ep 8) or in two expert-parallel "
            "windows of four tensor-parallel ranks (tp8ep2: moe_ep 2, moe_tp 4), and on 16 ranks "
            "with attention data parallel and the routed experts expert-parallel over them "
            "(dep16: attention_dp, moe_ep 16), and the same on 32 ranks (dep32: attention_dp, "
            "moe_ep 32)"
        )
    # The BF16 targets use the multi-node NVLink communication path.
    if not nvfp4 and not mapping.is_multi_node():
        raise NoTarget(
            f"parallel layout {split} inside one node of {mapping.gpus_per_node} GPUs; the "
            "BF16 targets require a multi-node NVLink deployment"
        )

    # The engine choices.
    if spec_config is not None:
        raise NoTarget(
            f"speculative decoding {type(spec_config).__name__}; the targets implement no "
            "draft path (the checkpoint's MTP module is not loaded)"
        )
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(
            f"the engine runs the model in {model_config.torch_dtype}; the targets are bf16"
        )
    if (llm_args.max_beam_width or 1) != 1:
        raise NoTarget(f"max_beam_width={llm_args.max_beam_width}; beam search is not implemented")
    refit_backends = None if nvfp4 else _BF16_REFIT_MOE_BACKENDS.get(layout)
    if llm_args.ray_worker_extension_cls is not None and refit_backends is None:
        # The RL weight-sync extensions (llmapi/rlhf_utils.py) are the engine's only in-flight
        # weight update; refusing here keeps an RL engine off a target that cannot take one,
        # before training starts.
        raise NoTarget(
            f"ray_worker_extension_cls={llm_args.ray_worker_extension_cls!r}: in-flight weight "
            f"updates stream partial checkpoints, and the target for {split} loads a whole "
            "checkpoint only; the BF16 dep16 and dep32 targets take them (AsyncLLM installs "
            "tensorrt_llm.llmapi.rlhf_utils.WorkerExtension by default; pass "
            "ray_worker_extension_cls=None to an engine that never updates its weights)"
        )
    kv_cache_config = llm_args.kv_cache_config
    if kv_cache_config.use_kv_cache_manager_v2 is not True:
        raise NoTarget(
            f"use_kv_cache_manager_v2={kv_cache_config.use_kv_cache_manager_v2}; the targets "
            "read the hybrid recurrent-state pools of KV cache manager V2"
        )
    if llm_args.kv_cache_compression_config is not None:
        raise NoTarget(
            f"kv_cache_compression_config={type(llm_args.kv_cache_compression_config).__name__}: "
            "the targets were gated without KV cache compression and do not implement it"
        )
    reuse_opt_in = None if nvfp4 else _BF16_BLOCK_REUSE_ENVS.get(layout)
    if kv_cache_config.enable_block_reuse and not (
        reuse_opt_in is not None and os.environ.get(reuse_opt_in[1], "0") == "1"
    ):
        hint = (
            f"; {reuse_opt_in[0]} runs it, not gated yet, with {reuse_opt_in[1]}=1"
            if reuse_opt_in is not None
            else ""
        )
        raise NoTarget(
            "enable_block_reuse=True: the targets were gated with block reuse off and implement "
            f"no Mamba state snapshots{hint}"
        )
    if llm_args.moe_config.load_balancer is not None and mapping.moe_ep_size > 1:
        raise NoTarget(
            "moe_config.load_balancer (EPLB): the targets run fixed contiguous expert windows "
            "and register no layer with the balancer"
        )
    requested = str(model_config.moe_backend_requested).upper()
    backends = _NVFP4_MOE_BACKENDS if nvfp4 else _BF16_MOE_BACKENDS[layout]
    if requested not in backends:
        reason = None if nvfp4 else _BF16_MOE_REFUSALS.get(layout, {}).get(requested)
        if reason is not None:
            raise NoTarget(f"moe_config.backend={model_config.moe_backend_requested!r}: {reason}")
        served = "TRTLLM" if nvfp4 else ", ".join(sorted(backends - {"AUTO"}))
        raise NoTarget(
            f"moe_config.backend={model_config.moe_backend_requested!r} at parallel layout "
            f"{split}; the target runs its routed experts on {served}"
        )
    if (
        llm_args.ray_worker_extension_cls is not None
        and requested not in refit_backends
        and not (requested == "TRTLLM" and _trtllm_bf16_refits_in_place())
    ):
        # A TRTLLM-Gen BF16 leaf without the in-place refit re-stages every routed expert during
        # an update (see _trtllm_bf16_refits_in_place).
        raise NoTarget(
            f"ray_worker_extension_cls={llm_args.ray_worker_extension_cls!r} with "
            f"moe_config.backend={model_config.moe_backend_requested!r}: that MoE leaf re-stages "
            "every routed expert during an in-flight weight update (a second copy of this rank's "
            "experts); use the CUTLASS BF16 backend for this build"
        )
    prefill_graph = llm_args.prefill_cuda_graph_backend.value
    if prefill_graph == "breakable" and layout in (_BF16_TEP8, _BF16_TP8EP2):
        raise NoTarget(
            f"prefill_cuda_graph_backend='breakable' at {split}; the two 8-rank BF16 targets "
            "do not implement breakable prefill CUDA graphs"
        )
    if prefill_graph == "piecewise":
        raise NoTarget(
            "prefill_cuda_graph_backend='piecewise' makes the engine torch.compile the model, "
            "which the targets do not implement"
        )
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    kv_algos = (QuantAlgo.FP8,) if nvfp4 else _BF16_KV_ALGOS[layout]
    if kv_cache_quant_algo not in kv_algos:
        served = " or ".join("bf16" if a is None else str(a) for a in kv_algos)
        raise NoTarget(
            f"KV cache {kv_cache_quant_algo} at parallel layout {split}; the target reads and "
            f"writes a {served} KV cache"
        )
    if not nvfp4:
        _check_bf16_kernels(
            compute_capability,
            layout,
            requested,
            kv_cache_config.tokens_per_block,
            paged_context=llm_args.enable_chunked_prefill or kv_cache_config.enable_block_reuse,
        )
    # Imported here: the loader module is heavy and routing modules hold no engine code.
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    state_dtype = effective_mamba_ssm_cache_dtype(
        model_config, kv_cache_config.mamba_ssm_cache_dtype
    )
    # The state dtype each release's gates ran with: the BF16 checkpoint's own fp32, and
    # fp16 for the NVFP4 targets.
    gated_state = torch.float16 if nvfp4 else torch.float32
    if state_dtype != gated_state:
        raise NoTarget(
            f"a {state_dtype} recurrent-state cache (kv_cache_config.mamba_ssm_cache_dtype); "
            f"the {'NVFP4' if nvfp4 else 'BF16'} targets were gated with a {gated_state} "
            "SSM state"
        )
    if nvfp4 and kv_cache_config.mamba_ssm_stochastic_rounding:
        raise NoTarget(
            "kv_cache_config.mamba_ssm_stochastic_rounding=True: the NVFP4 targets write the "
            "fp16 SSM state with round-to-nearest"
        )

    # Nemotron-3 Ultra 550B-A55B NVFP4 on 4 sm_107 GPUs, tep4.
    if layout == _NVFP4_TEP4:
        from .nemotron3_ultra_nvfp4__sm_107__tep4.modeling import (
            ModelingV2Nemotron3UltraNvfp4Sm107Tep4,
        )

        return ModelingV2Nemotron3UltraNvfp4Sm107Tep4

    # Nemotron-3 Ultra 550B-A55B NVFP4 on 4 sm_107 GPUs, dep4.
    if layout == _NVFP4_DEP4:
        from .nemotron3_ultra_nvfp4__sm_107__dep4.modeling import (
            ModelingV2Nemotron3UltraNvfp4Sm107Dep4,
        )

        return ModelingV2Nemotron3UltraNvfp4Sm107Dep4

    # Nemotron-3 Ultra 550B-A55B BF16 on 16 SM100/SM103/SM107 GPUs, dep16.
    if layout == _BF16_DEP16:
        from .nemotron3_ultra_bf16__sm_10x__dep16.modeling import (
            ModelingV2Nemotron3UltraBf16Sm10xDep16,
        )

        return ModelingV2Nemotron3UltraBf16Sm10xDep16

    # Nemotron-3 Ultra 550B-A55B BF16 on 32 GB200, GB300 or VR200 GPUs, dep32.
    if layout == _BF16_DEP32:
        from .nemotron3_ultra_bf16__sm_10x__dep32.modeling import (
            ModelingV2Nemotron3UltraBf16Sm10xDep32,
        )

        return ModelingV2Nemotron3UltraBf16Sm10xDep32

    # Nemotron-3 Ultra 550B-A55B BF16 on 8 SM100/SM103/SM107 GPUs, tep8.
    if layout == _BF16_TEP8:
        from .nemotron3_ultra_bf16__sm_10x__tep8.modeling import (
            ModelingV2Nemotron3UltraBf16Sm10xTep8,
        )

        return ModelingV2Nemotron3UltraBf16Sm10xTep8

    # Nemotron-3 Ultra 550B-A55B BF16 on 8 SM100/SM103/SM107 GPUs, tp8ep2: moe_ep 2 x moe_tp 4.
    from .nemotron3_ultra_bf16__sm_10x__tp8ep2.modeling import (
        ModelingV2Nemotron3UltraBf16Sm10xTp8ep2,
    )

    return ModelingV2Nemotron3UltraBf16Sm10xTp8ep2
