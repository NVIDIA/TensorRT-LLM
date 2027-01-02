# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash target routing, driven by synthetic configs on CPU, as one table of cases.

Each case is a deployment (one of the five shipped layouts: on GB300 the dep2 context role, and tep8 moe tp4 x ep2 and
dep at 8 or 32 ranks, generation roles; on RTX PRO 6000 tp4 moe tp2 x ep2) with a few settings changed, and what
routing must do with it: claim the expected target
(under ``auto`` and ``require``, also with ``modeling_v2`` unset: the targets are on by default), or refuse it
(``auto`` keeps the built-in model, ``require`` raises naming the criterion). The refusals kept are the settings a
target would otherwise accept and then compute something other than what the engine computes with them: a layout or
shape it was not written for, a GPU other than GB300 or RTX PRO 6000, routed experts in another format than the GPU's
target loads (NVFP4 on GB300, MXFP4 on RTX PRO 6000), a KV cache that is not FP8, a
MoE backend / load balancer / combine format it does not run, CSA2 options that change the picks, a draft longer than
the Engram ring, LoRA, and image input with the encoder on.
"""

import ast
import importlib
import tempfile
from pathlib import Path

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm.llmapi.llm_args import (
    CSA2SparseAttentionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping, MpiTopology
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_DUMMY_MODEL = "/tmp/dummy_model"
_DSPARK = DSparkDecodingConfig(max_draft_len=5)
_DEP2_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_103__dep2.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm103Dep2"
)
_CEP2_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_103__cep2.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm103Cep2"
)
_DEP2_IMAGES = _DEP2_TARGET + "Images"
_SM107_DEP2_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_107__dep2.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm107Dep2"
)
_TEP8_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2"
)
_SM120_TARGET = (
    "models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.modeling."
    "ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2"
)
_SM107_TEP16_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm107Tep16MoeTp4Ep4"
)
_SM120 = (12, 0)
_TEP8_IMAGES = _TEP8_TARGET + "Images"
# One attention-DP generation target serves both worlds.
_DEP_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_103__dep.modeling.ModelingV2DeepseekV41FlashNvfp4Sm103Dep"
)
_DEP_IMAGES = _DEP_TARGET + "Images"
_SM107_DEP16_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_107__dep16.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm107Dep16"
)
_DEFAULT_TARGET = (
    "models.deepseek_v41.flash_nvfp4__sm_103__default.modeling."
    "ModelingV2DeepseekV41FlashNvfp4Sm103Default"
)
# layout -> (mapping, its deployment's speculative config, the target that serves it)
_LAYOUTS = {
    "dep2": (
        dict(world_size=2, tp_size=2, enable_attention_dp=True, moe_ep_size=2, moe_tp_size=1),
        None,
        _DEP2_TARGET,
    ),
    "cep2": (
        dict(world_size=2, tp_size=2, enable_attention_dp=False, moe_ep_size=2, moe_tp_size=1),
        None,
        _CEP2_TARGET,
    ),
    "tep8": (dict(world_size=8, tp_size=8, moe_ep_size=2, moe_tp_size=4), _DSPARK, _TEP8_TARGET),
    "dep8": (
        dict(world_size=8, tp_size=8, enable_attention_dp=True, moe_ep_size=8, moe_tp_size=1),
        _DSPARK,
        _DEP_TARGET,
    ),
    "dep32": (
        dict(world_size=32, tp_size=32, enable_attention_dp=True, moe_ep_size=32, moe_tp_size=1),
        _DSPARK,
        _DEP_TARGET,
    ),
}
_LAYOUTS["sm120"] = (
    dict(world_size=4, tp_size=4, moe_ep_size=2, moe_tp_size=2, gpus_per_node=4),
    None,
    _SM120_TARGET,
)
_KEEP = object()  # the layout's own speculative config


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved target class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


# Routing declines a config without the checkpoint directory it was loaded from (Engram reads its tokenizer there).
_CHECKPOINT_DIR = tempfile.gettempdir()


def _config(overrides=None, composite=False):
    """The shape DeepSeek-V4.1-Flash-NVFP4's own config.json declares."""
    fields = dict(
        architectures=["DeepseekV41ForCausalLM"],
        num_hidden_layers=40,
        hidden_size=5120,
        n_routed_experts=384,
        q_lora_rank=1280,
        candidate_source_layer_id=2,
    )
    fields.update(overrides or {})
    if not composite:
        fields.setdefault("name_or_path", _CHECKPOINT_DIR)
    text = PretrainedConfig(**fields)
    if not composite:
        return text
    # The released checkpoint carries a vision tower: the text model is nested.
    return PretrainedConfig(
        architectures=["DeepseekV41ForConditionalGeneration"],
        text_config=text,
        name_or_path=_CHECKPOINT_DIR,
    )


def _vision_config(composite, layers=32):
    """The checkpoint as the loader builds it with its vision tower (composite or flat)."""
    vision = PretrainedConfig(num_hidden_layers=layers, hidden_size=1024)
    if composite:
        return PretrainedConfig(
            architectures=["DeepseekV41ForConditionalGeneration"],
            text_config=_config(),
            vision_config=vision,
            image_token_id=129264,
            name_or_path=_CHECKPOINT_DIR,
        )
    return _config(
        dict(
            architectures=["DeepseekV41ForConditionalGeneration"],
            vision_config=vision,
            image_token_id=129264,
        )
    )


def _experts(algo=QuantAlgo.NVFP4, group_size=16, layers=range(40)):
    """The per-layer routed-expert entries ``ModelConfig`` sets from the checkpoint's expert storage."""
    return {
        f"model.layers.{i}.mlp.experts": QuantConfig(quant_algo=algo, group_size=group_size)
        for i in layers
    }


def _case(
    id,
    layout,
    refuse=None,
    *,
    target=None,
    modes=("auto", "require"),
    mapping=None,
    spec=_KEEP,
    pretrained=_config,
    model=None,
    args=None,
    fields=None,
    env=None,
    sm=(10, 3),
    mnnvl=True,
):
    """One row of the table. ``refuse``: the message ``require`` raises (``auto`` keeps the built-in model); else
    routing must claim ``target`` (default: the layout's) under each of ``modes`` (``"off"``: no target)."""
    return pytest.param(
        dict(layout=layout, refuse=refuse, target=target, modes=modes, mapping=mapping or {}, spec=spec,
             pretrained=pretrained, model=model or {}, args=args or {}, fields=fields or {}, env=env or {}, sm=sm,
             mnnvl=mnnvl),
        id=id,
    )  # fmt: skip


def _megamoe(**moe):
    return dict(moe_config={"backend": "MEGAMOE_CUTEDSL", **moe}, max_num_tokens=1280)


def _csa2(**fields):
    return dict(sparse_attention_config=CSA2SparseAttentionConfig(**fields))


# The released checkpoint's expert fields the sm120 target's MoE kernels assume.
_SM120_FIELDS = dict(
    num_experts_per_tok=6, swiglu_limit=10.0, moe_intermediate_size=2304, n_shared_experts=1
)


def _sm120_config(overrides=None, composite=False):
    return _config({**_SM120_FIELDS, **(overrides or {})}, composite=composite)


def _sm120_missing():
    """None when this build carries the sm120 target's native library, else the loader's reason (a build that
    omitted the target: routing imports it, so its cases cannot run). A broken library still raises."""
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2"
        )
    except NoTarget as error:
        return str(error)
    return None


_SM120_MISSING = _sm120_missing()


def _sm120(id, refuse=None, *, model=None, pretrained=_sm120_config, **kw):
    """A case on the sm120 target's deployment: RTX PRO 6000, the native release's MXFP4 experts. Skipped on a build
    without the target."""
    case = _case(id, "sm120", refuse, sm=_SM120, mnnvl=False, pretrained=pretrained,
                 model={"quant_config_dict": _experts(QuantAlgo.W4A8_MXFP4_MXFP8, group_size=32), **(model or {})},
                 **kw)  # fmt: skip
    skip = pytest.mark.skipif(_SM120_MISSING is not None, reason=_SM120_MISSING or "")
    return pytest.param(*case.values, id=case.id, marks=skip)


def _sm120_vision_config():
    """The native release with its vision tower (composite config), as the loader builds it."""
    cfg = _sm120_config(composite=True)
    cfg.vision_config = PretrainedConfig(num_hidden_layers=32, hidden_size=1024)
    cfg.image_token_id = 129264
    return cfg


_GEN_B_BALANCER = {
    "num_slots": 416,
    "layer_updates_per_iter": 0,
    "warmup_placement": dict(
        count_every_steps=4, decay=0.5, interval_steps=12000, max_migrations=100000, max_moved_fraction=0.1,
        min_gain=0.01, min_pos=2, min_round_gain=0.5, min_rows=1048576, planner="cost", start_step=0,
    ),
}  # fmt: skip

_CTX_WARMUP = dict(num_slots=384, warmup_placement=dict(start_step=0, interval_steps=30))
_SM107 = (10, 7)
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, gpus_per_node=4)
_TEP16 = dict(world_size=16, tp_size=16, moe_ep_size=4, gpus_per_node=4)
_EMBEDDED = object()
# An embedded DSpark draft of five tokens with rejection sampling
_EMBEDDED_K5_RS = object()
# The GB300 low-latency generation server, the one SM103 TP16 deployment the tep8 target serves
_LL_TEP16 = dict(mapping=_TEP16, spec=_EMBEDDED_K5_RS, env={"TRTLLM_DISAGG_ROLE": "generation"},
                 model=dict(max_batch_size=1, cuda_graph_batch_sizes=(1,)))  # fmt: skip

CASES = [
    _case("sm107-dep2", "dep2", target=_SM107_DEP2_TARGET, spec=_EMBEDDED, sm=_SM107,
          model=dict(moe_backend="CUTEDSL"), args=dict(moe_config={"backend": "CUTEDSL"})),
    _case("sm107-dep2-fc12", "dep2", target=_SM107_DEP2_TARGET, spec=_EMBEDDED, sm=_SM107,
          model=dict(moe_backend="CUTEDSL_FC12"), args=dict(moe_config={"backend": "CUTEDSL_FC12"})),
    _case("sm107-dep2-no-finalize", "dep2", "fused finalization", sm=_SM107,
          model=dict(moe_backend="CUTEDSL_FC12"),
          args=dict(moe_config={"backend": "CUTEDSL_FC12", "disable_finalize_fusion": True})),
    _case("sm107-dep2-backend-mismatch", "dep2", "requested CUTEDSL_FC12", sm=_SM107,
          model=dict(moe_backend="CUTEDSL"), args=dict(moe_config={"backend": "CUTEDSL_FC12"})),
    _case("sm103-dep2-no-fc12", "dep2", "moe_config.backend CUTEDSL_FC12",
          args=dict(moe_config={"backend": "CUTEDSL_FC12"})),
    _case("sm107-dep2-warmup", "dep2", target=_SM107_DEP2_TARGET, spec=_EMBEDDED, sm=_SM107,
          model=dict(moe_backend="CUTEDSL", moe_load_balancer=MoeLoadBalancerConfig(**_CTX_WARMUP)),
          args=dict(moe_config={"backend": "CUTEDSL", "load_balancer": _CTX_WARMUP})),
    _case("sm107-dep2-map", "dep2", "initial_global_assignments", sm=_SM107,
          model=dict(moe_backend="CUTEDSL", moe_load_balancer=MoeLoadBalancerConfig(
              **_CTX_WARMUP, initial_global_assignments={0: list(range(384))}))),
    _case("sm107-dep2-replicas", "dep2", "one slot per expert", sm=_SM107,
          model=dict(moe_backend="CUTEDSL",
                     moe_load_balancer=MoeLoadBalancerConfig(**dict(_CTX_WARMUP, num_slots=386)))),
    _case("sm107-dep2-decode-mask", "dep2", "min_pos=0", sm=_SM107, model=dict(moe_backend="CUTEDSL"),
          args=dict(moe_config={"backend": "CUTEDSL", "load_balancer": dict(_GEN_B_BALANCER, num_slots=384)})),
    _case("sm107-dep2-odd-engram-heads", "dep2", "3 Engram table heads", sm=_SM107, model=dict(moe_backend="CUTEDSL"),
          pretrained=lambda: _config(dict(engram_max_ngram_size=2, engram_n_heads=3))),
    _case("sm107-dep2-o-groups", "dep2", "o_groups 4", sm=_SM107, model=dict(moe_backend="CUTEDSL"),
          pretrained=lambda: _config(dict(o_groups=4))),
    _case("sm107-dep16", "dep8", spec=_EMBEDDED, mapping=_DEP16, sm=_SM107, target=_SM107_DEP16_TARGET,
          model=dict(moe_backend="MEGAMOE_CUTEDSL"), args=_megamoe()),
    _case("sm107-dep16-unresolved", "dep8", "resolved MEGAMOE_CUTEDSL", spec=None, mapping=_DEP16,
          sm=_SM107, model=dict(moe_backend="TRTLLM"), args=_megamoe()),
    _case("sm103-tep16", "tep8", **_LL_TEP16),
    # each fact of the low-latency server unmet: SM103 TP16 keeps the built-in model
    _case("sm103-tep16-aggregated", "tep8", "disaggregated generation server", **dict(_LL_TEP16, env={})),
    _case("sm103-tep16-batch", "tep8", "max_batch_size 2",
          **dict(_LL_TEP16, model=dict(max_batch_size=2, cuda_graph_batch_sizes=(1,)))),
    _case("sm103-tep16-graphs", "tep8", "CUDA graph batch sizes",
          **dict(_LL_TEP16, model=dict(max_batch_size=1, cuda_graph_batch_sizes=(1, 2)))),
    _case("sm103-tep16-draft", "tep8", "max_draft_len 5 and use_rejection_sampling", **dict(_LL_TEP16, spec=_EMBEDDED)),
    _case("sm103-tep16-unbound-draft", "tep8", "embedded DSpark", mapping=_TEP16),
    _case("sm107-tep16", "tep8", target=_SM107_TEP16_TARGET, spec=_EMBEDDED, mapping=_TEP16, sm=_SM107),
    # an instance on MPI ranks 4-19 of a shared communicator: the replica communicators would collide
    _case("sm103-tep16-mpi-offset", "tep8", "shared MPI communicator",
          **dict(_LL_TEP16, mapping=dict(_TEP16, rank=4, mpi_rank_offset=4))),
    _case("sm107-tep16-mpi-offset", "tep8", "shared MPI communicator", spec=_EMBEDDED,
          mapping=dict(_TEP16, rank=4, mpi_rank_offset=4), sm=_SM107),
    _case("sm107-dep16-fused-shared", "dep8", "separate shared expert", spec=None,
          mapping=_DEP16, sm=_SM107, model=dict(moe_backend="MEGAMOE_CUTEDSL"),
          args=_megamoe(megamoe_fuse_shared_expert=True)),
    _case("sm107-wrong-backend", "dep8", "Unsupported SM107", spec=None, mapping=_DEP16,
          sm=_SM107, args=dict(moe_config={"backend": "TRTLLM"})),
    _case("sm107-no-fallthrough", "dep8", "Unsupported SM107", spec=None, sm=_SM107),
    _case("sm107-unbound-draft", "tep8", "embedded DSpark", mapping=_TEP16, sm=_SM107),
    _case("sm107-dense-reblock", "dep2", "32x32 UE8M0", sm=_SM107,
          pretrained=lambda: _config(dict(quantization_config={"weight_block_size": [128, 128]}))),
    _case("sm107-scale-format", "dep2", "32x32 UE8M0", sm=_SM107,
          pretrained=lambda: _config(dict(quantization_config={"scale_fmt": "float32"}))),
    _case("sm107-gen-manual-map", "dep8", "initial_global_assignments", spec=None, mapping=_DEP16,
          sm=_SM107, args=_megamoe(),
          model=dict(moe_backend="MEGAMOE_CUTEDSL", moe_load_balancer=MoeLoadBalancerConfig(
              num_slots=384, initial_global_assignments={0: list(range(384))}))),
    _case("sm107-gen-combine", "dep8", "use_low_precision_moe_combine on SM107 MegaMoE", spec=None,
          mapping=_DEP16, sm=_SM107,
          model=dict(moe_backend="MEGAMOE_CUTEDSL"), args=_megamoe(use_low_precision_moe_combine=True)),
    # ---- the deployments each target serves --------------------------------------------------------------------
    _case("dep2", "dep2", modes=("unset", "auto", "require")),
    _case("empty-engram-config", "dep2", args=dict(engram_config={})),
    _case("engram-fabric-context", "dep2", "engram_config.fabric_sharing",
          args=dict(engram_config=dict(fabric_sharing=dict(role="ctx_import", directory="/shared/run")))),
    _case("engram-fabric-generation", "dep8", "engram_config.fabric_sharing",
          args=dict(engram_config=dict(fabric_sharing=dict(role="gen_export", directory="/shared/run")))),
    _case("cep2", "cep2"),
    _case("tep8-dspark", "tep8", modes=("unset", "auto", "require")),
    _case("tep8", "tep8", spec=None),
    _case("dep8-dspark", "dep8", modes=("unset", "auto", "require")),
    _case("dep8", "dep8", spec=None),
    _case("dep8-lm-head-tp", "dep8", mapping=dict(enable_lm_head_tp_in_adp=True)),
    _case("dep32-dspark", "dep32", modes=("unset", "auto", "require")),
    _case("dep32-lm-head-tp", "dep32", mapping=dict(enable_lm_head_tp_in_adp=True)),
    _case("vision-composite-config", "tep8", pretrained=lambda: _config(composite=True)),
    _case("off-keeps-the-built-in-model", "dep8", modes=("off",)),
    _case("global-nvfp4-quant-config", "dep2",
          model=dict(quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, kv_cache_quant_algo=QuantAlgo.FP8),
                     quant_config_dict=None)),
    _case("kv-dtype-argument-overrides-checkpoint", "dep2", model=dict(quant_config=QuantConfig())),
    _case("auto-kv-dtype-fp8-checkpoint", "dep2",
          args=dict(kv_cache_config=KvCacheConfig(dtype="auto", tokens_per_block=128))),
    _case("dep2-cutedsl-backend", "dep2", args=dict(moe_config={"backend": "CUTEDSL"})),
    _case("cep2-cutedsl-backend", "cep2", args=dict(moe_config={"backend": "CUTEDSL"})),
    _case("cep2-sliding-window-128", "cep2", pretrained=lambda: _config(dict(sliding_window=128))),
    _case("cep2-beam-width-1", "cep2", args=dict(max_beam_width=1)),
    _case("cep2-no-block-reuse-without-encoder-replay", "cep2",
          args=dict(kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=128, enable_block_reuse=False)),
          env={"TRTLLM_V41_ENCODER_REPLAY": "0"}),
    _case("cep2-bounded-replay-window-below-budget", "cep2",
          args=dict(max_batch_size=16, max_num_tokens=513,
                    kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=128, enable_block_reuse=True)),
          env={"TRTLLM_V41_BOUNDED_REPLAY_TOKENS": "512"}),
    _case("tep8-trtllm-backend", "tep8", args=dict(moe_config={"backend": "TRTLLM"})),
    _case("dep8-megamoe", "dep8", mapping=dict(enable_lm_head_tp_in_adp=True), args=_megamoe(max_num_tokens=1280)),
    _case("dep8-megamoe-fp8-override", "dep8", args=_megamoe(),
          env={"MEGAMOE_COMBINE_FORMAT": "32e4m3xe8m0"},
          pretrained=lambda: _config(dict(n_shared_experts=1, moe_intermediate_size=2304))),
    _case("dep8-megamoe-fp4-override", "dep8", args=_megamoe(megamoe_fuse_shared_expert=True),
          env={"MEGAMOE_COMBINE_FORMAT": "16e2m1xbf16"},
          pretrained=lambda: _config(dict(n_shared_experts=1, moe_intermediate_size=2176))),
    _case("dep8-megamoe-fused-shared-expert", "dep8", args=_megamoe(megamoe_fuse_shared_expert=True),
          pretrained=lambda: _config(dict(n_shared_experts=1, moe_intermediate_size=2304))),
    _case("dep32-megamoe-gen-b-balancer", "dep32", args=_megamoe(load_balancer=_GEN_B_BALANCER),
          model=dict(moe_load_balancer=MoeLoadBalancerConfig(**_GEN_B_BALANCER))),
    _case("self-sampling-gvr-top-k", "dep8", model=_csa2(enable_heuristic_topk=True)),
    _case("13-drafts", "tep8", spec=DSparkDecodingConfig(max_draft_len=13)),
    _case("vision-without-encoder", "tep8", pretrained=lambda: _vision_config(True),
          args=dict(disable_mm_encoder=True)),
    _case("vision-tower-of-zero-layers", "dep2", pretrained=lambda: _vision_config(False, layers=0)),
    _sm120("sm120", modes=("unset", "auto", "require")),
    _sm120("sm120-cutlass-backend", args=dict(moe_config={"backend": "CUTLASS"})),
    _sm120("sm120-cutlass-moe-tactic", "honors no MoE tactic",
           model=dict(moe_tactic="cutlass", moe_backend="CUTLASS")),
    _sm120("sm120-breakable-prefill-graph-runs-eager", args=dict(prefill_cuda_graph_backend="breakable")),
    _sm120("sm120-bf16-staging", model=_csa2(use_fp8_staging=False)),
    _sm120("sm120-fp8-staging", "use_fp8_staging true .*in bf16", model=_csa2(use_fp8_staging=True)),
    _sm120("sm120-own-top-k", model=_csa2(use_cute_dsl_topk=False)),
    _sm120("sm120-vision-composite-config", pretrained=lambda: _sm120_config(composite=True)),
    _sm120("sm120-top-8", "num_experts_per_tok 8", pretrained=lambda: _sm120_config(dict(num_experts_per_tok=8))),
    _sm120("sm120-hash-layers", "n_hash_layers 3", pretrained=lambda: _sm120_config(dict(n_hash_layers=3))),
    _sm120("sm120-two-shared-experts", "n_shared_experts 2",
           pretrained=lambda: _sm120_config(dict(n_shared_experts=2))),
    *(_sm120(f"sm120-swiglu-limit-{v}", f"swiglu_limit {v}",
             pretrained=lambda v=v: _sm120_config(dict(swiglu_limit=v)))
      for v in (0.0, -1.0, float("nan"), float("inf"))),
    _sm120("sm120-wide-experts", "moe_intermediate_size 8704",
           pretrained=lambda: _sm120_config(dict(moe_intermediate_size=8704))),
    # ---- layouts and shapes no target was written for ----------------------------------------------------------
    _case("other-width", "tep8", r"shape \(40, 7168, 384, 1280\)", spec=None,
          pretrained=lambda: _config(dict(hidden_size=7168))),
    _case("dep2-without-adp", "dep2", target=_CEP2_TARGET, mapping=dict(enable_attention_dp=False)),
    _case("tep8-with-adp", "tep8", "attention_dp=True", spec=None, mapping=dict(enable_attention_dp=True)),
    _case("dep8-moe-tp2-ep4", "dep8", "moe_ep=4", spec=None, mapping=dict(moe_ep_size=4, moe_tp_size=2)),
    # default target layouts (admitted instead of refused)
    _case("default-dep4", "dep8", target=_DEFAULT_TARGET, modes=("unset", "auto", "require"), spec=None,
          mapping=dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)),
    _case("default-dep16", "dep8", target=_DEFAULT_TARGET, spec=None,
          mapping=dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1)),
    _case("default-tp4-ep4", "tep8", target=_DEFAULT_TARGET, spec=None,
          mapping=dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)),
    _case("default-tp8-moetp8", "tep8", target=_DEFAULT_TARGET, spec=_DSPARK,
          mapping=dict(world_size=8, tp_size=8, moe_ep_size=1, moe_tp_size=8)),
    _case("unmeasured-dep12", "dep8", "not been measured", spec=None,
          mapping=dict(world_size=12, tp_size=12, moe_ep_size=12, moe_tp_size=1)),
    _case("ctx-with-dspark", "dep2", "DSPARK.*context role", spec=_DSPARK),
    _case("cep2-with-dspark", "cep2", "DSPARK.*context role", spec=_DSPARK),
    _case("cep2-trtllm-backend", "cep2", "moe_config.backend TRTLLM", args=dict(moe_config={"backend": "TRTLLM"})),
    _case("cep2-breakable-prefill-graph", "cep2", "prefill_cuda_graph_backend='breakable'",
          args=dict(prefill_cuda_graph_backend="breakable")),
    _case("cep2-without-mnnvl", "cep2", "a platform without MNNVL", mnnvl=False),
    _case("cep2-32-heads", "cep2", "num_attention_heads 32", pretrained=lambda: _config(dict(num_attention_heads=32))),
    _case("cep2-sliding-window-64", "cep2", "sliding_window 64", pretrained=lambda: _config(dict(sliding_window=64))),
    _case("cep2-return-routed-experts", "cep2", "enable_return_routed_experts",
          args=dict(enable_return_routed_experts=True)),
    _case("cep2-beam-width-2", "cep2", "max_beam_width 2", args=dict(max_beam_width=2)),
    _case("cep2-max-batch-size-4097", "cep2", "max_batch_size 4097", args=dict(max_batch_size=4097)),
    _case("cep2-load-balancer", "cep2", "moe_config.load_balancer",
          args=dict(moe_config={"backend": "CUTEDSL", "load_balancer": {"num_slots": 384}})),
    _case("cep2-block-reuse-without-encoder-replay", "cep2", "without Encoder replay",
          args=dict(kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=128, enable_block_reuse=True)),
          env={"TRTLLM_V41_ENCODER_REPLAY": "0"}),
    _case("cep2-bounded-replay-window-at-budget", "cep2", "without Encoder replay",
          args=dict(max_batch_size=16, max_num_tokens=512,
                    kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=128, enable_block_reuse=True)),
          env={"TRTLLM_V41_BOUNDED_REPLAY_TOKENS": "512"}),
    _case("cep2-bounded-replay-on-generation", "cep2", "bounded_replay_on_generation",
          args=dict(bounded_replay_on_generation=True)),
    _case("cep2-vision-with-encoder", "cep2", "no image class", pretrained=lambda: _vision_config(True)),
    _case("mtp", "tep8", "MTP.*DSpark", spec=MTPDecodingConfig(max_draft_len=3)),
    _case("14-drafts-overrun-the-engram-ring", "tep8", "14 draft tokens per step",
          spec=DSparkDecodingConfig(max_draft_len=14)),
    _case("confidence-scheduling", "dep8", "enable_confidence_scheduling",
          spec=DSparkDecodingConfig(max_draft_len=5, enable_confidence_scheduling=True,
                                    confidence_cost_table_path="/tmp/costs.json")),
    _case("other-sm", "dep2", r"compute capability \(10, 0\)", sm=(10, 0)),
    _case("dep2-lm-head-tp", "dep2", "enable_lm_head_tp_in_adp", mapping=dict(enable_lm_head_tp_in_adp=True)),
    _sm120("sm120-tp8", "the deepseek_v41 sm120 target is tp4",
           mapping=dict(world_size=8, tp_size=8, moe_tp_size=4, gpus_per_node=8)),
    _sm120("sm120-attention-dp", "the deepseek_v41 sm120 target is tp4", mapping=dict(enable_attention_dp=True)),
    _sm120("sm120-moe-ep4", "the deepseek_v41 sm120 target is tp4", mapping=dict(moe_ep_size=4, moe_tp_size=1)),
    _sm120("sm120-two-nodes", "4 ranks over nodes of 2 GPUs", mapping=dict(gpus_per_node=2)),
    _sm120("sm120-dspark", "speculative decoding DSPARK", spec=_DSPARK),
    _sm120("sm120-vision-with-encoder", "no image class", pretrained=_sm120_vision_config),
    _sm120("sm120-vision-without-encoder", pretrained=_sm120_vision_config, args=dict(disable_mm_encoder=True)),
    _sm120("sm120-bounded-replay", "no remote-tail replay", args=dict(bounded_replay_on_generation=True),
           env={"TRTLLM_DISAGG_ROLE": "generation"}),
    # ---- weights and caches the targets do not read ------------------------------------------------------------
    _case("bf16-experts", "dep32", "routed experts unquantized in 40 layers",
          model=dict(quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8), quant_config_dict=None)),
    _case("fp8-experts", "dep2", "routed experts FP8_BLOCK_SCALES in 40 layers",
          model=dict(quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
                                              kv_cache_quant_algo=QuantAlgo.FP8), quant_config_dict=None)),
    _case("mxfp4-experts", "dep8", "routed experts W4A8_MXFP4_MXFP8 in 40 layers",
          model=dict(quant_config_dict=_experts(QuantAlgo.W4A8_MXFP4_MXFP8, group_size=32))),
    _case("one-fp8-expert-layer", "tep8", r"routed experts FP8_BLOCK_SCALES in 1 layers \(39\.\.39\)",
          model=dict(quant_config_dict={**_experts(), **_experts(QuantAlgo.FP8_BLOCK_SCALES, layers=[39])})),
    _case("no-kv-quant", "dep2", "KV cache", model=dict(quant_config=QuantConfig()),
          args=dict(kv_cache_config=KvCacheConfig(dtype="auto", tokens_per_block=128))),
    _case("nvfp4-kv-cache", "dep8", "KV cache",
          args=dict(kv_cache_config=KvCacheConfig(dtype="nvfp4", tokens_per_block=128))),
    _case("fp8-e4m3-swa-rows", "dep8", r"dtype='fp8', whose SWA cache holds 512-byte.*'fp8_ds_mla'",
          args=dict(kv_cache_config=KvCacheConfig(dtype="fp8", tokens_per_block=128))),
    _case("pages-of-64-rows", "dep2", "tokens_per_block 64",
          args=dict(kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=64))),
    _case("pages-of-256-rows", "dep32", "tokens_per_block 256",
          args=dict(kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=256))),
    _case("no-csa2", "dep2", "CSA2CacheManager", model=dict(sparse_attention_config=None)),
    _sm120("sm120-nvfp4-experts", r"routed experts NVFP4 in 40 layers.*MXFP4 routed experts",
           model=dict(quant_config_dict=_experts())),
    # ---- MoE settings the targets do not run -------------------------------------------------------------------
    _case("dep2-trtllm-backend", "dep2", "moe_config.backend TRTLLM", args=dict(moe_config={"backend": "TRTLLM"})),
    _case("dep2-megamoe", "dep2", "moe_config.backend MEGAMOE_CUTEDSL", args=_megamoe()),
    _case("tep8-megamoe", "tep8", "moe_config.backend MEGAMOE_CUTEDSL", args=_megamoe()),
    _case("tep8-cutedsl-backend", "tep8", "moe_config.backend CUTEDSL", args=dict(moe_config={"backend": "CUTEDSL"})),
    _case("dep8-cutlass-backend", "dep8", "moe_config.backend CUTLASS", args=dict(moe_config={"backend": "CUTLASS"})),
    _case("load-balancer-off-megamoe", "dep8", "moe_config.load_balancer",
          args=dict(moe_config={"backend": "TRTLLM", "load_balancer": {"num_slots": 384}})),
    _case("megamoe-per-layer-dynamic-eplb", "dep32", "per_layer_dynamic",
          args=_megamoe(load_balancer={"mode": "per_layer_dynamic", "num_slots": 416})),
    _case("megamoe-online-eplb", "dep32", "layer_updates_per_iter 2",
          args=_megamoe(load_balancer={"num_slots": 416, "layer_updates_per_iter": 2})),
    _case("megamoe-slots-not-multiple", "dep8", "num_slots 390", args=_megamoe(load_balancer={"num_slots": 390})),
    _case("megamoe-moe-cap-below-engine-cap", "dep8", "moe_config.max_num_tokens 1024 below max_num_tokens 1280",
          args=_megamoe(max_num_tokens=1024)),
    _case("megamoe-invalid-combine-format", "dep8", "MEGAMOE_COMBINE_FORMAT", args=_megamoe(),
          env={"MEGAMOE_COMBINE_FORMAT": "invalid"}),
    _case("megamoe-fp4-partial-shared-tile", "dep8", "moe_intermediate_size 2240",
          args=_megamoe(megamoe_fuse_shared_expert=False, use_low_precision_moe_combine=True),
          pretrained=lambda: _config(dict(n_shared_experts=1, moe_intermediate_size=2240))),
    _case("megamoe-fp4-two-shared-experts", "dep8", "n_shared_experts 2",
          args=_megamoe(megamoe_fuse_shared_expert=False, use_low_precision_moe_combine=True),
          pretrained=lambda: _config(dict(n_shared_experts=2, moe_intermediate_size=2304))),
    _case("megamoe-unfusable-shared-expert", "dep8", "megamoe_fuse_shared_expert with n_shared_experts 2",
          args=_megamoe(megamoe_fuse_shared_expert=True),
          pretrained=lambda: _config(dict(n_shared_experts=2, moe_intermediate_size=2304))),
    _case("dep8-without-mnnvl", "dep8", "a platform without MNNVL", mnnvl=False),
    _case("dep32-32-heads", "dep32", "num_attention_heads 32",
          pretrained=lambda: _config(dict(num_attention_heads=32))),
    _case("dep2-without-mnnvl", "dep2", "a platform without MNNVL", mnnvl=False),
    _case("dep2-32-heads", "dep2", "num_attention_heads 32", pretrained=lambda: _config(dict(num_attention_heads=32))),
    _case("low-precision-combine", "dep8", "use_low_precision_moe_combine",
          args=dict(moe_config={"backend": "TRTLLM", "use_low_precision_moe_combine": True})),
    _sm120("sm120-trtllm-backend", "moe_config.backend TRTLLM", args=dict(moe_config={"backend": "TRTLLM"})),
    _sm120("sm120-load-balancer", "moe_config.load_balancer",
           args=dict(moe_config={"backend": "CUTLASS", "load_balancer": {"num_slots": 384}})),
    # ---- attention and engine settings the targets do not run --------------------------------------------------
    _case("bf16-staging", "tep8", "use_fp8_staging false", model=_csa2(use_fp8_staging=False)),
    _case("temporal-hint-gvr", "dep8", "use_self_sampling_topk false",
          model=_csa2(enable_heuristic_topk=True, use_self_sampling_topk=False)),
    _case("no-short-seq-skip", "dep32", "skip_indexer_for_short_seqs false",
          model=_csa2(skip_indexer_for_short_seqs=False)),
    _case("tep8-q-split-threshold", "tep8", "q_split_threshold 4096", model=_csa2(q_split_threshold=4096)),
    _case("deterministic", "dep2", "FORCE_DETERMINISTIC=1", env={"FORCE_DETERMINISTIC": "1"}),
    _case("lora", "dep32", "LoRA", fields=dict(lora_config=object())),
    _case("bounded-replay-dep2-context", "dep2", target=_DEP2_TARGET,
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "context"}),
    _case("bounded-replay-dep2-non-context", "dep2", "context-only worker",
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "generation"}),
    _case("bounded-replay-dep8-generation", "dep8", target=_DEP_TARGET,
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "generation"}),
    _case("bounded-replay-dep8-context-refused", "dep8", "context-only worker",
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "context"}),
    _case("bounded-replay-dep8-switch-off-refused", "dep8", "TRTLLM_V41_DECODER_BOUNDED_REPLAY",
          args=dict(bounded_replay_on_generation=True),
          env={"TRTLLM_DISAGG_ROLE": "generation", "TRTLLM_V41_DECODER_BOUNDED_REPLAY": "0"}),
    _case("bounded-replay-tep8-generation", "tep8", target=_TEP8_TARGET,
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "generation"}),
    _case("bounded-replay-default-refused", "dep8", "bounded_replay_on_generation",
          mapping=dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
          args=dict(bounded_replay_on_generation=True), env={"TRTLLM_DISAGG_ROLE": "generation"}),
    _case("vision-with-encoder-dep2", "dep2", target=_DEP2_IMAGES, modes=("unset", "auto", "require"),
          pretrained=lambda: _vision_config(True)),
    _case("vision-with-encoder-dep8", "dep8", target=_DEP_IMAGES, pretrained=lambda: _vision_config(False)),
    _case("vision-with-encoder-tep8", "tep8", target=_TEP8_IMAGES, pretrained=lambda: _vision_config(True)),
    _case("vision-with-encoder-default-refused", "dep8", "no image class",
          mapping=dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
          pretrained=lambda: _vision_config(True)),
    _case("vision-mm-encoder-only-refused", "dep2", "mm_encoder_only",
          pretrained=lambda: _vision_config(True), args=dict(mm_encoder_only=True)),
    _case("vision-mm-encoder-dp2-refused", "dep8", "encoder_data_parallel_size=2",
          pretrained=lambda: _vision_config(True),
          args=dict(tensor_parallel_size=8, multimodal_config={"encoder_data_parallel_size": 2})),
    _case("vision-mm-encoder-dp1-refused", "tep8", "encoder_data_parallel_size=1",
          pretrained=lambda: _vision_config(True),
          args=dict(tensor_parallel_size=8, multimodal_config={"encoder_data_parallel_size": 1})),
]  # fmt: skip


def _llm_args(mode, case) -> TorchLlmArgs:
    """``mode`` is the ``modeling_v2`` option (``"unset"``: left at its default, as a deployment that never names
    it); ``fields`` are set past the argument validators (routing reads only the values)."""
    kwargs = dict(case["args"])
    kwargs.setdefault("kv_cache_config", KvCacheConfig(dtype="fp8_ds_mla", tokens_per_block=128))
    if mode != "unset":
        kwargs["modeling_v2"] = mode
    args = TorchLlmArgs(model=_DUMMY_MODEL, **kwargs)
    for name, value in case["fields"].items():
        object.__setattr__(args, name, value)
    return args


def _model_config(case) -> ModelConfig:
    mapping, spec, _ = _LAYOUTS[case["layout"]]
    fields = dict(
        pretrained_config=case["pretrained"](),
        mapping=(MpiTopology if "mpi_rank_offset" in case["mapping"] else Mapping)(
            **{**mapping, **case["mapping"]}
        ),
        spec_config=spec if case["spec"] is _KEEP else case["spec"],
        sparse_attention_config=CSA2SparseAttentionConfig(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        quant_config_dict=_experts(),
    )
    fields.update(case["model"])
    return ModelConfig(**fields)


@pytest.mark.parametrize("case", CASES)
def test_routing(case, monkeypatch, tmp_path):
    # route as if this were the case's GPU (a GB300 unless the case says otherwise), wherever the test actually runs
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: case["sm"])
    # and as if its NVLink fabric were the case's (a GB300 NVL72 has MNNVL unless the case says otherwise)
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: case["mnnvl"]))
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    for name, value in case["env"].items():
        monkeypatch.setenv(name, value)
    if case["sm"] == _SM107 or _TEP16.items() <= case["mapping"].items():
        monkeypatch.setattr("tensorrt_llm._utils.mpi_disabled", lambda: False)
        monkeypatch.setattr("tensorrt_llm.mapping.mpi_disabled", lambda: False)
    if case["sm"] == _SM107:
        monkeypatch.setattr(
            "tensorrt_llm._torch.cute_dsl_utils.IS_CUTLASS_DSL_RUBIN_AVAILABLE", True
        )
    if case["spec"] is _EMBEDDED or case["spec"] is _EMBEDDED_K5_RS:
        (tmp_path / "model.safetensors.index.json").write_text(
            '{"weight_map": {"mtp.0.norm.weight": "model.safetensors"}}'
        )
        draft = (
            dict(max_draft_len=5, block_size=5, use_rejection_sampling=True)
            if case["spec"] is _EMBEDDED_K5_RS
            else dict(max_draft_len=4)
        )
        spec = DSparkDecodingConfig(**draft, speculative_model=str(tmp_path))
        quant = QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES, kv_cache_quant_algo=QuantAlgo.FP8
        )
        case = dict(case, spec=spec, model=dict(case["model"], quant_config=quant))
    config = _model_config(case)

    def resolve(mode):
        return modeling_v2_resolve(config, _llm_args(mode, case))

    if case["refuse"] is not None:
        assert resolve("auto") is None
        with pytest.raises(ValueError, match=case["refuse"]):
            resolve("require")
        return
    want = case["target"] or _LAYOUTS[case["layout"]][2]
    for mode in case["modes"]:
        got = resolve(mode)
        if mode == "off":
            assert got is None
        else:
            assert got is not None and _qualified(got) == want, mode


def test_tp16_limits_without_mpi_name_the_mpi_refusal(monkeypatch):
    """Without MPI the TP16 limits return the MPI refusal instead of raising from the replica split."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.limits import tep8_refused

    monkeypatch.setattr("tensorrt_llm._utils.mpi_disabled", lambda: True)
    monkeypatch.setattr("tensorrt_llm.mapping.mpi_disabled", lambda: True)
    config = _model_config(_case("sm103-tep16-no-mpi", "tep8", mapping=_TEP16).values[0])
    assert type(config.mapping).__name__ == "DeviceMeshTopology"
    assert any("TLLM_DISABLE_MPI" in reason for reason in tep8_refused(config))


def test_cep2_is_opt_in(monkeypatch):
    """A deployment that leaves ``modeling_v2`` at its default keeps the built-in model at the cep2 layout."""
    case = _case("cep2-unset", "cep2").values[0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: case["sm"])
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: case["mnnvl"]))
    config = _model_config(case)
    assert modeling_v2_resolve(config, _llm_args("unset", case)) is None
    assert _qualified(modeling_v2_resolve(config, _llm_args("auto", case))) == _CEP2_TARGET


def test_direct_constructor_limits_fallbacks(monkeypatch):
    """`*_refused(model_config)` with `llm_args=None` checks `model_config` fallbacks (`mm_encoder_only`,
    `use_low_precision_moe_combine`, `moe_backend=MEGAMOE_CUTEDSL`, and `bounded_replay_on_generation` role)."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.limits import (
        default_refused,
        dep2_refused,
        dep_refused,
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))

    def _dep_cfg(**overrides):
        brg = overrides.pop("bounded_replay_on_generation", False)
        fields = dict(
            pretrained_config=_config(),
            mapping=Mapping(
                world_size=8, tp_size=8, enable_attention_dp=True, moe_ep_size=8, moe_tp_size=1
            ),
            sparse_attention_config=CSA2SparseAttentionConfig(),
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
            quant_config_dict=_experts(),
        )
        fields.update(overrides)
        cfg = ModelConfig(**fields)
        if brg:
            cfg.extra_attrs["bounded_replay_on_generation"] = True
        return cfg

    assert not dep_refused(_dep_cfg())
    assert any("mm_encoder_only" in r for r in dep_refused(_dep_cfg(mm_encoder_only=True)))
    assert any(
        "use_low_precision_moe_combine" in r
        for r in dep_refused(_dep_cfg(use_low_precision_moe_combine=True))
    )
    # AUTO backend with model_config.moe_backend == MEGAMOE_CUTEDSL triggers _megamoe_refused
    mm_bad_slots = _dep_cfg(
        moe_backend="MEGAMOE_CUTEDSL",
        moe_load_balancer=MoeLoadBalancerConfig(num_slots=390),
    )
    assert any(
        "num_slots 390" in r
        for r in dep_refused(mm_bad_slots, _llm_args("auto", dict(args={}, fields={})))
    )
    # Direct constructor role refusal for bounded_replay_on_generation
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    assert any(
        "context-only worker" in r for r in dep_refused(_dep_cfg(bounded_replay_on_generation=True))
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    dep2_brg = _dep_cfg(
        mapping=Mapping(
            world_size=2, tp_size=2, enable_attention_dp=True, moe_ep_size=2, moe_tp_size=1
        ),
        bounded_replay_on_generation=True,
    )
    assert any("context-only worker" in r for r in dep2_refused(dep2_brg))
    # Default refuses composite vision checkpoint even with llm_args=None
    dft_vis = _dep_cfg(
        pretrained_config=_vision_config(True),
        mapping=Mapping(
            world_size=4, tp_size=4, enable_attention_dp=True, moe_ep_size=4, moe_tp_size=1
        ),
    )
    assert any("no image class" in r for r in default_refused(dft_vis))


def test_accuracy_gates_declare_supported_kv_cache_dtype(monkeypatch):
    """Every DeepSeek-V4.1 Modeling V2 accuracy gate runs with ``modeling_v2='require'`` and must
    declare a KV-cache dtype that the SM103 router admits (528-byte ``fp8_ds_mla``, not 512-byte ``fp8``)."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    accuracy_dir = (
        Path(__file__).resolve().parents[5]
        / "integration"
        / "defs"
        / "accuracy"
        / "modeling_v2"
        / "deepseek_v41"
    )
    declared_dtypes: list[tuple[str, str]] = []
    for path in sorted(accuracy_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "KvCacheConfig"
            ):
                dtype_kw = next((kw for kw in node.keywords if kw.arg == "dtype"), None)
                assert dtype_kw is not None and isinstance(dtype_kw.value, ast.Constant), (
                    f"{path.relative_to(accuracy_dir)}:{node.lineno} KvCacheConfig must pass a literal dtype"
                )
                declared_dtypes.append(
                    (f"{path.relative_to(accuracy_dir)}:{node.lineno}", str(dtype_kw.value.value))
                )

    assert declared_dtypes, f"No KvCacheConfig declarations found under {accuracy_dir}"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    for site, kv_dtype in declared_dtypes:
        args = TorchLlmArgs(
            model=_DUMMY_MODEL,
            modeling_v2="require",
            kv_cache_config=KvCacheConfig(dtype=kv_dtype, tokens_per_block=128),
        )
        cfg = ModelConfig(
            pretrained_config=_config(),
            mapping=Mapping(
                world_size=4, tp_size=4, enable_attention_dp=True, moe_ep_size=4, moe_tp_size=1
            ),
            sparse_attention_config=CSA2SparseAttentionConfig(),
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
            quant_config_dict=_experts(),
        )
        resolved = modeling_v2_resolve(cfg, args)
        assert resolved is not None and _qualified(resolved) == _DEFAULT_TARGET, (site, kv_dtype)


def test_perf_sanity_recipes_declare_compatible_kv_cache_dtypes(monkeypatch):
    """DeepSeek-V4.1 perf-sanity YAMLs requesting ``modeling_v2: require`` must declare a KV-cache
    dtype admitted by the SM103 router, and disaggregated CTX/GEN peers must agree on SWA row format."""
    import yaml

    from tensorrt_llm._torch.attention.backends.sparse.csa2.formats import resolve_swa_cache_format
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    perf_dir = Path(__file__).resolve().parents[5] / "scripts" / "perf-sanity"
    checked = 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    cfg = ModelConfig(
        pretrained_config=_config(),
        mapping=Mapping(
            world_size=4, tp_size=4, enable_attention_dp=True, moe_ep_size=4, moe_tp_size=1
        ),
        sparse_attention_config=CSA2SparseAttentionConfig(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        quant_config_dict=_experts(),
    )
    for path in sorted(perf_dir.rglob("*deepseek*v41*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        workers = doc.get("worker_config") if isinstance(doc, dict) else None
        if not isinstance(workers, dict):
            continue
        if not any(
            isinstance(w, dict) and w.get("modeling_v2") == "require" for w in workers.values()
        ):
            continue
        checked += 1
        swa_formats: dict[str, str] = {}
        for role, worker in workers.items():
            if not isinstance(worker, dict):
                continue
            kv_cfg = worker.get("kv_cache_config") or {}
            kv_dtype = str(kv_cfg.get("dtype", "auto"))
            swa_formats[role] = resolve_swa_cache_format(kv_dtype)
            if worker.get("modeling_v2") == "require":
                args = TorchLlmArgs(
                    model=_DUMMY_MODEL,
                    modeling_v2="require",
                    kv_cache_config=KvCacheConfig(dtype=kv_dtype, tokens_per_block=128),
                )
                resolved = modeling_v2_resolve(cfg, args)
                assert resolved is not None and _qualified(resolved) == _DEFAULT_TARGET, (
                    path.name,
                    role,
                    kv_dtype,
                )
        assert len(set(swa_formats.values())) == 1, (path.name, swa_formats)

    assert checked >= 3, f"Expected at least 3 DeepSeek-V4.1 Modeling V2 perf recipes in {perf_dir}"
