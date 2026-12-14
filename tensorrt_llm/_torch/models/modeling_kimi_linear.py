# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KimiLinearForCausalLM — Kimi K3 text model, PyTorch backend.

Runtime integration of the Kimi K3 hybrid architecture for the standard
TRT-LLM PyTorch-backend flow (``LLM(model=<ckpt>) -> generate``):

* 93 decoder layers: 69 KDA (Kimi Delta Attention, linear attention) layers
  and 24 MLA (absorbed-MQA, NoPE) layers, per the 1-indexed
  ``linear_attn_config.kda_layers`` / ``full_attn_layers`` schedule.
* Layer 0 uses a dense SiTU MLP; layers 1..92 use the 896-expert latent MoE
  (top-16, sigmoid + e_score_correction_bias routing, MXFP4 routed experts,
  2 shared experts, latent down/norm/up projections).
* The attention-residual ("attn_res") scheme from the HF reference
  ``modeling_kimi.py`` is applied per token: snapshot mixing before
  ``input_layernorm`` / ``post_attention_layernorm`` and at the model output,
  with a new snapshot appended whenever ``layer_idx % attn_res_block_size == 0``.

Caching
-------
KDA states live on the mamba side of a ``MixedMambaHybridCacheManager``
(wired in ``pyexecutor/_util.py``): per layer, a short-conv slot of
``[3 * num_heads * head_dim, W]`` bf16 (the full FLA ``ShortConvolution``
cache window, sections ``[q | k | v]``) and a delta-rule recurrent slot of
``[num_heads, head_dim, head_dim]`` fp32 (``[H, V, K]``, the
``state_v_first`` FLA layout). MLA layers use the paged-KV side with
``num_kv_heads=1`` and ``head_dim = kv_lora_rank + qk_rope_head_dim`` (576),
SELFKONLY, exactly like DeepSeek MLA.

MLA prefill routing
-------------------
The in-tree ``KimiK3MLAAttention`` routes prefill through the normal
unabsorbed MLA context FMHA. It consumes the executor's original mixed-batch
metadata, letting the shared MLA implementation dispatch context and cached
generation work in one forward call.

Parallelism
-----------
The routed-expert bank supports a configurable MoE TP x EP split
(``moe_tp_size * moe_ep_size == mapping.tp_size``); the default is EP-only
(``moe_ep_size == mapping.tp_size``), the historical K3 layout. Under EP each
MoE layer holds a contiguous ``num_experts / moe_ep_size`` slice of the MXFP4
expert bank (whole experts); under MoE TP each rank holds ALL experts, with
w1/w3 column-sharded and w2 row-sharded along the intermediate dim
(``intermediate / moe_tp_size`` per rank; group-32 MXFP4 packed bytes and
scales sliced consistently by the stock TRTLLM-Gen quant-method loaders).
The split is EP-only unless the user sets ``moe_tensor_parallel_size`` /
``moe_expert_parallel_size`` explicitly. Routing is computed replicated; the
routed partial sums — EP partials of whole experts, or TP partials over the
intermediate shards — are all-reduced in the latent space (before
``routed_expert_norm`` / ``routed_expert_up_proj``, which are nonlinear/linear
layers applied to the full sum). When attention DP is off, the shared experts
use standard MLP TP over the model TP group: gate/up are column-sharded and down
is row-sharded. The shared down projection reduces on the auxiliary stream
while the routed expert chain runs on the main stream. After the streams join,
the routed latent partial is reduced before its norm/up projection. With
``TRTLLM_K3_MERGED_MOE_AR=1`` the shared expert leaves its partial unreduced and
one all-reduce over ``[latent partial | shared partial]`` serves both; with
``TRTLLM_K3_MERGED_AR_QUANT=1`` that all-reduce also emits the FP8-quantized latent.
Fused-communication routed backends already return a complete routed result and
need no outer reduction. Under attention DP the shared experts stay replicated.
``lm_head`` uses the stock ``LMHead`` (vocab-sharded + gather), so logits are
identical on all ranks.

Speculative decoding: SA (suffix automaton, one-engine, draft-weight-free);
the KDA/MLA runtimes implement multi-token verification with deferred
state promotion.

Chunked prefill is supported: continuation chunks feed the previous KDA
conv/recurrent state back into the FLA kernels (``use_initial_states``)
and the MLA prefill path natively attends over the cached latent prefix
(``kv_len = cached + q_len``). KV-cache block reuse is supported as an
opt-in via ``kv_cache_config.enable_block_reuse=true``, which routes to
the unified-pool ``CppMambaHybridCacheManager`` (per-block KDA state
snapshots every ``mamba_state_cache_interval`` tokens, FORCE_CHUNK
context chunking).

Not supported: pipeline parallelism, draft-head spec-dec modes
(MTP/Eagle — no draft-head checkpoint exists). SA speculative decoding
is validated only without block reuse (Mixed cache manager).
"""

from __future__ import annotations

import copy
import functools
import gc
import json
import math
import os
import threading
import weakref
from contextlib import ExitStack
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import torch
from safetensors import safe_open
from torch import nn

from ..._utils import get_env_flag, get_sm_version, is_sm_100f
from ...logger import logger
from ...mapping import Mapping
from ...models.modeling_utils import QuantAlgo, QuantConfig
from ..attention_backend import AttentionMetadata
from ..attention_backend.mla_plan_aux import (
    join_step_mla_plans,
    launch_step_mla_plans,
    mla_plan_aux_enabled,
)
from ..distributed import AllReduce, AllReduceFusionOp, AllReduceParams
from ..kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV, get_kimi_k3_fp8_kv_layer_ids
from ..model_config import ModelConfig
from ..modules.fused_moe import ConfigurableMoE, create_moe
from ..modules.fused_moe.interface import MoESchedulerKind
from ..modules.fused_moe.routing import DeepSeekV3MoeRoutingMethod
from ..modules.gated_mlp import GatedMLP
from ..modules.kimi_k3_moe_residual import MAX_FUSED_ROWS as _MOE_RESIDUAL_MAX_FUSED_ROWS
from ..modules.kimi_k3_oproj_lamport import (
    FORWARD_FAILED,
    K3LamportDelta,
    K3OprojLamport,
    run_attn_res_lamport,
)
from ..modules.k3_l2_prefetch import ENABLED as _K3_L2_PREFETCH
from ..modules.k3_l2_prefetch import K3L2Prefetch
from ..modules.kimi_kda import KimiKDALinearAttention
from ..modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
from ..modules.linear import Linear as TrtllmLinear
from ..modules.linear import TensorParallelMode
from ..modules.multi_stream_utils import _record_stream, do_multi_stream, maybe_execute_in_parallel
from ..modules.rms_norm import RMSNorm
from ..modules.situ import SituAndMul
from ..pyexecutor.dwdp import get_global_dwdp_manager
from ..utils import AuxStreamType
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import DecoderModel, register_auto_model, run_concurrently

# Helix MLA generation applies the V up-projection of all heads before the CP
# all-to-all (see ``MLA._helix_project_v_partials``), which needs every head's
# BF16 V weight on each rank.
_K3_HELIX_V_UP_BEFORE_A2A = os.environ.get("TRTLLM_HELIX_V_UP_BEFORE_A2A", "0") == "1"
_K3_FUSE_MOE_RESIDUAL = os.environ.get("TRTLLM_K3_FUSE_MOE_RESIDUAL", "0") == "1"
# TRTLLM_K3_FUSE_MOE_RESIDUAL_CTX=1: forwards with more than MAX_FUSED_ROWS tokens (context /
# prefill) compute the MoE residual update residual + bf16(routed + shared) in one kernel
# (kimi_k3_moe_residual) instead of two ATen adds: bitwise identical, one fewer pass over
# [tokens, hidden] BF16. Unlike TRTLLM_K3_FUSE_MOE_RESIDUAL it runs with Kimi K3 dense DWDP and
# never defers the update to the next layer. Inert under torch.compile (eager forwards only).
_K3_FUSE_MOE_RESIDUAL_CTX = os.environ.get("TRTLLM_K3_FUSE_MOE_RESIDUAL_CTX", "0") == "1"

# MoE block with a TP-sharded shared expert and an outer routed reduction: one all-reduce over
# [routed latent partial | shared-expert partial] replaces the latent all-reduce (+RMSNorm) and
# the shared expert's own all-reduce (see ``KimiK3MoERuntime._merged_reduce``).
_K3_MERGED_MOE_AR = os.environ.get("TRTLLM_K3_MERGED_MOE_AR", "0") == "1"
# Largest token count that takes the merged all-reduce (0: no limit). At a few hundred tokens
# the reduction is bandwidth-bound, so merging saves little, and it loses the overlap of the
# shared expert's own all-reduce with the routed experts when that chain is the longer one.
_K3_MERGED_MOE_AR_MAX_TOKENS = int(os.environ.get("TRTLLM_K3_MERGED_MOE_AR_MAX_TOKENS", "128"))
# TRTLLM_K3_DEFER_SHARED_AR=1: the shared expert's row-parallel all-reduce (auxiliary stream) waits for the routed
# experts before it launches, as it already does with the fused-communication MegaMoE backend; this extends the
# ordering to the routed backends whose outer all-reduce runs after the streams join. Without the wait the
# all-reduce launches as soon as the shared chain finishes, possibly while the routed finalize GEMM is still
# running. Only the launch order changes; no kernel and no arithmetic.
_K3_DEFER_SHARED_AR = os.environ.get("TRTLLM_K3_DEFER_SHARED_AR", "0") == "1"
# Token counts up to this value keep the unordered launch; TRTLLM_K3_DEFER_SHARED_AR applies above it (the
# fused-communication backend always defers).
_K3_DEFER_SHARED_AR_MIN_TOKENS = int(os.environ.get("TRTLLM_K3_DEFER_SHARED_AR_MIN_TOKENS", "0"))
# TRTLLM_K3_LATENT_AR_QUANT=1: the routed latent all-reduce (MNNVL) also quantizes its RMSNorm output to FP8 1x128
# with UE8M0 scales, and the FP8 latent up-projection reads it directly instead of quantizing the BF16 norm output in
# a separate kernel: on SM107 in the layout of the Rubin CuTe DSL MXFP8 GEMM (R128c4,
# ``_Fp8BlockScaleWeightReadLinear.forward_prequantized``), on SM100/103 in DeepGEMM's packed MN-major layout
# (``forward_prequantized_deepgemm``). The epilogue quantizes the same BF16 norm values with the same recipe as the
# standalone quantizer, so the chain is bit-identical to the unfused one; needs the FP8 weight read of the latent
# projections (KIMI_K3_FP8_WEIGHT_READ_MOE_MLP=1).
# Token counts that take the merged all-reduce (TRTLLM_K3_MERGED_MOE_AR=1, up to TRTLLM_K3_MERGED_MOE_AR_MAX_TOKENS)
# keep it: the merged route has precedence. Every call that stays unfused with this flag set says why, once.
_K3_LATENT_AR_QUANT = os.environ.get("TRTLLM_K3_LATENT_AR_QUANT", "0") == "1"
# TRTLLM_K3_MERGED_AR_QUANT=1: the merged MoE all-reduce (TRTLLM_K3_MERGED_MOE_AR=1) also quantizes the RMSNorm output
# of its latent rows to FP8 1x128 with UE8M0 scales in its epilogue (R128c4, the layout of the Rubin CuTe DSL MXFP8
# GEMM), and the latent up-projection reads it through ``forward_prequantized`` instead of running the standalone
# 1x128 quantizer on the normed BF16 rows. Only the latent rows are quantized; every row, shared rows included, still
# gets the residual sum. The kernel quantizes the same BF16 norm values with the same recipe as the standalone
# quantizer, so the chain is bit-identical to the merged all-reduce followed by that quantizer. Default off: unset
# keeps the merged all-reduce and the standalone quantizer exactly as they are.
# Needs the MNNVL all-reduce, the FP8 weight read of the latent up-projection with the Rubin R128c4 GEMM
# (KIMI_K3_FP8_WEIGHT_READ_MOE_MLP=1; there is no DeepGEMM variant), BF16, a latent width that is a multiple of 128,
# and a token count within TRTLLM_K3_MERGED_MOE_AR_MAX_TOKENS. A call that cannot take it falls back to the plain
# merged all-reduce and says why, once. Independent of TRTLLM_K3_LATENT_AR_QUANT, which the merged route preempts.
_K3_MERGED_AR_QUANT = os.environ.get("TRTLLM_K3_MERGED_AR_QUANT", "0") == "1"

# Zero residual operand of the merged MoE all-reduce, one per device, shared by every layer.
# It only grows outside CUDA graph capture, and a replaced buffer is kept alive because
# graphs captured earlier still read it.
_K3_ZERO_RESIDUALS: Dict[torch.device, List[torch.Tensor]] = {}


def _k3_zero_residual(numel: int, device: torch.device) -> Optional[torch.Tensor]:
    """``numel`` BF16 zeros, or ``None`` if that needs a new buffer during graph capture."""
    buffers = _K3_ZERO_RESIDUALS.setdefault(device, [])
    if not buffers or buffers[-1].numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            return None
        size = max(numel, 2 * buffers[-1].numel()) if buffers else numel
        buffers.append(torch.zeros(size, dtype=torch.bfloat16, device=device))
    return buffers[-1][:numel]


# A/B escape hatch: restore nn.Linear for the K3 latent MoE projections
# instead of the min-latency fused GEMM op (read once at import).
_K3_DISABLE_MIN_LATENCY_LATENT_PROJ = (
    os.environ.get("TLLM_K3_DISABLE_MIN_LATENCY_LATENT_PROJ", "0") == "1"
)

# Opt-in: on the communication-backed (attention-DP) MoE path, run the routed
# latent RMSNorm and the FP8 1x128 activation quantization of the FP8
# weight-read latent up-projection as one kernel
# (rmsnorm_fp8_quantize_1x128_cutedsl_ue8m0) instead of FlashInfer RMSNorm +
# fp8_quantize_1x128_cutedsl_ue8m0. Same rounding points (BF16 normalized row,
# then 1x128 UE8M0 quantization); rstd can differ in the last bit (FP32
# sum-of-squares order, FlashInfer's fast-math division).
_K3_FUSED_LATENT_NORM_QUANT = os.environ.get("TRTLLM_K3_FUSED_LATENT_NORM_QUANT", "0") == "1"

# A/B escape hatch (read once at import): TRTLLM_K3_LATENT_OVERLAP=0 (or false/no/off) runs the
# CuteDSL MoE latent down-projection on the main stream after the router GEMM, instead of beside
# the routing chain on the MoeOutputMemset aux stream.
_K3_LATENT_OVERLAP = get_env_flag("TRTLLM_K3_LATENT_OVERLAP", True)

# TRTLLM_K3_ROUTE_TAIL=1 (read once at import): the decode routing of a TP/EP MoE (not attention
# DP) on the CuteDSL NVFP4 backend runs ``noaux_tc_op`` -> ``moe_sort`` as one CuTe DSL launch
# (``cute_dsl_kernels/blackwell/k3_route_tail.py``): a cluster of at most eight CTAs up to 256
# tokens; TRTLLM_K3_ROUTE_TAIL_MAX_M (default 256, at most 2048) admits the multi-CTA grid above
# that (kernel-tested, not benchmarked). The router GEMM is unchanged; the tail runs when the
# routed experts ask for the routing (after the backend forks the input quantization). The top-k
# ids and weights are bit-identical to ``noaux_tc_op``'s, and the ``moe_sort`` outputs ride on the
# ids for the CuteDSL backend (used when its tile is 128; a mismatch logs a warning and sorts
# again). With ``routed_scaling_factor == 1.0`` (the K3 checkpoints) the weights are renormalized
# in FP32, so no FP64 instruction runs in the routing.
_K3_ROUTE_TAIL = get_env_flag("TRTLLM_K3_ROUTE_TAIL", False)
_K3_ROUTE_TAIL_MAX_M = int(os.environ.get("TRTLLM_K3_ROUTE_TAIL_MAX_M", "256"))

# TRTLLM_K3_ROUTE_EARLY=1 (read once at import; with TRTLLM_K3_ROUTE_TAIL=1): the routing tail launches
# right after the router GEMM, on the stream that ran it, instead of when the CuteDSL backend asks for
# the routing. The backend asks only after the routed input quantization, which waits for the latent
# down-projection (side stream), so the tail used to start after that projection; launched early it runs
# beside the projection (the latent chain forks before the router GEMM) and the quantization and FC1 follow
# the projection directly. The tail reads the router logits only: values are unchanged. Not used with the
# when the tail does not serve the forward (with the UMMA router GEMM the tail sums its partials).
_K3_ROUTE_EARLY = get_env_flag("TRTLLM_K3_ROUTE_EARLY", False)

# TRTLLM_K3_ROUTER_GEMM=umma (read once at import; with TRTLLM_K3_ROUTE_TAIL=1): from 17 up to
# TRTLLM_K3_ROUTER_GEMM_MAX_M tokens, the router logits are the split-K partials of the 35-CTA
# tcgen05 router GEMM (``cute_dsl_kernels/blackwell/k3_router_umma.py``) instead of the cuBLAS
# split-K GEMM (about 112 CTAs, which slow the latent down-projection running beside it) and its
# split-K reduction kernel. The routing tail sums the partials when the routed experts ask for the
# routing; the routed experts get the first split as the logits placeholder. Same stream order as
# the cuBLAS GEMM (the shared expert forks after it, the routed input quantization after that).
# The logits differ from cuBLAS at FP32 rounding level, so a token whose 16th and 17th expert are
# within that margin can route differently. The UMMA GEMM was faster than cuBLAS at the smaller
# token counts in a one-layer replica of the MoE entry (routed FC1/FC2 and the shared expert, TP8)
# and slower above them, hence the default limit of 32.
# Off by default until an in-situ A/B and the inline-accuracy run have confirmed it.
_K3_ROUTER_GEMM = os.environ.get("TRTLLM_K3_ROUTER_GEMM", "cublas")
if _K3_ROUTER_GEMM not in ("cublas", "umma"):
    raise ValueError(f"TRTLLM_K3_ROUTER_GEMM must be cublas or umma, got {_K3_ROUTER_GEMM!r}")
_K3_ROUTER_GEMM_MAX_M = int(os.environ.get("TRTLLM_K3_ROUTER_GEMM_MAX_M", "32"))
# The dsv3 router GEMM runs its own MMA kernel (one launch, no split-K reduction) up to 16 tokens
# and cuBLAS above; the UMMA GEMM only takes over from cuBLAS (nothing measured below that).
_K3_ROUTER_GEMM_MIN_M = 17

# TRTLLM_K3_NOAUX_TC_KF=1 (read once at import): the K3 routing that would run ``noaux_tc_op`` on
# FP32 logits (prefill, and decode where the routing tail does not serve) runs
# ``kimi_k3_noaux_tc_kf_op`` instead, a persistent warp-per-token kernel found by an automated
# kernel search (``cpp/tensorrt_llm/kernels/kimiK3NoAuxTcKf.cu``). Its ids and weights are
# bit-identical to ``noaux_tc_op``'s (top 16 of 896, n_group 1, routed_scaling_factor 1.0, SM10x).
# TRTLLM_K3_NOAUX_TC_KF_MIN_TOKENS (default 1) keeps ``noaux_tc_op`` below that many tokens.
_K3_NOAUX_TC_KF = get_env_flag("TRTLLM_K3_NOAUX_TC_KF", False)
_K3_NOAUX_TC_KF_MIN_TOKENS = int(os.environ.get("TRTLLM_K3_NOAUX_TC_KF_MIN_TOKENS", "1"))

# TRTLLM_K3_SHARED_LOW_M=1: the BF16 TP shared expert's gate/up and down GEMMs run as the low-M CuTe split-K tensor-core
#   GEMM (``cute_dsl_kernels/blackwell/low_m_bf16_splitk.py``, vendored FlashInfer) for decode batches of up to 32 rows,
#   instead of cuBLAS (split-K nvjet + reduction for gate/up). FP32 accumulation, cluster split-K partials reduced in rank
#   order: equal to cuBLAS up to the summation order. SiTU stays the fused situ_and_mul kernel. Tactics
#   (mma_m, mma_n, split_k, stages) per row bucket below are tuned for the TP8 shards with cold L2; a tactic that
#   does not validate for another shape falls back to the kernel's default.
# TRTLLM_K3_SHARED_EARLY_FORK=1: the shared expert forks off the main stream at the MoE entry, before the router GEMM and
#   the latent down-projection, instead of after the router GEMM (and the early routing tail).
_K3_SHARED_LOW_M = get_env_flag("TRTLLM_K3_SHARED_LOW_M", False)
_K3_SHARED_LOW_M_MAX_ROWS = 32
_K3_SHARED_LOW_M_TACTICS = {
    "gate_up": {8: (64, 8, 4, 10), 16: (64, 16, 4, 10), 32: (64, 32, 4, 8)},
    "down": {8: (64, 8, 1, 10), 16: (64, 16, 1, 9), 32: (64, 32, 1, 7)},
}
_K3_SHARED_EARLY_FORK = get_env_flag("TRTLLM_K3_SHARED_EARLY_FORK", False)
# TRTLLM_K3_SHARED_ORDER (needs TRTLLM_K3_SHARED_EARLY_FORK, not the merged all-reduce): removes the race between the shared
#   expert's down GEMM + all-reduce (aux stream) and the routed FC1/FC2 for the SMs. The shared all-reduce kernel spins on
#   every SM until all ranks have arrived, and a rank whose shared down GEMM lost the SMs to FC1 holds the others up.
#   "fc1pre": FC1 launches only after this rank's shared down GEMM has finished (so the all-reduce is entered before FC1
#   takes the SMs); "after_fc1": the shared all-reduce launches after FC1 has finished; "after_fc2": after FC2.
#   Launch order only; no arithmetic changes.
_K3_SHARED_ORDER = os.environ.get("TRTLLM_K3_SHARED_ORDER", "")
# TRTLLM_K3_SHARED_ORDER_MIN_ROWS: the ordering applies only from this many rows (batch x draft rows) up (default 0 = all).
_K3_SHARED_ORDER_MIN_ROWS = int(os.environ.get("TRTLLM_K3_SHARED_ORDER_MIN_ROWS", "0"))

# TRTLLM_K3_LOWM_FP8_LATENT_UP=1 / TRTLLM_K3_LOWM_FP8_LATENT_DOWN=1: the latent up / down FP8 projection of every MoE
#   layer runs, for decode batches of up to 32 rows, as the low-M FP8 block-scaled split-K GEMM
#   (``cute_dsl_kernels/blackwell/low_m_fp8_blockscaled_splitk.py``) instead of DeepGEMM 1d1d (SM100/103; DeepGEMM
#   above 32 rows). Same FP8 codes and UE8M0 scales; tcgen05 MXF8 MMAs over 128-row weight tiles split along K across
#   a cluster (DSMEM reduction in rank order), with the weight tiles loaded before griddepcontrol.wait so they stream in
#   under the predecessor (the routed all-reduce for latent-up). Equal to DeepGEMM up to the FP32 summation order of
#   the K split (bitwise at split_k 1).
_K3_LOWM_FP8_LATENT_UP = get_env_flag("TRTLLM_K3_LOWM_FP8_LATENT_UP", False)
_K3_LOWM_FP8_LATENT_DOWN = get_env_flag("TRTLLM_K3_LOWM_FP8_LATENT_DOWN", False)
# TRTLLM_K3_OPROJ_EPI_PUBLISH=1 (with TRTLLM_K3_OPROJ_LAMPORT=1, SM103): every attention o_proj runs on the low-M FP8
# kernel up to 32 rows and, where it holds a Lamport mailbox use, publishes the partial into the slot from the GEMM's
# epilogue (the slot contract of ``modules/kimi_k3_oproj_lamport.py``) instead of the separate
# ``k3_lamport_publish`` copy kernel. Bitwise equal to that kernel behind the same low-M GEMM. Rows above 32 keep
# DeepGEMM + the copy kernel.
_K3_OPROJ_EPI_MODE = os.environ.get("TRTLLM_K3_OPROJ_EPI_PUBLISH", "0").strip().lower()
# "arm": only the low-M o_proj GEMM (the publish stays the copy kernel): the control of the A/B.
_K3_OPROJ_EPI_PUBLISH = _K3_OPROJ_EPI_MODE in ("1", "true", "on")
_K3_OPROJ_LOWM = _K3_OPROJ_EPI_PUBLISH or _K3_OPROJ_EPI_MODE == "arm"


# TRTLLM_K3_FRONT_PRIO=1: the MoE front's critical chains run on streams at the greatest priority PyTorch offers, so the
#   block scheduler hands SMs to their pending CTAs before the shared expert's (stream priority 0): the latent chain
#   (fp8 quant, latent down-projection) and the routed experts' input quant on the MoeOutputMemset stream, and the
#   router GEMM + routing tail on a router stream that forks at the MoE entry and joins before the routed experts.
#   Graph capture records the stream priority on each kernel node, and replays honor it (a per-launch priority
#   attribute on a priority-0 stream is not relied on). No numerical change.
_K3_FRONT_PRIO = get_env_flag("TRTLLM_K3_FRONT_PRIO", False)
_K3_FRONT_STREAMS: Dict[int, Tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}


def _k3_front_streams() -> Tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """``TRTLLM_K3_FRONT_PRIO``: this device's ``(latent stream, router stream)`` at the greatest
    stream priority. Drawn together from PyTorch's stream pool, so they are distinct streams."""
    device = torch.cuda.current_device()
    streams = _K3_FRONT_STREAMS.get(device)
    if streams is None:
        greatest = torch.cuda.Stream.priority_range()[1]
        streams = (torch.cuda.Stream(priority=greatest), torch.cuda.Stream(priority=greatest))
        _K3_FRONT_STREAMS[device] = streams
    return streams

# TRTLLM_K3_MLA_LOWM_FP8=1: the MLA layers' [g|q_a|kv_a] and q_b FP8 projections (o_proj is K5's: EPI_PUBLISH) run the low-M FP8
# block-scaled split-K GEMM (k3gb/latfp8) for decode batches of at most TRTLLM_K3_MLA_LOWM_FP8_MAX_ROWS
# rows (default 8: the microbench gains at 8 rows and is neutral/negative at 16 and 32), DeepGEMM otherwise.
_K3_MLA_LOWM_FP8 = get_env_flag("TRTLLM_K3_MLA_LOWM_FP8", False)
# TRTLLM_K3_MLA_ATTN_RES_FP8=1 (needs TRTLLM_K3_ATTN_RES_FP8_OUT=1 and TRTLLM_K3_ATTN_RES_FP8_DG=1): the pre-attention
# attn_res kernel of an MLA layer also writes the FP8 1x128 input of the [g|q_a|kv_a] GEMM (DeepGEMM scale layout), so
# the separate quantize kernel disappears; bitwise the same operand as the quantize kernel produces.
_K3_MLA_ATTN_RES_FP8 = get_env_flag("TRTLLM_K3_MLA_ATTN_RES_FP8", False)
_K3_MLA_LOWM_FP8_MAX_ROWS = int(os.environ.get("TRTLLM_K3_MLA_LOWM_FP8_MAX_ROWS", "8"))


def _k3_latent_down_stream(aux_stream_dict, moe_backend: str):
    """Aux stream that overlaps the MoE latent down-projection with routing, or ``None``."""
    # CuteDSL already quantizes the MoE input on the MoeOutputMemset stream; the latent
    # down-projection runs there too, beside the routing chain.
    if not _K3_LATENT_OVERLAP or moe_backend not in ("CUTEDSL", "CUTEDSL_FC12"):
        return None
    return aux_stream_dict.get(AuxStreamType.MoeOutputMemset)


# Routed-expert MoE TP/EP split. An explicit moe_tensor_parallel_size /
# moe_expert_parallel_size pair from the user config is honored; otherwise the
# default stays EP-only (moe_ep == tp_size).
#
# Measured tradeoff for the TP override (16xGB200, TEP16, ISL 8192 / OSL
# 1024, concurrency 1, one allocation with the EP-only baseline bracketing
# the candidates): moe_tp 1 = 53.41 tok/s/user (TPOT 17.93 ms), moe_tp 4 =
# 61.59 (+15.3%, TPOT 15.54), moe_tp 8 = 61.06 (+14.3%). EP-only is
# balls-into-bins at decode -- top_k 16 over 16 EP ranks leaves the busiest
# rank ~3 experts and ~6 ranks with none, and the routed AllReduce waits for
# the busiest (per-layer routed gemm1 spans 4.1-27.4 us across the 93 layers
# purely from that draw). Splitting the intermediate makes every rank's share
# identical. 4 is the sweet spot: 8 leaves too little work per rank for the
# TRTLLM-Gen 128-wide intermediate tile, and 16 is worse still (3072/16 = 192
# is not 128-aligned, so the intermediate pads to 4096 and each rank stores
# and reads 33% more expert weight than it computes on). The win is a
# small-batch effect and fades as the batch grows (concurrency 4 measured
# +4.4%, roughly the run-to-run spread), so it stays opt-in.
if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from ...llmapi.llm_args import DecodingBaseConfig

# Identity-RoPE table positions for the MLA backends. K3 is NoPE (the table
# holds cos=1/sin=0), but the chunked-context path indexes the table by
# absolute position, so it must cover max_position_embeddings (~512MB per
# backend for the 1M-position checkpoint); a smaller table is read out of
# bounds. KIMI_K3_MLA_MAX_POSITIONS overrides the size for short-context
# deployments.
_KIMI_K3_MLA_MAX_POSITIONS_ENV = "KIMI_K3_MLA_MAX_POSITIONS"
_KIMI_K3_MLA_DERIVED_PARAM_SUFFIXES = (
    ".self_attn.mixer.k_b_proj_trans",
    ".self_attn.mixer.v_b_proj",
    ".self_attn.mixer.k_b_proj_trans_scale",
    ".self_attn.mixer.v_b_proj_scale",
    ".self_attn.mixer.k_b_proj_trans_dequant",
    ".self_attn.mixer.v_b_proj_dequant",
)

# BF16 shared/latent MLP weights are optionally quantized once after loading.
# Checkpoint-native attention FP8 is independent of this lossy conversion.
_KIMI_K3_FP8_WEIGHT_READ_MOE_MLP_ENV = "KIMI_K3_FP8_WEIGHT_READ_MOE_MLP"
# Also convert the TP-sharded shared expert (gate_up and the row-parallel down,
# whose reduction the MoE runtime then applies) to the FP8 weight read.
_KIMI_K3_FP8_WEIGHT_READ_SHARED_TP_ENV = "KIMI_K3_FP8_WEIGHT_READ_SHARED_TP"


class KimiK3MoEGate(nn.Module):
    """Kimi K3 gate weights and routing method for ``ConfigurableMoE``."""

    def __init__(
        self,
        config: Any,
        *,
        logits_gemm_dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_token
        self.num_experts = config.num_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.moe_router_activation_func = config.moe_router_activation_func
        self.num_expert_group = getattr(config, "num_expert_group", 1)
        self.topk_group = getattr(config, "topk_group", 1)
        self.moe_renormalize = config.moe_renormalize
        self.gating_dim = config.hidden_size

        assert self.moe_router_activation_func in ("sigmoid", "softmax"), (
            "K3 MoE gate supports sigmoid or softmax scoring only"
        )

        # The checkpoint stores the gate weight in bf16. Storing it in bf16
        # permits the single bf16xbf16 router GEMM while retaining fp32 output.
        weight_dtype = logits_gemm_dtype or torch.float32
        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.gating_dim), dtype=weight_dtype, device=device)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(self.num_experts, dtype=torch.float32, device=device)
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute fp32 routing logits shaped ``[num_tokens, num_experts]``."""
        hidden_2d = hidden_states.reshape(-1, self.gating_dim)
        if self.weight.dtype == torch.bfloat16 and hidden_2d.dtype == torch.bfloat16:
            return torch.ops.trtllm.dsv3_router_gemm_op(
                hidden_2d.contiguous(),
                self.weight.t(),
                bias=None,
                out_dtype=torch.float32,
            )
        return torch.nn.functional.linear(
            hidden_2d.type(torch.float32),
            self.weight.type(torch.float32),
            None,
        )

    @property
    def routing_method(self) -> DeepSeekV3MoeRoutingMethod:
        """Return the shared DeepSeek-V3 router used by ``ConfigurableMoE``."""
        if self.moe_router_activation_func != "sigmoid":
            raise ValueError("Kimi K3 ConfigurableMoE routing requires sigmoid scores.")
        if not self.moe_renormalize:
            raise ValueError(
                "Kimi K3 ConfigurableMoE routing requires top-k weight renormalization."
            )
        return _KimiK3RoutingMethod(
            top_k=self.top_k,
            n_group=self.num_expert_group,
            topk_group=self.topk_group,
            routed_scaling_factor=self.routed_scaling_factor,
            callable_e_score_correction_bias=lambda: self.e_score_correction_bias,
            is_fused=True,
        )


class _KimiK3RoutingMethod(DeepSeekV3MoeRoutingMethod):
    """DeepSeek-V3 routing that can run a router chosen per forward.

    ``KimiK3MoERuntime`` stores a ``deferred`` callable right before it calls the routed experts
    (``TRTLLM_K3_ROUTE_TAIL``); the next ``apply`` runs it once on ``logits`` instead of
    ``noaux_tc_op``. Without one, ``apply`` is DeepSeek-V3's, or ``kimi_k3_noaux_tc_kf_op``
    (``TRTLLM_K3_NOAUX_TC_KF``) on K3's routing shape.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.deferred: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None
        impl = self.routing_impl
        self._kf_route = (
            _K3_NOAUX_TC_KF
            and impl.is_fused
            and impl.top_k == 16
            and impl.n_group == 1
            and impl.topk_group == 1
            and impl.routed_scaling_factor == 1.0
            and is_sm_100f()
        )
        if _K3_NOAUX_TC_KF:
            logger.info_once(
                "TRTLLM_K3_NOAUX_TC_KF: K3 routing "
                + (
                    "runs kimi_k3_noaux_tc_kf_op"
                    if self._kf_route
                    else "keeps noaux_tc_op (needs SM10x, top_k 16, n_group 1, topk_group 1, "
                    "routed_scaling_factor 1.0)"
                ),
                key="k3_noaux_tc_kf_route",
            )

    def _kf_serves(self, logits: torch.Tensor) -> bool:
        """Whether ``kimi_k3_noaux_tc_kf_op`` routes ``logits`` (``TRTLLM_K3_NOAUX_TC_KF``)."""
        return (
            self._kf_route
            and logits.dtype == torch.float32
            and logits.dim() == 2
            and logits.shape[1] == 896
            and logits.shape[0] >= _K3_NOAUX_TC_KF_MIN_TOKENS
            and self.e_score_correction_bias.dtype == torch.float32
        )

    def apply(
        self, logits: torch.Tensor, input_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.deferred is not None:
            route, self.deferred = self.deferred, None
            return route(logits)
        if self._kf_serves(logits):
            topk_values, topk_indices = torch.ops.trtllm.kimi_k3_noaux_tc_kf_op(
                logits, self.e_score_correction_bias
            )
            return topk_indices, topk_values
        return super().apply(logits, input_ids)


class KimiK3RMSNorm(nn.Module):
    """RMSNorm matching the Kimi checkpoint implementation's rounding."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states_float = hidden_states.to(torch.float32)
        variance = hidden_states_float.pow(2).mean(-1, keepdim=True)
        hidden_states_float = hidden_states_float * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states_float.to(input_dtype)


# ---------------------------------------------------------------------------
# Config helpers.
# ---------------------------------------------------------------------------


def _get_text_config(pretrained_config: "PretrainedConfig"):
    """Return the Kimi text config, unwrapping a composite kimi_k3 config."""
    if getattr(pretrained_config, "model_type", None) == "kimi_k3" or (
        not hasattr(pretrained_config, "linear_attn_config")
        and hasattr(pretrained_config, "text_config")
    ):
        return pretrained_config.text_config
    return pretrained_config


def _is_kda_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["kda_layers"]


def _is_mla_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["full_attn_layers"]


# ---------------------------------------------------------------------------
# attn_res: per-token snapshot mixing (HF `_apply_attn_res`).
# ---------------------------------------------------------------------------


KIMI_K3_AUX_ATTN_RES_STREAM_ENV = "KIMI_K3_AUX_ATTN_RES_STREAM"
"""Which residual-stream value the DFlash/DSpark hidden-state tap captures.

``1`` (default) captures the pre-norm attn_res mixture -- the value the next
consumer actually reads. ``0`` captures the raw running prefix sum instead.

Both conventions exist in the wild and a drafter distilled against one scores
lower on the other with nothing raised, so this is a property of the DRAFTER
checkpoint, not a performance knob. SGLang (and therefore RadixArk/Kimi-K3-DSpark)
uses the mixture: ``kimi_k3.py _dspark_capture_stream`` -> ``attn_residual.py
aggregate_stream``. vLLM implements both and defaults to the prefix
(``VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0``, ``models/kimi_k3/nvidia/model.py
_capture_aux_hidden_stream``), which is what a TorchSpec-distilled drafter may
have been trained against. Measured cost of getting it wrong on K3 + RadixArk:
AR 71.4% -> 66.9%.

Per-checkpoint measurements on K3, GSM8K AL, n=200, TEP8:

===================  ==================  ============  ======
drafter              stream (default 1)  prefix (0)    delta
===================  ==================  ============  ======
RadixArk (GQA)       71.8%               --            --
Inferact (MLA)       65.7%               66.6%         +0.9pt
===================  ==================  ============  ======

So the default is right for RadixArk. For Inferact the prefix convention
matches its vLLM/TorchSpec lineage and measures better, but +0.9pt at n=200 is
inside this harness's noise band (it treats RadixArk's own 71-73% spread as
noise), so this is a direction, not a settled requirement -- unlike the 4.5pt
RadixArk case above, which was unambiguous. Both Inferact acc_len values (5.60
and 5.66) sit on its model card's 5.64, so neither convention is grossly wrong
for it.

Deriving this from checkpoint metadata is not possible today: neither published
drafter's config records which capture convention it was distilled against."""

_AUX_ATTN_RES_STREAM_ENABLED = os.environ.get(KIMI_K3_AUX_ATTN_RES_STREAM_ENV, "1") == "1"

KIMI_K3_FUSED_ATTN_RES_ENV = "KIMI_K3_FUSED_ATTN_RES"
"""Set to ``0`` to run attention-residual as the exact fp32 reference.

Two states, not three: either the fused ops are used -- selection and the
trailing RMSNorm together, and the residual add too where the call site has one
-- or nothing is fused and ``_apply_attn_res`` computes the reference in fp32.

There used to be a middle state, ``KIMI_K3_FUSED_ATTN_RES_NORM=0``, which kept
``trtllm::attn_res_fwd`` and ran the RMSNorm as a separate PyTorch module. It
existed to A/B the norm fusion when that fusion was new; that question is
answered and the fusion is the default. It is removed rather than kept, because
by now it was actively misleading: the persistent op instantiates
``HAS_OUTPUT_NORM=true`` only, so under the ``split`` and ``persistent``
topologies setting it to 0 did not give "persistent without the fused norm", it
silently fell all the way back to ``per_token``.

When this is ``0``, ``KIMI_K3_ATTN_RES_TOPOLOGY``,
``KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS`` and ``TRTLLM_K3_ATTN_RES_PDL`` have no
effect: no fused op is reached, so there is no topology to pick, no ceiling to
compare against, and neither the PDL kernels nor the deferred MoE residual
update run."""

_FUSED_ATTN_RES_ENABLED = os.environ.get(KIMI_K3_FUSED_ATTN_RES_ENV, "1") == "1"

KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS_ENV = "KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS"
"""Largest per-rank token count the fused epilogue is taken for.

Under attention-DP this is a concurrency ceiling divided by the DP degree: at
DEP16, 32 tokens per rank is concurrency 512, and the production max_batch_size
is 32 anyway. The default is the top of the measured range rather than a limit
of the kernel, which will launch for any token count -- past 32 there is simply
no measurement, and the split-K variant is already spilling into a second wave
there (256 CTAs against 212 SMs), so the trend is not safe to extrapolate.

The default follows KIMI_K3_ATTN_RES_TOPOLOGY rather than being a constant: 1
when the port is off, which is the pre-existing decode-only gate, and 32 when
it is on. Setting this explicitly overrides both.

Exposed as an environment variable so an A/B can hold the tree, the .so and the
image fixed and vary only this. Read at import, so CUDA-graph capture and replay
cannot disagree about it.
"""


def _read_fused_attn_res_max_tokens() -> int:
    """Resolved after the topology, because its default follows it.

    With the port off -- the default -- the ceiling is 1, which is exactly the
    pre-existing gate: the fused epilogue is taken at the single-token decode
    shape and nowhere else. Enabling the port raises it to 32, the top of the
    measured range.

    Tying the two together is the point. A ceiling of 32 under a topology of
    per_token would leave the shapes in 1 < M <= 32 quietly using the fused
    add+RMSNorm ops while the feature reads as disabled, so "off" would not mean
    "unchanged" -- and those shapes are the ones the end-to-end evidence covers
    least: the two 8k1k ABBAs that measured exactly this change sit inside a
    12-26% within-arm spread and neither show a gain nor rule out a regression.
    """
    default = "1" if _ATTN_RES_TOPOLOGY == "per_token" else "32"
    raw = os.environ.get(KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS_ENV, default)
    try:
        value = int(raw)
    except ValueError:
        # Failing loudly matters more than usual here: a mistyped A/B arm that
        # silently fell back to the default would measure the candidate twice
        # and report no difference.
        raise ValueError(
            f"{KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS_ENV} must be a positive integer, got {raw!r}"
        ) from None
    if value < 1:
        raise ValueError(f"{KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS_ENV} must be >= 1, got {value}")
    return value


KIMI_K3_ATTN_RES_TOPOLOGY_ENV = "KIMI_K3_ATTN_RES_TOPOLOGY"
"""Which fused attention-residual kernel topology to use.

Two implementations of the same fusion now exist, and they are good at opposite
ends of the token count:

  ``per_token``   one CTA (N<=4) or one 8-CTA cluster (N>=5) per token. Wins
                  when tokens are scarce enough that the machine is not full.
  ``persistent``  one CTA per SM looping over tokens, so the score projection is
                  loaded once per CTA rather than once per token.

``per_token`` is the small-token path. ``persistent`` is the large-token path.
Neither result is published here.

A third value, ``split``, routes by token count instead of picking one kernel
for the whole run: at or below ``KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS`` tokens the
per-token kernels, above it the persistent one. That is the policy the two
measurements above imply, and it is the only mode in which both fused paths are
reachable in a single process.

``split`` is deliberately one threshold and not a tuned table. The threshold is
the production ``max_batch_size``, which makes it the prefill/decode boundary
rather than a fitted constant: at most ``max_batch_size`` tokens can be in
flight one-per-request, so anything above it is several tokens of one sequence.
That is a fact about the deployment, not about a particular SM count, so it does
not need re-measuring per machine.

Resisting the alternative on purpose: the kernel sweep does show a crossover
that moves with N, and following it leads to a per-(N, token-count) lookup
table. SGLang has one -- ``_TMA_BEST_CONFIG`` in
``python/sglang/kernels/ops/kimi_k3/attn_res.py``, eight entries plus a
``num_tokens < 128`` special case -- and it went through a two-kernel selector
before deleting it. A table has to be re-measured whenever the SM count, the
candidate-count distribution, or the tile constants move, and nothing tells you
when it has gone stale. One number tied to a deployment parameter does not.

The default is ``per_token``, i.e. off: the ported kernel is not used at any
shape, and the behaviour is what shipped before this branch. Enabling it is
``KIMI_K3_ATTN_RES_TOPOLOGY=1``, which resolves to ``split`` -- the persistent
kernel above ``KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS`` tokens, the per-token
kernels at or below. In deployment terms that is persistent for prefill and
per-token for decode.

Off by default because the persistent path is not uniformly safe across
checkpoints. One MoE backend showed a context-phase regression that another
did not, so a single default is the wrong choice.

Enabling it selects ``split`` rather than ``persistent`` because that is the
strictly smaller change. Below the threshold it is byte-for-byte the previous
behaviour, so the only shapes that move are the ones the persistent kernel
exists for. ``persistent`` would additionally change decode.

The regression, where it appears, is downstream of this kernel in the MoE
backend. ``split`` leaves decode on the previously shipped path.

Read at import, so CUDA-graph capture and replay cannot disagree about it.
"""

_ATTN_RES_TOPOLOGIES = ("per_token", "persistent", "split")

# Turning the port on should not require knowing which of the three topologies
# is the right one. "1" is the policy this branch measured -- persistent at
# prefill, per-token at decode -- so enabling the feature and choosing the
# policy are the same action, through one variable rather than two.
_ATTN_RES_TOPOLOGY_ON = ("1", "on", "true")


def _read_attn_res_topology() -> str:
    """Default off. The persistent kernel is opt-in on this branch.

    ``per_token`` is what shipped before the port, so the default changes no
    behaviour for anyone who does not ask for it. The persistent path is not
    uniformly safe across checkpoints; see the module docstring above.

    Enabling it is ``=1``, which resolves to ``split``. The two named
    topologies stay available for measurement: ``persistent`` uses the ported
    kernel at every shape, ``per_token`` at none.
    """
    raw = os.environ.get(KIMI_K3_ATTN_RES_TOPOLOGY_ENV, "per_token")
    if raw.lower() in _ATTN_RES_TOPOLOGY_ON:
        return "split"
    if raw not in _ATTN_RES_TOPOLOGIES:
        # Loudly, for the same reason as the token ceiling: a mistyped A/B arm
        # that silently fell back to the default would measure one side twice.
        raise ValueError(
            f"{KIMI_K3_ATTN_RES_TOPOLOGY_ENV} must be one of "
            f"{_ATTN_RES_TOPOLOGIES} or one of {_ATTN_RES_TOPOLOGY_ON} "
            f"(which means 'split'), got {raw!r}"
        )
    return raw


_ATTN_RES_TOPOLOGY = _read_attn_res_topology()
_FUSED_ATTN_RES_MAX_TOKENS = _read_fused_attn_res_max_tokens()


def _persistent_attn_res_applicable(M: int, H: int, N: int) -> bool:
    """Shape gate for the persistent kernel.

    Note what is absent: a token ceiling. The persistent grid is sized by the SM
    count, not by the token count, so prefill is the case it exists for.
    """
    del M  # deliberately unused; see above
    return H == 7168 and 2 <= N <= 9


def _use_persistent_attn_res(M: int, H: int, N: int) -> bool:
    """Pick between the two fused kernels for this call site.

    ``split`` routes by token count, which is the only thing this layer can see
    and, as it happens, the thing that should decide. "Prefill" and "decode" are
    not available here and would be the wrong question anyway: chunked prefill
    produces intermediate token counts, a single forward can mix context and
    generation requests, and whether the two phases even run in separate
    processes is a deployment choice. A token-count threshold covers all three
    cases with one rule.

    One comparison against one constant, on purpose. The constant is the
    existing ``_FUSED_ATTN_RES_MAX_TOKENS``, i.e. the production
    ``max_batch_size``: at most that many tokens can be in flight one per
    request, so above it the batch is several tokens of one sequence. Today the
    gate means "above this, give up and run unfused"; under ``split`` it means
    "above this, switch topology".

    Note the two gates here are different kinds of thing.
    ``_persistent_attn_res_applicable`` is a capability gate -- the kernel is
    only instantiated for those shapes, so it tracks the code and never needs
    re-measuring. The token count is the only performance decision, and it stays
    a single number rather than a per-(N, tokens) table; see the module constant
    for why that trade is made deliberately.

    Shapes the persistent kernel does not implement (N outside [2, 9], H other
    than 7168) fall through to the caller's existing gate and land on the
    unfused path, exactly as they do today.
    """
    if not _persistent_attn_res_applicable(M, H, N):
        return False
    if _ATTN_RES_TOPOLOGY == "persistent":
        return True
    return _ATTN_RES_TOPOLOGY == "split" and M > _FUSED_ATTN_RES_MAX_TOKENS


# Token limit of trtllm::attn_res_fwd (cpp/tensorrt_llm/thop/attnResOp.cpp).
_ATTN_RES_OP_MAX_TOKENS = 16384


def _apply_attn_res_fused(
    prefix_sum: torch.Tensor, block_residual: torch.Tensor, proj: nn.Linear, norm: KimiK3RMSNorm
) -> Optional[torch.Tensor]:
    """Fused attn_res via the in-tree ``trtllm::attn_res_fwd`` op.

    Returns ``None`` when the call falls outside the fused kernel's
    contract (dtype/shape/arch) so the caller can use the exact fp32 reference
    instead. ``block_residual`` is kept in the kernel-native ``[K, M, H]``
    layout. Candidate order matches the reference: snapshots first, the
    running prefix sum last.
    """
    if (
        prefix_sum.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not block_residual.is_cuda
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    if K + 1 > 12 or not (4096 <= H <= 8192 and H % 1024 == 0):
        return None
    try:
        attn_res_op = torch.ops.trtllm.attn_res_fwd
    except (AttributeError, RuntimeError):
        return None
    proj_w = proj.weight.reshape(-1).to(torch.bfloat16).contiguous()
    norm_w = norm.weight.to(torch.bfloat16).contiguous()

    def run(prefix, block):
        t = prefix.shape[0]
        output, _rsigma, _probs, _logits = attn_res_op(
            prefix.reshape(t, 1, H).contiguous(),
            block.reshape(K, t, 1, H).contiguous(),
            proj_w,
            norm_w,
            float(norm.eps),
        )
        return output.reshape(t, H)

    if M <= _ATTN_RES_OP_MAX_TOKENS:
        return run(prefix_sum, block_residual)
    # The op takes at most _ATTN_RES_OP_MAX_TOKENS tokens per call and is
    # per-token, so longer prefill chunks run in slices; the fp32 reference
    # below would otherwise cost seconds per iteration at 24k+ tokens.
    out = torch.empty_like(prefix_sum)
    for lo in range(0, M, _ATTN_RES_OP_MAX_TOKENS):
        hi = min(M, lo + _ATTN_RES_OP_MAX_TOKENS)
        out[lo:hi] = run(prefix_sum[lo:hi], block_residual[:, lo:hi])
    return out


def _rms_norm_eps(norm: nn.Module) -> float:
    if hasattr(norm, "eps"):
        return float(norm.eps)
    return float(norm.variance_epsilon)


def _note_attn_res_fusion(site: str, fused: bool, M: int, H: int, N: int) -> None:
    """Report whether the fused path was actually reached, once per shape.

    ``_FUSED_ATTN_RES_ENABLED`` only says the feature is switched on. It does
    not say the shape gate below let the call through, and a rejected call
    looks exactly like a disabled one in the logs. Under attention-DP the
    per-rank token count decides it, so one job can fuse at low concurrency and
    fall back at high concurrency -- without this line, a benchmark that shows
    no change is indistinguishable from one that never ran the kernel.
    """
    logger.info_once(
        f"Kimi K3 attn-res fusion [{site}]: "
        f"{'FUSED' if fused else 'fallback'} (M={M}, H={H}, N={N})",
        key=f"kimi_k3_attn_res_fusion_{site}_{fused}_{M}_{H}_{N}",
    )


# TRTLLM_K3_ATTN_RES_PDL=1: up to TRTLLM_K3_ATTN_RES_PDL_MAX_M tokens, the fused attn_res(+add)
# +RMSNorm runs as trtllm::k3_attn_res_(add_)rmsnorm (cute_dsl_kernels/blackwell/k3_attn_res.py):
# a CTA cluster per token that loads the weights and snapshot rows and reduces their statistics
# before griddepcontrol.wait, i.e. under the kernel in front of it. It takes precedence over the
# persistent topology at those token counts. The updated prefix sum is bit-identical; the
# normalized output can differ from the C++ per-token kernels by one BF16 rounding step in a small
# fraction of the elements (TRTLLM_K3_ATTN_RES_PDL_EXACT=1 selects a slower, bit-identical variant).
# TRTLLM_K3_ATTN_RES_PDL=2 also leaves the MoE residual update residual + bf16(routed + shared)
# of the BF16-add path (kimi_k3_moe_residual) to the next layer's pre-attention mix, which
# computes it bit-identically (trtllm::k3_attn_res_moe_add_rmsnorm) behind the latent-up GEMM.
_K3_ATTN_RES_PDL_MODE = os.environ.get("TRTLLM_K3_ATTN_RES_PDL", "0")
if _K3_ATTN_RES_PDL_MODE not in ("0", "1", "2"):
    raise ValueError(f"TRTLLM_K3_ATTN_RES_PDL must be 0, 1 or 2, got {_K3_ATTN_RES_PDL_MODE!r}")
# KIMI_K3_FUSED_ATTN_RES=0 switches every PDL and FP8-output path off, as it does the BF16 dispatch.
_K3_ATTN_RES_PDL = _K3_ATTN_RES_PDL_MODE != "0" and _FUSED_ATTN_RES_ENABLED
_K3_ATTN_RES_PDL_MAX_M = int(os.environ.get("TRTLLM_K3_ATTN_RES_PDL_MAX_M", "64"))
# TRTLLM_K3_ATTN_RES_FP8_OUT=1 (needs TRTLLM_K3_ATTN_RES_PDL=1|2): where the pre-attention mix
# feeds an FP8 block-scale GEMM that takes a prequantized input -- the KDA q|k|v|g projection of a
# speculative-verification batch -- the PDL kernel also writes that GEMM's FP8 1x128 activation
# (R128c4 UE8M0 scales), bit-identical to the GEMM's own quantize kernel, which is then skipped.
# Output-identical by construction.
# TRTLLM_K3_ATTN_RES_FP8_OUT_POST=1 does the same for the post-attention mix and the FP8
# weight-read latent-down projection. Off by default: it pays only when the latent-down leg of the
# MoE entry is the critical one, and the router leg beside it is as long.
_K3_ATTN_RES_FP8_OUT_REQUESTED = get_env_flag("TRTLLM_K3_ATTN_RES_FP8_OUT", False)
_K3_ATTN_RES_FP8_OUT_POST_REQUESTED = get_env_flag("TRTLLM_K3_ATTN_RES_FP8_OUT_POST", False)
_K3_ATTN_RES_FP8_OUT = _K3_ATTN_RES_FP8_OUT_REQUESTED and _K3_ATTN_RES_PDL
_K3_ATTN_RES_FP8_OUT_POST = _K3_ATTN_RES_FP8_OUT_POST_REQUESTED and _K3_ATTN_RES_PDL

# TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE=1: the same two fusions where the persistent C++ kernel runs
# (KIMI_K3_ATTN_RES_TOPOLOGY=1 above KIMI_K3_FUSED_ATTN_RES_MAX_TOKENS, and above
# TRTLLM_K3_ATTN_RES_PDL_MAX_M when the PDL kernels are on): the next layer's pre-attention mix
# folds the MoE residual update residual + bf16(routed + shared) (deferred by
# TRTLLM_K3_FUSE_MOE_RESIDUAL=1), and writes the FP8 1x128 R128c4 input of the KDA q|k|v|g
# projection in its epilogue, so the residual-add and quantize launches go away. The op,
# trtllm::attn_res_persistent_ext_fwd, is bit-identical to the launches it replaces (the persistent
# kernel, the Triton residual add and fp8_quantize_1x128_cutedsl_ue8m0) for finite inputs. It is in
# images built with it; otherwise TRTLLM_K3_ATTN_RES_EXT_LIB names a standalone build of it.
# TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE_MAX_TOKENS (default 1024) caps it to decode token counts.
_K3_ATTN_RES_PERSISTENT_FUSE = (
    get_env_flag("TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE", False) and _FUSED_ATTN_RES_ENABLED
)
_K3_ATTN_RES_PERSISTENT_FUSE_MAX_TOKENS = int(
    os.environ.get("TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE_MAX_TOKENS", "1024")
)
# TRTLLM_K3_ATTN_RES_POST_FP8 (default on; inert without TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE=1): where
# the persistent kernel runs the post-attention mix of a MoE layer (DEP16 decode; the PDL kernels
# serve the TP8 rows below TRTLLM_K3_ATTN_RES_PDL_MAX_M), the same launch also writes the FP8 1x128
# R128c4 input of the FP8 latent-down projection in its epilogue
# (trtllm::attn_res_persistent_ext_fwd, bit-identical to the persistent mix followed by
# fp8_quantize_1x128_cutedsl_ue8m0), and the MoE skips its own quantize launch. The latent-down leg
# of the MoE entry is the longer of its two parallel legs at DEP16. The generated attn_res kernel
# (TRTLLM_K3_ATTN_RES_KF) keeps the plain mixes it serves, so those calls take no FP8 epilogue.
# TRTLLM_K3_ATTN_RES_POST_FP8_MIN_TOKENS (default 0) raises the smallest token count that takes it.
_K3_ATTN_RES_POST_FP8 = get_env_flag("TRTLLM_K3_ATTN_RES_POST_FP8", True)
_K3_ATTN_RES_POST_FP8_MIN_TOKENS = int(
    os.environ.get("TRTLLM_K3_ATTN_RES_POST_FP8_MIN_TOKENS", "0")
)
_K3_ATTN_RES_EXT_LIB_ENV = "TRTLLM_K3_ATTN_RES_EXT_LIB"
_ATTN_RES_EXT_OP = None


def _attn_res_persistent_ext_op():
    """``trtllm::attn_res_persistent_ext_fwd``, else loaded from TRTLLM_K3_ATTN_RES_EXT_LIB."""
    global _ATTN_RES_EXT_OP
    if _ATTN_RES_EXT_OP is not None:
        return _ATTN_RES_EXT_OP
    lib = os.environ.get(_K3_ATTN_RES_EXT_LIB_ENV, "")
    try:
        _ATTN_RES_EXT_OP = torch.ops.trtllm.attn_res_persistent_ext_fwd
        if lib:
            logger.info(
                "Kimi K3 attn_res persistent ext op: built into this image, "
                f"{_K3_ATTN_RES_EXT_LIB_ENV} ignored"
            )
        return _ATTN_RES_EXT_OP
    except (AttributeError, RuntimeError):
        pass
    if not lib:
        raise RuntimeError(
            "TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE=1 needs trtllm::attn_res_persistent_ext_fwd: an "
            f"image built with it, or {_K3_ATTN_RES_EXT_LIB_ENV}=<path of its standalone library>"
        )
    torch.ops.load_library(lib)
    _ATTN_RES_EXT_OP = torch.ops.trtllm.attn_res_persistent_ext_fwd
    logger.info(f"Kimi K3 attn_res persistent ext op loaded from {lib}")
    return _ATTN_RES_EXT_OP


def _check_attn_res_fp8_flags() -> None:
    """Fail at model build (not at import) on an FP8-output switch without the PDL kernels."""
    if _K3_ATTN_RES_PDL_MODE == "0" and (
        _K3_ATTN_RES_FP8_OUT_REQUESTED or _K3_ATTN_RES_FP8_OUT_POST_REQUESTED
    ):
        raise ValueError(
            "TRTLLM_K3_ATTN_RES_FP8_OUT / TRTLLM_K3_ATTN_RES_FP8_OUT_POST need "
            "TRTLLM_K3_ATTN_RES_PDL=1 or 2"
        )
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    if k3_attn_res.SF_DEEPGEMM:
        # The FP8 output's scales are DeepGEMM's packed layout: only the SM100/103 DeepGEMM
        # consumers (_latent_down) read it; the C++ persistent kernel and the Rubin GEMMs use R128c4.
        if _K3_ATTN_RES_PERSISTENT_FUSE:
            raise ValueError(
                "TRTLLM_K3_ATTN_RES_FP8_DG writes DeepGEMM-layout scales, which the persistent "
                "attn_res kernel (TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE) does not: unset one of "
                "them"
            )
        if _rubin_mxfp8_is_available():
            raise ValueError(
                "TRTLLM_K3_ATTN_RES_FP8_DG is for SM100/103 (DeepGEMM); the Rubin GEMMs read "
                "R128c4 scales"
            )
        logger.info_once(
            "Kimi K3 attn_res FP8 output: DeepGEMM-layout scales (TRTLLM_K3_ATTN_RES_FP8_DG=1); "
            f"post-attention FP8 hand-off to latent-down: {bool(_K3_ATTN_RES_FP8_OUT_POST)}",
            key="kimi_k3_attn_res_fp8_dg",
        )
    if _K3_ATTN_RES_PERSISTENT_FUSE:
        if _ATTN_RES_TOPOLOGY == "per_token":
            raise ValueError(
                "TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE=1 needs the persistent attn_res kernel "
                "(KIMI_K3_ATTN_RES_TOPOLOGY=1 or persistent)"
            )
        _attn_res_persistent_ext_op()  # resolve (and load) before any CUDA graph capture
        if not _K3_FUSE_MOE_RESIDUAL:
            logger.warning(
                "TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE=1 without TRTLLM_K3_FUSE_MOE_RESIDUAL=1: the "
                "MoE residual update is not deferred, only the FP8 output is fused"
            )


def _persistent_fuse_applies(num_tokens: int, num_candidates: int) -> bool:
    """Whether TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE serves a mix of this shape: where the persistent
    kernel runs today and the PDL kernels do not, within the extension's int candidate stride.
    Off while torch.compile traces (the op has no fake kernel), like the MoE residual deferral."""
    if not _K3_ATTN_RES_PERSISTENT_FUSE or num_tokens > _K3_ATTN_RES_PERSISTENT_FUSE_MAX_TOKENS:
        return False
    if torch.compiler.is_compiling():
        return False
    if _K3_ATTN_RES_PDL and num_tokens <= _K3_ATTN_RES_PDL_MAX_M:
        return False
    return _use_persistent_attn_res(num_tokens, 7168, num_candidates)


def _post_fp8_persistent_applies(num_tokens: int, num_candidates: int) -> bool:
    """Whether a post-attention mix of this shape writes the MoE latent-down FP8 input in the
    persistent kernel's epilogue (TRTLLM_K3_ATTN_RES_POST_FP8): the single place that decides.
    Where the generated attn_res kernel serves the plain mix it keeps it (see the flag's comment)."""
    if not _K3_ATTN_RES_POST_FP8 or num_tokens < _K3_ATTN_RES_POST_FP8_MIN_TOKENS:
        return False
    if _K3_ATTN_RES_KF and num_tokens <= _K3_ATTN_RES_KF_MAX_M:
        return False
    return _persistent_fuse_applies(num_tokens, num_candidates)


# TRTLLM_K3_ATTN_RES_KF=1: a generated attn_res + RMSNorm kernel (trtllm::attn_res_kf_fwd) takes
# the plain mixes (no MoE residual fold, no FP8 output) that the persistent kernel runs, up to
# TRTLLM_K3_ATTN_RES_KF_MAX_M tokens (default 84). At TP8 that is the post-attention mix above
# TRTLLM_K3_ATTN_RES_PDL_MAX_M: one row per 7-CTA cluster instead of the persistent grid. NOT
# bit-identical to the persistent kernel (both keep the mix in FP32 and round once, in a different
# reduction order): a small fraction of the output elements differ, none by more than one BF16 ulp
# or 2^-8 of the row RMS; the updated prefix sum is bit-identical. Needs an image built with
# cpp/tensorrt_llm/thop/attnResKfOp.cpp.
_K3_ATTN_RES_KF = get_env_flag("TRTLLM_K3_ATTN_RES_KF", False) and _FUSED_ATTN_RES_ENABLED
_K3_ATTN_RES_KF_MAX_M = int(os.environ.get("TRTLLM_K3_ATTN_RES_KF_MAX_M", "84"))
_K3_ATTN_RES_KF_ALIGNMENT = 32  # the op's 32-byte row accesses


def _check_attn_res_kf_flag() -> None:
    """Fail at model build on TRTLLM_K3_ATTN_RES_KF=1 where it could never apply."""
    if not _K3_ATTN_RES_KF:
        return
    if _ATTN_RES_TOPOLOGY == "per_token":
        raise ValueError(
            "TRTLLM_K3_ATTN_RES_KF=1 replaces the persistent attn_res kernel "
            "(KIMI_K3_ATTN_RES_TOPOLOGY=1 or persistent)"
        )
    try:
        torch.ops.trtllm.attn_res_kf_fwd
    except (AttributeError, RuntimeError) as err:
        raise RuntimeError(
            "TRTLLM_K3_ATTN_RES_KF=1 needs trtllm::attn_res_kf_fwd "
            "(an image built with cpp/tensorrt_llm/thop/attnResKfOp.cpp)"
        ) from err


def _k3_attn_res_kf(
    prefix_sum: torch.Tensor,
    addend: Optional[torch.Tensor],
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """TRTLLM_K3_ATTN_RES_KF: ``(updated prefix sum, output)`` of a mix the persistent kernel would run,
    from trtllm::attn_res_kf_fwd; ``None`` above TRTLLM_K3_ATTN_RES_KF_MAX_M tokens, for shapes or
    layouts the op does not take, and while torch.compile traces (the op has no fake kernel)."""
    if not _K3_ATTN_RES_KF or torch.compiler.is_compiling():
        return None
    M, H = prefix_sum.shape
    if M > _K3_ATTN_RES_KF_MAX_M or H != 7168 or not 1 <= block_residual.shape[0] <= 8:
        return None
    rows = (prefix_sum, block_residual) if addend is None else (prefix_sum, addend, block_residual)
    if any(not t.is_contiguous() or t.data_ptr() % _K3_ATTN_RES_KF_ALIGNMENT for t in rows):
        return None
    return torch.ops.trtllm.attn_res_kf_fwd(
        prefix_sum,
        addend,
        block_residual,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.eps),
        _rms_norm_eps(output_norm),
    )


class _Fp8Activation(NamedTuple):
    """An FP8 1x128 block-scale GEMM input: E4M3 ``[M, K]`` codes and R128c4 UE8M0 scales."""

    act: torch.Tensor
    scale: torch.Tensor


class _DeferredMoEResidual(NamedTuple):
    """A MoE layer's ``residual + bf16(routed + shared)`` that the next layer fuses or materializes."""

    residual: torch.Tensor
    routed: torch.Tensor
    shared: torch.Tensor

    def materialize(self) -> torch.Tensor:
        from ..modules.kimi_k3_moe_residual import _fused_moe_residual_add

        return _fused_moe_residual_add(self.routed, self.shared, self.residual)


def _moe_residual_max_rows() -> Optional[int]:
    """Row cap of the fused MoE residual add: none under TRTLLM_K3_FUSE_MOE_RESIDUAL_CTX."""
    return None if _K3_FUSE_MOE_RESIDUAL_CTX else _MOE_RESIDUAL_MAX_FUSED_ROWS


def _defer_moe_residual(num_tokens: int) -> bool:
    """Whether a MoE layer leaves its BF16 residual update to the next layer.

    PDL mode 2 up to TRTLLM_K3_ATTN_RES_PDL_MAX_M tokens; TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE where
    the persistent kernel runs (the next layer's candidate count is not known here; a mix that
    cannot fold the update materializes it, bit-identically).
    """
    if _K3_ATTN_RES_PDL and _K3_ATTN_RES_PDL_MODE == "2" and num_tokens <= _K3_ATTN_RES_PDL_MAX_M:
        return True
    return _persistent_fuse_applies(num_tokens, 2)


def _materialize_prefix_sum(hidden_states):
    if isinstance(hidden_states, _DeferredMoEResidual):
        return hidden_states.materialize()
    return hidden_states


def _k3_attn_res_pdl(
    prefix_sum: torch.Tensor,
    addend: Optional[torch.Tensor],
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
):
    """``trtllm::k3_attn_res_(add_)rmsnorm`` when enabled and applicable, else ``None``."""
    if not _K3_ATTN_RES_PDL or prefix_sum.shape[0] > _K3_ATTN_RES_PDL_MAX_M:
        return None
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    weights = (proj.weight.reshape(-1), norm.weight, output_norm.weight)
    addends = () if addend is None else (addend,)
    if not k3_attn_res.can_use_k3_attn_res(prefix_sum, addends, block_residual, *weights):
        return None
    eps = float(norm.eps)
    out_eps = _rms_norm_eps(output_norm)
    if addend is None:
        return torch.ops.trtllm.k3_attn_res_rmsnorm(
            prefix_sum, block_residual, *weights, eps, out_eps
        )
    return torch.ops.trtllm.k3_attn_res_add_rmsnorm(
        prefix_sum, addend, block_residual, *weights, eps, out_eps
    )


def _k3_attn_res_fp8(
    prefix_sum: torch.Tensor,
    addend: Optional[torch.Tensor],
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[Optional[torch.Tensor], torch.Tensor, _Fp8Activation]]:
    """``(updated prefix or None, normed mix, its FP8 1x128 activation)`` or ``None``.

    The FP8-output twin of :func:`_k3_attn_res_pdl` (the caller checks its FP8-output switch): the same kernel,
    so ``updated`` and the normalized mix are bit-identical to that path; ``None`` wherever it would
    not be taken, and the caller then runs the BF16-output dispatch.
    """
    if not _K3_ATTN_RES_PDL or prefix_sum.shape[0] > _K3_ATTN_RES_PDL_MAX_M:
        return None
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    weights = (proj.weight.reshape(-1), norm.weight, output_norm.weight)
    addends = () if addend is None else (addend,)
    if not k3_attn_res.can_use_k3_attn_res(prefix_sum, addends, block_residual, *weights):
        return None
    M, H = prefix_sum.shape
    eps = float(norm.eps)
    out_eps = _rms_norm_eps(output_norm)
    if addend is None:
        _note_attn_res_fusion("attn_res+norm/pdl+fp8", True, M, H, int(block_residual.shape[0]) + 1)
        normed, act, scale = torch.ops.trtllm.k3_attn_res_rmsnorm_fp8(
            prefix_sum, block_residual, *weights, eps, out_eps
        )
        return None, normed, _Fp8Activation(act, scale)
    _note_attn_res_fusion("add+attn_res+norm/pdl+fp8", True, M, H, int(block_residual.shape[0]) + 1)
    updated, normed, act, scale = torch.ops.trtllm.k3_attn_res_add_rmsnorm_fp8(
        prefix_sum, addend, block_residual, *weights, eps, out_eps
    )
    return updated, normed, _Fp8Activation(act, scale)


def _k3_attn_res_moe_add_fp8(
    deferred: _DeferredMoEResidual,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, _Fp8Activation]]:
    """``(prefix, normed mix, FP8 activation)`` of a deferred MoE residual update, or ``None``.

    The FP8-output twin of :func:`_k3_attn_res_pdl_moe_add` (TRTLLM_K3_ATTN_RES_FP8_OUT).
    """
    residual, routed, shared = deferred
    if not _K3_ATTN_RES_PDL or residual.shape[0] > _K3_ATTN_RES_PDL_MAX_M:
        return None
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    weights = (proj.weight.reshape(-1), norm.weight, output_norm.weight)
    if not k3_attn_res.can_use_k3_attn_res(residual, (routed, shared), block_residual, *weights):
        return None
    M, H = residual.shape
    _note_attn_res_fusion(
        "moe_add+attn_res+norm/pdl+fp8", True, M, H, int(block_residual.shape[0]) + 1
    )
    prefix, normed, act, scale = torch.ops.trtllm.k3_attn_res_moe_add_rmsnorm_fp8(
        residual,
        routed,
        shared,
        block_residual,
        *weights,
        float(norm.eps),
        _rms_norm_eps(output_norm),
    )
    return prefix, normed, _Fp8Activation(act, scale)


def _k3_attn_res_persistent_ext(
    prefix_sum: torch.Tensor,
    deferred: Optional[_DeferredMoEResidual],
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
    fp8: bool,
    addend: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[_Fp8Activation]]]:
    """``(prefix sum, normed mix, FP8 1x128 activation or None)`` of a mix from
    ``trtllm::attn_res_persistent_ext_fwd`` (TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE), or ``None`` where
    it does not apply; the caller then takes its existing path.

    With ``deferred`` the mix folds that MoE residual update (``prefix_sum`` is ignored); with
    ``addend`` it is the post-attention mix of ``prefix_sum + addend`` (the updated prefix sum is
    ``bf16(prefix_sum + addend)``); without either the prefix sum is mixed as is and only ``fp8``
    makes this worth a call, and the returned prefix sum is ``prefix_sum`` itself.
    """
    assert deferred is None or addend is None
    residual = deferred.residual if deferred is not None else prefix_sum
    if residual.dtype is not torch.bfloat16 or not residual.is_cuda or residual.dim() != 2:
        return None
    M, H = residual.shape
    N = int(block_residual.shape[0]) + 1
    if H != 7168 or not _persistent_fuse_applies(M, N):
        return None
    site = "moe_add+" if deferred is not None else ("add+" if addend is not None else "")
    site += "attn_res+norm/persistent" + ("+fp8" if fp8 else "")
    addends = () if deferred is None else (deferred.routed, deferred.shared)
    if addend is not None:
        addends = (addend,)
    if any(a.shape != residual.shape or a.dtype is not torch.bfloat16 for a in addends):
        _note_attn_res_fusion(site, False, M, H, N)
        return None
    residual = residual.contiguous()
    addends = tuple(a.contiguous() for a in addends)
    block_residual = block_residual.contiguous()
    if any(t.data_ptr() % 16 for t in (residual, *addends, block_residual)):
        # The kernel loads rows with TMA, which needs 16-byte aligned sources. The caller takes its
        # existing path (materializing a deferred update with the same add): same result.
        _note_attn_res_fusion(site, False, M, H, N)
        return None
    _note_attn_res_fusion(site, True, M, H, N)
    updated, normed, act, scale = _attn_res_persistent_ext_op()(
        residual,
        addends[0] if addends else None,
        addends[1] if len(addends) > 1 else None,
        block_residual,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.eps),
        _rms_norm_eps(output_norm),
        fp8,
    )
    return updated, normed, (_Fp8Activation(act, scale) if fp8 else None)


def _k3_attn_res_pdl_moe_add(
    deferred: _DeferredMoEResidual,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(prefix_sum, normed mix)`` of a deferred MoE residual update, or ``None``."""
    residual, routed, shared = deferred
    if residual.shape[0] > _K3_ATTN_RES_PDL_MAX_M:
        return None
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    weights = (proj.weight.reshape(-1), norm.weight, output_norm.weight)
    if not k3_attn_res.can_use_k3_attn_res(residual, (routed, shared), block_residual, *weights):
        return None
    M, H = residual.shape
    _note_attn_res_fusion("moe_add+attn_res+norm/pdl", True, M, H, int(block_residual.shape[0]) + 1)
    return torch.ops.trtllm.k3_attn_res_moe_add_rmsnorm(
        residual,
        routed,
        shared,
        block_residual,
        *weights,
        float(norm.eps),
        _rms_norm_eps(output_norm),
    )


def _apply_attn_res_rmsnorm_fused(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[torch.Tensor]:
    """Fuse attention-residual mixing with its immediately following norm."""
    if (
        prefix_sum.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not block_residual.is_cuda
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    N = K + 1
    # At small token counts the fused kernel avoids two extra launches. The
    # ceiling is the production max_batch_size. Prefill stays on the unfused
    # path: a persistent-grid epilogue serializes a CTA-wide reduction across
    # tokens, while the single-CTA kernels this gate selects put one CTA (or
    # one cluster) on each token.
    pdl_out = _k3_attn_res_pdl(prefix_sum, None, block_residual, proj, norm, output_norm)
    if pdl_out is not None:
        _note_attn_res_fusion("attn_res+norm/pdl", True, M, H, N)
        return pdl_out
    if _use_persistent_attn_res(M, H, N):
        kf_out = _k3_attn_res_kf(prefix_sum, None, block_residual, proj, norm, output_norm)
        if kf_out is not None:
            _note_attn_res_fusion("attn_res+norm/kf", True, M, H, N)
            return kf_out[1]
        try:
            persistent_op = torch.ops.trtllm.attn_res_add_rmsnorm_persistent_fwd
        except (AttributeError, RuntimeError):
            return None
        _, output = persistent_op(
            prefix_sum.reshape(M, 1, H).contiguous(),
            None,
            block_residual.reshape(K, M, 1, H).contiguous(),
            proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
            norm.weight.to(torch.bfloat16).contiguous(),
            output_norm.weight.to(torch.bfloat16).contiguous(),
            float(norm.eps),
            _rms_norm_eps(output_norm),
        )
        _note_attn_res_fusion("attn_res+norm/persistent", True, M, H, N)
        return output.reshape(M, H)

    if M > _FUSED_ATTN_RES_MAX_TOKENS or H != 7168 or N > 12:
        _note_attn_res_fusion("attn_res+norm", False, M, H, N)
        return None
    try:
        attn_res_rmsnorm_op = torch.ops.trtllm.attn_res_rmsnorm_fwd
    except (AttributeError, RuntimeError):
        return None
    layer_kernel = prefix_sum.reshape(M, 1, H).contiguous()
    block_kernel = block_residual.reshape(K, M, 1, H).contiguous()
    output = attn_res_rmsnorm_op(
        layer_kernel,
        block_kernel,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.eps),
        _rms_norm_eps(output_norm),
    )
    _note_attn_res_fusion("attn_res+norm", True, M, H, N)
    return output.reshape(M, H)


def _apply_attn_res_add_rmsnorm_fused(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fuse ``prefix_sum + addend``, attention-residual, and trailing norm.

    The production residual add produces a BF16 tensor that remains live
    across the following MLP. The kernel therefore returns that materialized,
    BF16-rounded prefix sum alongside the normalized attention-residual
    output, while avoiding a separate add launch and a re-read of the
    intermediate by attention-residual selection.
    """
    if (
        prefix_sum.dtype is not torch.bfloat16
        or addend.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not addend.is_cuda
        or not block_residual.is_cuda
        or prefix_sum.shape != addend.shape
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    N = K + 1
    # Same measured window as _apply_attn_res_rmsnorm_fused above.
    pdl_out = _k3_attn_res_pdl(prefix_sum, addend, block_residual, proj, norm, output_norm)
    if pdl_out is not None:
        _note_attn_res_fusion("add+attn_res+norm/pdl", True, M, H, N)
        return pdl_out
    if _use_persistent_attn_res(M, H, N):
        kf_out = _k3_attn_res_kf(prefix_sum, addend, block_residual, proj, norm, output_norm)
        if kf_out is not None:
            _note_attn_res_fusion("add+attn_res+norm/kf", True, M, H, N)
            return kf_out
        try:
            persistent_op = torch.ops.trtllm.attn_res_add_rmsnorm_persistent_fwd
        except (AttributeError, RuntimeError):
            return None
        updated_prefix_sum, output = persistent_op(
            prefix_sum.reshape(M, 1, H).contiguous(),
            addend.reshape(M, 1, H).contiguous(),
            block_residual.reshape(K, M, 1, H).contiguous(),
            proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
            norm.weight.to(torch.bfloat16).contiguous(),
            output_norm.weight.to(torch.bfloat16).contiguous(),
            float(norm.eps),
            _rms_norm_eps(output_norm),
        )
        _note_attn_res_fusion("add+attn_res+norm/persistent", True, M, H, N)
        return updated_prefix_sum.reshape(M, H), output.reshape(M, H)

    if M > _FUSED_ATTN_RES_MAX_TOKENS or H != 7168 or N > 12:
        _note_attn_res_fusion("add+attn_res+norm", False, M, H, N)
        return None
    try:
        attn_res_add_rmsnorm_op = torch.ops.trtllm.attn_res_add_rmsnorm_fwd
    except (AttributeError, RuntimeError):
        return None
    layer_kernel = prefix_sum.reshape(M, 1, H).contiguous()
    addend_kernel = addend.reshape(M, 1, H).contiguous()
    block_kernel = block_residual.reshape(K, M, 1, H).contiguous()
    updated_prefix_sum, output = attn_res_add_rmsnorm_op(
        layer_kernel,
        addend_kernel,
        block_kernel,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.eps),
        _rms_norm_eps(output_norm),
    )
    _note_attn_res_fusion("add+attn_res+norm", True, M, H, N)
    return updated_prefix_sum.reshape(M, H), output.reshape(M, H)


def _apply_attn_res(
    prefix_sum: torch.Tensor, block_residual: torch.Tensor, proj: nn.Linear, norm: KimiK3RMSNorm
) -> torch.Tensor:
    """Exact port of HF ``modeling_kimi._apply_attn_res`` (fp32 math).

    prefix_sum:     ``[num_tokens, hidden_size]``
    block_residual: ``[num_snapshots, num_tokens, hidden_size]``

    Unless ``KIMI_K3_FUSED_ATTN_RES=0``, inputs fitting the fused kernel's
    contract dispatch directly to the in-tree ``trtllm::attn_res_fwd`` op.
    Only the fallback boundary restores the HF ``[M, K, H]`` layout.
    """
    if _FUSED_ATTN_RES_ENABLED:
        fused = _apply_attn_res_fused(prefix_sum, block_residual, proj, norm)
        if fused is not None:
            return fused
        # The fp32 reference below is orders of magnitude slower at prefill
        # sizes; say so once per shape rather than fall back silently.
        _note_attn_res_fusion(
            "attn_res",
            False,
            prefix_sum.shape[0],
            prefix_sum.shape[1],
            int(block_residual.shape[0]) + 1,
        )
    block_residual_hf = block_residual.transpose(0, 1)
    v = torch.cat((block_residual_hf, prefix_sum.unsqueeze(1)), dim=1)
    v_float = v.float()
    variance = v_float.pow(2).mean(-1, keepdim=True)
    k = v_float * torch.rsqrt(variance + norm.eps)
    score_weight = norm.weight.float() * proj.weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = scores.softmax(-1).unsqueeze(1)
    hidden_states = torch.matmul(probs, v_float).squeeze(1)
    return hidden_states.to(v.dtype)


def _apply_attn_res_and_rmsnorm(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> torch.Tensor:
    """Apply attention-residual selection and the next RMSNorm."""
    if _FUSED_ATTN_RES_ENABLED:
        fused = _apply_attn_res_rmsnorm_fused(prefix_sum, block_residual, proj, norm, output_norm)
        if fused is not None:
            return fused
    return output_norm(_apply_attn_res(prefix_sum, block_residual, proj, norm))


def _apply_attn_res_add_and_rmsnorm(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: KimiK3RMSNorm,
    output_norm: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Add an attention output to the running residual, then select and norm."""
    if _FUSED_ATTN_RES_ENABLED:
        fused = _apply_attn_res_add_rmsnorm_fused(
            prefix_sum, addend, block_residual, proj, norm, output_norm
        )
        if fused is not None:
            return fused
    updated_prefix_sum = prefix_sum + addend
    return updated_prefix_sum, _apply_attn_res_and_rmsnorm(
        updated_prefix_sum, block_residual, proj, norm, output_norm
    )


# ---------------------------------------------------------------------------
# Dense / shared-expert MLP: fused [gate | up] layout (``GatedMLP``).
#
# The HF checkpoint stores separate ``gate_proj`` / ``up_proj`` tensors;
# ``load_weights`` row-concatenates them into ``gate_up_proj`` (see
# ``_gate_up_ckpt_keys``), replacing two GEMMs + torch.cat with one GEMM.
# ---------------------------------------------------------------------------


_GATE_UP_FUSED_SUFFIX = ".gate_up_proj.weight"


def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:
    """Checkpoint ``(gate_proj, up_proj)`` keys whose row-concat loads the
    fused ``gate_up_proj`` parameter named by ``fused_key``."""
    return (
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".gate_proj.weight"),
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".up_proj.weight"),
    )


# ---------------------------------------------------------------------------
# FP8 block-scale weight read for attention and replicated MoE-layer MLP projections.
# ---------------------------------------------------------------------------


# TRTLLM_K3_KDA_DG_LAMPORT=1 (read once at import; SM103): TRTLLM_K3_KDA_OUT_QUANT_DG also applies on layers
# whose o_proj publishes into the Lamport mailbox (TRTLLM_K3_OPROJ_LAMPORT), where it is otherwise off:
# the verify epilogue writes the o_proj operand, so the standalone quantize kernel disappears.
_K3_KDA_DG_LAMPORT = os.environ.get("TRTLLM_K3_KDA_DG_LAMPORT", "0") == "1"


def _rubin_mxfp8_is_available() -> bool:
    """Whether this rank can run the SM107 native block-scaled MXFP8 GEMM.

    Same predicate ``FP8BlockScalesLinearMethod`` uses for the generic
    FP8-block-scale ``Linear``. Recomputed rather than cached: the SM version
    cannot change within a run, so weight preparation and forward always agree.
    """
    from ..cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return get_sm_version() == 107 and IS_CUTLASS_DSL_RUBIN_AVAILABLE


#: MK1 (SM107 only, see kimi_k3_mk1_gate): 1 or 2 quantize the activation of the FP8 weight-read
#: GEMM with the bitwise twin of the C++ 1x128 quantizer that lets the (PDL) GEMM launch right
#: after its own wait (1) or at its entry (2), instead of after its last store; 0 keeps the C++
#: quantizer. Lets the GEMM stage its weights (TRTLLM_K3_GEMM_PREWAIT_STAGES) behind the producer.
_K3_QUANT_EARLY_TRIGGER_ENV = "TRTLLM_K3_QUANT_EARLY_TRIGGER"


def _k3_quant_early_trigger() -> int:
    from ..modules.kimi_k3_mk1_gate import mk1_value

    return mk1_value(_K3_QUANT_EARLY_TRIGGER_ENV, (0, 1, 2))


_LAMPORT_CARRIERS: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def _lamport_carrier(rows: int, n: int, device: torch.device) -> torch.Tensor:
    """A never-written ``[rows, n]`` BF16 view the epilogue-publishing GEMM takes for its output
    extents (one buffer per device and width, shared by every layer)."""
    key = (device, n)
    buf = _LAMPORT_CARRIERS.get(key)
    if buf is None:
        buf = _LAMPORT_CARRIERS[key] = torch.zeros((32, n), dtype=torch.bfloat16, device=device)
    return buf[:rows]


def _oproj_lamport_sm103() -> bool:
    """Whether the o_proj Lamport publish runs behind the SM103 DeepGEMM o_proj (the BF16 GEMM
    output is copied into the mailbox slot, ``K3LamportTarget.publish_rows``)."""
    return get_sm_version() == 103


def _attn_res_fp8_deepgemm(proj: "_Fp8BlockScaleWeightReadLinear") -> bool:
    """Whether the attn_res FP8 output feeds ``proj`` in DeepGEMM's packed scale layout
    (``TRTLLM_K3_ATTN_RES_FP8_DG``, SM100/103): the producer and this consumer must agree."""
    from ..cute_dsl_kernels.blackwell import k3_attn_res

    return k3_attn_res.SF_DEEPGEMM and proj.supports_deepgemm_prequantized_gate


class _Fp8BlockScaleWeightReadLinear(nn.Module):
    """Bias-free FP8 block-scale GEMM for checkpoint attention and converted MLPs.

    Attention loads checkpoint E4M3 codes and 128x128 scales directly. The optional
    MLP path quantizes BF16 weights once at load. Both prepare UE8M0 scales
    for DeepGEMM and quantize BF16 activations inside the GEMM.

    On Rubin, the activation is quantized directly into the GEMM's scale layout
    by the specialized CuTe quantizer. SM100/103 use DeepGEMM's internal
    activation quantization. The CuTe wrapper caches its scalar alpha so Rubin
    forward does not launch a fill kernel during CUDA graph capture.
    """

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        out_features: int,
    ) -> None:
        super().__init__()
        self.in_features = weight_fp8.shape[1]
        self.out_features = out_features
        self._weights_transformed = True
        self._fused_projection = None
        # Buffers (not parameters): these are the module's weights post-load;
        # there is nothing further to load into them and they must not be
        # touched by any later autocast/dtype move.
        self.register_buffer("weight", weight_fp8, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        # TRTLLM_K3_OPROJ_LAMPORT: a ``K3LamportTarget`` set by the decoder layer around its
        # attention; the GEMM then publishes into the mailbox and returns the target's handle.
        self.lamport_out = None
        # TRTLLM_K3_LOWM_FP8_*: ``({mma_n bucket: Fp8SplitKTactic}, pdl)`` once armed
        # (``arm_low_m_fp8``); decode batches of up to 32 rows then skip DeepGEMM.
        self._low_m_fp8 = None
        self._low_m_fp8_max_rows = 32

    def arm_low_m_fp8(self, max_rows: int = 32) -> Optional[str]:
        """Arm the low-M FP8 block-scaled GEMM for this projection once its weights are final:
        pick the tactic of each row bucket and compile it (CuTe DSL JIT) here, outside CUDA graph
        capture. Returns ``None`` once armed, else why the projection keeps DeepGEMM; a failed
        import or compile is such a reason (one warning), not a failed weight load."""
        if _rubin_mxfp8_is_available() or not is_sm_100f():
            return "not the SM100/103 DeepGEMM projection"
        weight, scale = self.weight, self.weight_scale
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.int32:
            return "weights are not FP8 with DeepGEMM-packed scales"
        n, k = weight.shape
        if k % 128 or weight.stride() != (k, 1) or weight.data_ptr() % 16:
            return "the weight is not a dense, 16-byte aligned [N, K] matrix with K % 128 == 0"
        from ..flashinfer_utils import get_env_enable_pdl

        pdl = bool(get_env_enable_pdl())
        try:
            from ..cute_dsl_kernels.blackwell import low_m_fp8_blockscaled_splitk as lowm

            tactics = {}
            for rows in (8, 16, 32):
                try:
                    tactics[rows] = lowm.default_tactic(rows, n, k)
                except ValueError as exc:
                    return f"no tactic for {rows} rows: {exc}"
            k_words = -(-k // 512)
            for rows, tactic in tactics.items():
                act = torch.zeros((rows, k), dtype=torch.float8_e4m3fn, device=weight.device)
                act_scale = torch.zeros(
                    (k_words, rows), dtype=torch.int32, device=weight.device
                ).t()
                out = torch.empty((rows, n), dtype=torch.bfloat16, device=weight.device)
                lowm.run_fp8_blockscaled_splitk(act, act_scale, weight, scale, out, pdl, tactic)
            if _K3_OPROJ_EPI_PUBLISH and n % 128 == 0:
                # The epilogue-publish variants compile here too (outside graph capture).
                for rows, tactic in tactics.items():
                    act = torch.zeros((rows, k), dtype=torch.float8_e4m3fn, device=weight.device)
                    act_scale = torch.zeros(
                        (k_words, rows), dtype=torch.int32, device=weight.device
                    ).t()
                    carrier = torch.zeros((rows, n), dtype=torch.bfloat16, device=weight.device)
                    lowm.run_fp8_blockscaled_splitk(
                        act,
                        act_scale,
                        weight,
                        scale,
                        carrier,
                        pdl,
                        tactic,
                        lamport=(carrier.data_ptr(), n * 2),
                    )
        except Exception as exc:  # noqa: BLE001 - any import / JIT compile failure keeps DeepGEMM
            reason = f"the low-M FP8 GEMM did not build ({type(exc).__name__}: {exc})"
            logger.warning_once(
                f"Kimi K3: {reason}; DeepGEMM keeps the projection", key="kimi_k3_lowm_fp8_arm"
            )
            return reason
        self._low_m_fp8 = (tactics, pdl)
        self._low_m_fp8_max_rows = max_rows
        return None

    def _low_m_fp8_publish(
        self, activation: torch.Tensor, activation_scale: torch.Tensor
    ) -> Optional[Any]:
        """The o_proj partial published from the low-M GEMM's epilogue into this use's mailbox slot
        (``TRTLLM_K3_OPROJ_EPI_PUBLISH``), returning the use's handle, or ``None`` to leave the call
        to the GEMM + copy kernel (flag off, not armed, no use, other row count)."""
        target = self.lamport_out
        armed = self._low_m_fp8
        rows = activation.shape[0]
        if (
            not _K3_OPROJ_EPI_PUBLISH
            or target is None
            or armed is None
            or not 0 < rows <= 32
            or rows != target.delta.m
            or self.out_features % 128
            or torch.compiler.is_compiling()
            or target.slot_address % 16
            or (target.leading_dim * 2) % 16
        ):
            return None
        from ..cute_dsl_kernels.blackwell import low_m_fp8_blockscaled_splitk as lowm

        reason = lowm.unsupported_reason(
            activation, activation_scale, self.weight, self.weight_scale
        )
        if reason is not None:
            logger.warning_once(
                f"Kimi K3 low-M FP8 o_proj publish [{self.out_features}, {self.in_features}]: "
                f"{reason}; the GEMM + copy kernel publish these calls",
                key=f"kimi_k3_lowm_fp8_publish_{self.out_features}_{self.in_features}_{reason}",
            )
            return None
        tactics, pdl = armed
        carrier = _lamport_carrier(rows, self.out_features, activation.device)
        lowm.run_fp8_blockscaled_splitk(
            activation,
            activation_scale,
            self.weight,
            self.weight_scale,
            carrier,
            pdl,
            tactics[lowm.mma_n_for(rows)],
            lamport=(target.slot_address, target.leading_dim * 2),
        )
        return target.mark_published()

    def _low_m_fp8_gemm(
        self, activation: torch.Tensor, activation_scale: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """The armed low-M FP8 GEMM of a prequantized ``[M, K]`` activation, or ``None`` to leave
        the call to DeepGEMM: not armed, more rows than it serves, or operands it does not take
        (one warning per projection shape and reason; it never raises on operands)."""
        armed = self._low_m_fp8
        rows = activation.shape[0]
        if armed is None or not 0 < rows <= self._low_m_fp8_max_rows:
            return None
        from ..cute_dsl_kernels.blackwell import low_m_fp8_blockscaled_splitk as lowm

        reason = lowm.unsupported_reason(
            activation, activation_scale, self.weight, self.weight_scale
        )
        if reason is not None:
            logger.warning_once(
                f"Kimi K3 low-M FP8 GEMM [{self.out_features}, {self.in_features}]: {reason}; "
                "DeepGEMM runs these calls",
                key=f"kimi_k3_lowm_fp8_operands_{self.out_features}_{self.in_features}_{reason}",
            )
            return None
        tactics, pdl = armed
        out = torch.empty((rows, self.out_features), dtype=torch.bfloat16, device=activation.device)
        return lowm.run_fp8_blockscaled_splitk(
            activation,
            activation_scale,
            self.weight,
            self.weight_scale,
            out,
            pdl,
            tactics[lowm.mma_n_for(rows)],
        )

    @property
    def has_fp8_qdq(self) -> bool:
        """Match the ``Linear`` interface consumed by ``GatedMLP``."""
        return False

    @property
    def has_w4a8_nvfp4_fp8(self) -> bool:
        """Match the ``Linear`` interface consumed by ``GatedMLP``."""
        return False

    @property
    def supports_prequantized_input(self) -> bool:
        """Whether the KDA fused producer emits this GEMM's scale layout."""
        return _rubin_mxfp8_is_available()

    @property
    def supports_deepgemm_prequantized_gate(self) -> bool:
        """Whether ``forward_prequantized_deepgemm`` can serve this projection even when it holds a
        Lamport mailbox use (it publishes the GEMM output): the DeepGEMM (SM100/103) projection."""
        return not _rubin_mxfp8_is_available()

    @property
    def supports_deepgemm_prequantized_input(self) -> bool:
        """Whether this projection is the DeepGEMM one (SM100/103), which takes an activation that
        a producer quantized with scales in DeepGEMM's packed MN-major layout
        (``forward_prequantized_deepgemm``)."""
        if _rubin_mxfp8_is_available():
            return False
        # TRTLLM_K3_KDA_DG_LAMPORT: also under an o_proj Lamport use (the DeepGEMM output is then
        # published into the mailbox slot, see forward_prequantized_deepgemm).
        return self.lamport_out is None or _K3_KDA_DG_LAMPORT

    def forward_prequantized_deepgemm(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Project an activation the fused KDA producer quantized with DeepGEMM-packed scales.

        Same GEMM as ``forward`` without its quantize kernel (``activation_scale``: int32
        ``[M, K / 512]`` with strides ``(1, ceil4(M))``).
        """
        if activation.dtype is not torch.float8_e4m3fn:
            raise TypeError("prequantized Kimi K3 activation must be float8_e4m3fn")
        if activation_scale.dtype is not torch.int32:
            raise TypeError("DeepGEMM prequantized scale must be packed int32")
        if _rubin_mxfp8_is_available():
            raise RuntimeError("DeepGEMM prequantized input needs the SM100/103 DeepGEMM path")
        activation_2d = activation.reshape(-1, activation.shape[-1])
        published = self._low_m_fp8_publish(activation_2d, activation_scale)
        if published is not None:
            return published
        out = self._low_m_fp8_gemm(activation_2d, activation_scale)
        if out is None:
            out = torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
                activation_2d,
                activation_scale,
                self.weight,
                self.weight_scale,
                output_dtype=torch.bfloat16,
                disable_ue8m0_cast=True,
            )
        if self.lamport_out is not None:
            # TRTLLM_K3_OPROJ_LAMPORT on SM103: the partial goes into the mailbox slot.
            return self.lamport_out.publish_rows(out)
        return out.reshape(activation.shape[:-1] + (self.out_features,))

    @staticmethod
    def _pack_scales(
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert a K128 block scale to the active GEMM's required layout."""
        from ...quantization.utils.fp8_utils import resmooth_to_fp8_e8m0

        weight_fp8, k128_scale = resmooth_to_fp8_e8m0(
            weight_fp8.contiguous(), weight_scale.contiguous().float()
        )
        mn, k = weight_fp8.shape[0], weight_fp8.shape[1]

        if _rubin_mxfp8_is_available():
            from ...quantization.utils.fp8_utils import (
                transform_k128_scales_to_cutedsl_mxfp8_layout,
            )

            weight_scale = transform_k128_scales_to_cutedsl_mxfp8_layout(k128_scale, mn=mn, k=k)
        else:
            from ...quantization.utils.fp8_utils import transform_sf_into_required_layout

            weight_scale = transform_sf_into_required_layout(
                k128_scale,
                mn=mn,
                k=k,
                recipe=(1, 128, 128),
                is_sfa=False,
            )
        return weight_fp8, weight_scale

    @staticmethod
    def quantize_weight(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """BF16 ``[out, in]`` weight -> FP8 weight and backend-ready scale.

        Both dims must be multiples of 128. Because the 128x128 block scale is
        computed per block, concatenating several such weights along ``out``
        and quantizing the result is per-block identical to quantizing each
        separately (no block crosses a 128-aligned boundary), so a fused
        weight's row slices equal the individually quantized weights.
        """
        # Lazy import: only pulled in on the FP8 path.
        from ...deep_gemm.utils.math import per_block_cast_to_fp8

        weight_fp8, weight_scale = per_block_cast_to_fp8(weight, use_ue8m0=False)
        return _Fp8BlockScaleWeightReadLinear._pack_scales(weight_fp8, weight_scale)

    @staticmethod
    def prepare_checkpoint_scale(
        weight_fp8: torch.Tensor, weight_scale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Checkpoint FP8 + FP32 K128 scale -> FP8 and backend-ready scale.

        This is ``quantize_weight`` without its first step. A checkpoint that
        already stores FP8_PB_WO weights (``nvidia/Kimi-K3-NVFP4``) supplies
        exactly what ``per_block_cast_to_fp8`` would have produced, so the only
        work left is the scale bridge -- see ``_pack_scales``.

        Taking this route instead of dequantizing to BF16 and re-quantizing
        avoids a lossy round trip: the re-quantization recomputes each block's
        scale from the dequantized values, which need not reproduce the
        scale the checkpoint was written with.
        """
        return _Fp8BlockScaleWeightReadLinear._pack_scales(weight_fp8, weight_scale)

    @classmethod
    def from_linear(cls, linear: nn.Linear | TrtllmLinear) -> "_Fp8BlockScaleWeightReadLinear":
        assert linear.bias is None, "FP8 weight read expects a bias-free Linear"
        if isinstance(linear, TrtllmLinear) and linear.has_fp8_block_scales:
            result = cls(linear.weight.detach(), linear.weight_scale.detach(), linear.out_features)
            result.quant_config = linear.quant_config
            result.tp_size, result.tp_rank = linear.tp_size, linear.tp_rank
            result._weights_transformed = False
            return result
        weight_fp8, weight_scale = cls.quantize_weight(linear.weight.data)
        return cls(weight_fp8, weight_scale, linear.out_features)

    def transform_weights(self) -> None:
        if not self._weights_transformed:
            self.weight, self.weight_scale = self.prepare_checkpoint_scale(
                self.weight, self.weight_scale
            )
            if self._fused_projection is not None:
                owner_ref, start = self._fused_projection
                owner = owner_ref()
                if owner is None:
                    raise RuntimeError("KDA fused FP8 projection was released before its views")
                owner.transform_weights()
                self.weight = owner.weight[start : start + self.out_features]
            self._weights_transformed = True

    def post_load_weights(self) -> None:
        self.transform_weights()

    def forward(
        self,
        x: torch.Tensor,
        *,
        all_reduce_params: Optional[AllReduceParams] = None,
        lora_params: Optional[dict] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        if lora_params:
            raise NotImplementedError("Kimi K3 FP8 weight read does not support LoRA.")
        out_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])

        if _rubin_mxfp8_is_available():
            trigger = _k3_quant_early_trigger()
            if trigger:
                from ..modules.kimi_k3_fp8_quant import fp8_quantize_1x128_r128c4

                act_fp8, act_scale = fp8_quantize_1x128_r128c4(x_flat, trigger=trigger)
            else:
                act_fp8, act_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(x_flat)
            if self.lamport_out is not None:
                return self.lamport_out.publish(act_fp8, act_scale, self.weight, self.weight_scale)
            out = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                act_fp8,
                self.weight,
                act_scale,
                self.weight_scale,
                output_dtype=torch.bfloat16,
                fine_grained_m=True,
            )
        else:
            if self.lamport_out is not None and not _oproj_lamport_sm103():
                raise RuntimeError("the o_proj Lamport publish needs the Rubin MXFP8 GEMM")
            out = None
            if (
                self._low_m_fp8 is not None
                and 0 < x_flat.shape[0] <= self._low_m_fp8_max_rows
                and x.dtype == torch.bfloat16
            ):
                # fp8_swap_ab_gemm's CUDA quantizer on SM100+ (DeepGEMM's packed MN-major scales).
                act_fp8, act_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x_flat, False)
                published = self._low_m_fp8_publish(act_fp8, act_scale)
                if published is not None:
                    return published
                out = self._low_m_fp8_gemm(act_fp8, act_scale)
            if out is None:
                out = torch.ops.trtllm.fp8_swap_ab_gemm(
                    x_flat,
                    self.weight,
                    self.weight_scale,
                    output_dtype=x.dtype,
                    disable_ue8m0_cast=True,
                )
            if self.lamport_out is not None:
                # SM103: the DeepGEMM output is published into the mailbox slot by the copy kernel
                # (the GEMM has no mailbox epilogue); the sum stays with the attention residual.
                return self.lamport_out.publish_rows(out)
        return out.reshape(out_shape)

    def forward_prequantized(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Project an activation that the fused KDA producer already quantized."""
        if activation.dtype is not torch.float8_e4m3fn:
            raise TypeError("prequantized Kimi K3 activation must be float8_e4m3fn")
        if not self.supports_prequantized_input:
            raise RuntimeError("prequantized Kimi K3 activation requires the Rubin CuTe GEMM")
        if activation_scale.dtype is not torch.uint8:
            raise TypeError("prequantized Kimi K3 activation scale must be uint8 R128c4")
        if self.lamport_out is not None:
            return self.lamport_out.publish(
                activation.reshape(-1, activation.shape[-1]),
                activation_scale,
                self.weight,
                self.weight_scale,
            )
        out = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            activation.reshape(-1, activation.shape[-1]),
            self.weight,
            activation_scale,
            self.weight_scale,
            output_dtype=torch.bfloat16,
            fine_grained_m=True,
        )
        return out.reshape(activation.shape[:-1] + (self.out_features,))


def _swap_linear_to_fp8_weight_read(
    parent: nn.Module,
    attr: str,
    linear_types: Tuple[type, ...] = (nn.Linear,),
) -> int:
    """Replace ``parent.<attr>`` with an FP8 weight-read module if it is a
    plain linear of one of ``linear_types``; return the number of modules
    converted (0 or 1), so callers can accumulate a conversion count.

    Transfer checkpoint FP8 storage or release the original BF16 storage
    after conversion. The loader's transient parameter map must not retain
    an unused BF16 copy until loading completes.
    """
    child = getattr(parent, attr, None)
    if not isinstance(child, linear_types):
        return 0
    setattr(parent, attr, _Fp8BlockScaleWeightReadLinear.from_linear(child))
    child.weight.data = child.weight.data.new_empty(0)
    return 1


# TRTLLM_K3_MLA_FUSE_GATE_A=1: after weight load, stack each MLA layer's output-gate projection
# and fused q_a/kv_a projection ([g_proj; kv_a_proj_with_mqa], FP8 block-scale projections of
# the same layer input) into one weight, so the layer runs one activation quant and one GEMM
# instead of two each (KimiK3MLA.forward). g_proj goes first: its 128-row multiple keeps every
# 128x128 scale block inside one projection. Each output element keeps its codes, scales and K
# order, so the outputs are bitwise identical to the separate projections.
_KIMI_K3_MLA_FUSE_GATE_A_ENV = "TRTLLM_K3_MLA_FUSE_GATE_A"


def _fuse_mla_gate_and_a_proj(attention: nn.Module) -> bool:
    """Build ``attention.g_fused_a_proj`` when the MLA layer is eligible; return whether it did.

    Must run before the FP8 weight-read swap (the fused module is built from the checkpoint
    codes and K128 scales); the caller then repoints both projections to row views of it.
    """
    gate = getattr(attention, "g_proj", None)
    fused_a = getattr(attention, "kv_a_proj_with_mqa", None)
    eligible = (
        hasattr(attention, "g_fused_a_proj")
        and getattr(attention, "use_output_gate", False)
        and getattr(attention, "fuse_qkv_a_proj", False)
        and not getattr(attention, "is_lite", True)
        and getattr(attention, "sparse_attn_hooks", None) is None
        and not attention.mapping.has_cp_helix()
        and all(
            isinstance(module, TrtllmLinear) and module.has_fp8_block_scales
            for module in (gate, fused_a)
        )
        and gate.out_features % 128 == 0
        and gate.in_features == fused_a.in_features
    )
    if not eligible:
        logger.warning_once(
            f"{_KIMI_K3_MLA_FUSE_GATE_A_ENV}=1 ignored for an MLA layer: needs FP8 block-scale "
            "g_proj (128-row multiple) and fused q_a/kv_a projections without helix or sparse "
            "attention",
            key="k3_mla_fuse_gate_a_ineligible",
        )
        return False
    with torch.no_grad():
        attention.g_fused_a_proj = KimiKDALinearAttention.fuse_checkpoint_projections(
            (gate, fused_a)
        )
    return True


def _convert_moe_mlps_to_fp8_weight_read(
    model: nn.Module, include_fused_gate_up: bool = True, include_tp_shards: bool = False
) -> int:
    """Swap the replicated MoE-layer MLP projections to an FP8 weight read.

    Targets the shared-expert MLP (gate/up/down) and the latent up/down
    projection on every MoE layer — the bias-free BF16 projections that
    attention data-parallelism re-reads in full each decode step. Attention
    follows checkpoint quantization separately. Routed experts and the dense
    layer-0 MLP are not converted. With include_tp_shards the TP-sharded
    shared expert is converted as well; its row-parallel down projection then
    no longer reduces its output, and the MoE runtime applies that reduction
    with the original module (shared_down_all_reduce). Returns the number
    of projections converted.
    """
    count = 0

    for layer in model.layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        shared = getattr(moe, "shared_experts", None)
        if shared is not None:
            # GatedMLP fuses gate and up into gate_up_proj; keep the split
            # names too so either MLP layout converts. The fused gate_up read
            # only pays off when attention DP re-reads it per rank per step;
            # under TP the bf16 GEMM overlaps on the aux stream and the FP8
            # quantize+GEMM would serialize onto the critical path.
            shared_attrs = (
                ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
                if include_fused_gate_up
                else ("gate_proj", "up_proj", "down_proj")
            )
            for attr in shared_attrs:
                child = getattr(shared, attr, None)
                if isinstance(child, TrtllmLinear) and child.tp_size != 1:
                    if not include_tp_shards:
                        continue
                    if child.reduce_output:
                        # The FP8 read is a plain GEMM; the MoE runtime applies
                        # the row-parallel reduction with the original module.
                        moe.shared_down_all_reduce = child.all_reduce
                count += _swap_linear_to_fp8_weight_read(
                    shared, attr, linear_types=(nn.Linear, TrtllmLinear)
                )
        for attr in ("routed_expert_down_proj", "routed_expert_up_proj"):
            count += _swap_linear_to_fp8_weight_read(moe, attr)

    # Return the freed BF16 blocks to the driver so the raw (non-caching-
    # allocator) allocations made during executor creation succeed on the
    # tight DEP16 memory headroom.
    if count:
        gc.collect()
        torch.cuda.empty_cache()
    return count


# ---------------------------------------------------------------------------
# Latent MoE block using the unified ConfigurableMoE stack.
# ---------------------------------------------------------------------------

# Routed-expert key spellings that ModelOpt emits for Kimi K3. The NVFP4
# checkpoint (``nvidia/Kimi-K3-NVFP4``) lists every prefix x module-name
# combination in ``quantized_layers``, so a lookup over this product finds it
# without needing the MiniMax-M3-style prefix normalization in ``ModelConfig``.
_K3_ROUTED_EXPERT_KEY_PREFIXES = ("language_model.model.", "model.", "")
_K3_ROUTED_EXPERT_KEY_SUFFIXES = ("block_sparse_moe.experts", "mlp.experts")

# Routed-expert quantization used when the checkpoint declares nothing per
# layer. The original ``moonshotai/Kimi-K3`` ships a compressed-tensors
# ``mxfp4-pack-quantized`` config with no ModelOpt per-layer entries, and that
# checkpoint is what this default has always served.
_K3_DEFAULT_ROUTED_QUANT_ALGO = QuantAlgo.W4A8_MXFP4_MXFP8


# ---------------------------------------------------------------------------
# Routed-expert checkpoint layouts.
#
# K3 streams routed experts one at a time (see ``load_weights``), so the tensor
# names, the per-expert loader and the finalization it needs are all decided by
# the checkpoint's routed-expert quantization rather than by the MoE backend.
# Three call sites need that decision — the expected-key plan, the loader, and
# the file grouping — so it lives in one spec instead of three conditionals.
# ---------------------------------------------------------------------------


def _load_packed_mxfp4_expert(backend, base, expert_idx, local_slot_id, get_tensor) -> None:
    backend.quant_method.load_packed_mxfp4_expert(
        backend,
        global_expert_id=expert_idx,
        local_slot_id=local_slot_id,
        w1_weight=get_tensor(f"{base}.{expert_idx}.w1.weight_packed"),
        w1_weight_scale=get_tensor(f"{base}.{expert_idx}.w1.weight_scale"),
        w2_weight=get_tensor(f"{base}.{expert_idx}.w2.weight_packed"),
        w2_weight_scale=get_tensor(f"{base}.{expert_idx}.w2.weight_scale"),
        w3_weight=get_tensor(f"{base}.{expert_idx}.w3.weight_packed"),
        w3_weight_scale=get_tensor(f"{base}.{expert_idx}.w3.weight_scale"),
    )


def _load_nvfp4_expert(backend, base, expert_idx, local_slot_id, get_tensor) -> None:
    backend.quant_method.load_streaming_nvfp4_expert(
        backend,
        global_expert_id=expert_idx,
        local_slot_id=local_slot_id,
        **{
            f"{w}_{kind}": get_tensor(f"{base}.{expert_idx}.{w}.{kind}")
            for w in ("w1", "w2", "w3")
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")
        },
    )


class _K3ExpertCkptSpec(NamedTuple):
    """How one routed-expert quantization is spelled and loaded."""

    # Per-``w{1,2,3}`` checkpoint tensor suffixes this layout stores.
    kinds: Tuple[str, ...]
    loader: Callable[..., None]
    # Set of filled slots the loader maintains, checked after the load.
    loaded_slots_attr: str
    # NVFP4 defers cat/pad/interleave and the alpha computation to
    # ``process_weights_after_loading``; the MXFP4 loaders write through.
    needs_layer_finalize: bool


_K3_EXPERT_CKPT_SPECS = {
    QuantAlgo.W4A8_MXFP4_MXFP8: _K3ExpertCkptSpec(
        kinds=("weight_packed", "weight_scale"),
        loader=_load_packed_mxfp4_expert,
        loaded_slots_attr="_packed_mxfp4_loaded_slots",
        needs_layer_finalize=False,
    ),
    QuantAlgo.NVFP4: _K3ExpertCkptSpec(
        kinds=("weight", "weight_scale", "weight_scale_2", "input_scale"),
        loader=_load_nvfp4_expert,
        loaded_slots_attr="_streamed_expert_slots",
        needs_layer_finalize=True,
    ),
}


def _k3_expert_ckpt_spec(quant_algo: Optional[QuantAlgo]) -> _K3ExpertCkptSpec:
    spec = _K3_EXPERT_CKPT_SPECS.get(quant_algo)
    if spec is None:
        raise NotImplementedError(
            f"Kimi K3 routed experts are quantized as {quant_algo}, for which "
            "no per-expert checkpoint layout is known. Supported: "
            f"{sorted(a.name for a in _K3_EXPERT_CKPT_SPECS)}."
        )
    return spec


# MoE router gate GEMM input dtype: unset or 1/true/yes/on = bf16 everywhere, 0/false/no/off =
# the fp32 upcast (TF32 cuBLAS) everywhere, "legacy" = bf16 without attention DP and the upcast
# under it, the previous unset default.
_K3_ROUTER_BF16_ENV = "KIMI_K3_ROUTER_BF16"


def _k3_router_gemm_bf16(enable_attention_dp: bool) -> bool:
    """Whether the K3 MoE router gate GEMM takes bf16 inputs (see ``_K3_ROUTER_BF16_ENV``)."""
    if os.environ.get(_K3_ROUTER_BF16_ENV, "").strip().lower() == "legacy":
        return not enable_attention_dp
    try:
        return get_env_flag(_K3_ROUTER_BF16_ENV, True)
    except ValueError as error:
        raise ValueError(f"{error}, or legacy") from None


class KimiK3MoERuntime(nn.Module):
    """Kimi K3 latent MoE block backed by ConfigurableMoE."""

    # Token count above which the shared all-reduce is deferred when ``_defer_shared_allreduce`` is set
    # (never in a compiled graph); ``None``: at every token count.
    _defer_shared_ar_min_tokens: Optional[int] = None

    def __init__(
        self,
        model_config: ModelConfig,
        cfg,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_token
        self.moe_hidden_size = cfg.routed_expert_hidden_size
        # ValueError (not assert): these guard unsupported checkpoint
        # configurations and must stay active under ``python -O``.
        if self.moe_hidden_size is None:
            raise ValueError("Kimi K3 runtime expects the latent MoE (routed_expert_hidden_size)")
        if not getattr(cfg, "latent_moe_use_norm", False):
            raise ValueError("Kimi K3 runtime expects latent_moe_use_norm=True")

        _cfg_beta = getattr(cfg, "activation_situ_beta", None)
        # Keep 0.0 (invalid, rejected downstream) instead of swallowing it
        # with ``or 1.0``. Shared-expert SituAndMul still keeps
        # ``linear_beta is None`` as "up half stays linear".
        situ_beta = float(_cfg_beta) if _cfg_beta is not None else 1.0
        situ_linear_beta = getattr(cfg, "activation_situ_linear_beta", None)
        situ_linear_beta_moe = float(situ_linear_beta) if situ_linear_beta is not None else 1.0
        dtype = torch.bfloat16

        # Routing scores stay fp32; the gate GEMM runs bf16xbf16 with fp32
        # accumulate/output (checkpoint stores the gate weight in bf16; saves
        # a per-layer input cast + fp32 splitK pair). Both inputs are bf16, so
        # every product is exact in fp32 and in TF32: the legacy
        # upcast-to-fp32 (TF32 cuBLAS) GEMM differs only in summation order.
        # It was kept under attention-DP after an accuracy bisect attributed to flipped borderline
        # top-16 picks, but on real gate weights the upcast path is the less accurate one, and at DEP
        # decode batch sizes it is also the slower one. KIMI_K3_ROUTER_BF16=0 restores the upcast path
        # and =legacy the old per-role default (upcast only under attention DP).
        _router_bf16 = _k3_router_gemm_bf16(model_config.mapping.enable_attention_dp)
        self.gate = KimiK3MoEGate(cfg, logits_gemm_dtype=torch.bfloat16 if _router_bf16 else None)

        routed_moe_model_config = self._routed_moe_model_config(model_config)
        routed_quant_config = self._resolve_routed_quant_config(model_config, layer_idx)
        # Resolved here so ``load_weights`` reads the checkpoint layout off the
        # module instead of re-deriving it at each of its three call sites.
        self.expert_ckpt_spec = _k3_expert_ckpt_spec(routed_quant_config.quant_algo)
        routed_moe_kwargs = dict(
            routing_method=self.gate.routing_method,
            num_experts=self.num_experts,
            hidden_size=self.moe_hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            dtype=dtype,
            # Kimi owns the latent reduction so it can order that collective
            # after the shared expert's auxiliary-stream reduction.
            reduce_results=False,
            model_config=routed_moe_model_config,
            override_quant_config=routed_quant_config,
            layer_idx=layer_idx,
            aux_stream_dict=aux_stream_dict,
            # Let CommunicationFactory select the best available strategy.
            communication_method=None,
        )
        # trtllm-gen has fused SiTu FC1 cubins for two input formats and no
        # standalone SiTu activation kernel, so anything else dies here rather
        # than in a cubin lookup. Keep this set in sync with
        # TRTLLMGenFusedMoE._SITU_SUPPORTED_QUANT_ALGOS.
        #   NVFP4               group-16 Bmm_E2m1_E2m1E2m1_..._siTuGlu_*
        #   W4A8_MXFP4_MXFP8    group-32 Bmm_MxE4m3_MxE2m1MxE4m3_..._siTuGlu_*
        # Checked against the resolved backend, not the K3 architecture
        # branch, because the generic FP8_BLOCK_SCALES fallback in
        # ``resolve_moe_backend`` can also land on TRTLLM.
        if (
            routed_moe_model_config.moe_backend == "TRTLLM"
            and routed_quant_config.quant_algo
            not in {
                QuantAlgo.NVFP4,
                QuantAlgo.W4A8_MXFP4_MXFP8,
            }
        ):
            raise ValueError(
                f"Kimi K3 routed experts are quantized as "
                f"{routed_quant_config.quant_algo}, which the TRTLLM "
                "(trtllm-gen) MoE backend cannot serve: fused SiTu cubins "
                "exist only for NVFP4 and W4A8_MXFP4_MXFP8. Set "
                "moe_config.backend to one of the other backends in "
                "_routed_moe_model_config's supported_backends "
                "(CUTLASS / CUTEDSL / CUTEDSL_FC12 / MEGAMOE_CUTEDSL for "
                "NVFP4, MEGAMOE_DEEPGEMM for W4A8_MXFP4_MXFP8)."
            )

        # SiTU is named once, in the canonical form. ``create_moe_backend``
        # translates it into whichever signature the resolved backend wants --
        # per-expert tensors for CUTLASS, a backend-local enum for TRTLLM-Gen,
        # scalars for CuteDSL and MegaMoE. Keeping those dialects out of the
        # model is the point: an unsupported backend is rejected there with a
        # message naming the backend, not here.
        routed_moe_kwargs.update(
            activation="situ",
            situ_beta=float(situ_beta),
            situ_linear_beta=situ_linear_beta_moe,
        )
        self.routed_experts = create_moe(**routed_moe_kwargs)
        if not isinstance(self.routed_experts, ConfigurableMoE):
            raise RuntimeError(
                "Kimi K3 requires ConfigurableMoE; ENABLE_CONFIGURABLE_MOE must not be disabled."
            )
        if routed_moe_model_config.moe_backend == "MEGAMOE_DEEPGEMM":
            from ..modules.fused_moe.mega_moe import MegaMoEDeepGemm

            if not isinstance(self.routed_experts.backend, MegaMoEDeepGemm):
                raise RuntimeError(
                    "Kimi K3 explicitly requested MEGAMOE_DEEPGEMM, but the "
                    f"MoE factory selected {type(self.routed_experts.backend).__name__}."
                )
        if routed_moe_model_config.moe_backend == "CUTEDSL":
            from ..modules.fused_moe.fused_moe_cute_dsl import CuteDslFusedMoE

            # Same guard, same reason as the MegaMoE ones below: create_moe
            # silently falls back when a backend declines the config, and a
            # request that quietly became CUTLASS would be measured as if it
            # were CuteDSL.
            #
            # Exact type, not isinstance: CuteDslB12xFusedMoE subclasses
            # CuteDslFusedMoE but is a different (SM120/121 FlashInfer-decode)
            # backend that has no SiTu epilogue, so isinstance would wave it
            # through.
            if type(self.routed_experts.backend) is not CuteDslFusedMoE:
                raise RuntimeError(
                    "Kimi K3 explicitly requested CUTEDSL, but the MoE factory "
                    f"selected {type(self.routed_experts.backend).__name__}."
                )
        if routed_moe_model_config.moe_backend == "CUTEDSL_FC12":
            from ..modules.fused_moe.fused_moe_cute_dsl_fc12 import CuteDslFc12FusedMoE

            # Same reason as CUTEDSL: CUTEDSL_FC12 is not in
            # NO_FALLBACK_BACKENDS, so a declined config becomes CUTLASS and
            # would be measured as the fused kernel. Exact type: the class
            # subclasses CuteDslFusedMoE.
            if type(self.routed_experts.backend) is not CuteDslFc12FusedMoE:
                raise RuntimeError(
                    "Kimi K3 explicitly requested CUTEDSL_FC12, but the MoE "
                    "factory selected "
                    f"{type(self.routed_experts.backend).__name__}."
                )
        if routed_moe_model_config.moe_backend == "MEGAMOE_CUTEDSL":
            from ..modules.fused_moe.mega_moe import MegaMoECuteDsl

            # Same guard as MEGAMOE_DEEPGEMM above, and for the same reason:
            # create_moe silently falls back when a backend declines the
            # config, and for MegaMoE the decline is easy to trigger (it is
            # EP-only and has its own token/top-k limits), so an explicit
            # request that quietly became CUTLASS would be measured as if it
            # were MegaMoE.
            if not isinstance(self.routed_experts.backend, MegaMoECuteDsl):
                raise RuntimeError(
                    "Kimi K3 explicitly requested MEGAMOE_CUTEDSL, but the "
                    f"MoE factory selected {type(self.routed_experts.backend).__name__}."
                )
        if self.routed_experts.layer_load_balancer is not None:
            raise NotImplementedError(
                "Kimi K3 packed-checkpoint streaming does not yet support "
                "dynamic EPLB or replicated expert slots."
            )
        local_expert_ids = list(self.routed_experts.backend.initial_local_expert_ids)
        if local_expert_ids != list(
            range(local_expert_ids[0], local_expert_ids[0] + len(local_expert_ids))
        ):
            raise NotImplementedError(
                "Kimi K3 packed-checkpoint streaming currently requires a "
                "contiguous static expert partition."
            )
        self.local_expert_ids = tuple(local_expert_ids)
        self.experts_per_rank = len(local_expert_ids)
        self.expert_lo = local_expert_ids[0]
        self.expert_hi = self.expert_lo + self.experts_per_rank

        shared_intermediate = cfg.moe_intermediate_size * cfg.num_shared_experts
        attention_dp = model_config.mapping.enable_attention_dp
        shared_model_config = copy.copy(model_config)
        shared_model_config.quant_config = QuantConfig()
        # Under attention DP each rank owns different tokens, so the shared
        # expert is replicated (TP size 1) and must not reduce across ranks.
        #
        # Replication is a limitation, not a design goal. Sharding it under
        # attention DP would need the DP group's tokens all-gathered before the
        # GEMMs and scattered back after -- ConfigurableMoE owns its own
        # reduction, so column-shard partial sums have no existing collective to
        # ride on, and joining them to the MoE combine needs a partial-carry
        # hook in the wrapper (follow-up).
        #
        # The cost is concentrated on the decode path, which is weight-bandwidth
        # bound: at DEP16 every rank re-reads the full shared-expert
        # gate_up+down every step. Order of magnitude with the K3 dims (92 MoE
        # layers, hidden 7168, shared intermediate 6144, bf16) that is ~24 GB
        # per rank per step, against a few MB of all-gathered activations at
        # c256. The FP8 block-scale read of these projections (on by default,
        # see KIMI_K3_FP8_WEIGHT_READ_MOE_MLP) halves that read today without
        # needing the collective.
        #
        # Otherwise GatedMLP owns the row-parallel reduction, which runs on
        # the auxiliary stream used for the shared-expert branch.
        # Fused-communication routed backends already return the cross-rank
        # combined result and need no outer routed all-reduce.
        use_shared_tp = not attention_dp and model_config.mapping.tp_size > 1
        # CuteDSL is the validated scope, not a correctness dependency:
        # DeepGEMM rejects TP without attention DP.
        defer_shared_ar_always = (
            use_shared_tp
            and routed_moe_model_config.moe_backend == "MEGAMOE_CUTEDSL"
            and self.routed_experts.backend.scheduler_kind == MoESchedulerKind.FUSED_COMM
        )
        # TRTLLM_K3_DEFER_SHARED_AR extends the deferral to the other backends above a token count.
        self._defer_shared_allreduce = defer_shared_ar_always or (
            use_shared_tp and _K3_DEFER_SHARED_AR
        )
        self._defer_shared_ar_min_tokens = (
            None if defer_shared_ar_always else _K3_DEFER_SHARED_AR_MIN_TOKENS
        )
        self._reduce_routed_output = (
            use_shared_tp
            and self.routed_experts.backend.scheduler_kind != MoESchedulerKind.FUSED_COMM
        )
        if self._reduce_routed_output and self.routed_experts.all_reduce is None:
            raise RuntimeError(
                "Kimi K3 direct MoE tensor parallelism requires the "
                "ConfigurableMoE all-reduce even when reduce_results=False."
            )
        # TRTLLM_K3_MERGED_MOE_AR: the shared expert hands back its row-parallel partial and the
        # routed reduction sums it together with the latent partial (``_merged_reduce``). The
        # shared partial is reduced as rows of the latent width, so the hidden size must be a
        # multiple of it.
        self._merge_moe_allreduce = (
            _K3_MERGED_MOE_AR
            and self._reduce_routed_output
            and cfg.hidden_size % self.moe_hidden_size == 0
        )
        if _K3_LATENT_AR_QUANT and self._merge_moe_allreduce:
            logger.warning_once(
                "TRTLLM_K3_LATENT_AR_QUANT=1 together with TRTLLM_K3_MERGED_MOE_AR=1: token counts up to "
                f"{_K3_MERGED_MOE_AR_MAX_TOKENS} (all of decode) take the merged all-reduce, which has "
                "precedence; the latent AR + RMSNorm + FP8 quant applies only above that.",
                key="kimi_k3_latent_ar_quant_vs_merged_moe_ar",
            )
        self.shared_experts = GatedMLP(
            hidden_size=cfg.hidden_size,
            intermediate_size=shared_intermediate,
            bias=False,
            activation=SituAndMul(
                beta=situ_beta,
                linear_beta=situ_linear_beta,
                use_fused_activation=True,
                overlaps_moe_dispatch=attention_dp,
            ),
            dtype=dtype,
            config=shared_model_config,
            overridden_tp_size=1 if attention_dp else None,
            reduce_output=use_shared_tp,
            layer_idx=layer_idx,
            is_shared_expert=True,
        )
        # Set when the shared expert's TP-sharded down projection is converted
        # to the FP8 weight read, which does not reduce its output itself.
        self.shared_down_all_reduce = None
        # TRTLLM_K3_SHARED_LOW_M: ``({"gate_up" | "down": {row bucket: SplitKTactic}}, pdl)`` once armed
        # (``prepare_shared_low_m``).
        self._shared_low_m = None
        # Side stream (+ fork/join events) for overlapping shared-expert
        # compute with the routed chain. Only engaged when multi-stream is
        # active (CUDA graphs on); otherwise both run in order on the default
        # stream.
        self.shared_expert_stream = aux_stream_dict[AuxStreamType.MoeShared]
        # TRTLLM_K3_L2_PREFETCH: ``rows -> None`` fork, installed by ``KimiLinearModel``.
        self._l2pf_in_moe = None
        self.moe_main_event = torch.cuda.Event()
        self.moe_shared_event = torch.cuda.Event()
        self.moe_routed_event = torch.cuda.Event() if self._defer_shared_allreduce else None
        self.latent_down_stream = _k3_latent_down_stream(
            aux_stream_dict, routed_moe_model_config.moe_backend
        )
        has_latent_stream = self.latent_down_stream is not None
        self.moe_latent_fork_event = torch.cuda.Event() if has_latent_stream else None
        self.moe_latent_ready_event = torch.cuda.Event() if has_latent_stream else None
        # TRTLLM_K3_FRONT_PRIO: the router GEMM + routing tail stream (+ fork/join events).
        self.router_stream = _k3_front_streams()[1] if _K3_FRONT_PRIO else None
        self.moe_router_fork_event = torch.cuda.Event() if _K3_FRONT_PRIO else None
        self.moe_router_ready_event = torch.cuda.Event() if _K3_FRONT_PRIO else None
        self.routed_expert_down_proj = nn.Linear(
            cfg.hidden_size, self.moe_hidden_size, bias=False, dtype=dtype
        )
        self.routed_expert_up_proj = nn.Linear(
            self.moe_hidden_size, cfg.hidden_size, bias=False, dtype=dtype
        )
        # Stock fused RMSNorm (flashinfer kernel; the no-flashinfer
        # fallback is the same fp32-variance eager math as KimiK3RMSNorm).
        self.routed_expert_norm = RMSNorm(
            hidden_size=self.moe_hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )

    def prepare_shared_low_m(self) -> Optional[str]:
        """Arm TRTLLM_K3_SHARED_LOW_M once the weights are final: pick the split-K tactic of each shared GEMM per row
        bucket and compile them (CuTe DSL JIT) here, outside CUDA graph capture. Returns ``None`` once armed, else
        why the shared expert keeps cuBLAS."""
        blocker = self._shared_low_m_blocker()
        if blocker is not None:
            return blocker
        from ..cute_dsl_kernels.blackwell import low_m_bf16_splitk as splitk
        from ..flashinfer_utils import get_env_enable_pdl

        shared = self.shared_experts
        pdl = bool(get_env_enable_pdl())
        tactics = {}
        for name, proj in (("gate_up", shared.gate_up_proj), ("down", shared.down_proj)):
            n, k = proj.weight.shape
            table = {}
            for rows, spec in _K3_SHARED_LOW_M_TACTICS[name].items():
                tactic = splitk.SplitKTactic(*spec)
                try:
                    splitk.validate_tactic(tactic, rows, n, k)
                except ValueError:
                    tactic = splitk.default_tactic(rows, n, k)
                table[rows] = tactic
            tactics[name] = table
        device = shared.gate_up_proj.weight.device
        for rows in _K3_SHARED_LOW_M_TACTICS["gate_up"]:
            x = torch.zeros((rows, shared.gate_up_proj.weight.shape[1]), dtype=torch.bfloat16, device=device)
            h = torch.empty((rows, shared.gate_up_proj.weight.shape[0]), dtype=torch.bfloat16, device=device)
            splitk.run_splitk_dense(x, shared.gate_up_proj.weight.t(), None, h, pdl, tactics["gate_up"][rows])
            h2 = shared.activation(h)
            y = torch.empty((rows, shared.down_proj.weight.shape[0]), dtype=torch.bfloat16, device=device)
            splitk.run_splitk_dense(h2, shared.down_proj.weight.t(), None, y, pdl, tactics["down"][rows])
        self._shared_low_m = (tactics, pdl)
        return None

    def _shared_low_m_blocker(self) -> Optional[str]:
        """Why the shared expert cannot take the low-M split-K path, or ``None``. Eligible: the TP shared expert as
        built for decode -- BF16 fused [gate | up] and down shards, fused SiTU, no bias, its partial reduced by the
        down projection's own all-reduce from a plain output tensor (as ``Linear.forward`` does unless the GEMM is
        fused with the all-reduce or cuBLAS writes into the NCCL window), no FP8 weight read."""
        from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

        shared = self.shared_experts
        if not IS_CUTLASS_DSL_AVAILABLE:
            return "CuTe DSL unavailable"
        if not is_sm_100f():
            return "not an SM100-family GPU"
        if not isinstance(shared, GatedMLP):
            return "shared expert is not a GatedMLP"
        if self.shared_down_all_reduce is not None:
            return "shared down projection runs the FP8 weight read"
        activation = shared.activation
        if not (isinstance(activation, SituAndMul) and activation.use_fused_activation):
            return "activation is not the fused SiTU"
        gate_up, down = shared.gate_up_proj, shared.down_proj
        if not (isinstance(gate_up, TrtllmLinear) and isinstance(down, TrtllmLinear)):
            return "projections are not TRT-LLM Linear modules"
        if gate_up.bias is not None or down.bias is not None:
            return "bias"
        if gate_up.weight.dtype != torch.bfloat16 or down.weight.dtype != torch.bfloat16:
            return f"weight dtypes {gate_up.weight.dtype} / {down.weight.dtype}"
        if not (gate_up.weight.is_contiguous() and down.weight.is_contiguous()):
            return "non-contiguous weight"
        two_inter, hidden = gate_up.weight.shape
        if two_inter % 2 or tuple(down.weight.shape) != (hidden, two_inter // 2):
            return f"weight shapes {tuple(gate_up.weight.shape)} / {tuple(down.weight.shape)}"
        if gate_up.tp_mode != TensorParallelMode.COLUMN or gate_up.gather_output:
            return "gate/up is not a column-parallel shard without gather"
        if down.tp_mode != TensorParallelMode.ROW or not down.reduce_output or down.all_reduce is None:
            return "down is not a reduced row-parallel shard"
        if getattr(down, "use_fused_gemm_allreduce", False):
            return "down runs the fused GEMM + all-reduce"
        if (
            getattr(down, "use_custom_cublas_mm", False)
            and down.all_reduce.uses_nccl_symmetric_memory_window()
        ):
            return "down writes its cuBLAS output into the NCCL window"
        if any(
            getattr(getattr(proj, "partition_plan", None), "enabled", False)
            for proj in (gate_up, down)
        ):
            return "uGPU partition plan"
        # No LoRA check: GatedMLP always attaches LoRA layers to its projections, but they only apply when
        # ``lora_params`` are passed, and the MoE runtime calls the shared expert without them.
        if (
            shared._can_fuse_gate_up_swiglu_fp4out()
            or shared._can_fuse_gate_up_swiglu()
            or shared._can_fuse_swiglu_fp8_quant()
        ):
            return "fused gate/up activation path"
        return None

    def _shared_low_m_partial(
        self, hidden_states: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """The shared expert's row-parallel partial (into ``out`` if given) from the low-M split-K GEMMs, or ``None``
        (not armed / not a decode batch)."""
        state = self._shared_low_m
        if (
            state is None
            or hidden_states.dim() != 2
            or not 0 < hidden_states.shape[0] <= _K3_SHARED_LOW_M_MAX_ROWS
            or hidden_states.dtype != torch.bfloat16
            # The kernel takes dense, 32-byte aligned operands (TMA); anything else keeps cuBLAS.
            or not hidden_states.is_contiguous()
            or hidden_states.data_ptr() % 32
            or torch.compiler.is_compiling()
        ):
            return None
        from ..cute_dsl_kernels.blackwell import low_m_bf16_splitk as splitk

        tactics, pdl = state
        rows = hidden_states.shape[0]
        bucket = 8 if rows <= 8 else 16 if rows <= 16 else 32
        shared = self.shared_experts
        gate_up_w, down_w = shared.gate_up_proj.weight, shared.down_proj.weight
        h = torch.empty((rows, gate_up_w.shape[0]), dtype=torch.bfloat16, device=hidden_states.device)
        splitk.run_splitk_dense(hidden_states, gate_up_w.t(), None, h, pdl, tactics["gate_up"][bucket])
        h = shared.activation(h)
        if out is None:
            out = torch.empty((rows, down_w.shape[0]), dtype=torch.bfloat16, device=hidden_states.device)
        splitk.run_splitk_dense(h, down_w.t(), None, out, pdl, tactics["down"][bucket])
        return out

    def _defer_shared_ar_for(self, num_tokens: int) -> bool:
        """Whether the shared all-reduce waits for the routed experts at this token count."""
        if not self._defer_shared_allreduce:
            return False
        min_tokens = self._defer_shared_ar_min_tokens
        if min_tokens is None:
            return True
        # A compiled graph keeps the default launch: the comparison would guard on the token count.
        return not torch.compiler.is_compiling() and num_tokens > min_tokens

    def _shared_all_reduce(self) -> nn.Module:
        """The shared expert's row-parallel reduction (kept aside if its down projection is FP8)."""
        if self.shared_down_all_reduce is not None:
            return self.shared_down_all_reduce
        return self.shared_experts.down_proj.all_reduce

    def _merged_reduce_buffers(
        self, hidden_states: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """``(buffer, zero_residual)`` of the merged MoE all-reduce, or ``None`` to keep two.

        ``buffer`` is flat: the routed latent partial ``[M, moe_hidden_size]`` followed by the
        shared-expert partial ``[M, hidden_size]``, both contiguous.
        """
        num_tokens = hidden_states.shape[0]
        if (
            not self._merge_moe_allreduce
            or num_tokens == 0
            or 0 < _K3_MERGED_MOE_AR_MAX_TOKENS < num_tokens
            or hidden_states.dtype != torch.bfloat16
            or torch.compiler.is_compiling()
        ):
            return None
        numel = num_tokens * (self.moe_hidden_size + self.hidden_size)
        zero_residual = _k3_zero_residual(numel, hidden_states.device)
        if zero_residual is None:
            return None
        return torch.empty_like(zero_residual), zero_residual

    def _merged_quant_blocker(self, num_tokens: int, dtype: torch.dtype) -> Optional[str]:
        """Why the merged all-reduce cannot emit the FP8 latent of the up-projection (``None``: it can).

        Checked per call: the up-projection becomes an FP8 weight read only after weight loading, and only the
        MNNVL all-reduce implements the quantized epilogue (R128c4, the Rubin CuTe DSL MXFP8 GEMM's layout).
        """
        if not _K3_MERGED_AR_QUANT:
            return "TRTLLM_K3_MERGED_AR_QUANT is not set"
        if dtype != torch.bfloat16:
            return f"the merged buffer is {dtype}, not bfloat16"
        if self.moe_hidden_size % 128 != 0:
            return f"the latent width {self.moe_hidden_size} is not a multiple of 128"
        if torch.compiler.is_compiling():
            return "torch.compile is tracing"
        if 0 < _K3_MERGED_MOE_AR_MAX_TOKENS < num_tokens:
            return f"{num_tokens} tokens exceed TRTLLM_K3_MERGED_MOE_AR_MAX_TOKENS={_K3_MERGED_MOE_AR_MAX_TOKENS}"
        if getattr(self.routed_experts.all_reduce, "mnnvl_allreduce", None) is None:
            return "the MoE all-reduce is not MNNVL"
        up_proj = self.routed_expert_up_proj
        if not (
            isinstance(up_proj, _Fp8BlockScaleWeightReadLinear)
            and up_proj.supports_prequantized_input
        ):
            return (
                "the latent up-projection is not the FP8 weight read with the Rubin R128c4 CuTe DSL MXFP8 GEMM "
                "(KIMI_K3_FP8_WEIGHT_READ_MOE_MLP=1)"
            )
        return None

    def _merged_reduce(
        self, buffer: torch.Tensor, zero_residual: torch.Tensor, num_tokens: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """All-reduce ``[routed latent partial | shared partial]`` in one collective.

        The buffer is viewed as rows of the latent width (a shared row spans
        ``hidden_size / moe_hidden_size`` of them) and reduced with the residual-RMSNorm fusion
        against a zero residual: the residual output is the plain sum of every row, and the norm
        output of the first ``num_tokens`` rows is ``routed_expert_norm`` of the reduced latent.
        Returns ``(normed latent [M, moe_hidden_size], None, reduced shared [M, hidden_size])``; with
        ``TRTLLM_K3_MERGED_AR_QUANT`` and no blocker, ``(FP8 latent, R128c4 scales, reduced shared)`` instead,
        the latent being quantized by the all-reduce epilogue.
        """
        latent = self.moe_hidden_size
        rows = buffer.numel() // latent
        # Once per token count: the evidence that a run took the merged reduction.
        logger.info_once(
            f"Kimi K3 merged MoE all-reduce: M={num_tokens}, [{rows}, {latent}] rows",
            key=f"kimi_k3_merged_moe_allreduce_{num_tokens}",
        )
        quant_blocker = self._merged_quant_blocker(num_tokens, buffer.dtype)
        if quant_blocker is None:
            latent_fp8, latent_scale, reduced = self.routed_experts.all_reduce(
                buffer.view(rows, latent),
                all_reduce_params=AllReduceParams(
                    fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4,
                    residual=zero_residual.view(rows, latent),
                    norm_weight=self.routed_expert_norm.weight,
                    eps=float(self.routed_expert_norm.variance_epsilon),
                    quant_rows=num_tokens,
                ),
            )
            return (
                latent_fp8,
                latent_scale,
                reduced[num_tokens:].view(num_tokens, self.hidden_size),
            )
        if _K3_MERGED_AR_QUANT:
            logger.warning_once(
                f"TRTLLM_K3_MERGED_AR_QUANT=1 but the merged MoE all-reduce stays unquantized: {quant_blocker}",
                key=f"kimi_k3_merged_ar_quant_off_{quant_blocker}",
            )
        normed, reduced = self.routed_experts.all_reduce(
            buffer.view(rows, latent),
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=zero_residual.view(rows, latent),
                norm_weight=self.routed_expert_norm.weight,
                eps=float(self.routed_expert_norm.variance_epsilon),
            ),
        )
        return normed[:num_tokens], None, reduced[num_tokens:].view(num_tokens, self.hidden_size)

    def _latent_ar_quant_blocker(
        self, moe_all_reduce: nn.Module, routed_partial: torch.Tensor
    ) -> Optional[str]:
        """Why the routed all-reduce cannot emit the FP8 latent that the up-projection consumes (``None``: it can).

        Checked per call: the up-projection becomes an FP8 weight read only after weight loading, and the MNNVL
        all-reduce is the only implementation of the quantized epilogues (R128c4 on SM107, DeepGEMM's packed
        MN-major layout on SM100/103).
        """
        if not _K3_LATENT_AR_QUANT:
            return "TRTLLM_K3_LATENT_AR_QUANT is not set"
        if routed_partial.dtype != torch.bfloat16:
            return f"the routed partial is {routed_partial.dtype}, not bfloat16"
        if routed_partial.shape[0] == 0:
            return "the batch has no tokens"
        if routed_partial.shape[-1] % 128 != 0:
            return f"the latent width {routed_partial.shape[-1]} is not a multiple of 128"
        if torch.compiler.is_compiling():
            return "torch.compile is tracing"
        if getattr(moe_all_reduce, "mnnvl_allreduce", None) is None:
            return "the MoE all-reduce is not MNNVL"
        up_proj = self.routed_expert_up_proj
        if not (
            isinstance(up_proj, _Fp8BlockScaleWeightReadLinear)
            and (
                up_proj.supports_prequantized_input
                or up_proj.supports_deepgemm_prequantized_input
            )
        ):
            return (
                "the latent up-projection is not the FP8 weight read with a prequantized input (CuTe DSL MXFP8 "
                "GEMM on SM107, DeepGEMM on SM100/103; KIMI_K3_FP8_WEIGHT_READ_MOE_MLP=1)"
            )
        return None

    @staticmethod
    def _routed_projection(hidden_states: torch.Tensor, projection: nn.Module) -> torch.Tensor:
        if _K3_DISABLE_MIN_LATENCY_LATENT_PROJ or not isinstance(projection, nn.Linear):
            return projection(hidden_states)
        return torch.ops.trtllm.dsv3_fused_a_gemm_op(
            hidden_states, projection.weight.t(), None, None
        )

    def _can_fuse_latent_norm_quant(self, routed_latent: torch.Tensor) -> bool:
        up = self.routed_expert_up_proj
        norm = self.routed_expert_norm
        return (
            _K3_FUSED_LATENT_NORM_QUANT
            and isinstance(up, _Fp8BlockScaleWeightReadLinear)
            and up.supports_prequantized_input
            # The fused kernel implements the plain FlashInfer formula bf16((x * rstd) * w).
            and not norm.use_gemma
            and not norm.use_cuda_tile
            and not norm.is_nvfp4
            and norm.weight.dtype == torch.bfloat16
            and routed_latent.is_cuda
            and routed_latent.dim() == 2
            and routed_latent.dtype == torch.bfloat16
            and routed_latent.stride(-1) == 1
            # Op limits (fp8Quantize.cpp): k % 128 == 0, k <= 16384, 16-byte aligned rows.
            and routed_latent.shape[-1] % 128 == 0
            and routed_latent.shape[-1] <= 16384
            and routed_latent.stride(0) % 8 == 0
            and routed_latent.data_ptr() % 16 == 0
        )

    def _latent_norm_up_projection(self, routed_latent: torch.Tensor) -> torch.Tensor:
        """Latent RMSNorm + up-projection of a combined routed result."""
        if self._can_fuse_latent_norm_quant(routed_latent):
            activation, activation_scale = (
                torch.ops.trtllm.rmsnorm_fp8_quantize_1x128_cutedsl_ue8m0(
                    routed_latent,
                    self.routed_expert_norm.weight,
                    float(self.routed_expert_norm.variance_epsilon),
                )
            )
            return self.routed_expert_up_proj.forward_prequantized(activation, activation_scale)
        normed = self.routed_expert_norm(routed_latent)
        return self._routed_projection(normed, self.routed_expert_up_proj)

    def accepts_fp8_input(self) -> bool:
        """Whether ``forward`` can use a prequantized ``hidden_fp8`` (TRTLLM_K3_ATTN_RES_FP8_OUT).

        Only the FP8 weight-read latent-down projection consumes it, on the paths that run that
        projection by itself (not the fused router + latent-down GEMM).
        """
        from ..cute_dsl_kernels.blackwell import k3_attn_res

        down = self.routed_expert_down_proj
        if not isinstance(down, _Fp8BlockScaleWeightReadLinear):
            if k3_attn_res.SF_DEEPGEMM:
                logger.warning_once(
                    "Kimi K3 attn_res FP8 DG: latent-down is not the FP8 weight-read linear "
                    f"({type(down).__name__}); the FP8 hand-off is NOT engaged",
                    key="kimi_k3_attn_res_fp8_dg_not_engaged",
                )
            return False
        ok = down.supports_prequantized_input or _attn_res_fp8_deepgemm(down)
        if k3_attn_res.SF_DEEPGEMM and not ok:
            logger.warning_once(
                "Kimi K3 attn_res FP8 DG: latent-down cannot take DeepGEMM prequantized input; "
                "the FP8 hand-off is NOT engaged",
                key="kimi_k3_attn_res_fp8_dg_not_engaged",
            )
        return ok

    def _latent_down(
        self, hidden_states: torch.Tensor, hidden_fp8: Optional[_Fp8Activation]
    ) -> torch.Tensor:
        """The latent-down projection, from the prequantized input when there is one."""
        if hidden_fp8 is not None:
            down = self.routed_expert_down_proj
            if _attn_res_fp8_deepgemm(down):
                # TRTLLM_K3_ATTN_RES_FP8_DG: the attn_res kernel wrote DeepGEMM's packed scales.
                logger.info_once(
                    "Kimi K3 attn_res FP8 DG: latent-down consumes the DeepGEMM-layout FP8 "
                    "activation (engaged)",
                    key="kimi_k3_attn_res_fp8_dg_latent_engaged",
                )
                rows = hidden_fp8.act.shape[0]
                words = hidden_fp8.scale.view(torch.int32)
                scale = words.as_strided((rows, words.numel() // ((rows + 3) // 4 * 4)), (1, (rows + 3) // 4 * 4))
                return down.forward_prequantized_deepgemm(hidden_fp8.act, scale)
            return down.forward_prequantized(hidden_fp8.act, hidden_fp8.scale)
        return self._routed_projection(hidden_states, self.routed_expert_down_proj)

    def _route_tail_target(self, num_tokens: int) -> Optional[Tuple[int, int]]:
        """``(local_expert_offset, local_num_experts)`` if the CuTe routing tail serves this
        forward (``TRTLLM_K3_ROUTE_TAIL``), else ``None``."""
        if not _K3_ROUTE_TAIL or torch.compiler.is_compiling():
            return None
        routing = self.routed_experts.routing_method
        backend = self.routed_experts.backend
        if not isinstance(routing, _KimiK3RoutingMethod) or self.routed_experts.use_dp:
            return None
        if not self._backend_takes_presorted_route(backend):
            return None
        slot_start = getattr(backend, "slot_start", None)
        num_local = getattr(backend, "expert_size_per_partition", None)
        if (
            slot_start is None
            or num_local is None
            or getattr(backend, "num_slots", None) != self.gate.num_experts
        ):
            return None
        from ..cute_dsl_kernels.blackwell import k3_route_tail

        if not 1 <= num_tokens <= min(_K3_ROUTE_TAIL_MAX_M, k3_route_tail.WIDE_MAX_M):
            return None
        if num_tokens > k3_route_tail.MAX_M:
            if not k3_route_tail.wide_sort_fits(num_tokens, num_local):
                return None
            # The multi-CTA kernel's workspace must exist before graph capture.
            device = self.gate.e_score_correction_bias.device
            if not torch.cuda.is_current_stream_capturing():
                k3_route_tail.wide_workspace(device)
            elif not k3_route_tail.wide_workspace_ready(device):
                return None
        return slot_start, num_local

    @staticmethod
    def _backend_takes_presorted_route(backend) -> bool:
        """Only the NVFP4 path of ``CuteDslFusedMoE`` itself (not its subclasses, uGPU or BF16)
        consumes the routing tail's ``moe_sort`` outputs; elsewhere the tail would pay for a sort
        that is thrown away."""
        from ..modules.fused_moe.fused_moe_cute_dsl import CuteDslFusedMoE

        return (
            type(backend) is CuteDslFusedMoE
            and getattr(backend, "_ugpu_runtime", None) is None
            and backend.has_nvfp4
        )

    @staticmethod
    def _attach_route(
        outs: Tuple[torch.Tensor, ...], target: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(topk_ids, topk_weights)`` of a routing-tail result; the ids carry this rank's
        ``moe_sort`` outputs (tile 128) for the CuteDSL backend."""
        topk_ids = outs[0]
        topk_ids._k3_presorted = ((target[0], target[1], 128), tuple(outs[2:8]))
        return topk_ids, outs[1]

    def _tail_route(
        self, logits: torch.Tensor, target: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The routing tail on ``logits`` (the ``deferred`` router of ``_KimiK3RoutingMethod``)."""
        outs = torch.ops.trtllm.k3_route_tail(
            logits,
            self.gate.e_score_correction_bias,
            float(self.gate.routed_scaling_factor),
            target[0],
            target[1],
            128,
        )
        return self._attach_route(outs, target)

    def _can_umma_route(self, hidden_states: torch.Tensor) -> bool:
        """Whether ``TRTLLM_K3_ROUTER_GEMM=umma`` computes this forward's router logits (the
        caller has checked that the routing tail serves it)."""
        if (
            _K3_ROUTER_GEMM != "umma"
            or not _K3_ROUTER_GEMM_MIN_M <= hidden_states.shape[0] <= _K3_ROUTER_GEMM_MAX_M
        ):
            return False
        from ..cute_dsl_kernels.blackwell import k3_router_umma

        return k3_router_umma.can_run(hidden_states, self.gate.weight)

    def _umma_router_partials(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 split-K partial router logits ``[S, M, 896]`` of the UMMA router GEMM."""
        from ..cute_dsl_kernels.blackwell import k3_router_umma

        num_tokens = hidden_states.shape[0]
        # Once per token count: the evidence that a run took this route.
        logger.info_once(
            f"Kimi K3 router GEMM on tcgen05 UMMA ({k3_router_umma.DEFAULT_SPLITS} split-K "
            f"partials, routing tail sums them): M={num_tokens}",
            key=f"kimi_k3_router_umma_{num_tokens}",
        )
        partials = torch.empty(
            (k3_router_umma.DEFAULT_SPLITS, num_tokens, self.gate.num_experts),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        k3_router_umma.run_k3_router_umma(hidden_states, self.gate.weight, partials)
        return partials

    def _router_chain(
        self, hidden_states: torch.Tensor, route_target: Optional[Tuple[int, int]]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """``(router_logits, router_partials, early_route)``: the router GEMM, then the early
        routing tail (``_early_route``)."""
        router_partials = None
        if route_target is not None and self._can_umma_route(hidden_states):
            # The partials replace the logits; the tail sums them when the routed experts
            # ask for the routing (see _K3_ROUTER_GEMM).
            router_partials = self._umma_router_partials(hidden_states)
            router_logits = router_partials[0]
        else:
            router_logits = self.gate.compute_logits(hidden_states)
        early_route = self._early_route(router_logits, router_partials, route_target)
        return router_logits, router_partials, early_route

    def _early_route(
        self,
        router_logits: torch.Tensor,
        router_partials: Optional[torch.Tensor],
        route_target: Optional[Tuple[int, int]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """``TRTLLM_K3_ROUTE_EARLY``: the routing tail right after the router GEMM, beside the
        latent down-projection (with the UMMA router GEMM it sums the split-K partials)."""
        if not _K3_ROUTE_EARLY or route_target is None:
            return None
        return self._tail_route(
            router_logits if router_partials is None else router_partials, route_target
        )

    def _front_router_stream(self) -> Optional[torch.cuda.Stream]:
        """``TRTLLM_K3_FRONT_PRIO``: the router stream, when this forward forks streams."""
        if self.router_stream is None or not do_multi_stream() or torch.compiler.is_compiling():
            return None
        return self.router_stream

    def _tail_route_partials(
        self, partials: torch.Tensor, logits: torch.Tensor, target: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The routing tail on a router GEMM's split-K partials (``logits``, the first split, is
        the placeholder the routed experts were handed)."""
        return self._tail_route(partials, target)

    # The TP CuteDSL gate scopes validation; fusion does not depend on it.
    def _can_fuse_router_down(self, hidden_states: torch.Tensor) -> bool:
        if (
            torch.compiler.is_compiling()
            or _K3_DISABLE_MIN_LATENCY_LATENT_PROJ
            or not hidden_states.is_cuda
            or self.routed_experts.use_dp
            or self.routed_experts.parallel_size <= 1
            or self.routed_experts.moe_backend != "MEGAMOE_CUTEDSL"
            or self.routed_experts.backend.scheduler_kind != MoESchedulerKind.FUSED_COMM
            or get_sm_version() != 107
        ):
            return False
        down = self.routed_expert_down_proj
        if not isinstance(down, nn.Linear) or down.bias is not None:
            return False
        if (
            hidden_states.ndim != 2
            or not 1 <= hidden_states.shape[0] <= 16
            or hidden_states.shape[1] != 7168
            or self.gate.weight.shape != (896, 7168)
            or down.weight.shape != (3584, 7168)
        ):
            return False
        # Inspect the loaded weights: FP8 conversion can replace the down module.
        return all(
            tensor.dtype == torch.bfloat16
            and tensor.is_cuda
            and tensor.device == hidden_states.device
            and tensor.stride() == (7168, 1)
            and tensor.data_ptr() % 16 == 0
            for tensor in (hidden_states, self.gate.weight, down.weight)
        )

    @staticmethod
    def _select_moe_tp_ep(mapping: Mapping) -> Tuple[int, int]:
        """Resolve the routed-expert ``(moe_tp, moe_ep)`` split.

        Precedence:

        1. Explicit ``moe_tensor_parallel_size`` / ``moe_expert_parallel_size``
           from the user config. Detected via
           ``mapping.moe_tp_ep_user_specified`` so the auto-resolved mapping
           default (``moe_tp=tp_size, moe_ep=1``) is NOT mistaken for a TP
           request.
        2. Default: EP-only (``moe_tp=1, moe_ep=tp_size``), the historical
           K3 layout.
        """
        tp_size = mapping.tp_size
        if getattr(mapping, "moe_tp_ep_user_specified", False):
            return mapping.moe_tp_size, mapping.moe_ep_size
        return 1, tp_size

    @staticmethod
    def _resolve_routed_quant_config(model_config: ModelConfig, layer_idx: int) -> QuantConfig:
        """Routed-expert quantization for ``layer_idx``, taken from the checkpoint.

        ``nvidia/Kimi-K3-NVFP4`` declares the routed experts per layer as
        ``NVFP4`` with ``group_size=16``; the original ``moonshotai/Kimi-K3``
        declares nothing per layer and keeps the historical
        ``W4A8_MXFP4_MXFP8`` default. Reading the checkpoint instead of
        hardcoding is what lets one code path serve both.
        """
        per_layer = getattr(model_config, "quant_config_dict", None)
        if per_layer:
            for prefix in _K3_ROUTED_EXPERT_KEY_PREFIXES:
                for suffix in _K3_ROUTED_EXPERT_KEY_SUFFIXES:
                    cfg = per_layer.get(f"{prefix}layers.{layer_idx}.{suffix}")
                    if cfg is not None and cfg.quant_algo is not None:
                        # Logged once per layer: the routed-expert format decides
                        # which MoE backends can serve this checkpoint at all.
                        logger.debug(
                            "Kimi K3 layer %d routed experts: %s (group_size=%s) "
                            "from the checkpoint",
                            layer_idx,
                            cfg.quant_algo,
                            cfg.group_size,
                        )
                        return cfg
        logger.debug(
            "Kimi K3 layer %d routed experts: no per-layer quant config in the "
            "checkpoint, defaulting to %s",
            layer_idx,
            _K3_DEFAULT_ROUTED_QUANT_ALGO,
        )
        return QuantConfig(quant_algo=_K3_DEFAULT_ROUTED_QUANT_ALGO)

    @staticmethod
    def _routed_moe_model_config(model_config: ModelConfig) -> ModelConfig:
        """Build a private routed-expert mapping without mutating the shared
        config. Default split is EP-only; see ``_select_moe_tp_ep``."""
        # Every backend listed here must have a matching SiTU translation in
        # ``create_moe_backend`` -- the model passes SiTU explicitly in the
        # canonical form; no backend infers it from the checkpoint config, and
        # no backend dialect appears in this file.
        #
        # CUTLASS is admitted together with SM107 in ``fused_moe_cutlass.py``'s
        # NVFP4 ``sm_constraint`` -- ``resolve_moe_cls`` runs ``can_implement``
        # even for an explicitly requested backend, so listing it here without
        # that constraint would only trade this message for a less obvious
        # "no MoE implementation can serve this layer".
        #
        # W4A8_MXFP4_MXFP8 still excludes SM107, so MXFP4 + CUTLASS remains
        # unavailable on Rubin. That path has no GSM8K validation yet, so it is
        # left closed until measured.
        supported_backends = {
            "TRTLLM",
            "MEGAMOE_DEEPGEMM",
            "MEGAMOE_CUTEDSL",
            "CUTEDSL",
            "CUTLASS",
            "CUTEDSL_FC12",
        }
        if model_config.moe_backend not in supported_backends:
            raise ValueError(
                "Kimi K3 SiTU routed experts support "
                f"{', '.join(sorted(supported_backends))}; "
                f"got {model_config.moe_backend!r}."
            )
        if model_config.moe_load_balancer is not None:
            raise NotImplementedError(
                "Kimi K3 packed-checkpoint streaming does not yet support "
                "EPLB or replicated expert slots."
            )
        mapping = model_config.mapping
        if getattr(mapping, "_dwdp_size", 0) > 1:
            # DWDP does not hook the load path at all: setup_dwdp() scans the
            # model *after* every weight is loaded, reads w3_w1_weight /
            # w2_weight and their block scales straight off the backend
            # (dwdp/setup.py::collect_moe_params), copies them into fabric
            # memory, frees the originals, and rebinds param.data to a
            # composite VA view.  K3's packed-checkpoint streaming produces
            # exactly those tensors, so the two are compatible -- but only on
            # the backends that declare supports_dwdp, which is the CuteDSL
            # family (fused_moe_cute_dsl.py) and NVFP4 only.
            #
            # MEGAMOE_CUTEDSL is excluded deliberately rather than by
            # oversight: its process_weights_after_loading packs into the mega
            # buffers and shrinks the raw source params back to placeholders
            # (see maybe_finalize_layer), which has never been checked against
            # DWDP's copy-then-free of those same originals.
            if model_config.moe_backend not in ("CUTEDSL", "CUTEDSL_FC12"):
                raise NotImplementedError(
                    "Kimi K3 with DWDP requires moe_config.backend CUTEDSL or "
                    f"CUTEDSL_FC12; got {model_config.moe_backend!r}."
                )

        moe_tp, moe_ep = KimiK3MoERuntime._select_moe_tp_ep(mapping)
        if moe_tp < 1 or moe_ep < 1 or moe_tp * moe_ep != mapping.tp_size:
            raise ValueError(
                f"Kimi K3 routed MoE split moe_tp={moe_tp} x moe_ep={moe_ep} "
                f"must multiply to tp_size={mapping.tp_size}."
            )
        if moe_tp > 1 and mapping.enable_attention_dp:
            raise NotImplementedError(
                "Kimi K3 MoE tensor parallelism requires "
                "enable_attention_dp=false (the attention-DP dispatch/combine "
                "path is validated for EP-only splits)."
            )
        logger.info_once(
            f"Kimi K3 routed MoE parallelism: moe_tp={moe_tp}, "
            f"moe_ep={moe_ep} (tp_size={mapping.tp_size})",
            key="kimi_k3_moe_tp_ep_split",
        )

        mapping_dict = mapping.to_dict()
        mapping_dict["moe_cluster_size"] = 1
        mapping_dict["moe_tp_size"] = moe_tp
        mapping_dict["moe_ep_size"] = moe_ep
        routed_mapping = Mapping.from_dict(mapping_dict)

        routed_model_config = copy.copy(model_config)
        routed_model_config._frozen = False
        routed_model_config.extra_attrs = copy.copy(model_config.extra_attrs)
        routed_model_config.mapping = routed_mapping
        routed_model_config.moe_backend = model_config.moe_backend
        # MegaMoE uses this value as global DP SymmBuffer capacity, then
        # divides it by EP size for the per-rank allocation. Other backends
        # keep the user-configured value as their MoE chunking bound.
        # Preserve an explicitly larger capacity.
        if routed_model_config.moe_backend == "MEGAMOE_DEEPGEMM":
            default_moe_max_num_tokens = routed_model_config.max_num_tokens * routed_mapping.dp_size
            configured_moe_max_num_tokens = int(routed_model_config.moe_max_num_tokens or 0)
            if configured_moe_max_num_tokens < default_moe_max_num_tokens:
                logger.info_once(
                    "Kimi K3 MegaMoE raises moe_max_num_tokens from "
                    f"{configured_moe_max_num_tokens} to {default_moe_max_num_tokens} "
                    "because the global DP SymmBuffer requires capacity for "
                    "max_num_tokens * dp_size.",
                    key=(
                        "kimi_k3_megamoe_capacity_override_"
                        f"{configured_moe_max_num_tokens}_{default_moe_max_num_tokens}"
                    ),
                )
            routed_model_config.moe_max_num_tokens = max(
                configured_moe_max_num_tokens,
                default_moe_max_num_tokens,
            )
        routed_model_config._frozen = True
        return routed_model_config

    def forward(
        self,
        hidden_states: torch.Tensor,
        all_rank_num_tokens=None,
        *,
        residual: Optional[torch.Tensor] = None,
        defer_residual: bool = False,
        hidden_fp8: Optional[_Fp8Activation] = None,
    ) -> torch.Tensor:
        """``hidden_states``: ``[num_tokens, hidden_size]`` bf16.

        With ``residual``, returns ``residual + moe_output``; with ``defer_residual`` as well, a
        ``_DeferredMoEResidual`` instead where that update would be the separate BF16 add.
        ``hidden_fp8``: the same rows already quantized for the FP8 latent-down projection
        (``accepts_fp8_input``); its quantize kernel is skipped.
        """
        identity = hidden_states
        projected_input = None
        early_routed_in = None
        router_partials = None
        route_target = self._route_tail_target(hidden_states.shape[0])
        if hidden_fp8 is not None and not self.accepts_fp8_input():
            hidden_fp8 = None
        num_tokens = hidden_states.shape[0]
        merged = self._merged_reduce_buffers(hidden_states)
        # The merged all-reduce carries the shared partial after both streams join, so no separate
        # shared all-reduce is deferred.
        defer_shared_ar = merged is None and self._defer_shared_ar_for(num_tokens)
        overlap_shared_allreduce = (
            defer_shared_ar
            and do_multi_stream()
            and self.shared_expert_stream is not None
            and not torch.compiler.is_compiling()
        )
        routed_slot = shared_slot = None
        if merged is not None:
            split = num_tokens * self.moe_hidden_size
            routed_slot = merged[0][:split].view(num_tokens, self.moe_hidden_size)
            shared_slot = merged[0][split:].view(num_tokens, self.hidden_size)

        order_active = (
            bool(_K3_SHARED_ORDER)
            and num_tokens >= _K3_SHARED_ORDER_MIN_ROWS
            and _K3_SHARED_EARLY_FORK
            and merged is None
            and not defer_shared_ar
            and not overlap_shared_allreduce
            and do_multi_stream()
            and self.shared_expert_stream is not None
            and not torch.compiler.is_compiling()
        )

        def _shared_output():
            final_all_reduce_params = (
                AllReduceParams(enable_allreduce=False)
                if defer_shared_ar or merged is not None or order_active
                else None
            )
            # TRTLLM_K3_SHARED_LOW_M: the same partial from the low-M split-K GEMMs (merged: written in place).
            partial = self._shared_low_m_partial(identity, out=shared_slot)
            if partial is not None:
                shared_out = self.shared_experts.down_proj.all_reduce(
                    partial, all_reduce_params=final_all_reduce_params
                )
            else:
                shared_out = self.shared_experts(
                    identity, final_all_reduce_params=final_all_reduce_params
                )
            if merged is not None:
                # The partial joins the routed reduction (``_merged_reduce``). The Rubin MXFP8
                # down projection returns its own tensor, so this is one copy.
                if shared_out.data_ptr() != shared_slot.data_ptr():
                    shared_slot.copy_(shared_out)
                return shared_slot
            if order_active:
                return shared_out
            if overlap_shared_allreduce:
                # Wait for all routed chunks, but overlap the norm/up tail.
                self.moe_routed_event.wait()
                shared_out = self._shared_all_reduce()(shared_out)
            elif self.shared_down_all_reduce is not None and not defer_shared_ar:
                shared_out = self.shared_down_all_reduce(shared_out)
            return shared_out

        # TRTLLM_K3_SHARED_EARLY_FORK: the shared expert forks here, at the MoE entry, so it runs beside the
        # router GEMM and the latent down-projection instead of starting after the router GEMM. Not with the
        # deferred shared all-reduce, whose wait needs the routed chain's event first.
        shared_early = (
            _K3_SHARED_EARLY_FORK
            and not overlap_shared_allreduce
            and do_multi_stream()
            and self.shared_expert_stream is not None
            and not torch.compiler.is_compiling()
        )
        shared_out = None
        order_events = None
        if shared_early and order_active:
            if getattr(self, "_k3_order_events", None) is None:
                self._k3_order_events = {
                    k: torch.cuda.Event() for k in ("gemm", "post_fc1", "post_fc2")
                }
            order_events = self._k3_order_events
            self.moe_main_event.record()
            with torch.cuda.stream(self.shared_expert_stream):
                self.moe_main_event.wait()
                shared_out = _shared_output()
                order_events["gemm"].record()
                if _K3_SHARED_ORDER == "fc1pre":
                    shared_out = self._shared_all_reduce()(shared_out)
                    self.moe_shared_event.record()
        elif shared_early:
            self.moe_main_event.record()
            with torch.cuda.stream(self.shared_expert_stream):
                self.moe_main_event.wait()
                shared_out = _shared_output()
                self.moe_shared_event.record()
        if self._can_fuse_router_down(hidden_states):
            router_logits, projected_input = torch.ops.trtllm.dsv3_router_latent_gemm_op(
                hidden_states, self.gate.weight, self.routed_expert_down_proj.weight
            )
            early_route = self._early_route(router_logits, None, route_target)
        else:
            if (
                self.latent_down_stream is not None
                and do_multi_stream()
                and not torch.compiler.is_compiling()
            ):
                # Forked ahead of the router GEMM: the latent chain needs only
                # hidden_states.
                self.moe_latent_fork_event.record()
                with torch.cuda.stream(self.latent_down_stream):
                    self.moe_latent_fork_event.wait()
                    early_routed_in = self._latent_down(hidden_states, hidden_fp8)
                    self.moe_latent_ready_event.record()
                # No record_stream (under graph capture it holds every layer's
                # blocks until capture ends): both tensors are read on main only
                # after the join, and later work on this stream forks from main.
            router_stream = self._front_router_stream()
            if router_stream is None:
                router_logits, router_partials, early_route = self._router_chain(
                    hidden_states, route_target
                )
            else:
                # TRTLLM_K3_FRONT_PRIO: the router GEMM and the routing tail run on the
                # greatest-priority router stream, forked here beside the latent chain and joined
                # before main reads their outputs. No record_stream, as for the latent chain.
                self.moe_router_fork_event.record()
                with torch.cuda.stream(router_stream):
                    self.moe_router_fork_event.wait()
                    router_logits, router_partials, early_route = self._router_chain(
                        hidden_states, route_target
                    )
                    self.moe_router_ready_event.record()
                self.moe_router_ready_event.wait()
        moe_all_reduce = self.routed_experts.all_reduce if self._reduce_routed_output else None

        def _routed_output():
            moe_kwargs = {}
            if projected_input is not None:
                routed_in = projected_input
            elif early_routed_in is not None:
                routed_in = early_routed_in
                moe_kwargs = {"input_ready_event": self.moe_latent_ready_event}
            else:
                routed_in = self._latent_down(hidden_states, hidden_fp8)
            if merged is not None:
                # The finalize writes the routed latent partial straight into the merged buffer
                # (CUTEDSL_FC12 and the other ExternalComm backends take ``moe_output``).
                moe_kwargs["moe_output"] = routed_slot
            routing = self.routed_experts.routing_method
            if route_target is not None:
                # Routed by the CuTe tail when the backend asks for the routing (after it forks
                # the input quantization); with the UMMA router GEMM the tail sums its partials.
                if early_route is not None:
                    routing.deferred = lambda _logits, _route=early_route: _route
                elif router_partials is not None:
                    routing.deferred = functools.partial(
                        self._tail_route_partials, router_partials, target=route_target
                    )
                else:
                    routing.deferred = functools.partial(self._tail_route, target=route_target)
            if self._l2pf_in_moe is not None:
                self._l2pf_in_moe(num_tokens)
            try:
                y = self.routed_experts(
                    routed_in,
                    router_logits,
                    all_rank_num_tokens=all_rank_num_tokens,
                    **moe_kwargs,
                )
            finally:
                if route_target is not None:
                    # A deferred router the backend did not consume must not route a later call.
                    routing.deferred = None
            if overlap_shared_allreduce:
                self.moe_routed_event.record()
            if merged is not None:
                if y.data_ptr() != routed_slot.data_ptr():
                    routed_slot.copy_(y)
                return routed_slot
            if self._reduce_routed_output:
                return y
            # Communication-backed paths return a complete routed result.
            return self._latent_norm_up_projection(y)

        # The final join includes the shared all-reduce (or, merged, the shared partial),
        # keeping it ordered before any outer routed reduction or the next layer's collectives.
        if shared_early:
            if order_events is not None:
                from tensorrt_llm._torch.modules.fused_moe import fused_moe_cute_dsl as _fmc

                _fmc.K3_ORDER_HOOKS.clear()
                if _K3_SHARED_ORDER == "fc1pre":
                    _fmc.K3_ORDER_HOOKS["pre_fc1"] = order_events["gemm"]
                else:
                    _fmc.K3_ORDER_HOOKS["post_fc1"] = order_events["post_fc1"]
                    _fmc.K3_ORDER_HOOKS["post_fc2"] = order_events["post_fc2"]
                try:
                    routed_out = _routed_output()
                finally:
                    _fmc.K3_ORDER_HOOKS.clear()
                if _K3_SHARED_ORDER != "fc1pre":
                    with torch.cuda.stream(self.shared_expert_stream):
                        key = "post_fc1" if _K3_SHARED_ORDER == "after_fc1" else "post_fc2"
                        order_events[key].wait()
                        shared_out = self._shared_all_reduce()(shared_out)
                        self.moe_shared_event.record()
            else:
                routed_out = _routed_output()
            self.moe_shared_event.wait()
            if not torch.cuda.is_current_stream_capturing():
                # As maybe_execute_in_parallel: the aux-stream output outlives its use on this stream. The guarded
                # helper tolerates cudaMallocAsync's assert on a buffer PyTorch did not allocate.
                _record_stream(shared_out, torch.cuda.current_stream())
        else:
            routed_out, shared_out = maybe_execute_in_parallel(
                _routed_output,
                _shared_output,
                self.moe_main_event,
                self.moe_shared_event,
                self.shared_expert_stream,
                disable_on_compile=True,
            )
        if defer_shared_ar and not overlap_shared_allreduce:
            shared_out = self._shared_all_reduce()(shared_out)
        if merged is not None or self._reduce_routed_output:
            if merged is not None:
                routed_latent, latent_scale, shared_out = self._merged_reduce(*merged, num_tokens)
                if latent_scale is not None:
                    # The all-reduce epilogue already quantized the latent rows (TRTLLM_K3_MERGED_AR_QUANT).
                    routed_out = self.routed_expert_up_proj.forward_prequantized(
                        routed_latent, latent_scale
                    )
                else:
                    routed_out = self._routed_projection(routed_latent, self.routed_expert_up_proj)
            elif (
                latent_quant_blocker := self._latent_ar_quant_blocker(moe_all_reduce, routed_out)
            ) is None:
                # All-reduce + RMSNorm + FP8 1x128 quant in one MNNVL kernel; the scales come out in the layout
                # the latent up-projection reads: R128c4 for the Rubin MXFP8 GEMM, DeepGEMM's packed MN-major
                # int32 on SM100/103. Once per token count: the evidence that a run took this route.
                up_proj = self.routed_expert_up_proj
                rubin = up_proj.supports_prequantized_input
                logger.info_once(
                    f"Kimi K3 latent all-reduce + RMSNorm + FP8 quant ({'R128c4' if rubin else 'DeepGEMM'}): "
                    f"M={num_tokens}",
                    key=f"kimi_k3_latent_ar_quant_{num_tokens}",
                )
                latent_fp8, latent_scale = moe_all_reduce(
                    routed_out,
                    all_reduce_params=AllReduceParams(
                        fusion_op=(
                            AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4
                            if rubin
                            else AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE
                        ),
                        norm_weight=self.routed_expert_norm.weight,
                        eps=float(self.routed_expert_norm.variance_epsilon),
                    ),
                )
                if rubin:
                    routed_out = up_proj.forward_prequantized(latent_fp8, latent_scale)
                else:
                    routed_out = up_proj.forward_prequantized_deepgemm(latent_fp8, latent_scale)
            else:
                if _K3_LATENT_AR_QUANT:
                    logger.warning_once(
                        f"TRTLLM_K3_LATENT_AR_QUANT=1 but the routed all-reduce stays unfused: {latent_quant_blocker}",
                        key=f"kimi_k3_latent_ar_quant_off_{latent_quant_blocker}",
                    )
                # RMSNorm folded into the routed all-reduce (kARRMSNorm): the
                # MNNVL kernel normalizes straight out of the lamport buffer, so
                # the reduced row never round-trips through HBM for a norm kernel.
                routed_latent = moe_all_reduce(
                    routed_out,
                    all_reduce_params=AllReduceParams(
                        fusion_op=AllReduceFusionOp.RMS_NORM,
                        norm_weight=self.routed_expert_norm.weight,
                        eps=float(self.routed_expert_norm.variance_epsilon),
                    ),
                )
                routed_out = self._routed_projection(routed_latent, self.routed_expert_up_proj)
        if residual is not None:
            if defer_residual:
                return _DeferredMoEResidual(residual, routed_out, shared_out)
            from ..modules.kimi_k3_moe_residual import _fused_moe_residual_add

            return _fused_moe_residual_add(
                routed_out, shared_out, residual, max_rows=_moe_residual_max_rows()
            )
        return routed_out + shared_out


def _helix_cp_v_b_shard(
    v_weight: torch.Tensor, *, num_heads_tp_cp: int, cp_rank: int
) -> torch.Tensor:
    """Select the CP rank's head chunk from a TP-local KV-B tensor."""
    start = cp_rank * num_heads_tp_cp
    return v_weight[start : start + num_heads_tp_cp]


def resolve_attention_quant_config(
    config: ModelConfig | None, layer_idx: int, projection: str
) -> QuantConfig:
    """Resolve a checkpoint projection, including mixed-precision exclusions."""
    if config is None:
        return QuantConfig()
    global_config = config.quant_config or QuantConfig()
    names = [
        f"{prefix}layers.{layer_idx}.self_attn.{projection}"
        for prefix in ("language_model.model.", "model.", "")
    ]
    if any(global_config.is_module_excluded_from_quantization(name) for name in names):
        return QuantConfig(kv_cache_quant_algo=global_config.kv_cache_quant_algo)
    declarations = config.quant_config_dict or {}
    matches = [declarations[name] for name in names if name in declarations]
    if matches:
        selected = matches[0]
        if any(match.quant_algo != selected.quant_algo for match in matches[1:]):
            raise ValueError(f"Conflicting Kimi K3 quantization aliases for {names[0]}")
    elif global_config.quant_algo == QuantAlgo.MIXED_PRECISION:
        selected = QuantConfig()
    else:
        selected = global_config
    if selected.quant_algo not in (None, QuantAlgo.FP8_BLOCK_SCALES):
        raise ValueError(
            f"Kimi K3 attention projection {names[0]} has unsupported checkpoint "
            f"quantization {selected.quant_algo}"
        )
    if selected.quant_algo == QuantAlgo.FP8_BLOCK_SCALES and selected.group_size not in (None, 128):
        raise ValueError(f"Kimi K3 attention requires 128x128 FP8 blocks for {names[0]}")
    result = copy.copy(selected)
    result.kv_cache_quant_algo = global_config.kv_cache_quant_algo
    return result


# ---------------------------------------------------------------------------
# KDA runtime (pool-backed prefill / decode via the FLA kernels).
# ---------------------------------------------------------------------------


class KimiMLARuntime(nn.Module):
    """Wraps K3 MLA and applies its external TP output reduction."""

    def __init__(
        self,
        cfg: "PretrainedConfig",
        layer_idx: int,
        model_config: ModelConfig,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        mapping_with_cp: Optional[Mapping] = None,
    ) -> None:
        super().__init__()

        from ..modules.kimi_k3_mla import KimiK3MLAAttention

        max_positions = int(
            os.environ.get(
                _KIMI_K3_MLA_MAX_POSITIONS_ENV,
                cfg.max_position_embeddings,
            )
        )
        self.layer_idx = layer_idx
        # KimiK3MLAAttention owns MLA projection/head sharding. Keep only the
        # final output reduction in this wrapper so the output gate remains
        # between attention and the row-parallel o_proj.
        # Helix: mapping_with_cp (the CP original) activates the base MLA's
        # helix machinery; this wrapper's allreduce over the repurposed
        # mapping sums the base o_proj's tp*cp partials.
        mapping = model_config.mapping
        reduce_output = not mapping.enable_attention_dp and mapping.tp_size > 1
        self._o_allreduce = (
            AllReduce(
                mapping=mapping,
                strategy=model_config.allreduce_strategy,
                dtype=torch.bfloat16,
            )
            if reduce_output
            else None
        )
        attention_config = copy.copy(model_config)
        attention_config._frozen = False
        attention_config.quant_config_dict = {
            name: resolve_attention_quant_config(model_config, layer_idx, name)
            for name in (
                "q_a_proj",
                "kv_a_proj_with_mqa",
                "q_b_proj",
                "kv_b_proj",
                "g_proj",
                "o_proj",
            )
        }
        kv_quant_algo = (
            model_config.quant_config.kv_cache_quant_algo
            if model_config.quant_config is not None
            else None
        )
        fp8_kv_layer_ids = get_kimi_k3_fp8_kv_layer_ids(
            cfg, nvfp4_enabled=kv_quant_algo == QuantAlgo.NVFP4
        )
        if layer_idx in fp8_kv_layer_ids:
            if kv_quant_algo != QuantAlgo.NVFP4:
                raise ValueError(
                    f"{KIMI_K3_FP8_KV_LAYERS_ENV} requires the model-wide "
                    "KV cache dtype to be NVFP4."
                )
            kv_quant_algo = QuantAlgo.FP8
            logger.info_once(
                f"Kimi K3 MLA layers using FP8 KV-cache fallback: {sorted(fp8_kv_layer_ids)}.",
                key="kimi_k3_fp8_kv_fallback_layers",
            )
        attention_config.quant_config = QuantConfig(kv_cache_quant_algo=kv_quant_algo)
        for projection_config in attention_config.quant_config_dict.values():
            projection_config.kv_cache_quant_algo = kv_quant_algo
        attention_config._frozen = model_config._frozen
        self.mixer = KimiK3MLAAttention(
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_attention_heads,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            rms_norm_eps=cfg.rms_norm_eps,
            dtype=torch.bfloat16,
            layer_idx=layer_idx,
            use_output_gate=cfg.mla_use_output_gate,
            max_position_embeddings=max_positions,
            model_config=attention_config,
            aux_stream_dict=aux_stream_dict,
            mapping_with_cp=mapping_with_cp,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        hidden_fp8: Optional[Any] = None,
    ) -> torch.Tensor:
        out = (
            self.mixer(hidden_states, attn_metadata)
            if hidden_fp8 is None
            else self.mixer(hidden_states, attn_metadata, hidden_fp8=hidden_fp8)
        )
        if self._o_allreduce is not None and not isinstance(out, K3LamportDelta):
            # Head-sharded TP: sum the row-sharded o_proj partials across
            # the head-shard group (the attention residual sums a mailbox's).
            out = self._o_allreduce(out)
        return out


# ---------------------------------------------------------------------------
# Dense DWDP: the tables its setup reads off every decoder layer.
# ---------------------------------------------------------------------------

# The tables are kept as on the main branch, so three names match nothing here: no module of this
# branch defines ``_gate_b_t``, ``_o_dense`` or ``_fused_q_placeholder``.

# Plain attributes (a tensor, or a tuple of tensors) under the dense roots that dense DWDP may
# move as weights: the fused KDA projections and decode constants. Parameters and buffers need no
# entry.
DWDP_DENSE_ATTR_ALLOW: frozenset[str] = frozenset(
    {
        "_bfa_proj_weight",
        "_qkvg_proj_weight",
        "_gate_b_t",
        "_packed_conv_weight",
        "_mtp_conv_weights",
        "_w_q_t",
        "_w_k_t",
        "_w_v_t",
        "_A_log_f32",
        "_dt_bias_f32",
        "_onorm_w_f32",
    }
)

# Names that never make dense DWDP move a storage: per-call scratch tensors and the routing bias.
# A reference under one of these names to a storage that moves through another reference is still
# repointed with it.
DWDP_DENSE_EXCLUDE: frozenset[str] = frozenset(
    {
        "_o_dense",
        "_fused_q_placeholder",
        "softmax_stats_tensor",
        "temp_softmax_stats_tensor",
        "e_score_correction_bias",
    }
)

_DENSE_DWDP_SEGMENTS = ("attn", "moe")
# Children of the MoE block that hold its dense weights: the router, the shared expert and the
# latent projections and norm. The routed experts belong to expert DWDP and are never a dense root.
_DENSE_DWDP_MOE_ROOTS = (
    "gate",
    "shared_experts",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
    "routed_expert_norm",
)


# ---------------------------------------------------------------------------
# Decoder layer.
# ---------------------------------------------------------------------------


class KimiLinearDecoderLayer(nn.Module):
    # Read by dense DWDP setup next to ``dense_dwdp_roots``.
    dense_dwdp_attr_allow: frozenset[str] = DWDP_DENSE_ATTR_ALLOW
    dense_dwdp_exclude: frozenset[str] = DWDP_DENSE_EXCLUDE

    def __init__(
        self,
        model_config: ModelConfig,
        cfg,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        dtype = torch.bfloat16

        self.is_kda = _is_kda_layer(cfg, layer_idx)
        is_mla = _is_mla_layer(cfg, layer_idx)
        if self.is_kda == is_mla:
            raise ValueError(f"Kimi K3 layer {layer_idx} must be exactly one of KDA/MLA")

        if self.is_kda:
            projection_names = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
            attention_config = copy.copy(model_config)
            attention_config._frozen = False
            attention_config.quant_config_dict = {
                name: resolve_attention_quant_config(model_config, layer_idx, name)
                for name in projection_names
            }
            attention_config._frozen = model_config._frozen
            self.linear_attn = KimiKDALinearAttention(
                cfg,
                layer_idx,
                mapping=model_config.mapping,
                allreduce_strategy=model_config.allreduce_strategy,
                aux_stream=aux_stream_dict[AuxStreamType.Attention],
                model_config=attention_config,
            )
        else:
            self.self_attn = KimiMLARuntime(
                cfg,
                layer_idx,
                model_config=model_config,
                aux_stream_dict=aux_stream_dict,
                # CP original stashed by _setup_helix_mappings; None outside helix.
                mapping_with_cp=getattr(model_config, "_helix_mapping_with_cp", None),
            )

        self.is_moe = (
            cfg.num_experts is not None
            and layer_idx >= cfg.first_k_dense_replace
            and layer_idx % getattr(cfg, "moe_layer_freq", 1) == 0
        )
        if self.is_moe:
            self.block_sparse_moe = KimiK3MoERuntime(model_config, cfg, layer_idx, aux_stream_dict)
        else:
            situ_beta = getattr(cfg, "activation_situ_beta", None) or 1.0
            situ_linear_beta = getattr(cfg, "activation_situ_linear_beta", None)
            attention_dp = model_config.mapping.enable_attention_dp
            if attention_dp:
                self.mlp_tp_size = 1
            else:
                self.mlp_tp_size = math.gcd(cfg.intermediate_size, model_config.mapping.tp_size)
                if self.mlp_tp_size > model_config.mapping.gpus_per_node:
                    self.mlp_tp_size = math.gcd(
                        self.mlp_tp_size, model_config.mapping.gpus_per_node
                    )
            mlp_model_config = copy.copy(model_config)
            mlp_model_config.quant_config = QuantConfig()
            # K3's dense layer is BF16, so a unit block size gives the same
            # subgroup selection as DeepSeek-V3. Attention DP replicates the
            # MLP because ranks own different tokens; otherwise the subgroup
            # is block-aligned and stays within one node.
            self.mlp = GatedMLP(
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                bias=False,
                activation=SituAndMul(
                    beta=situ_beta,
                    linear_beta=situ_linear_beta,
                    use_fused_activation=True,
                ),
                dtype=dtype,
                config=mlp_model_config,
                overridden_tp_size=self.mlp_tp_size,
                reduce_output=self.mlp_tp_size > 1,
                layer_idx=layer_idx,
            )

        # Stock fused RMSNorm for the plain (whole-tensor) norms; numerics
        # are drop-in for KimiK3RMSNorm (fp32 variance, weight applied
        # after downcast, use_gemma=False).
        self.input_layernorm = RMSNorm(
            hidden_size=cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )

        # Attention residual scheme (always on for K3). The res norms stay
        # KimiK3RMSNorm: they are consumed field-wise (.weight/.eps) by
        # _apply_attn_res and the fused attn_res op, never called as
        # modules.
        self.attn_res_block_size = cfg.attn_res_block_size
        assert self.attn_res_block_size is not None, (
            "Kimi K3 runtime expects attn_res_block_size to be set"
        )
        self.self_attention_res_norm = KimiK3RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self.mlp_res_norm = KimiK3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        self.self_attention_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        self.mlp_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)

        # The DWDP manager exists before the model is built; forward() reaches the dense DWDP
        # runtime through it.
        self._dwdp = get_global_dwdp_manager()
        # TRTLLM_K3_L2_PREFETCH: set by ``KimiLinearModel`` once the weights are final.
        self._l2pf = None

    def dense_dwdp_roots(self, segment: str) -> list[tuple[str, nn.Module]]:
        """The modules holding this layer's dense DWDP weights of ``segment``.

        Implements ``modules.dwdp.dense.types.DenseRootsProvider``. Dense DWDP moves the
        replicated weights reachable from these roots (see ``DWDP_DENSE_ATTR_ALLOW`` and
        ``DWDP_DENSE_EXCLUDE``) and reads them back only inside the windows ``forward`` opens.

        Args:
            segment: ``"attn"`` for the attention weights, ``"moe"`` for the MoE-dense weights:
                the router, the shared expert and the latent projections. The routed experts
                are never a root.

        Returns:
            ``(path relative to this layer, module)`` pairs in walk order; [] when the layer's
            weights stay replicated: a layer without the MoE block (layer 0 of Kimi-K3) or one
            whose weights were removed (layer-wise benchmarks).

        Raises:
            ValueError: ``segment`` is neither ``"attn"`` nor ``"moe"``, or
                ``TRTLLM_K3_FUSE_MOE_RESIDUAL=1`` (not validated with dense DWDP).
        """
        if segment not in _DENSE_DWDP_SEGMENTS:
            raise ValueError(
                f"Kimi K3 dense DWDP segment must be one of {_DENSE_DWDP_SEGMENTS}; got {segment!r}"
            )
        if _K3_FUSE_MOE_RESIDUAL:
            # The fused MoE residual path (a generation low-latency option) has not run with
            # dense DWDP (context only); refusing the roots abandons dense DWDP setup, which
            # raises unless TRTLLM_DWDP_DENSE_REQUIRED=0.
            raise ValueError(
                "TRTLLM_K3_FUSE_MOE_RESIDUAL=1 is not validated with Kimi K3 dense DWDP; "
                "unset it (or TRTLLM_DWDP_DENSE) for this process"
            )
        # ``modeling_utils.remove_weights()`` marks the modules it strips.
        if not self.is_moe or getattr(self, "_weights_removed", False):
            return []
        if segment == "attn":
            if self.is_kda:
                return [("linear_attn", self.linear_attn)]
            return [("self_attn", self.self_attn)]
        moe = self.block_sparse_moe
        return [(f"block_sparse_moe.{name}", getattr(moe, name)) for name in _DENSE_DWDP_MOE_ROOTS]

    def _oproj_module(self) -> nn.Module:
        return self.linear_attn.o_proj if self.is_kda else self.self_attn.mixer.o_proj

    def oproj_lamport_eligible(self, num_tokens: int, num_snapshots: int, capture) -> bool:
        """Whether this layer may take a Lamport mailbox use (``kimi_k3_oproj_lamport``).

        ``num_snapshots``: the bank rows of the post-attention mix. Eligible where the PDL
        attention-residual kernel runs today (so the outputs stay bit-identical), the o_proj is
        the Rubin FP8 weight-read GEMM, and the layer is neither layer 0 nor a capture layer.
        A pure function of the batch and static settings: every rank decides the same.
        """
        if self.layer_idx == 0 or capture is not None:
            return False
        if not _K3_ATTN_RES_PDL or num_tokens > _K3_ATTN_RES_PDL_MAX_M:
            return False
        from ..cute_dsl_kernels.blackwell import k3_attn_res

        if not k3_attn_res.MIN_CANDIDATES <= num_snapshots + 1 <= k3_attn_res.MAX_CANDIDATES:
            return False
        o_proj = self._oproj_module()
        return (
            isinstance(o_proj, _Fp8BlockScaleWeightReadLinear)
            and (o_proj.supports_prequantized_input or _oproj_lamport_sm103())
            and o_proj.out_features == self.hidden_size
        )

    def _post_attn_res_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.mlp_res_proj.weight.reshape(-1),
            self.mlp_res_norm.weight,
            self.post_attention_layernorm.weight,
        )

    def _check_attn_res_lamport(
        self, m: int, prefix_sum: Optional[torch.Tensor], block_residual: torch.Tensor
    ) -> None:
        """Raise unless the post-attention mix can run the slots kernel. Checked before the
        o_proj publishes, so this deterministic failure leaves every rank's mailbox untouched."""
        from ..cute_dsl_kernels.blackwell import k3_attn_res

        weights = self._post_attn_res_weights()
        if not k3_attn_res.can_use_k3_attn_res_slots(m, prefix_sum, block_residual, *weights):
            raise RuntimeError(
                f"Kimi K3 layer {self.layer_idx}: the attn_res slots kernel cannot take this "
                f"o_proj Lamport use ({m} rows, {block_residual.shape[0]} snapshots)"
            )

    def _attn_res_lamport(
        self,
        delta: K3LamportDelta,
        prefix_sum: Optional[torch.Tensor],
        block_residual: torch.Tensor,
        fp8_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[_Fp8Activation]]:
        """The post-attention mix of a layer whose o_proj published into ``delta``'s region."""
        updated, normed, fp8 = run_attn_res_lamport(
            delta,
            prefix_sum,
            block_residual,
            self._post_attn_res_weights(),
            float(self.mlp_res_norm.eps),
            _rms_norm_eps(self.post_attention_layernorm),
            fp8_output,
        )
        return updated, normed, None if fp8 is None else _Fp8Activation(*fp8)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        num_snapshots: int,
        attn_metadata: AttentionMetadata,
        capture: Optional[Tuple[Any, int]] = None,
        oproj_lamport: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Port of HF ``KimiDecoderLayer._forward_attn_residual`` (per token).

        ``block_residual`` is a preallocated snapshot bank in kernel-native
        ``[K_max, M, H]`` layout. Returns the running prefix sum and the
        number of valid bank rows. The prefix sum (input and output) can be a
        ``_DeferredMoEResidual`` (``TRTLLM_K3_ATTN_RES_PDL=2``).

        ``capture`` is ``(spec_metadata, layer_id)``: the attention-side mixture
        computed below IS the aggregated stream value for ``layer_id``, so the
        DSpark tap reuses it instead of recomputing it.

        ``oproj_lamport`` (``TRTLLM_K3_OPROJ_LAMPORT``, see ``kimi_k3_oproj_lamport``): this
        layer's mailbox use; the o_proj publishes its partial there instead of being
        all-reduced and the post-attention mix sums the TP partials itself.
        """
        # Dense DWDP read windows: every read of this layer's attention weights happens between
        # H1 (wait_layer) and H2 (attention_done), every read of its MoE-dense weights (router,
        # shared expert, latent projections) between H1 and H3 (layer_done). Their staging slots
        # are refilled with a later layer's weights once a window closes, so a read outside its
        # window sees another layer's bytes.
        dwdp = getattr(self, "_dwdp", None)
        dense = dwdp.dense if dwdp is not None else None
        if dense is not None and not dense.covers(self.layer_idx):
            dense = None
        if dense is not None:
            dense.wait_layer(self.layer_idx)  # H1
        valid_block_residual = block_residual[:num_snapshots]
        normed = None
        # TRTLLM_K3_ATTN_RES_FP8_OUT: the FP8 1x128 input of the attention's first GEMM, written by
        # the pre-attention mix (pure generation batches whose mixer can take it).
        attn_fp8 = None
        # The mixer takes a prequantized operand on this batch (fused speculative verification).
        attn_takes_fp8 = (
            (_K3_ATTN_RES_FP8_OUT or _K3_ATTN_RES_PERSISTENT_FUSE)
            and capture is None
            and self.is_kda
            and self.linear_attn.consumes_prequantized_input(attn_metadata, block_residual.shape[1])
        ) or (
            # TRTLLM_K3_MLA_ATTN_RES_FP8: the MLA [g|q_a|kv_a] projection takes the pre-attention mix's FP8 output.
            _K3_MLA_ATTN_RES_FP8
            and _K3_ATTN_RES_FP8_OUT
            and capture is None
            and not self.is_kda
            and self.self_attn.mixer.consumes_prequantized_input(attn_metadata)
        )
        want_attn_fp8 = _K3_ATTN_RES_FP8_OUT and attn_takes_fp8
        if isinstance(hidden_states, _DeferredMoEResidual):
            # The previous layer's MoE residual update, folded into this mix when possible.
            if capture is None and num_snapshots > 0:
                fused = None
                if want_attn_fp8:
                    fused = _k3_attn_res_moe_add_fp8(
                        hidden_states,
                        valid_block_residual,
                        self.self_attention_res_proj,
                        self.self_attention_res_norm,
                        self.input_layernorm,
                    )
                if fused is not None:
                    hidden_states, normed, attn_fp8 = fused
                elif _K3_ATTN_RES_PDL:
                    fused = _k3_attn_res_pdl_moe_add(
                        hidden_states,
                        valid_block_residual,
                        self.self_attention_res_proj,
                        self.self_attention_res_norm,
                        self.input_layernorm,
                    )
                    if fused is not None:
                        hidden_states, normed = fused
                if normed is None:
                    # TRTLLM_K3_ATTN_RES_PERSISTENT_FUSE: above the PDL kernels' token range.
                    fused = _k3_attn_res_persistent_ext(
                        None,
                        hidden_states,
                        valid_block_residual,
                        self.self_attention_res_proj,
                        self.self_attention_res_norm,
                        self.input_layernorm,
                        fp8=attn_takes_fp8,
                    )
                    if fused is not None:
                        hidden_states, normed, attn_fp8 = fused
            if normed is None:
                hidden_states = hidden_states.materialize()
        prefix_sum = hidden_states

        if capture is not None and not _AUX_ATTN_RES_STREAM_ENABLED:
            # prefix_only wants the incoming running prefix, which is already in
            # hand -- no pre-norm intermediate is needed, so the tap is a plain
            # read and this layer keeps the fused attn_res+RMSNorm path like the
            # other 88. ``prefix_sum`` already has the previous layer's MLP
            # output folded in, i.e. the quantity vLLM builds as
            # ``prefix_sum + pending_mlp_out`` on its deferred-add path.
            capture[0].maybe_capture_hidden_states(capture[1], prefix_sum, None)
            capture = None

        if capture is not None:
            # The mixture tap needs the PRE-norm value (SGLang's
            # aggregate_stream is a "softmax mixture, no output norm"), which
            # the fused attn-res+RMSNorm kernel below does not expose. Split
            # the two steps on captured layers only — 5 of 93 — and leave the
            # fused path for every other layer.
            mixed = (
                _apply_attn_res(
                    prefix_sum,
                    valid_block_residual,
                    self.self_attention_res_proj,
                    self.self_attention_res_norm,
                )
                if num_snapshots > 0
                else hidden_states
            )
            capture[0].maybe_capture_hidden_states(capture[1], mixed, None)
            hidden_states = self.input_layernorm(mixed)
        elif normed is not None:
            hidden_states = normed
        elif num_snapshots > 0:
            fused = None
            if want_attn_fp8:
                fused = _k3_attn_res_fp8(
                    prefix_sum,
                    None,
                    valid_block_residual,
                    self.self_attention_res_proj,
                    self.self_attention_res_norm,
                    self.input_layernorm,
                )
            if fused is None and attn_takes_fp8:
                fused = _k3_attn_res_persistent_ext(
                    prefix_sum,
                    None,
                    valid_block_residual,
                    self.self_attention_res_proj,
                    self.self_attention_res_norm,
                    self.input_layernorm,
                    fp8=True,
                )
            if fused is not None:
                _, hidden_states, attn_fp8 = fused
            else:
                hidden_states = _apply_attn_res_and_rmsnorm(
                    prefix_sum,
                    valid_block_residual,
                    self.self_attention_res_proj,
                    self.self_attention_res_norm,
                    self.input_layernorm,
                )
        else:
            hidden_states = self.input_layernorm(hidden_states)

        if self.layer_idx % self.attn_res_block_size == 0:
            block_residual[num_snapshots].copy_(prefix_sum)
            num_snapshots += 1
            valid_block_residual = block_residual[:num_snapshots]
            prefix_sum = None

        l2pf = self._l2pf
        l2pf_rows = block_residual.shape[1]
        if l2pf is not None:
            l2pf.fork("pre_attn", self.layer_idx, l2pf_rows)

        o_proj = None
        if oproj_lamport is not None:
            self._check_attn_res_lamport(oproj_lamport.delta.m, prefix_sum, valid_block_residual)
            o_proj = self._oproj_module()
            o_proj.lamport_out = oproj_lamport
        try:
            if self.is_kda:
                if attn_fp8 is not None:
                    hidden_states = self.linear_attn(
                        hidden_states, attn_metadata, hidden_fp8=attn_fp8
                    )
                else:
                    hidden_states = self.linear_attn(hidden_states, attn_metadata)
            elif attn_fp8 is not None:
                hidden_states = self.self_attn(hidden_states, attn_metadata, hidden_fp8=attn_fp8)
            else:
                hidden_states = self.self_attn(hidden_states, attn_metadata)
        finally:
            if o_proj is not None:
                o_proj.lamport_out = None
        if oproj_lamport is not None and not (
            isinstance(hidden_states, K3LamportDelta) and oproj_lamport.published
        ):
            # A planned use without this rank's publish: the peers' polls of its slot never
            # complete (or trap under TRTLLM_K3_LAMPORT_SPIN_LIMIT). Fail loudly instead of
            # running on with a wrong mix.
            raise RuntimeError(
                f"Kimi K3 layer {self.layer_idx}: the o_proj did not publish its planned "
                "Lamport mailbox use"
            )
        if dense is not None:
            dense.attention_done(self.layer_idx)  # H2: no attention weight is read after this.
        if l2pf is not None:
            l2pf.fork("post_attn", self.layer_idx, l2pf_rows)

        # TRTLLM_K3_ATTN_RES_FP8_OUT_POST: the post-attention mix also writes the latent-down input.
        moe_fp8 = None
        fused = None
        moe_takes_fp8 = (
            (_K3_ATTN_RES_FP8_OUT_POST or (_K3_ATTN_RES_POST_FP8 and _K3_ATTN_RES_PERSISTENT_FUSE))
            and self.is_moe
            and self.block_sparse_moe.accepts_fp8_input()
        )
        fp8_post = _K3_ATTN_RES_FP8_OUT_POST and moe_takes_fp8
        if isinstance(hidden_states, K3LamportDelta):
            fused = self._attn_res_lamport(
                hidden_states, prefix_sum, valid_block_residual, fp8_post
            )
        else:
            layer_row = hidden_states if prefix_sum is None else prefix_sum
            addend = None if prefix_sum is None else hidden_states
            if fp8_post:
                fused = _k3_attn_res_fp8(
                    layer_row,
                    addend,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                )
            if (
                fused is None
                and moe_takes_fp8
                and _post_fp8_persistent_applies(
                    layer_row.shape[0], int(valid_block_residual.shape[0]) + 1
                )
            ):
                # TRTLLM_K3_ATTN_RES_POST_FP8: the persistent kernel also writes the latent-down input.
                fused = _k3_attn_res_persistent_ext(
                    layer_row,
                    None,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                    fp8=True,
                    addend=addend,
                )
        if fused is not None:
            updated, hidden_states_mix, moe_fp8 = fused
            # No addend: the layer row (the attention output) is the new prefix sum.
            prefix_sum = hidden_states if updated is None else updated
            hidden_states = hidden_states_mix
        elif prefix_sum is None:
            prefix_sum = hidden_states
            hidden_states = _apply_attn_res_and_rmsnorm(
                prefix_sum,
                valid_block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                self.post_attention_layernorm,
            )
        else:
            prefix_sum, hidden_states = _apply_attn_res_add_and_rmsnorm(
                prefix_sum,
                hidden_states,
                valid_block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                self.post_attention_layernorm,
            )
        if l2pf is not None:
            l2pf.fork("pre_moe", self.layer_idx, l2pf_rows)
        moe_kwargs = {} if moe_fp8 is None else {"hidden_fp8": moe_fp8}
        fuse_ctx_residual = (
            _K3_FUSE_MOE_RESIDUAL_CTX
            and not torch.compiler.is_compiling()
            and prefix_sum.shape[0] > _MOE_RESIDUAL_MAX_FUSED_ROWS
            # Where TRTLLM_K3_FUSE_MOE_RESIDUAL defers the update to the next layer's mix (PDL
            # mode 2 with TRTLLM_K3_ATTN_RES_PDL_MAX_M above the cap), the deferral stays.
            and not (_K3_FUSE_MOE_RESIDUAL and _defer_moe_residual(prefix_sum.shape[0]))
        )
        if (
            self.is_moe
            and (_K3_FUSE_MOE_RESIDUAL or fuse_ctx_residual)
            and not torch.compiler.is_compiling()
        ):
            prefix_sum = self.block_sparse_moe(
                hidden_states,
                getattr(attn_metadata, "all_rank_num_tokens", None),
                residual=prefix_sum,
                defer_residual=not fuse_ctx_residual and _defer_moe_residual(prefix_sum.shape[0]),
                **moe_kwargs,
            )
            if dense is not None:
                dense.layer_done(self.layer_idx)  # H3, as on the unfused path below.
            if l2pf is not None:
                l2pf.fork("post_moe", self.layer_idx, l2pf_rows)
            return prefix_sum, num_snapshots
        if self.is_moe:
            hidden_states = self.block_sparse_moe(
                hidden_states, getattr(attn_metadata, "all_rank_num_tokens", None), **moe_kwargs
            )
        else:
            hidden_states = self.mlp(hidden_states)
        if dense is not None:
            dense.layer_done(self.layer_idx)  # H3: no MoE-dense weight is read after this.

        prefix_sum = prefix_sum + hidden_states
        if l2pf is not None:
            l2pf.fork("post_moe", self.layer_idx, l2pf_rows)
        return prefix_sum, num_snapshots


# ---------------------------------------------------------------------------
# Model.
# ---------------------------------------------------------------------------


class KimiLinearModel(DecoderModel):
    # The prefill body captured by a breakable CUDA graph serves batches of context requests
    # only (see ``KimiKDALinearAttention._forward_breakable``): the engine runs a batch that
    # also carries generation requests eagerly.
    breakable_cuda_graph_context_only = True

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = _get_text_config(model_config.pretrained_config)
        self._text_cfg = cfg
        dtype = torch.bfloat16
        # TRTLLM_K3_L2_PREFETCH: built lazily by ``_l2_prefetch_for_step``.
        self._l2pf = None
        self._l2pf_failed = False

        # Attention and MoE phases are sequential, so their branch-overlap
        # roles share one stream; MoE-internal overlap roles remain separate.
        aux_stream_list = [torch.cuda.Stream() for _ in range(4)]
        if _K3_FRONT_PRIO:
            # The latent chain and the routed experts' input quantization run on MoeOutputMemset.
            aux_stream_list[3], router_stream = _k3_front_streams()
            logger.info_once(
                "Kimi K3: TRTLLM_K3_FRONT_PRIO: latent / routed-input-quant stream priority "
                f"{aux_stream_list[3].priority}, router stream priority {router_stream.priority}, "
                f"shared-expert stream priority {aux_stream_list[0].priority}",
                key="kimi_k3_front_prio",
            )
        self.aux_stream_dict = {
            AuxStreamType.Attention: aux_stream_list[0],
            AuxStreamType.MoeShared: aux_stream_list[0],
            AuxStreamType.MoeChunkingOverlap: aux_stream_list[1],
            AuxStreamType.MoeBalancer: aux_stream_list[2],
            AuxStreamType.MoeOutputMemset: aux_stream_list[3],
        }

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                KimiLinearDecoderLayer(model_config, cfg, layer_idx, self.aux_stream_dict)
                for layer_idx in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size=cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)

        # KimiK3RMSNorm (not RMSNorm): consumed field-wise (.weight/.eps)
        # by _apply_attn_res and the fused attn_res op.
        self.output_attn_res_norm = KimiK3RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self.output_attn_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        self.num_attn_res_snapshots = (
            cfg.num_hidden_layers + cfg.attn_res_block_size - 1
        ) // cfg.attn_res_block_size

        _check_attn_res_fp8_flags()
        _check_attn_res_kf_flag()
        logger.info_once(
            f"Kimi K3 attention-residual kernels: fused={_FUSED_ATTN_RES_ENABLED}, "
            f"topology={_ATTN_RES_TOPOLOGY}, max_tokens={_FUSED_ATTN_RES_MAX_TOKENS}",
            key="kimi_k3_attn_res_fusion",
        )
        # Which convention the drafter tap is on is not recoverable from the
        # served output -- a mismatch only lowers acceptance -- so state it once
        # at construction rather than leaving it to be inferred from an AL.
        logger.info_once(
            "Kimi K3 aux hidden capture: mode="
            f"{'attn_res_stream' if _AUX_ATTN_RES_STREAM_ENABLED else 'prefix_only'} "
            f"({KIMI_K3_AUX_ATTN_RES_STREAM_ENV}={int(_AUX_ATTN_RES_STREAM_ENABLED)})",
            key="kimi_k3_aux_capture_mode",
        )

        # The DWDP manager exists before the model is built; forward() primes dense DWDP
        # through it.
        self._dwdp = get_global_dwdp_manager()
        # TRTLLM_K3_OPROJ_LAMPORT: the TP group's mailbox arena (collective, before warmup).
        self._oproj_lamport = K3OprojLamport.create(model_config.mapping)

    def _capture_of(self, i: int, spec_metadata, capture_set):
        """DFlash/DSpark capture ``(spec_metadata, layer_id)`` of layer ``i``'s pre-attention mix."""
        if (
            spec_metadata is not None
            and i > 0
            and (capture_set is None or self.layers[i - 1].layer_idx in capture_set)
        ):
            return (spec_metadata, self.layers[i - 1].layer_idx)
        return None

    def _oproj_lamport_plan(self, attn_metadata, num_tokens: int, spec_metadata, capture_set):
        """This forward's o_proj Lamport uses (``kimi_k3_oproj_lamport``), or None."""
        if self._oproj_lamport is None or attn_metadata.num_contexts != 0:
            return None
        sites = []
        num_snapshots = 0
        for i, layer in enumerate(self.layers):
            if layer.layer_idx % layer.attn_res_block_size == 0:
                num_snapshots += 1  # as the layer's forward adds its snapshot before attention
            capture = self._capture_of(i, spec_metadata, capture_set)
            if layer.oproj_lamport_eligible(num_tokens, num_snapshots, capture):
                sites.append(i)
        return self._oproj_lamport.plan(num_tokens, sites)

    def _l2_prefetch_for_step(self):
        """The L2 weight prefetcher (``TRTLLM_K3_L2_PREFETCH=1``) once built, else ``None``.

        Built on the first eager forward (the weights are final and nothing is being captured);
        a build failure disables it for the process. During CUDA graph capture the prefetcher
        exists already (the engine warms up eagerly first); without a prior eager forward it
        stays off for that capture.
        """
        if not _K3_L2_PREFETCH or self._l2pf_failed or torch.compiler.is_compiling():
            return None
        if self._l2pf is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            try:
                self._l2pf = K3L2Prefetch(list(self.layers))
            except Exception as exc:  # noqa: BLE001 - optional optimization, never fatal
                logger.warning(f"Kimi K3 L2 prefetch disabled: {type(exc).__name__}: {exc}")
                self._l2pf_failed = True
                return None
            for layer in self.layers:
                layer._l2pf = self._l2pf
                if layer.is_moe and "in_moe" in {site for site, _ in self._l2pf.points}:
                    layer.block_sparse_moe._l2pf_in_moe = functools.partial(
                        self._l2pf.fork, "in_moe", layer.layer_idx
                    )
        return self._l2pf

    def _mla_plan_attentions(self):
        """The first FP4-cache and first FP8-cache MLA attention modules (None when absent): the
        shapes the step-start plan launch (``launch_step_mla_plans``) plans for."""
        cached = getattr(self, "_mla_plan_attn_cache", None)
        if cached is None:
            fp4_attn = fp8_attn = None
            for layer in self.layers:
                if getattr(layer, "is_kda", True):
                    continue
                mqa = getattr(
                    getattr(getattr(layer, "self_attn", None), "mixer", None), "mqa", None
                )
                if mqa is None:
                    continue
                if getattr(mqa, "uses_fp4_mla_attention", False):
                    fp4_attn = fp4_attn or mqa
                elif getattr(mqa, "has_fp8_kv_cache", False):
                    fp8_attn = fp8_attn or mqa
            cached = (fp4_attn, fp8_attn)
            self._mla_plan_attn_cache = cached
        return cached

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata=None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # Dense DWDP H0: make sure the first two layers' dense and expert weights are enqueued
        # before any layer runs (the executor loop usually already did). After a forward that
        # stopped midway, a WAR barrier on this stream comes first.
        dwdp = getattr(self, "_dwdp", None)
        if dwdp is not None and dwdp.dense is not None:
            dwdp.ensure_primed()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        num_tokens = attn_metadata.num_tokens
        # Only a prefill CUDA graph batch carries padding rows: the engine pads it up to the
        # graph's token count (``attn_metadata.padded_num_tokens``), and the attention layers
        # leave those rows as zeros. Any other row count is a mismatch.
        assert hidden_states.shape[0] in (num_tokens, attn_metadata.padded_num_tokens), (
            f"Kimi K3 does not support padded batches other than the token padding of a "
            f"prefill CUDA graph (got {hidden_states.shape[0]} rows, metadata says "
            f"{num_tokens} tokens, padded to {attn_metadata.padded_num_tokens}); disable CUDA "
            "graphs and the overlap scheduler."
        )

        block_residual = hidden_states.new_empty(
            self.num_attn_res_snapshots,
            hidden_states.shape[0],
            hidden_states.shape[1],
        )
        num_snapshots = 0
        capture_set = (
            getattr(spec_metadata, "_capture_layer_set", None)
            if spec_metadata is not None
            else None
        )
        lamport = self._oproj_lamport_plan(attn_metadata, num_tokens, spec_metadata, capture_set)
        l2pf = self._l2_prefetch_for_step()
        if mla_plan_aux_enabled():
            launch_step_mla_plans(attn_metadata, *self._mla_plan_attentions())
        try:
            for i, layer in enumerate(self.layers):
                # DFlash/DSpark hidden-state capture. The drafter is distilled on
                # the aggregated stream value -- the pre-norm softmax mixture its
                # next consumer sees -- not on the raw prefix sum a layer returns.
                # Layer i+1 computes exactly that tensor as its own attention-side
                # mixture, so the tap rides along instead of recomputing it.
                # Capturing the prefix sum instead lowers the draft acceptance.
                capture = self._capture_of(i, spec_metadata, capture_set)
                target = lamport.take() if lamport is not None and i in lamport.sites else None
                hidden_states, num_snapshots = layer(
                    hidden_states,
                    block_residual,
                    num_snapshots,
                    attn_metadata,
                    capture=capture,
                    oproj_lamport=target,
                )
        except BaseException as exc:
            join_step_mla_plans(attn_metadata)
            # The mailbox state is unknown: poison the arena and stop the executor
            # (kimi_k3_oproj_lamport), unless this was a graph capture (nothing ran).
            if lamport is not None and not lamport.abort() and isinstance(exc, Exception):
                raise RuntimeError(FORWARD_FAILED) from exc
            raise
        join_step_mla_plans(attn_metadata)
        if lamport is not None:
            lamport.finish()
        if l2pf is not None:
            l2pf.join()
        hidden_states = _materialize_prefix_sum(hidden_states)

        # The last layer has no successor to fold the tap into, so its stream
        # value uses the model's own output-side score weights.
        if spec_metadata is not None and len(self.layers) > 0:
            last = self.layers[-1]
            if capture_set is None or last.layer_idx in capture_set:
                tail = (
                    _apply_attn_res(
                        hidden_states,
                        block_residual[:num_snapshots],
                        self.output_attn_res_proj,
                        self.output_attn_res_norm,
                    )
                    if num_snapshots > 0 and _AUX_ATTN_RES_STREAM_ENABLED
                    else hidden_states
                )
                spec_metadata.maybe_capture_hidden_states(last.layer_idx, tail, None)

        return _apply_attn_res_and_rmsnorm(
            hidden_states,
            block_residual[:num_snapshots],
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            self.norm,
        )


# ---------------------------------------------------------------------------
# Causal LM wrapper + weight loading.
# ---------------------------------------------------------------------------


_FP8_BLOCK_SCALE_SUFFIX = "_scale"
_FP8_BLOCK = 128


def _fp8_block_scale_key(weight_key: str) -> str:
    return weight_key + _FP8_BLOCK_SCALE_SUFFIX


def _value_shape(value) -> Tuple[int, ...]:
    """Return a tensor or lazy safetensors slice shape without materializing it."""
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    get_shape = getattr(value, "get_shape", None)
    if get_shape is None:
        raise ValueError(f"unsupported weight type: {type(value)}")
    return tuple(get_shape())


# Read the routed-expert shards with O_DIRECT (page-cache bypass) instead of through an mmap of
# the file. Same bytes, dtypes and consumption order; only the I/O path changes. Default off.
_K3_DIRECT_READ_ENV = "TRTLLM_K3_DIRECT_READ"
# Number of shard files streamed concurrently per rank (default 4, the historical value).
_K3_EXPERT_LOAD_WORKERS_ENV = "TRTLLM_K3_EXPERT_LOAD_WORKERS"


def _k3_expert_load_workers() -> int:
    return max(1, int(os.environ.get(_K3_EXPERT_LOAD_WORKERS_ENV, "4")))


def _open_expert_shard(path: str):
    """Context manager exposing ``get_tensor(key)`` for one safetensors shard."""
    if get_env_flag(_K3_DIRECT_READ_ENV, False):
        from .checkpoints.hf.direct_safetensors import DirectSafetensorsFile

        return DirectSafetensorsFile(path)
    return safe_open(path, framework="pt", device="cpu")


def _materialize(value, indices=None) -> torch.Tensor:
    """Materialize all or part of a tensor or lazy safetensors slice."""
    if indices is not None:
        return value[indices]
    if isinstance(value, torch.Tensor):
        return value
    # ``[:]`` is invalid for the scalar NVFP4 weight_scale_2/input_scale
    # entries. This matches ``_ReopenSafeTensorSlice._tensor``.
    if len(_value_shape(value)) == 0:
        return value[()]
    return value[:]


def _checkpoint_fp8_pair(
    ckpt_key: str,
    src,
    weights,
    *,
    weight_slice=None,
    scale_slice=None,
):
    """``(fp8 weight, fp32 128x128 block scale)`` if this tensor is FP8_PB_WO.

    ``None`` for an ordinary (BF16) checkpoint tensor. Raises when an FP8
    tensor has no companion scale rather than letting the caller fall through
    to a cast that would silently drop it.
    """
    src = _materialize(src, weight_slice)
    if src.dtype != torch.float8_e4m3fn:
        return None
    scale_key = _fp8_block_scale_key(ckpt_key)
    if scale_key not in weights and scale_key + "_inv" in weights:
        scale_key += "_inv"
    if scale_key not in weights:
        raise KeyError(
            f"Kimi K3: {ckpt_key} is FP8 E4M3 but has no {scale_key} or {scale_key}_inv; refusing "
            "to load it as if it were unquantized."
        )
    scale = _materialize(weights[scale_key]).float()
    # The checkpoint stores the block scale 4-D as
    # [ceil(N/128), 1, ceil(K/128), 1]. Normalize here, once, so every
    # consumer sees the plain 2-D [n_blocks_m, n_blocks_k] expected by both
    # the dequantization below and the CuTe scale preparation.
    if scale.dim() == 4:
        scale = scale.reshape(scale.shape[0], scale.shape[2])
    if scale_slice is not None:
        scale = scale[scale_slice]
    return src, scale


def _dequantize_fp8_block_scaled(ckpt_key: str, src: torch.Tensor, weights) -> torch.Tensor:
    """Apply checkpoint scales for projections explicitly configured as BF16.

    Checkpoint-native FP8 attention bypasses this loader. This handles an
    excluded projection or another unquantized trunk parameter whose source
    tensor is quantized; casting the codes alone would discard its scales.
    """
    pair = _checkpoint_fp8_pair(ckpt_key, src, weights)
    if pair is None:
        return src
    src, scale = pair
    out = src.to(torch.float32)
    if scale.numel() == 1:
        return (out * scale.reshape(())).to(torch.bfloat16)
    expanded = scale.repeat_interleave(_FP8_BLOCK, dim=0).repeat_interleave(_FP8_BLOCK, dim=1)
    if expanded.shape[0] < out.shape[0] or expanded.shape[1] < out.shape[1]:
        raise ValueError(
            f"Kimi K3: {_fp8_block_scale_key(ckpt_key)} covers "
            f"{tuple(expanded.shape)} but {ckpt_key} is {tuple(out.shape)}."
        )
    return (out * expanded[: out.shape[0], : out.shape[1]]).to(torch.bfloat16)


@register_auto_model("KimiLinearForCausalLM")
class KimiLinearForCausalLM(SpecDecOneEngineForCausalLM[KimiLinearModel, Any]):
    """Kimi K3 text core (KDA + MLA + MoE).

    Serves text-only ``kimi_linear`` checkpoints directly, and is reused as the
    text backbone by the multimodal ``KimiK3ForConditionalGeneration`` wrapper
    (``modeling_kimi_k3_vl``). The composite ``KimiK3ForConditionalGeneration``
    architecture is registered by that wrapper, not here."""

    mamba_metadata_cls = KimiK3MambaMetadata

    def __init__(self, model_config: ModelConfig):
        mlp_fp8 = os.environ.get(_KIMI_K3_FP8_WEIGHT_READ_MOE_MLP_ENV, "0")
        if mlp_fp8 not in ("0", "1"):
            raise ValueError(
                f"{_KIMI_K3_FP8_WEIGHT_READ_MOE_MLP_ENV} must be 0 or 1; got {mlp_fp8!r}"
            )
        self._fp8_weight_read_moe_mlp = mlp_fp8 == "1"
        cfg = _get_text_config(model_config.pretrained_config)
        assert model_config.mapping.pp_size == 1, "Kimi K3 does not support pipeline parallelism"
        spec_config = getattr(model_config, "spec_config", None)

        # Helix: swap in the repurposed mapping; restored after super().__init__.
        self._setup_helix_mappings(model_config, cfg, spec_config)
        # Supported spec-dec modes:
        # - SA (suffix automaton): one-engine in-forward drafting, no draft
        #   weights; the KDA/MLA verify paths below implement multi-token
        #   verification for it.
        # - DFlash: external-drafter parallel drafting; the drafter is a
        #   separate dense checkpoint (K2.7-Code-DFlash schema) consumed by
        #   the generic DFlashForCausalLM wrapper, and the target only has
        #   to expose per-layer hidden states via maybe_capture_hidden_states
        #   (see KimiLinearModel.forward).
        # - DSpark: the same external-drafter flow with the Markov and
        #   confidence heads enabled (RadixArk/Kimi-K3-DSpark and friends).
        #   The target side is identical -- the capture in
        #   KimiLinearModel.forward is unconditional -- so this gate is the
        #   only place the mode has to be admitted.
        # Modes needing draft heads (MTP/Eagle) are blocked until a
        # draft-head checkpoint exists.
        assert (
            spec_config is None
            or spec_config.spec_dec_mode.is_sa()
            or spec_config.spec_dec_mode.is_dflash()
            or spec_config.spec_dec_mode.is_dspark()
        ), "Kimi K3 supports speculative decoding only with SA, DFlash or DSpark"
        super().__init__(
            KimiLinearModel(model_config),
            model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )

        # Restore the CP original: executor-side helix bookkeeping keys off
        # has_cp_helix() at runtime.
        if self.mapping_with_cp is not None:
            model_config._frozen = False
            model_config.mapping = self.mapping_with_cp
            model_config._frozen = True

    def _setup_helix_mappings(
        self,
        model_config: ModelConfig,
        cfg: "PretrainedConfig",
        spec_config: Optional["DecodingBaseConfig"],
    ) -> None:
        """Validate helix preconditions and stage the dual-mapping swap.

        DeepseekV3 pattern: the MLA layers keep the CP original; everything
        else is built against the repurposed mapping (CP ranks become TP
        ranks). Sets ``mapping_with_cp`` (restored after construction) and
        ``_repurposed_tp_mapping`` (load_weights shard selection); both stay
        None outside helix.
        """
        self.mapping_with_cp = None
        self._repurposed_tp_mapping = None
        if not model_config.mapping.has_cp_helix():
            return
        if model_config.mapping.enable_attention_dp:
            raise ValueError(
                "Kimi K3 helix phase 1 requires enable_attention_dp="
                "False: the helix ADP token-scatter conflicts with the "
                "per-request locality of KDA recurrent state."
            )
        if spec_config is not None:
            # Helix supports only the standalone DSpark drafter (verified on
            # the V2 superblock ledger); reject everything else loudly rather
            # than let an unsupported spec mode run silently wrong.
            if not spec_config.spec_dec_mode.is_dspark():
                raise ValueError(
                    "Kimi K3 helix supports speculative decoding only with "
                    f"DSpark (standalone drafter); got "
                    f"{spec_config.decoding_type!r}."
                )
            # The SpeculationGate acceptance-rate trip permanently disables
            # speculation mid-flight while enable_spec_decode stays True;
            # in-flight helix requests then fall into the plain generation
            # loop whose position math (total_input_len_cp +
            # py_decoding_iter - 1) is stale once any draft token was
            # accepted -> silently wrong RoPE positions and KV slots. Reject
            # the trip wires until that loop is helix-group aware.
            if (
                spec_config.acceptance_rate_window_size is not None
                or spec_config.acceptance_rate_threshold is not None
            ):
                raise ValueError(
                    "Kimi K3 helix does not support the speculation "
                    "acceptance-rate gate (acceptance_rate_window_size / "
                    "acceptance_rate_threshold): dynamically disabling "
                    "speculation mid-flight leaves helix requests on a "
                    "single-token position formula."
                )
            # DSparkDecodingConfig resolves this from the drafter checkpoint's
            # weight index; the embedded flavour also carries a
            # speculative_model path, so the flag is the only reliable probe.
            if spec_config.draft_is_embedded_in_target:
                raise ValueError(
                    "Kimi K3 helix supports only the standalone DSpark "
                    "drafter; the embedded (in-target) flavour shares the "
                    "target KV bookkeeping in ways the helix ledger does "
                    "not model."
                )
        cp = model_config.mapping.cp_size
        repurposed_tp = model_config.mapping.tp_size * cp
        if cfg.num_attention_heads % repurposed_tp != 0:
            raise ValueError(
                f"Kimi K3 helix requires tp_size*cp_size ({repurposed_tp}) "
                f"to divide the MLA head count ({cfg.num_attention_heads})."
            )
        kda_heads = cfg.linear_attn_config["num_heads"]
        if kda_heads % repurposed_tp != 0:
            raise ValueError(
                f"Kimi K3 helix requires tp_size*cp_size ({repurposed_tp}) to "
                f"divide the KDA head count ({kda_heads})."
            )
        # MoE splits apply to the repurposed tp*cp group (helix
        # moe_world_size = tp*cp); default EP-only. The Mapping constructor
        # skips its product check when both sizes are 1, so validate here.
        moe_ep = repurposed_tp
        if model_config.mapping.moe_tp_ep_user_specified:
            moe_tp = model_config.mapping.moe_tp_size
            moe_ep = model_config.mapping.moe_ep_size
            if moe_tp * moe_ep != repurposed_tp:
                raise ValueError(
                    f"Kimi K3 helix: moe_tensor_parallel_size ({moe_tp}) x "
                    f"moe_expert_parallel_size ({moe_ep}) must equal "
                    f"tp_size*cp_size ({repurposed_tp}): MoE runs on the "
                    "repurposed tp*cp group."
                )
        if cfg.num_experts and cfg.num_experts % moe_ep != 0:
            raise ValueError(
                f"Kimi K3 helix requires the MoE EP size ({moe_ep}) to "
                f"divide the routed expert count ({cfg.num_experts}): each "
                "EP rank of the repurposed tp*cp group holds whole experts."
            )
        self.mapping_with_cp = copy.deepcopy(model_config.mapping)
        repurposed = model_config.mapping.repurpose_helix_cp_to_tp()
        # repurpose passes resolved moe sizes, which the Mapping constructor
        # mistakes for user-specified values; restore the flag.
        repurposed.moe_tp_ep_user_specified = self.mapping_with_cp.moe_tp_ep_user_specified
        # load_weights shard selection must use this tp_rank; the restored
        # CP original's tp_rank is 0 on every rank.
        self._repurposed_tp_mapping = repurposed
        model_config._frozen = False
        model_config.mapping = repurposed
        # Side-channel for the MLA layers (avoids threading a kwarg through
        # every intermediate signature).
        model_config._helix_mapping_with_cp = self.mapping_with_cp
        model_config._frozen = True

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        # - enable_block_reuse defaults off: reuse is supported as an
        #   explicit opt-in (routes to CppMambaHybridCacheManager with
        #   per-block KDA state snapshots); the default stays on the
        #   Mixed manager, which SA speculative decoding requires.
        # - tokens_per_block=64 remains the validated K3 page size. When the
        #   effective MLA backend is trtllm-gen, H=96 is declined by the
        #   FlashInfer wrapper and served by the legacy TRTLLM-Gen fallback.
        return {
            "kv_cache_config": {
                "enable_block_reuse": False,
                "tokens_per_block": 64,
            }
        }

    @classmethod
    def get_preferred_transceiver_runtime(
        cls,
        pretrained_config: Any = None,
    ) -> Literal["PYTHON"]:
        """Kimi K3 disaggregated serving requires the Python transceiver.

        Only the Python NIXL transceiver (KvCacheTransceiverV2) can move
        the KDA recurrent state; the C++ transceiver has no KDA support.
        Adopted when the user leaves
        ``cache_transceiver_config.transceiver_runtime`` at 'auto' and the
        effective backend is NIXL. An explicit non-Python runtime is
        rejected by ``get_kv_cache_manager_cls`` rather than silently
        routed to a path that cannot transfer the recurrent state.
        """
        return "PYTHON"

    # ------------------------------------------------------------------
    # Weight loading (streams the 1.5TB checkpoint; only the rank-local
    # expert slice of each MoE layer is kept: whole experts under MoE EP,
    # the intra-expert intermediate shard of ALL experts under MoE TP —
    # in the TP case every expert tensor is read and sliced, so expect a
    # correspondingly longer load).
    # ------------------------------------------------------------------

    def _attention_fp8_linears(self) -> list[tuple[str, TrtllmLinear, nn.Module]]:
        """Collect checkpoint-backed FP8 attention projections for weight loading.

        The loader uses this list to enumerate required weight/scale keys, exclude
        these parameters from ordinary trunk loading, and load FP8 codes and scales
        together. Derived QKVG fusion is excluded because it is built after loading.

        Returns:
            Tuples of runtime module path, linear, and owning attention module.
        """
        projections = []
        for index, layer in enumerate(self.model.layers):
            if layer.is_kda:
                attention = layer.linear_attn
                scope = f"model.layers.{index}.linear_attn"
            else:
                attention = layer.self_attn.mixer
                scope = f"model.layers.{index}.self_attn.mixer"
            for attr, module in attention.named_children():
                if attr in ("qkvg_proj", "g_fused_a_proj"):
                    # Decode fusion is derived from separately loaded checkpoint projections.
                    continue
                if isinstance(module, TrtllmLinear) and module.has_fp8_block_scales:
                    projections.append((f"{scope}.{attr}", module, attention))
        return projections

    def _load_attention_fp8(self, weights: Dict[str, torch.Tensor], prefix: str) -> int:
        """Load checkpoint FP8 codes/scales without a BF16 projection intermediate."""
        projections = self._attention_fp8_linears()
        for name, linear, attention in projections:
            # Both attention implementations use self_attn keys in the checkpoint.
            key = (
                prefix
                + name.replace(".linear_attn.", ".self_attn.").replace(
                    ".self_attn.mixer.", ".self_attn."
                )
                + ".weight"
            )
            attr = name.rsplit(".", 1)[1]
            if attr == "kv_a_proj_with_mqa" and attention.fuse_qkv_a_proj:
                # The runtime fuses Q-A/KV-A, but the checkpoint stores them separately.
                # Construction checks that the fusion boundary aligns with FP8 blocks.
                q_key = key.replace("kv_a_proj_with_mqa.weight", "q_a_proj.weight")
                pairs = []
                for part_key, rows in (
                    (q_key, attention.q_lora_rank),
                    (key, attention.kv_lora_rank + attention.qk_rope_head_dim),
                ):
                    part = _materialize(weights[part_key])
                    pair = _checkpoint_fp8_pair(part_key, part, weights)
                    if pair is None:
                        raise ValueError(
                            f"{part_key}: quant config declares FP8 but tensor is not E4M3"
                        )
                    codes, scales = pair
                    expected = (rows, attention.hidden_size)
                    if tuple(codes.shape) != expected:
                        raise ValueError(
                            f"{part_key}: checkpoint shape {tuple(codes.shape)} != {expected}"
                        )
                    if tuple(scales.shape) != tuple(math.ceil(d / _FP8_BLOCK) for d in expected):
                        raise ValueError(f"{part_key}: scale shape does not cover {expected}")
                    pairs.append(pair)
                linear.load_weights(
                    [
                        {
                            "weight": torch.cat([pair[0] for pair in pairs], dim=0),
                            "weight_scale": torch.cat([pair[1] for pair in pairs], dim=0),
                        }
                    ]
                )
                continue
            source = weights[key]
            shape = (
                tuple(source.shape)
                if isinstance(source, torch.Tensor)
                else tuple(source.get_shape())
            )
            local_shape = (linear.out_features, linear.in_features)
            scale_slice = None
            if isinstance(attention, KimiKDALinearAttention):
                # KDA linears already have rank-local dimensions. Slice the lazy source
                # before materializing it, and apply the same shard to its block scales.
                split_dim = 1 if attr == "o_proj" else 0
                tp_size = attention._kda_tp_size
                tp_rank = attention._kda_tp_rank
                expected_shape = list(local_shape)
                expected_shape[split_dim] *= tp_size
                if shape != tuple(expected_shape):
                    raise ValueError(f"{key}: checkpoint shape {shape} != {tuple(expected_shape)}")
                if tp_size > 1:
                    width = local_shape[split_dim]
                    start, end = tp_rank * width, (tp_rank + 1) * width
                    if start % _FP8_BLOCK or end % _FP8_BLOCK:
                        raise ValueError(f"{key}: TP slice [{start}:{end}] is not block-aligned")
                    indices = [slice(None), slice(None)]
                    indices[split_dim] = slice(start, end)
                    source = source[tuple(indices)]
                    scale_indices = [slice(None), slice(None)]
                    scale_indices[split_dim] = slice(
                        start // _FP8_BLOCK, math.ceil(end / _FP8_BLOCK)
                    )
                    scale_slice = tuple(scale_indices)
            pair = _checkpoint_fp8_pair(key, _materialize(source), weights)
            if pair is None:
                raise ValueError(
                    f"{key}: quant config declares FP8 but checkpoint tensor is not E4M3"
                )
            weight, scale = pair
            full_scale_shape = tuple(math.ceil(dim / _FP8_BLOCK) for dim in shape)
            if tuple(scale.shape) != full_scale_shape:
                raise ValueError(f"{key}: scale shape {tuple(scale.shape)} != {full_scale_shape}")
            if scale_slice is not None:
                scale = scale[scale_slice]
            if isinstance(attention, KimiKDALinearAttention):
                if tuple(scale.shape) != tuple(math.ceil(dim / _FP8_BLOCK) for dim in local_shape):
                    raise ValueError(f"{key}: scale shard does not cover local shape {local_shape}")
                linear.load_weights([{"weight": weight, "weight_scale": scale}])
            elif attr == "kv_b_proj":
                # KV-B also supplies decode absorption weights; reorder codes and scales
                # together and retain raw FP8 copies for the absorption kernels.
                self._load_mla_fp8_kv_b(attention, weight, scale)
            else:
                # Other MLA projections delegate TP sharding to the common Linear loader.
                expected_shape = list(local_shape)
                if linear.tp_mode is not None:
                    split_dim = 0 if linear.tp_mode == TensorParallelMode.COLUMN else 1
                    expected_shape[split_dim] *= linear.tp_size
                if shape != tuple(expected_shape):
                    raise ValueError(f"{key}: checkpoint shape {shape} != {tuple(expected_shape)}")
                linear.load_weights([{"weight": weight, "weight_scale": scale}])
        return len(projections)

    @staticmethod
    def _load_mla_fp8_kv_b(attention: nn.Module, weight: torch.Tensor, scale: torch.Tensor) -> None:
        """Reorder checkpoint KV-B heads and their scale grid together."""
        linear = attention.kv_b_proj
        h, n, v, k = (
            attention.num_heads_tp,
            attention.qk_nope_head_dim,
            attention.v_head_dim,
            attention.kv_lora_rank,
        )
        if any(dim % _FP8_BLOCK for dim in (n, v, k)):
            raise ValueError(
                "Kimi MLA FP8 absorption requires block-aligned head and latent dimensions"
            )
        expected_shape = (h * linear.tp_size * (n + v), k)
        if tuple(weight.shape) != expected_shape:
            raise ValueError(f"Kimi MLA KV-B shape {tuple(weight.shape)} != {expected_shape}")
        device = linear.weight.device
        local = linear.load_shard(weight, device=device).reshape(h, n + v, k)
        local_scale = linear.load_shard(scale, scale_span=_FP8_BLOCK, device=device).reshape(
            h, (n + v) // _FP8_BLOCK, k // _FP8_BLOCK
        )
        key_weight, value_weight = local.split((n, v), dim=1)
        key_scale, value_scale = local_scale.split((n // _FP8_BLOCK, v // _FP8_BLOCK), dim=1)
        linear.weight.data.copy_(
            torch.cat((key_weight.reshape(h * n, k), value_weight.reshape(h * v, k)))
        )
        linear.weight_scale.data.copy_(
            torch.cat((key_scale.flatten(0, 1), value_scale.flatten(0, 1)))
        )
        attention.k_b_proj_trans.data.copy_(key_weight.transpose(1, 2))
        attention.k_b_proj_trans_scale.data.copy_(key_scale.transpose(1, 2))
        if _K3_HELIX_V_UP_BEFORE_A2A and attention.mapping.has_cp_helix():
            expanded = value_scale.repeat_interleave(_FP8_BLOCK, -2).repeat_interleave(
                _FP8_BLOCK, -1
            )
            attention.helix_v_b_proj_full = (value_weight.float() * expanded).to(torch.bfloat16)
        value_weight = _helix_cp_v_b_shard(
            value_weight,
            num_heads_tp_cp=attention.num_heads_tp_cp,
            cp_rank=attention.mapping.cp_rank,
        )
        value_scale = _helix_cp_v_b_shard(
            value_scale,
            num_heads_tp_cp=attention.num_heads_tp_cp,
            cp_rank=attention.mapping.cp_rank,
        )
        # Absorption must keep raw checkpoint codes independent of Linear's
        # backend-specific weight transformations.
        attention.v_b_proj = nn.Parameter(value_weight.clone().contiguous(), requires_grad=False)
        attention.v_b_proj_scale.data.copy_(value_scale)
        for target, codes, scales in (
            (
                attention.k_b_proj_trans_dequant,
                key_weight.transpose(1, 2),
                key_scale.transpose(1, 2),
            ),
            (attention.v_b_proj_dequant, value_weight, value_scale),
        ):
            if target is not None:
                expanded = scales.repeat_interleave(_FP8_BLOCK, -2).repeat_interleave(
                    _FP8_BLOCK, -1
                )
                target.data.copy_((codes.float() * expanded).to(target.dtype))
        linear.process_weights_after_loading()

    def _trunk_parameters(self) -> Dict[str, torch.nn.Parameter]:
        """Named parameters of the trunk only. Spec-dec draft modules
        (e.g. the DFlash drafter attached by SpecDecOneEngineForCausalLM)
        live in a separate checkpoint loaded by
        ModelLoader.load_draft_weights, not in the target checkpoint. MLA
        K/V absorb Parameters are derived by the KV-B loader and are likewise
        excluded from checkpoint jobs."""
        fp8_prefixes = tuple(name + "." for name, _, _ in self._attention_fp8_linears())
        return {
            name: param
            for name, param in self.named_parameters()
            if not name.startswith("draft_model.")
            and not name.startswith(fp8_prefixes)
            and ".linear_attn.qkvg_proj." not in name
            and not name.endswith(_KIMI_K3_MLA_DERIVED_PARAM_SUFFIXES)
        }

    def checkpoint_name_plan(self, prefix: str):
        """Return ``(name_map, expected_keys, expert_jobs)``.

        ``name_map`` maps every model parameter name to its checkpoint key
        (for fused ``gate_up_proj`` parameters the mapped key is virtual;
        the two real per-half keys come from ``_gate_up_ckpt_keys``);
        ``expected_keys`` additionally covers the rank-local per-expert MXFP4
        tensors; ``expert_jobs`` lists ``(layer_idx, moe_module, key_base)``
        for backend-owned expert slots. Exposed separately so the weight-name
        mapping can be dry-run without touching any tensor data.
        """
        params = self._trunk_parameters()
        expected_keys = set()
        name_map: Dict[str, str] = {}
        for name in params:
            # ConfigurableMoE's backend owns already-packed runtime weights,
            # generated zero biases, and SiTU constants. They do not have
            # one-to-one checkpoint parameter names.
            if ".routed_experts.backend." in name:
                continue
            if name == "lm_head.weight":
                ckpt_key = prefix + "lm_head.weight"
            elif ".linear_attn." in name:
                ckpt_key = prefix + name.replace(".linear_attn.", ".self_attn.")
            else:
                # MLA backends remain wrapped by ``self_attn.mixer`` while
                # checkpoint names have no ``mixer`` scope.
                ckpt_key = prefix + name.replace(".self_attn.mixer.", ".self_attn.")
            name_map[name] = ckpt_key
            if name.endswith(_GATE_UP_FUSED_SUFFIX):
                # Fused [gate | up] MLP layout (dense mlp / shared_experts):
                # the checkpoint stores two separate tensors.
                expected_keys.update(_gate_up_ckpt_keys(ckpt_key))
            else:
                expected_keys.add(ckpt_key)

        # Backend-owned expert slots (per-expert checkpoint tensors; the
        # rank-local id range — an EP slice of whole experts, or ALL experts
        # when the routed MoE is TP-sharded (moe_ep=1 -> ids 0..num_experts)).
        expert_jobs = []
        for layer_idx, layer in enumerate(self.model.layers):
            if not getattr(layer, "is_moe", False):
                continue
            moe = layer.block_sparse_moe
            base = f"{prefix}model.layers.{layer_idx}.block_sparse_moe.experts"
            kinds = moe.expert_ckpt_spec.kinds
            for expert_idx in moe.local_expert_ids:
                for w in ("w1", "w2", "w3"):
                    for kind in kinds:
                        expected_keys.add(f"{base}.{expert_idx}.{w}.{kind}")
            expert_jobs.append((layer_idx, moe, base))
        for name, _, _ in self._attention_fp8_linears():
            key = (
                prefix
                + name.replace(".linear_attn.", ".self_attn.").replace(
                    ".self_attn.mixer.", ".self_attn."
                )
                + ".weight"
            )
            expected_keys.update((key, _fp8_block_scale_key(key)))
        for index, layer in enumerate(self.model.layers):
            if getattr(layer, "is_kda", True):
                continue
            attention = layer.self_attn.mixer
            if getattr(attention, "fuse_qkv_a_proj", False):
                key = f"{prefix}model.layers.{index}.self_attn.q_a_proj.weight"
                expected_keys.add(key)
                if attention.kv_a_proj_with_mqa.has_fp8_block_scales:
                    expected_keys.add(_fp8_block_scale_key(key))
        return name_map, expected_keys, expert_jobs

    def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        if getattr(self.model, "_dense_dwdp_active", False):
            # The dense weights are views of staging slots that several layers share: a load
            # would write into them, and the next gather overwrites that from the row store.
            raise RuntimeError(
                "Kimi K3 load_weights is not supported while dense DWDP is active: the dense "
                "weights live in staging slots shared across layers"
            )
        prefix = "language_model." if any(k.startswith("language_model.") for k in weights) else ""
        params = self._trunk_parameters()
        name_map, expected_keys, expert_jobs = self.checkpoint_name_plan(prefix)

        self._validate_checkpoint_keys(weights, expected_keys, prefix)
        num_params = self._load_trunk_params(weights, params, name_map)
        num_params += self._load_attention_fp8(weights, prefix)
        self._load_expert_slices(weights, expert_jobs)
        self._finalize_weight_load(num_params, len(expert_jobs))
        device = next(self.parameters()).device
        if device.type == "cuda":
            # Lazy source mappings are load-scoped; finish nonblocking H2D
            # work before the caller can release the weights container.
            torch.cuda.synchronize(device)

    def _validate_checkpoint_keys(
        self, weights: Dict[str, torch.Tensor], expected_keys: Set[str], prefix: str
    ) -> None:
        """Key-set validation (both directions): every expected key must be
        present; unmatched checkpoint keys (beyond the expected leftovers)
        only warn."""
        ckpt_keys = set(weights.keys())
        relevant_ckpt_keys = {
            k
            for k in ckpt_keys
            if not (k.startswith("vision_tower.") or k.startswith("mm_projector."))
        }
        missing = sorted(
            key
            for key in expected_keys - ckpt_keys
            if not (key.endswith(".weight_scale") and key + "_inv" in ckpt_keys)
        )
        if missing:
            raise KeyError(
                f"Kimi K3 load_weights: {len(missing)} expected checkpoint "
                f"keys are missing, e.g. {missing[:10]}"
            )
        unexpected = relevant_ckpt_keys - expected_keys
        # Non-local experts and (in layer-truncated debug mode) extra layers
        # are expected leftovers.
        surprising = sorted(
            k
            for k in unexpected
            if ".block_sparse_moe.experts." not in k and not k.startswith(f"{prefix}model.layers.")
        )
        if surprising:
            logger.warning(
                f"Kimi K3 load_weights: {len(surprising)} unmatched "
                f"checkpoint keys, e.g. {surprising[:10]}"
            )

    def _load_trunk_params(
        self,
        weights: Dict[str, torch.Tensor],
        params: Dict[str, torch.nn.Parameter],
        name_map: Dict[str, str],
    ) -> int:
        """Load every non-expert trunk parameter concurrently (with the
        per-parameter TP-shard / pad / fuse conversions) and return the
        number of parameters loaded."""
        # The checkpoint stores every MLA KV-B head as interleaved [K | V]
        # rows. Runtime keeps one DeepSeek-style [all K | all V] parameter
        # instead, so context can project directly into the FMHA layout and
        # absorbed decode can take zero-copy K/V views.
        mla_mixers = [
            layer.self_attn.mixer
            for layer in self.model.layers
            if not getattr(layer, "is_kda", True)
        ]
        mla_kv_b_mixers = {id(mixer.kv_b_proj.weight): mixer for mixer in mla_mixers}
        mla_fused_a_mixers = {
            id(mixer.kv_a_proj_with_mqa.weight): mixer
            for mixer in mla_mixers
            if getattr(mixer, "fuse_qkv_a_proj", False)
        }
        mla_head_shard_linears = {}
        for mixer in mla_mixers:
            mla_head_shard_linears[id(mixer.q_b_proj.weight)] = mixer.q_b_proj
            mla_head_shard_linears[id(mixer.o_proj.weight)] = mixer.o_proj
            g_proj = getattr(mixer, "g_proj", None)
            if g_proj is not None:
                mla_head_shard_linears[id(g_proj.weight)] = g_proj

        device = next(self.parameters()).device

        # MLP TP shard index. A dense MLP whose intermediate size does not
        # divide model TP uses a smaller repeated TP subgroup, so its local
        # shard rank is model tp_rank modulo the parameter's shard count.
        # Under helix the modules were sharded against the repurposed
        # mapping; the restored CP original's tp_rank is 0 on every rank.
        model_tp_rank = (
            self._repurposed_tp_mapping.tp_rank
            if self._repurposed_tp_mapping is not None
            else self.model_config.mapping.tp_rank
        )
        # KDA head-shard (attention-DP off): rank r loads head rows/cols
        # [r*local : (r+1)*local] of every head-major KDA tensor.
        kda_tp_size, kda_tp_rank = 1, 0
        for layer in self.model.layers:
            if getattr(layer, "is_kda", False):
                kda_tp_size = layer.linear_attn._kda_tp_size
                kda_tp_rank = layer.linear_attn._kda_tp_rank
                break

        def load_param(name: str, param: torch.nn.Parameter):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            if name.endswith(_GATE_UP_FUSED_SUFFIX):
                # Row-concat the checkpoint's separate gate_proj / up_proj
                # tensors into the fused [gate | up] parameter.
                gate_key, up_key = _gate_up_ckpt_keys(name_map[name])
                # This branch materializes its own sources, so it needs the
                # same FP8 handling as the single-tensor path below.
                gate = _dequantize_fp8_block_scaled(
                    gate_key, _materialize(weights[gate_key]), weights
                )
                up = _dequantize_fp8_block_scaled(up_key, _materialize(weights[up_key]), weights)
                inter = param.shape[0] // 2
                if gate.shape[0] != inter and gate.shape[0] % inter == 0:
                    # TP-sharded fused MLP (shared experts on the direct
                    # MoE path, dense MLP with attention-DP off): take this
                    # subgroup rank's matching row block from each half so
                    # the SiTU gate/up pairs stay aligned.
                    shard_count = gate.shape[0] // inter
                    lo = (model_tp_rank % shard_count) * inter
                    gate = gate[lo : lo + inter]
                    up = up[lo : lo + inter]
                if gate.shape != (inter, param.shape[1]) or up.shape != gate.shape:
                    raise ValueError(
                        f"{name}: checkpoint gate/up shapes "
                        f"{tuple(gate.shape)} / {tuple(up.shape)} do not "
                        f"concat to param shape {tuple(param.shape)}"
                    )
                param.data[:inter].copy_(gate.to(param.dtype))
                param.data[inter:].copy_(up.to(param.dtype))
                return
            src = _materialize(weights[name_map[name]])
            src = _dequantize_fp8_block_scaled(name_map[name], src, weights)
            fused_a = mla_fused_a_mixers.get(id(param))
            if fused_a is not None:
                q_key = name_map[name].replace("kv_a_proj_with_mqa.weight", "q_a_proj.weight")
                q_weight = _dequantize_fp8_block_scaled(
                    q_key, _materialize(weights[q_key]), weights
                )
                if q_weight.shape != (fused_a.q_lora_rank, fused_a.hidden_size) or src.shape != (
                    fused_a.kv_lora_rank + fused_a.qk_rope_head_dim,
                    fused_a.hidden_size,
                ):
                    raise ValueError(
                        f"{name}: checkpoint Q-A/KV-A shapes do not match MLA dimensions"
                    )
                src = torch.cat((q_weight, src), dim=0)
            if name == "lm_head.weight":
                # LMHead is vocab-sharded (TP column) + gathered; its
                # load_weights shards the full checkpoint tensor.
                self.lm_head.load_weights(weights=[{"weight": src}])
                return
            mla_mixer = mla_kv_b_mixers.get(id(param))
            if mla_mixer is not None:
                h = mla_mixer.num_heads_tp
                n = mla_mixer.qk_nope_head_dim
                v = mla_mixer.v_head_dim
                kv = mla_mixer.kv_lora_rank
                local = mla_mixer.kv_b_proj.load_shard(src, device=param.device).view(h, n + v, kv)
                k_weight, v_weight = local.split([n, v], dim=1)
                param.data.copy_(
                    torch.cat(
                        [
                            k_weight.reshape(h * n, kv),
                            v_weight.reshape(h * v, kv),
                        ],
                        dim=0,
                    ).to(param.dtype)
                )
                mla_mixer.k_b_proj_trans.data.copy_(k_weight.transpose(1, 2))
                # Share the loaded BF16 V rows with context GEMM instead of keeping a
                # separate copy. Wrap the view to retain v_b_proj's parameter registration.
                v_weight = _helix_cp_v_b_shard(
                    param[h * n :].view(h, v, kv),
                    num_heads_tp_cp=mla_mixer.num_heads_tp_cp,
                    cp_rank=mla_mixer.mapping.cp_rank,
                )
                mla_mixer.v_b_proj = nn.Parameter(v_weight, requires_grad=False)
                if _K3_HELIX_V_UP_BEFORE_A2A and mla_mixer.mapping.has_cp_helix():
                    mla_mixer.helix_v_b_proj_full = param[h * n :].view(h, v, kv)
                return
            if name.endswith(".A_log") and src.numel() != param.numel():
                # The checkpoint pads A_log from [num_heads] to [head_dim]
                # (e.g. [96] -> [128]); the tail must be zeros. Under KDA
                # head-shard TP the param holds this rank's head range
                # instead of the full [num_heads].
                assert src.numel() > param.numel(), (name, src.shape)
                if kda_tp_size > 1:
                    lo = kda_tp_rank * param.numel()
                    src = src[lo : lo + param.numel()]
                else:
                    tail = src[param.numel() :]
                    if tail.abs().max().item() != 0.0:
                        raise ValueError(
                            f"{name}: expected zero padding beyond "
                            f"{param.numel()} entries, got nonzero tail"
                        )
                    src = src[: param.numel()]
            if src.shape != param.shape:
                # Delegate MLA q_b/g/o slicing to the same Linear modules that
                # own their COLUMN/ROW sharding policy. KV-B is handled above.
                mla_sharded_linear = mla_head_shard_linears.get(id(param))
                if mla_sharded_linear is not None:
                    shard = mla_sharded_linear.load_shard(src, device=param.device)
                    if shard.shape != param.shape:
                        raise ValueError(
                            f"{name}: MLA shard shape {tuple(shard.shape)} does "
                            f"not match param shape {tuple(param.shape)}"
                        )
                    param.data.copy_(shard.to(param.dtype))
                    return
                # KDA head-shard (attention-DP off): every mismatching KDA
                # tensor is head-major with the checkpoint exactly
                # kda_tp_size times larger on one axis — q/k/v/g/f_b
                # projections, b_proj, dt_bias, and the depthwise conv
                # weights on dim 0 (rows), o_proj on dim 1 (columns).
                # MLA head-sharded projections were handled by parameter
                # identity above, so shape ratios identify the KDA slices.
                if kda_tp_size > 1 and ".linear_attn." in name:
                    if (
                        src.shape[0] == param.shape[0] * kda_tp_size
                        and src.shape[1:] == param.shape[1:]
                    ):
                        s = param.shape[0]
                        lo = kda_tp_rank * s
                        param.data.copy_(src[lo : lo + s].to(param.dtype))
                        return
                    if (
                        src.dim() == 2
                        and src.shape[0] == param.shape[0]
                        and src.shape[1] == param.shape[1] * kda_tp_size
                    ):
                        s = param.shape[1]
                        lo = kda_tp_rank * s
                        param.data.copy_(src[:, lo : lo + s].to(param.dtype))
                        return
                # Shared-expert TP (direct MoE path): the module holds a
                # 1/tp shard of the FFN dim — column shard for gate/up
                # (output rows), row shard for down (input columns).
                if ".shared_experts." in name or ".mlp." in name:
                    # Shared experts (direct MoE path) and the dense L0
                    # MLP (attention-DP off): the fused gate_up_proj is
                    # sliced in its dedicated branch above; here the
                    # unfused halves (if ever configured) and down_proj.
                    if (
                        name.endswith((".gate_proj.weight", ".up_proj.weight"))
                        and src.shape[0] % param.shape[0] == 0
                        and src.shape[1:] == param.shape[1:]
                    ):
                        shard_count = src.shape[0] // param.shape[0]
                        lo = (model_tp_rank % shard_count) * param.shape[0]
                        param.data.copy_(src[lo : lo + param.shape[0]].to(param.dtype))
                        return
                    if (
                        name.endswith(".down_proj.weight")
                        and src.shape[1] % param.shape[1] == 0
                        and src.shape[0] == param.shape[0]
                    ):
                        shard_count = src.shape[1] // param.shape[1]
                        lo = (model_tp_rank % shard_count) * param.shape[1]
                        param.data.copy_(src[:, lo : lo + param.shape[1]].to(param.dtype))
                        return
                raise ValueError(
                    f"{name}: checkpoint shape "
                    f"{tuple(src.shape)} != param shape "
                    f"{tuple(param.shape)}"
                )
            param.data.copy_(src.to(param.dtype))

        param_jobs = [(name, params[name]) for name in name_map]
        run_concurrently(load_param, param_jobs, num_workers=8)

        logger.info(
            f"Kimi K3: loaded {len(mla_mixers)} MLA KV-B projections in grouped runtime layout"
        )
        return len(param_jobs)

    def _load_expert_slices(
        self,
        weights: Dict[str, torch.Tensor],
        expert_jobs: List[Tuple[int, KimiK3MoERuntime, str]],
    ) -> None:
        """Load FP8-resident attention projections and rank-local expert slices."""
        device = next(self.parameters()).device

        # Layouts whose per-expert loader only stages its input must have the
        # staging containers created before any thread runs, and must be
        # finalized once the layer's last slot lands: nothing else on this path
        # calls process_weights_after_loading. Which thread completes a layer is
        # a race, so the completion test and the "already finalized" bookkeeping
        # are one critical section.
        finalize_lock = threading.Lock()
        finalized_backends = set()
        prepared_backends = set()

        def ensure_prepared(moe: KimiK3MoERuntime):
            """Prepare a layer's streaming state on its FIRST expert, not up front.

            Preparing every layer before the load starts is what OOM-ed the
            MegaMoE CuteDSL backend: it keeps its raw NVFP4 source params as
            0-element placeholders and rematerializes them at full shape here,
            so preparing all 92 layers held 92 layers of raw weights at once
            instead of the handful actually being filled. Cutlass did not care
            because its parameters are allocated either way.

            Bounded lazily instead. The paired shrink already happens per layer
            in process_weights_after_loading, so the live set is whatever is
            genuinely in flight -- measured at 1 layer per shard file for this
            checkpoint (its rank-local experts are 1:1 with files), so ~4 with
            4 loader threads. Correctness does not depend on that layout
            though; a checkpoint that split a layer across files would only
            raise the peak, not break this.

            The membership add happens AFTER preparing, so the lock-free fast
            path can only ever be stale in the safe direction.
            """
            spec = moe.expert_ckpt_spec
            if not spec.needs_layer_finalize:
                return
            backend = moe.routed_experts.backend
            if id(backend) in prepared_backends:
                return
            with finalize_lock:
                if id(backend) in prepared_backends:
                    return
                backend.quant_method.prepare_streaming_expert_load(backend)
                prepared_backends.add(id(backend))

        def maybe_finalize_layer(moe: KimiK3MoERuntime):
            spec = moe.expert_ckpt_spec
            if not spec.needs_layer_finalize:
                return
            backend = moe.routed_experts.backend
            with finalize_lock:
                loaded = len(getattr(backend, spec.loaded_slots_attr, ()))
                if loaded != backend.expert_size_per_partition:
                    return
                if id(backend) in finalized_backends:
                    return
                finalized_backends.add(id(backend))
            # Computes the alphas, interleaves the w2 scales, and (MegaMoE)
            # packs into the mega buffers and shrinks the raw source params
            # back to placeholders. Paired with ensure_prepared above, that
            # pairing is what bounds the per-layer footprint. The per-expert
            # drain inside load_streaming_nvfp4_expert separately bounds the
            # Cutlass w3_w1 staging, which is per expert rather than per layer.
            backend.process_weights_after_loading()

        def load_expert(
            moe: KimiK3MoERuntime, base: str, local_slot_id: int, expert_idx: int, get_tensor
        ):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            backend = moe.routed_experts.backend
            # Every route into an expert goes through here (file-grouped,
            # split-file and the shared-dict fallback alike), so this is the
            # one place preparation has to be hooked.
            ensure_prepared(moe)
            moe.expert_ckpt_spec.loader(backend, base, expert_idx, local_slot_id, get_tensor)
            maybe_finalize_layer(moe)

        def load_experts_from_weights(layer_idx: int, moe: KimiK3MoERuntime, base: str):
            del layer_idx
            for local_slot_id, expert_idx in enumerate(moe.local_expert_ids):
                load_expert(
                    moe,
                    base,
                    local_slot_id,
                    expert_idx,
                    lambda key: _materialize(weights[key]),
                )

        # ---- backend expert slots: file-grouped streaming ----
        # The shared lazy ``weights`` dict keeps every shard mmapped for the
        # whole load, so pages it touches cannot be dropped until the load
        # ends (fadvise skips mapped pages). The expert slices are ~90 GB of
        # DISTINCT pages per rank — with 4 ranks/node that overruns the job
        # cgroup and OOM-kills the step (observed repeatedly on GB300
        # trays). Instead, group the rank-local expert tensors by shard file
        # and stream each file through a short-lived handle:
        # open -> copy -> close (unmap) -> fadvise(DONTNEED).
        # The lazy loader records the directory it opened; prefer it over
        # ``_name_or_path``, which transformers no longer populates (it is
        # empty on transformers 5.x, which silently sent the whole load down
        # the fallback below and OOM-killed the step).
        ckpt_dir = getattr(weights, "checkpoint_dir", None) or getattr(
            self.model_config.pretrained_config, "_name_or_path", None
        )
        index_path = os.path.join(ckpt_dir or "", "model.safetensors.index.json")
        checkpoint_prefix = getattr(weights, "checkpoint_prefix", "")

        def checkpoint_key(key: str) -> str:
            return f"{checkpoint_prefix}{key}"

        if expert_jobs and ckpt_dir and os.path.isfile(index_path):
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            per_file: Dict[str, list] = {}
            split_file_jobs = []
            for layer_idx, moe, base in expert_jobs:
                del layer_idx
                for local_slot_id, expert_idx in enumerate(moe.local_expert_ids):
                    keys = [
                        f"{base}.{expert_idx}.{w}.{kind}"
                        for w in ("w1", "w2", "w3")
                        for kind in moe.expert_ckpt_spec.kinds
                    ]
                    files = {weight_map[checkpoint_key(key)] for key in keys}
                    job = (moe, base, local_slot_id, expert_idx)
                    if len(files) == 1:
                        per_file.setdefault(files.pop(), []).append(job)
                    else:
                        split_file_jobs.append((job, files))

            def drop_file_pages(file_name: str):
                path = os.path.join(ckpt_dir, file_name)
                try:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass

            def load_expert_file(file_name: str, jobs: list):
                if device.type == "cuda":
                    torch.cuda.set_device(device)
                path = os.path.join(ckpt_dir, file_name)
                with _open_expert_shard(path) as fh:
                    for moe, base, local_slot_id, expert_idx in jobs:
                        load_expert(
                            moe,
                            base,
                            local_slot_id,
                            expert_idx,
                            lambda key: fh.get_tensor(checkpoint_key(key)),
                        )
                # Handle closed -> pages unmapped -> the drop takes effect.
                drop_file_pages(file_name)

            def load_split_file_expert(job, files):
                if device.type == "cuda":
                    torch.cuda.set_device(device)
                with ExitStack() as stack:
                    handles = {
                        file_name: stack.enter_context(
                            _open_expert_shard(os.path.join(ckpt_dir, file_name))
                        )
                        for file_name in files
                    }

                    def get_tensor(key):
                        source_key = checkpoint_key(key)
                        return handles[weight_map[source_key]].get_tensor(source_key)

                    load_expert(*job, get_tensor)
                for file_name in files:
                    drop_file_pages(file_name)

            run_concurrently(
                load_expert_file, sorted(per_file.items()), num_workers=_k3_expert_load_workers()
            )
            run_concurrently(
                load_split_file_expert, split_file_jobs, num_workers=_k3_expert_load_workers()
            )
        else:
            # Falling back is a silent loss of the whole point of the block
            # above: the shared lazy dict keeps every shard mapped, which is
            # the OOM this streaming path exists to avoid. Say so.
            if expert_jobs:
                logger.warning(
                    f"Kimi K3: no safetensors index at '{index_path}', so routed "
                    "experts are loaded from the shared lazy weight dict instead "
                    "of being streamed per shard file. Every shard stays mapped "
                    "for the whole load, which OOM-kills the step at DEP8 scale."
                )
            run_concurrently(load_experts_from_weights, expert_jobs, num_workers=4)

        for _, moe, _ in expert_jobs:
            spec = moe.expert_ckpt_spec
            backend = moe.routed_experts.backend
            loaded_slots = getattr(backend, spec.loaded_slots_attr, set())
            expected_slots = set(range(backend.expert_size_per_partition))
            if loaded_slots != expected_slots:
                missing_slots = sorted(expected_slots - loaded_slots)
                raise RuntimeError(
                    "Kimi K3 streaming expert loading did not fill all backend "
                    f"slots; missing {missing_slots[:10]}."
                )
            if (
                spec.needs_layer_finalize
                and expected_slots
                and id(backend) not in finalized_backends
            ):
                # Unreachable via load_expert (the last slot finalizes), so
                # reaching it means the two bookkeeping paths disagree. Guarded
                # on expected_slots because a layer that owns no local slots is
                # never prepared and so is legitimately never finalized.
                raise RuntimeError(
                    "Kimi K3 streaming expert loading filled every slot but "
                    "never finalized the layer."
                )
            backend._weights_transformed = False

    def _finalize_weight_load(self, num_params: int, num_moe_layers: int) -> None:
        """Finalize checkpoint-loaded attention and optional BF16 MLP conversion."""
        fuse_mla_gate_a = get_env_flag(_KIMI_K3_MLA_FUSE_GATE_A_ENV, False)
        for layer in self.model.layers:
            if getattr(layer, "is_kda", False):
                attention = layer.linear_attn
                attention.finalize_decode_weights()
                attention._build_mtp_conv_weights()
                fused_members = ("qkvg_proj", ("q_proj", "k_proj", "v_proj", "g_proj"))
            else:
                attention = layer.self_attn.mixer
                if fuse_mla_gate_a:
                    _fuse_mla_gate_and_a_proj(attention)
                fused_members = ("g_fused_a_proj", ("g_proj", "kv_a_proj_with_mqa"))
            for name, linear in attention.named_children():
                if isinstance(linear, TrtllmLinear) and linear.has_fp8_block_scales:
                    _swap_linear_to_fp8_weight_read(attention, name, (TrtllmLinear,))
            fused_name, member_names = fused_members
            fused = getattr(attention, fused_name, None)
            if isinstance(fused, _Fp8BlockScaleWeightReadLinear):
                offset = 0
                for name in member_names:
                    projection = getattr(attention, name)
                    projection._fused_projection = (weakref.ref(fused), offset)
                    offset += projection.out_features
                    # Repoint to the fused rows now rather than in post_load:
                    # deferring kept every layer's standalone codes alongside
                    # its fused copy, which overflows a DEP8 context rank at peak.
                    projection.transform_weights()
        logger.info(
            f"Kimi K3: loaded {num_params} parameters and expert slices of {num_moe_layers} layers"
        )
        if self._fp8_weight_read_moe_mlp and is_sm_100f():
            shared_tp = os.environ.get(_KIMI_K3_FP8_WEIGHT_READ_SHARED_TP_ENV, "0") == "1"
            converted = _convert_moe_mlps_to_fp8_weight_read(
                self.model,
                include_fused_gate_up=self.model_config.mapping.enable_attention_dp or shared_tp,
                include_tp_shards=shared_tp,
            )
            logger.info(f"Kimi K3: quantized {converted} BF16 shared/latent MLP projections to FP8")
        if _K3_SHARED_LOW_M:
            armed, blockers = 0, {}
            for layer in self.model.layers:
                moe = getattr(layer, "block_sparse_moe", None)
                if not isinstance(moe, KimiK3MoERuntime):
                    continue
                blocker = moe.prepare_shared_low_m()
                if blocker is None:
                    armed += 1
                else:
                    blockers[blocker] = blockers.get(blocker, 0) + 1
            logger.info(
                f"Kimi K3: TRTLLM_K3_SHARED_LOW_M armed the low-M split-K shared expert on {armed} MoE layers "
                f"(up to {_K3_SHARED_LOW_M_MAX_ROWS} rows)"
                + (f"; kept cuBLAS (layers per reason): {blockers}" if blockers else "")
            )
        if _K3_OPROJ_LOWM:
            armed, blockers = 0, {}
            for layer in self.model.layers:
                projection = layer._oproj_module()
                if isinstance(projection, _Fp8BlockScaleWeightReadLinear):
                    blocker = projection.arm_low_m_fp8()
                else:
                    blocker = f"{type(projection).__name__} is not the FP8 weight read"
                if blocker is None:
                    armed += 1
                else:
                    blockers[blocker] = blockers.get(blocker, 0) + 1
            logger.info(
                f"Kimi K3: TRTLLM_K3_OPROJ_EPI_PUBLISH={_K3_OPROJ_EPI_MODE} armed the low-M FP8 o_proj "
                f"(epilogue Lamport publish: {_K3_OPROJ_EPI_PUBLISH}) "
                f"on {armed} attention layers"
                + (f"; kept DeepGEMM (layers per reason): {blockers}" if blockers else "")
            )
        if _K3_MLA_LOWM_FP8:
            armed, blockers = 0, {}
            for layer in self.model.layers:
                if getattr(layer, "is_kda", True):
                    continue
                mixer = layer.self_attn.mixer
                for name in ("g_fused_a_proj", "q_b_proj"):  # o_proj: K5 (TRTLLM_K3_OPROJ_EPI_PUBLISH)
                    projection = getattr(mixer, name, None)
                    if projection is None:
                        continue
                    if isinstance(projection, _Fp8BlockScaleWeightReadLinear):
                        projection.transform_weights()  # idempotent: the DeepGEMM-packed scales are needed now
                        blocker = projection.arm_low_m_fp8(_K3_MLA_LOWM_FP8_MAX_ROWS)
                    else:
                        blocker = f"{type(projection).__name__} is not the FP8 weight read"
                    if blocker is None:
                        armed += 1
                    else:
                        blockers[blocker] = blockers.get(blocker, 0) + 1
            logger.info(
                f"Kimi K3: TRTLLM_K3_MLA_LOWM_FP8 armed the low-M FP8 GEMM on {armed} MLA projections "
                f"(g_fused_a/q_b, up to {_K3_MLA_LOWM_FP8_MAX_ROWS} rows)"
                + (f"; kept DeepGEMM (projections per reason): {blockers}" if blockers else "")
            )
        if get_env_flag("TRTLLM_K3_MLA_FUSED_Q", False):
            armed, blockers = 0, {}
            for layer in self.model.layers:
                if getattr(layer, "is_kda", True):
                    continue
                q_b = layer.self_attn.mixer.q_b_proj
                if isinstance(q_b, _Fp8BlockScaleWeightReadLinear):
                    q_b.transform_weights()  # idempotent: the DeepGEMM-packed scales are needed now
                blocker = layer.self_attn.mixer.prepare_fused_q()
                if blocker is None:
                    armed += 1
                else:
                    blockers[blocker] = blockers.get(blocker, 0) + 1
            logger.info(
                f"Kimi K3: TRTLLM_K3_MLA_FUSED_Q armed the fused MLA query kernel on {armed} MLA layers"
                + (f"; kept the stock chain (layers per reason): {blockers}" if blockers else "")
            )
        if _K3_LOWM_FP8_LATENT_UP or _K3_LOWM_FP8_LATENT_DOWN:
            armed, blockers = 0, {}
            names = [
                name
                for name, on in (
                    ("routed_expert_down_proj", _K3_LOWM_FP8_LATENT_DOWN),
                    ("routed_expert_up_proj", _K3_LOWM_FP8_LATENT_UP),
                )
                if on
            ]
            for layer in self.model.layers:
                moe = getattr(layer, "block_sparse_moe", None)
                if not isinstance(moe, KimiK3MoERuntime):
                    continue
                for projection in (getattr(moe, name) for name in names):
                    if isinstance(projection, _Fp8BlockScaleWeightReadLinear):
                        blocker = projection.arm_low_m_fp8()
                    else:
                        blocker = (
                            f"{type(projection).__name__} is not the FP8 weight read "
                            "(KIMI_K3_FP8_WEIGHT_READ_MOE_MLP=1)"
                        )
                    if blocker is None:
                        armed += 1
                    else:
                        blockers[blocker] = blockers.get(blocker, 0) + 1
            logger.info(
                f"Kimi K3: TRTLLM_K3_LOWM_FP8_LATENT_UP/DOWN armed the low-M FP8 GEMM on {armed} latent "
                f"projections ({'/'.join(names)}, up to 32 rows)"
                + (f"; kept DeepGEMM (projections per reason): {blockers}" if blockers else "")
            )
