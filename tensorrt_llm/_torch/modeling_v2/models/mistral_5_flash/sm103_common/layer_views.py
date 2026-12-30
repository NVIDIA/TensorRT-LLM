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
"""SM103 pre-packed layer views, load-time constant precomputes, and shared base decoder.

This module intentionally does not import from ``mxfp4__sm_10x__default``, ``decoder.py``,
``gdp.py``, or ``mtp.py`` so that baseline files stay isolated and untouched while
``mxfp4__sm_103__tep`` and ``mxfp4__sm_103__dep`` share pre-flattened ``LayerView`` /
``MtpView`` execution state and load-time constant folding.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream, private_stream

try:
    from tensorrt_llm.logger import logger
except ImportError:  # pragma: no cover - standalone CPU unit-test harnesses
    logger = logging.getLogger(__name__)

from ..attention_metadata import attention_step_args, generation_width
from ..ops.attention.fp8_dsa_indexer import (
    INDEXER_CACHE_BYTES_PER_TOKEN,
    DecodeLogitsWorkspace,
    M5IndexerWeights,
    _use_split_radix_pdl,
    align_decode_context_len,
    run_fp8_dsa_indexer,
    warmup_radix_topk_decode,
)
from ..ops.moe.mxfp4_clamped_relu2 import run_mxfp4_clamped_relu2_moe
from .cache_manager import (
    MidchunkSnapshotPlan,
    get_sm103_runtime_hooks,
    sm103_midchunk_snapshots_enabled,
)

try:
    from .dep_fast_step_prep import fast_max_kv_len_host, sm103_dep_fast_step_prep_enabled
except ImportError:  # pragma: no cover - standalone CPU stub-package unit tests

    def sm103_dep_fast_step_prep_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def fast_max_kv_len_host(kv_host: Any, num_seqs: int, fallback: int) -> int:
        return (
            int(kv_host[:num_seqs].max().item())
            if kv_host is not None and num_seqs > 0
            else int(fallback)
        )


try:
    from .ctx_eager_opt import (
        Sm103CtxStepCache,
        get_ctx_scratch_buffer,
        prepare_sm103_ctx_step_cache,
        sm103_ctx_host_eager_opt_enabled,
    )
except (
    ImportError
):  # pragma: no cover - standalone CPU unit-test harnesses without full package tree
    Sm103CtxStepCache = Any  # type: ignore[misc,assignment]

    def sm103_ctx_host_eager_opt_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def prepare_sm103_ctx_step_cache(*_args: Any, **_kwargs: Any) -> Any:
        return None

    def get_ctx_scratch_buffer(
        slot: str,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        del slot
        return torch.empty(shape, dtype=dtype, device=device)


from .kernels.attention import DEFAULT_DENSE_KL_THRESHOLD as _SM103_DENSE_KL_THRESHOLD
from .kernels.attention import (
    Sm103IndexerStepPlan,
    Sm103SparseMqaStepPlan,
    Sm103SparseMqaWorkspace,
    ensure_sm103_topk_aux_capacity,
    is_sm103_b4_sparse_mqa_decode_enabled,
    is_sm103_b4_topk_enabled,
    is_sm103_indexer_8h_enabled,
    pack_indexer_wk_w,
    prepare_sm103_indexer_step_plan,
    prepare_sm103_sparse_mqa_step_plan,
    run_sm103_fp8_dsa_indexer,
    run_sm103_sparse_mqa_fp8_decode,
    warmup_decode_mqa_heads,
    warmup_sm103_b4_topk,
)

try:
    from .kernels.attention import (
        is_sm103_indexer_8h_cutedsl_enabled,
        run_sm103_ctx_smqa_prefill_v3_batch,
        sm103_ctx_smqa_prefill_v3_enabled,
        warmup_sm103_ctx_smqa_prefill_v3,
        warmup_sm103_indexer_8h_prefill_cutedsl,
    )
except ImportError:  # pragma: no cover - CPU stub-package unit tests

    def is_sm103_indexer_8h_cutedsl_enabled() -> bool:
        return False

    def run_sm103_ctx_smqa_prefill_v3_batch(*_args: Any, **_kwargs: Any) -> bool:
        return False

    def sm103_ctx_smqa_prefill_v3_enabled(*_args: Any, **_kwargs: Any) -> bool:
        return False

    def warmup_sm103_ctx_smqa_prefill_v3(*_args: Any, **_kwargs: Any) -> int:
        return 0

    def warmup_sm103_indexer_8h_prefill_cutedsl(*_args: Any, **_kwargs: Any) -> int:
        return 0


from .kernels.gemm import (
    is_sm103_low_m_bf16_gemm_available,
    sm103_low_m_bf16_cublas_prune_enabled,
    sm103_low_m_bf16_extended_enabled,
    sm103_low_m_bf16_gemm_enabled,
    warmup_ml5_low_m_bf16_tactics,
)
from .kernels.moe.router_and_sort import NUM_EXPERTS as _SM103_MOE_MAX_EXPERTS
from .kernels.moe.router_and_sort import TOP_K_PAD as _SM103_MOE_TOP_K_PAD
from .kernels.moe.runner import (
    is_sm103_cutedsl_moe_available,
    run_sm103_w4a8_clamped_relu2_moe,
    sm103_moe_backend,
    sm103_moe_prefill_min_tokens,  # noqa: F401
)

try:
    from .kernels.wide_residual_v2_cutedsl import (
        sm103_ctx_wideres_v2_enabled,
        sm103_dep_wideres_decode_v2_enabled,
        warmup_sm103_wideres_v2,
    )
except ImportError:  # pragma: no cover - standalone CPU unit-test harnesses with minimal quant stub

    def sm103_ctx_wideres_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def sm103_dep_wideres_decode_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def warmup_sm103_wideres_v2(*_args: Any, **_kwargs: Any) -> int:
        return 0


from .logits import (
    Sm103Fp32LogitsProcessor,
    Sm103MXFP8DraftHead,
    sm103_fused_target_argmax_enabled,
    sm103_mxfp8_draft_head_enabled,
    sm103_mxfp8_draft_head_shape_supported,
)
from .ops.dense_gemm import (
    PackedRouterFc1SharedUpWeight,
    PackedRouterFc1Weight,
    ShardedMtpEhWeight,
    ml5_bf16_linear,
    ml5_topology_dense_shapes,
    pack_router_fc1_latent_weight,
    pack_router_fc1_shared_up_weight,
    run_packed_router_fc1_latent,
    run_packed_router_fc1_shared_up,
    shard_mtp_eh_proj_weight,
    sm103_highbw_bf16_v2_enabled,
    sm103_pack_bf16_projs_enabled,
    sm103_pack_router_fc1_enabled,
    sm103_shard_mtp_eh_enabled,
)
from .ops.ssm.gdp_prefill_chunk import MIN_CHUNK_PREFILL_TOKENS as _GDP_MIN_CHUNK_PREFILL_TOKENS
from .ops.ssm.gdp_prefill_chunk import _chunk_prefill_enabled as _gdp_chunk_prefill_enabled

# Default 528-B FP8 sparse-MQA constants (mirrors ops/attention/sparse_mqa_fp8.py without
# importing triton at module-import time on CPU-only environments).
_FP8_ROW_BYTES = 528
_DEFAULT_PREFILL_WORKSPACE_ROWS = 1 << 20
_DEFAULT_GATHER_QUERY_THRESHOLD = 256

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata


class BlockKind:
    """Folded Mistral 5 Flash block kinds."""

    GDP = "linear_attention"
    MLP = "mlp"
    ATTN_MOE = "shortcut_moe_attn"
    GDP_MOE = "shortcut_moe_gdp"


_CONNECTIONS: dict[str, tuple[str, ...]] = {
    BlockKind.GDP: ("res",),
    BlockKind.MLP: ("res",),
    BlockKind.ATTN_MOE: ("mix", "moe"),
    BlockKind.GDP_MOE: ("mix", "moe"),
}

_ATTENTION_CALL_CONSTANTS: dict[str, Any] = dict(
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    quant_mode=0,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
    attention_sinks=None,
)

#: SM103 Component 2 toggle: overlap pure-decode QKV projection + FP8 KV cache append on a
#: dedicated non-blocking side stream (``_qkv_side_stream``) concurrently with the FP8 DSA
#: indexer + decode top-k on ``main_stream`` (zero data dependency: QKV reads ``x_norm``,
#: indexer reads ``raw_hidden``). Default ON (``"1"``) strictly on low-batch non-ADP TP/TEP
#: decode (``1 <= M <= 8`` per live GB300 Run ``47d0a9db``: ``-113..-129 us`` on TP4 B1 while
#: gated OFF for ``M > 8`` and inside DEP SM103 where Run ``47d0a9db`` measured ``+23.4 us``).
#: Set ``"0"`` for instant rollback to strictly serial execution.
SM103_DECODE_QKV_IDX_OVERLAP_MAX_ROWS = 8


def sm103_decode_qkv_idx_overlap_enabled() -> bool:
    """Return True (low-M non-ADP decode QKV + indexer overlap is enabled on SM103)."""
    return True


def _record_stream_safe(tensor: torch.Tensor | None, stream: torch.cuda.Stream) -> None:
    """Call ``tensor.record_stream(stream)`` safely on CUDA tensors, ignoring non-caching allocs."""
    if tensor is None or not tensor.is_cuda:
        return
    try:
        tensor.record_stream(stream)
    except RuntimeError as exc:
        if "ptr not found in ptr_info" not in str(exc):
            raise


#: SM103 Fix 1A v2 toggle: pure-CPU TP host barrier placed RIGHT AFTER ``self.spec_worker(...)``
#: at the end of ``Sm103BaseForCausalLM.forward`` (solving ``cc3afbe4``'s root cause where the v1
#: barrier fired inside ``PrefillTarget.forward`` BEFORE ``target_logits + 3 eager MTP draft steps``
#: in ``self.spec_worker``, letting 4.1-4.7 ms cross-rank skew re-accumulate before ``d1``!).
#: Live GB300 Run ``61b6e98b`` proved ``-3.595 ms / -39.1%`` TP4 TTST p50 & ``-2.837 ms`` TTST p90
#: with zero TTFT tax. Default ON (``"1"``) strictly when ``is_eager_prefill and tp_size > 1 and
#: not capturing`` on non-ADP TP targets; set ``"0"`` for instant rollback.


def post_prefill_spec_barrier_enabled(*, default: bool = True) -> bool:
    """Return True (pure-CPU post-prefill TP barrier after spec_worker is enabled)."""
    return bool(default)


def _is_cuda_stream_capturing() -> bool:
    """Return True iff CUDA is available and the current stream is capturing a CUDA graph."""
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _is_eager_prefill_step(attn_metadata: Any) -> bool:
    """Return True iff ``attn_metadata`` describes a prefill/mixed step with context tokens."""
    if attn_metadata is None:
        return False
    num_ctx = getattr(attn_metadata, "num_contexts", None)
    if num_ctx is not None and int(num_ctx) > 0:
        return True
    num_ctx_tok = getattr(attn_metadata, "num_ctx_tokens", None)
    if num_ctx_tok is not None and int(num_ctx_tok) > 0:
        return True
    return False


def _extract_cpu_pg_barrier(pg: Any) -> Any:
    """Return a zero-GPU-sync pure-CPU host barrier callable for ``pg`` iff it has a Gloo/MPI CPU backend."""
    if pg is None:
        return None
    try:
        if int(pg.size()) <= 1:
            return None
    except Exception:
        return None
    get_backend = getattr(pg, "_get_backend", None)
    if callable(get_backend):
        try:
            cpu_backend = get_backend(torch.device("cpu"))
        except Exception:
            cpu_backend = None
        if cpu_backend is not None and callable(getattr(cpu_backend, "barrier", None)):
            be_name = ""
            for attr in ("name", "_get_backend_name"):
                fn = getattr(cpu_backend, attr, None)
                if callable(fn):
                    try:
                        be_name = str(fn()).lower()
                        break
                    except Exception:
                        pass
            if be_name in ("", "gloo", "mpi") or "gloo" in be_name or "mpi" in be_name:

                def _gloo_barrier(_be: Any = cpu_backend) -> None:
                    _be.barrier().wait()

                return _gloo_barrier
    try:
        pg_be = str(torch.distributed.get_backend(pg)).lower()
    except Exception:
        pg_be = ""
    if pg_be in ("gloo", "mpi"):

        def _dist_pg_barrier(_pg: Any = pg) -> None:
            torch.distributed.barrier(group=_pg)

        return _dist_pg_barrier
    return None


def _run_post_prefill_spec_tp_host_barrier(model_or_core: Any) -> bool:
    """Align all TP ranks' host threads via a pure CPU barrier RIGHT AFTER ``self.spec_worker``.

    Strictly zero GPU stream sync (never touches NCCL/CUDA barrier). Runs ONLY when:
      - ``tp_size > 1`` and NOT attention-DP (``enable_attention_dp=False``; ADP ranks can
        legitimately execute different step mixes across ranks and must NEVER barrier here),
      - ``post_prefill_spec_barrier_enabled()`` is True,
      - ``_is_eager_prefill_step(attn_metadata)`` is True, and
      - ``not _is_cuda_stream_capturing()``.

    Returns ``True`` iff an active multi-rank pure-CPU host barrier executed; returns ``False``
    safely without raising or deadlocking on single-rank / dummy unit-test harnesses.
    """
    core = getattr(model_or_core, "model", model_or_core)
    if bool(getattr(core, "attn_dp", False)):
        return False
    tp_size = int(getattr(core, "tp_size", 1))
    if tp_size <= 1:
        return False

    mapping = getattr(core, "mapping", None)
    if mapping is not None and bool(getattr(mapping, "enable_attention_dp", False)):
        return False

    # Optional direct hook on causal_lm or core for unit tests / custom shared-memory transport.
    for owner in (model_or_core, core):
        hook = getattr(owner, "_post_prefill_spec_barrier_fn", None)
        if callable(hook):
            hook()
            return True

    cached = getattr(core, "_post_prefill_spec_barrier_cached", None)
    if cached is not None:
        if cached is False:
            return False
        cached()
        return True

    barrier_fn: Any = None
    mpi_is_disabled = False
    try:
        from tensorrt_llm._utils import mpi_disabled

        mpi_is_disabled = bool(mpi_disabled())
    except Exception:
        mpi_is_disabled = False

    # Path 1: torch.distributed pure-CPU (Gloo) backend on the TP ProcessGroup (fast, zero GPU sync!).
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        tp_pg = None
        if mapping is not None:
            try:
                tp_pg = getattr(mapping, "tp_group_pg", None)
            except Exception:
                tp_pg = None
        barrier_fn = _extract_cpu_pg_barrier(tp_pg)

    # Path 2: torch.distributed WORLD pure-CPU (Gloo) backend when WORLD == tp_size (preferred
    # over MPI_Barrier when Gloo is available because Gloo TCP/loopback has lower CPU overhead).
    if (
        barrier_fn is None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        try:
            if int(torch.distributed.get_world_size()) == tp_size:
                barrier_fn = _extract_cpu_pg_barrier(torch.distributed.group.WORLD)
        except Exception:
            barrier_fn = None

    # Path 3: MPI TP communicator fallback when MPI is active and world >= tp_size > 1.
    if barrier_fn is None and not mpi_is_disabled:
        try:
            from tensorrt_llm._utils import mpi_comm

            world_comm = mpi_comm()
            if world_comm is not None and int(world_comm.Get_size()) >= tp_size > 1:
                tp_comm = None
                if mapping is not None and getattr(mapping, "tp_group", None):
                    tp_ranks = list(mapping.tp_group)
                    if len(tp_ranks) == tp_size:
                        if tp_ranks == list(range(int(world_comm.Get_size()))):
                            tp_comm = world_comm
                        else:
                            sub_grp = world_comm.group.Incl(tp_ranks)
                            tp_comm = world_comm.Create_group(sub_grp)
                elif int(world_comm.Get_size()) == tp_size:
                    tp_comm = world_comm
                if tp_comm is not None:

                    def _mpi_tp_barrier(_c: Any = tp_comm) -> None:
                        _c.Barrier()

                    barrier_fn = _mpi_tp_barrier
        except Exception:
            barrier_fn = None

    if barrier_fn is None:
        return False

    try:
        core._post_prefill_spec_barrier_cached = barrier_fn
    except Exception:
        pass
    barrier_fn()
    return True


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm in FP32 and cast back to the input dtype."""
    wide = x.float()
    normalized = wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def clamped_relu2(x: torch.Tensor, clamp_value: float = 16.0) -> torch.Tensor:
    """Compute clamped squared-ReLU matching Mistral 5 Flash BF16 rounding."""
    clamped = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    activated = F.relu(clamped)
    return activated * activated


def linear_bf16_or_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pdl: bool | None = None,
    max_m: int | None = None,
) -> torch.Tensor:
    """Run SM103 low-M CuTe-DSL BF16 GEMM / cuBLAS / ``F.linear``."""
    if x.shape[0] == 0:
        if out is not None:
            return out
        return x.new_empty((0, weight.shape[0]), dtype=x.dtype)
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        if sm103_low_m_bf16_gemm_enabled():
            return ml5_bf16_linear(x, weight, weight_t=weight_t, out=out, pdl=pdl, max_m=max_m)
        res = cublas_mm(x, weight.t() if weight_t is None else weight_t)
        if out is not None:
            out.copy_(res)
            return out
        return res
    res = F.linear(x, weight)
    if out is not None:
        out.copy_(res)
        return out
    return res


def precompute_wide_connection_factors(
    read_logit: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
) -> WideConnectionView:
    """Precompute FP32 wide-residual read/write/retention factors once at load time."""
    read_w = torch.sigmoid(read_logit.float()).view(1, -1, 1).contiguous()
    write_w = (2.0 * torch.sigmoid(write_logit.float())).view(1, -1, 1).contiguous()
    retain_w = (
        (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, -1, 1).contiguous()
    )
    return WideConnectionView(read_w=read_w, write_w=write_w, retain_w=retain_w)


def precompute_neg_exp_a_log(gdp_a_log: torch.Tensor) -> torch.Tensor:
    """Precompute ``-exp(A_log)`` in FP32 once at load time for GDP decay."""
    return (-gdp_a_log.float().exp()).contiguous()


def wide_residual_read_with_factors(
    streams: torch.Tensor,
    read_w: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Read a weighted stream combination of shape ``[T, H]`` using precomputed FP32 factors."""
    return (streams.float() * read_w).sum(dim=1).to(out_dtype)


def wide_residual_write_with_factors(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
) -> torch.Tensor:
    """Apply learned-retention wide-residual update in FP32 using precomputed factors."""
    return streams.float() * retain_w + update.float().unsqueeze(1) * write_w


def sigmoid_logit_bias_routing(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    *,
    bias_space: str = "logit",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k experts with logit-space bias and return normalized sigmoid weights."""
    logits_f = logits.float()
    probs = torch.sigmoid(logits_f)
    if bias_space == "logit":
        selection_keys = logits_f + bias.float()
    elif bias_space == "score":
        selection_keys = probs + bias.float()
    else:
        raise ValueError(f"Unsupported router bias_space={bias_space!r}.")
    _, indices = torch.topk(selection_keys, k=topk, dim=-1)
    selected_probs = probs.gather(dim=-1, index=indices)
    denom = selected_probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    weights = (selected_probs / denom) * float(routed_scale)
    return indices.to(torch.int32), weights.to(torch.float32)


@dataclass(frozen=True)
class WideConnectionView:
    """Load-time precomputed wide-residual connection factors shaped ``[1, S, 1]`` in FP32."""

    read_w: torch.Tensor
    write_w: torch.Tensor
    retain_w: torch.Tensor


@dataclass(frozen=True)
class GdpLayerView:
    """Pre-packed parameter views and load-time precomputed decay constants for one GDP layer."""

    gdp_in: torch.Tensor
    gdp_in_t: torch.Tensor
    gdp_conv: torch.Tensor
    neg_exp_a_log: torch.Tensor
    gdp_dt_bias: torch.Tensor
    gdp_norm: torch.Tensor
    gdp_out: torch.Tensor
    gdp_out_t: torch.Tensor


@dataclass(frozen=True)
class AttentionLayerView:
    """Pre-packed parameter views and optional indexer weights for one sparse MQA layer."""

    qkv: torch.Tensor
    qkv_t: torch.Tensor
    o: torch.Tensor
    o_t: torch.Tensor
    indexer_weights: M5IndexerWeights | None
    shares_previous_index: bool
    idx_wk_w: torch.Tensor | None = None
    idx_wk_w_t: torch.Tensor | None = None
    idx_wq_b_t: torch.Tensor | None = None


@dataclass(frozen=True)
class MoeLayerView:
    """Pre-packed parameter views and MXFP4 expert handle for one latent MoE sublayer."""

    prefix: str
    pre_moe_norm: torch.Tensor
    shortcut_read_w: torch.Tensor | None
    shortcut_norm: torch.Tensor | None
    router: torch.Tensor
    router_t: torch.Tensor
    router_bias: torch.Tensor
    fc1_latent: torch.Tensor
    fc1_latent_t: torch.Tensor
    fc2_norm: torch.Tensor
    fc2_latent: torch.Tensor
    fc2_latent_t: torch.Tensor
    shared_up: torch.Tensor
    shared_up_t: torch.Tensor
    shared_down: torch.Tensor
    shared_down_t: torch.Tensor
    router_fc1_packed: PackedRouterFc1Weight | None = None
    router_fc1_shared_up_packed: PackedRouterFc1SharedUpWeight | None = None


@dataclass(frozen=True)
class LayerView:
    """Flat, dictionary-free view of one folded Mistral 5 Flash decoder block."""

    index: int
    kind: str
    norm_in: torch.Tensor
    res_conn: WideConnectionView | None = None
    mix_conn: WideConnectionView | None = None
    moe_conn: WideConnectionView | None = None
    gdp: GdpLayerView | None = None
    attn: AttentionLayerView | None = None
    mlp_up: torch.Tensor | None = None
    mlp_up_t: torch.Tensor | None = None
    mlp_down: torch.Tensor | None = None
    mlp_down_t: torch.Tensor | None = None
    moe: MoeLayerView | None = None


@dataclass(frozen=True)
class MtpView:
    """Flat, dictionary-free view of the repeated SM103 MTP draft block."""

    layer_idx: int
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh: torch.Tensor
    eh_t: torch.Tensor
    norm_in: torch.Tensor
    final_norm: torch.Tensor
    attn: AttentionLayerView
    moe: MoeLayerView
    eh_sharded: ShardedMtpEhWeight | None = None


@dataclass(frozen=True)
class Sm103GdpStep:
    """Per-step host-side GDP batch geometry read once before block execution."""

    contexts: int
    ctx_tokens: int
    decodes: int
    width: int
    slots: torch.Tensor
    resumed: torch.Tensor | None
    bounds: torch.Tensor | None
    long_bounds: torch.Tensor | None
    intermediate_rows: torch.Tensor | None
    bounds_3x_i32: torch.Tensor | None = None
    max_ctx_seqlen_3x: int | None = None
    cu_seqlens_3x_cpu: tuple[int, ...] | None = None
    midchunk_plan: MidchunkSnapshotPlan | None = None
    cutedsl_chunk_plan: Any = None
    ctx_slots_i32: torch.Tensor | None = None
    ctx_resumed_i32: torch.Tensor | None = None
    conv_snap_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ctx_max_seq_len: int | None = None
    ctx_any_resumed: bool | None = None


def prepare_sm103_gdp_step(
    md: Any,
    n_rows: int,
    *,
    allow_midchunk_plan: bool = True,
) -> Sm103GdpStep:
    """Read host-side batch geometry once for SM103 GDP blocks (and build midchunk plan if active)."""
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[: md.seq_lens.shape[0]]
    decodes = slots.shape[0] - contexts
    width = generation_width(n_rows - ctx_tokens, decodes)
    bounds = meta.query_start_loc[: contexts + 1] if contexts else None
    long_bounds = meta.query_start_loc_long[: contexts + 1] if contexts else None
    bounds_3x_i32: torch.Tensor | None = None
    max_ctx_seqlen_3x: int | None = None
    cu_seqlens_3x_cpu: tuple[int, ...] | None = None
    midchunk_plan: MidchunkSnapshotPlan | None = None
    ctx_max_seq_len: int | None = None
    if contexts and bounds is not None:
        bounds_3x_i32 = (bounds * 3).to(torch.int32).contiguous()
        seq_host = getattr(md, "seq_lens", None)
        if seq_host is None:
            seq_host = getattr(md, "prompt_lens", None)
        ctx_lens_list: list[int] | None = None
        if (
            isinstance(seq_host, torch.Tensor)
            and seq_host.device.type == "cpu"
            and seq_host.numel() >= contexts
        ):
            ctx_lens_list = [int(v) for v in seq_host[:contexts].tolist()]
        elif (
            seq_host is not None
            and not isinstance(seq_host, torch.Tensor)
            and len(seq_host) >= contexts
        ):
            ctx_lens_list = [int(v) for v in seq_host[:contexts]]
        if ctx_lens_list is not None and sum(ctx_lens_list) == ctx_tokens:
            cu_list = [0]
            running = 0
            max_len = 0
            max_tok_len = 0
            for length in ctx_lens_list:
                step_len = length * 3
                running += step_len
                cu_list.append(running)
                if step_len > max_len:
                    max_len = step_len
                if length > max_tok_len:
                    max_tok_len = length
            cu_seqlens_3x_cpu = tuple(cu_list)
            max_ctx_seqlen_3x = max_len
            ctx_max_seq_len = max_tok_len

            # MID-M4: Build midchunk_plan once per context step ONLY when the multi-segment
            # chunked prefill path can execute (ctx_tokens > MIN_CHUNK_PREFILL_TOKENS,
            # CUDA state pool, and chunk prefill enabled). For T_ctx <= 4 (or CPU/non-chunk
            # fallback), do NOT call build_midchunk_snapshot_plan so rid is never marked in
            # _gdp_fetched when the non-midchunk recurrence fallback runs.
            if (
                allow_midchunk_plan
                and ctx_tokens > _GDP_MIN_CHUNK_PREFILL_TOKENS
                and _gdp_chunk_prefill_enabled()
                and sm103_midchunk_snapshots_enabled()
                and (slots.is_cuda if isinstance(slots, torch.Tensor) else True)
            ):
                kv_mgr = getattr(md, "kv_cache_manager", None)
                build_plan = (
                    getattr(kv_mgr, "build_midchunk_snapshot_plan", None)
                    if kv_mgr is not None
                    else None
                )
                req_ids = getattr(md, "request_ids", None)
                if (
                    callable(build_plan)
                    and getattr(kv_mgr, "midchunk_enabled", False)
                    and req_ids is not None
                    and len(req_ids) >= contexts
                ):
                    midchunk_plan = build_plan(req_ids[:contexts], ctx_lens_list)
    resumed_ctx = meta.has_initial_states[:contexts] if contexts else None
    cutedsl_chunk_plan: Any = None
    ctx_slots_i32: torch.Tensor | None = None
    ctx_resumed_i32: torch.Tensor | None = None
    conv_snap_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ctx_any_resumed: bool | None = None
    if contexts and resumed_ctx is not None:
        # Check CPU mirror first to guarantee ZERO GPU-CPU sync (.any().item() on CUDA is forbidden!).
        host_has_init = getattr(meta, "has_initial_states_cpu", None)
        if host_has_init is None:
            host_has_init = getattr(md, "host_has_initial_states", None)
        if (
            isinstance(host_has_init, torch.Tensor)
            and host_has_init.device.type == "cpu"
            and host_has_init.numel() >= contexts
        ):
            ctx_any_resumed = bool(host_has_init[:contexts].any().item())
        elif isinstance(resumed_ctx, torch.Tensor) and resumed_ctx.device.type == "cpu":
            ctx_any_resumed = bool(resumed_ctx.any().item())
        else:
            # Conservative True when only device tensor exists (avoids D2H sync).
            ctx_any_resumed = True
    if (
        contexts
        and ctx_tokens > _GDP_MIN_CHUNK_PREFILL_TOKENS
        and cu_seqlens_3x_cpu is not None
        and _gdp_chunk_prefill_enabled()
        and isinstance(slots, torch.Tensor)
        and slots.is_cuda
    ):
        from .ops.ssm.gdp_prefill_cutedsl_dv64 import (
            is_sm103_gdp_cutedsl_dv64_available,
            prepare_cutedsl_dv64_chunk_plan,
            sm103_gdp_cutedsl_dv64_enabled,
        )

        need_cutedsl = sm103_gdp_cutedsl_dv64_enabled() and is_sm103_gdp_cutedsl_dv64_available()
        if need_cutedsl:
            ctx_slots = slots[:contexts]
            ctx_slots_i32 = (
                ctx_slots
                if ctx_slots.dtype == torch.int32 and ctx_slots.is_contiguous()
                else ctx_slots.to(torch.int32).contiguous()
            )
            if resumed_ctx is not None:
                ctx_resumed_i32 = (
                    resumed_ctx
                    if resumed_ctx.dtype == torch.int32 and resumed_ctx.is_contiguous()
                    else resumed_ctx.to(torch.int32).contiguous()
                )
        if need_cutedsl:
            cu_tok = [x // 3 for x in cu_seqlens_3x_cpu]
            cutedsl_chunk_plan = prepare_cutedsl_dv64_chunk_plan(
                cu_tok, slots.device, midchunk_plan=midchunk_plan
            )
    return Sm103GdpStep(
        contexts=contexts,
        ctx_tokens=ctx_tokens,
        decodes=decodes,
        width=width,
        slots=slots,
        resumed=resumed_ctx,
        bounds=bounds,
        long_bounds=long_bounds,
        intermediate_rows=(
            md.kv_cache_manager.intermediate_state_indices[:decodes]
            if decodes and width > 1
            else None
        ),
        bounds_3x_i32=bounds_3x_i32,
        max_ctx_seqlen_3x=max_ctx_seqlen_3x,
        cu_seqlens_3x_cpu=cu_seqlens_3x_cpu,
        midchunk_plan=midchunk_plan,
        cutedsl_chunk_plan=cutedsl_chunk_plan,
        ctx_slots_i32=ctx_slots_i32,
        ctx_resumed_i32=ctx_resumed_i32,
        conv_snap_tensors=conv_snap_tensors,
        ctx_max_seq_len=ctx_max_seq_len,
        ctx_any_resumed=ctx_any_resumed,
    )


_DEFAULT_PREPARE_SM103_GDP_STEP = prepare_sm103_gdp_step


def _safe_t(tensor: torch.Tensor) -> torch.Tensor:
    """Transpose 2-D BF16 weight or return 1-D released placeholder unchanged."""
    return tensor.t() if tensor.ndim == 2 else tensor


def _build_gdp_view(
    w: nn.ParameterDict,
    prefix: str,
) -> GdpLayerView:
    gdp_in_key = f"{prefix}gdp_in"
    gdp_out_key = f"{prefix}gdp_out"
    gdp_in = w[gdp_in_key]
    gdp_out = w[gdp_out_key]
    return GdpLayerView(
        gdp_in=gdp_in,
        gdp_in_t=_safe_t(gdp_in),
        gdp_conv=w[f"{prefix}gdp_conv"],
        neg_exp_a_log=precompute_neg_exp_a_log(w[f"{prefix}gdp_a_log"]),
        gdp_dt_bias=w[f"{prefix}gdp_dt_bias"],
        gdp_norm=w[f"{prefix}gdp_norm"],
        gdp_out=gdp_out,
        gdp_out_t=_safe_t(gdp_out),
    )


def _build_attention_view(
    w: nn.ParameterDict,
    prefix: str,
    *,
    has_indexer: bool,
    shares_previous_index: bool,
) -> AttentionLayerView:
    qkv_key = f"{prefix}qkv"
    o_key = f"{prefix}o"
    qkv = w[qkv_key]
    o = w[o_key]
    indexer_weights = None
    idx_wk_w = None
    idx_wk_w_t = None
    idx_wq_b_t = None
    if has_indexer and f"{prefix}idx_wq_b" in w:
        wq_b = w[f"{prefix}idx_wq_b"]
        wk = w[f"{prefix}idx_wk"]
        weights_proj = w[f"{prefix}idx_weights_proj"]
        indexer_weights = M5IndexerWeights(
            q_input_norm_weight=w[f"{prefix}idx_q_norm_w"],
            q_input_norm_bias=w[f"{prefix}idx_q_norm_b"],
            wq_b=wq_b,
            wk=wk,
            k_norm_weight=w[f"{prefix}idx_k_norm_w"],
            k_norm_bias=w[f"{prefix}idx_k_norm_b"],
            weights_proj=weights_proj,
        )
        idx_wk_w, idx_wk_w_t = pack_indexer_wk_w(wk, weights_proj)
        idx_wq_b_t = wq_b.t()
    return AttentionLayerView(
        qkv=qkv,
        qkv_t=_safe_t(qkv),
        o=o,
        o_t=_safe_t(o),
        indexer_weights=indexer_weights,
        shares_previous_index=shares_previous_index,
        idx_wk_w=idx_wk_w,
        idx_wk_w_t=idx_wk_w_t,
        idx_wq_b_t=idx_wq_b_t,
    )


def _build_moe_view(
    w: nn.ParameterDict,
    prefix: str,
    *,
    include_shortcut: bool,
) -> MoeLayerView:
    shortcut_read_w = (
        torch.sigmoid(w[f"{prefix}shortcut_read"].float()).view(1, -1, 1).contiguous()
        if include_shortcut
        else None
    )
    shortcut_norm = w[f"{prefix}shortcut_norm"] if include_shortcut else None
    router = w[f"{prefix}router"]
    fc1_key = f"{prefix}fc1_latent"
    fc2_key = f"{prefix}fc2_latent"
    fc1_latent = w[fc1_key]
    fc2_latent = w[fc2_key]
    shared_up_key = f"{prefix}shared_up"
    shared_down_key = f"{prefix}shared_down"
    shared_up = w[shared_up_key]
    shared_down = w[shared_down_key]
    router_fc1_shared_up_packed: PackedRouterFc1SharedUpWeight | None = None
    if not include_shortcut and sm103_pack_bf16_projs_enabled() and not False and not False:
        router_fc1_shared_up_packed = pack_router_fc1_shared_up_weight(
            router, fc1_latent, shared_up
        )
        router_fc1_packed = router_fc1_shared_up_packed.router_fc1_view
    else:
        router_fc1_packed = None if False else pack_router_fc1_latent_weight(router, fc1_latent)
    return MoeLayerView(
        prefix=prefix,
        pre_moe_norm=w[f"{prefix}pre_moe_norm"],
        shortcut_read_w=shortcut_read_w,
        shortcut_norm=shortcut_norm,
        router=router,
        router_t=router.t(),
        router_bias=w[f"{prefix}router_bias"],
        fc1_latent=fc1_latent,
        fc1_latent_t=_safe_t(fc1_latent),
        fc2_norm=w[f"{prefix}fc2_norm"],
        fc2_latent=fc2_latent,
        fc2_latent_t=_safe_t(fc2_latent),
        shared_up=shared_up,
        shared_up_t=_safe_t(shared_up),
        shared_down=shared_down,
        shared_down_t=_safe_t(shared_down),
        router_fc1_packed=router_fc1_packed,
        router_fc1_shared_up_packed=router_fc1_shared_up_packed,
    )


def build_layer_views(decoder: Sm103BaseDecoder) -> tuple[LayerView, ...]:
    """Flatten ``decoder.w`` into immutable ``LayerView`` entries with precomputed factors."""
    w = decoder.w
    max_forget = decoder.max_forget
    views: list[LayerView] = []
    for i, kind in enumerate(decoder.kinds):
        prefix = f"l{i}_"
        norm_in = w[f"{prefix}norm_in"]
        if kind == BlockKind.GDP:
            views.append(
                LayerView(
                    index=i,
                    kind=kind,
                    norm_in=norm_in,
                    res_conn=precompute_wide_connection_factors(
                        w[f"{prefix}res_read"],
                        w[f"{prefix}res_write"],
                        w[f"{prefix}res_retain"],
                        max_forget=max_forget,
                    ),
                    gdp=_build_gdp_view(w, prefix),
                )
            )
        elif kind == BlockKind.MLP:
            up_key = f"{prefix}up"
            down_key = f"{prefix}down"
            up = w[up_key]
            down = w[down_key]
            views.append(
                LayerView(
                    index=i,
                    kind=kind,
                    norm_in=norm_in,
                    res_conn=precompute_wide_connection_factors(
                        w[f"{prefix}res_read"],
                        w[f"{prefix}res_write"],
                        w[f"{prefix}res_retain"],
                        max_forget=max_forget,
                    ),
                    mlp_up=up,
                    mlp_up_t=_safe_t(up),
                    mlp_down=down,
                    mlp_down_t=_safe_t(down),
                )
            )
        elif kind == BlockKind.GDP_MOE:
            views.append(
                LayerView(
                    index=i,
                    kind=kind,
                    norm_in=norm_in,
                    mix_conn=precompute_wide_connection_factors(
                        w[f"{prefix}mix_read"],
                        w[f"{prefix}mix_write"],
                        w[f"{prefix}mix_retain"],
                        max_forget=max_forget,
                    ),
                    moe_conn=precompute_wide_connection_factors(
                        w[f"{prefix}moe_read"],
                        w[f"{prefix}moe_write"],
                        w[f"{prefix}moe_retain"],
                        max_forget=max_forget,
                    ),
                    gdp=_build_gdp_view(w, prefix),
                    moe=_build_moe_view(w, prefix, include_shortcut=True),
                )
            )
        elif kind == BlockKind.ATTN_MOE:
            views.append(
                LayerView(
                    index=i,
                    kind=kind,
                    norm_in=norm_in,
                    mix_conn=precompute_wide_connection_factors(
                        w[f"{prefix}mix_read"],
                        w[f"{prefix}mix_write"],
                        w[f"{prefix}mix_retain"],
                        max_forget=max_forget,
                    ),
                    moe_conn=precompute_wide_connection_factors(
                        w[f"{prefix}moe_read"],
                        w[f"{prefix}moe_write"],
                        w[f"{prefix}moe_retain"],
                        max_forget=max_forget,
                    ),
                    attn=_build_attention_view(
                        w,
                        prefix,
                        has_indexer=(
                            decoder.index_topk is not None and decoder.index_sharing[i] == "full"
                        ),
                        shares_previous_index=(decoder.index_sharing[i] == "shared"),
                    ),
                    moe=_build_moe_view(w, prefix, include_shortcut=True),
                )
            )
        else:
            raise ValueError(f"Unsupported block kind {kind!r} at block {i}.")
    return tuple(views)


def build_mtp_view(decoder: Sm103BaseDecoder) -> MtpView | None:
    """Build the flat ``MtpView`` when repeated MTP drafting is enabled."""
    if not decoder.mtp_enabled:
        return None
    w = decoder.w
    eh = w["mtp_eh"]
    eh_tp_size = 1 if decoder.attn_dp else int(decoder.tp_size)
    eh_tp_rank = 0 if eh_tp_size == 1 else int(decoder.tp_rank)
    eh_sharded = shard_mtp_eh_proj_weight(
        eh,
        tp_rank=eh_tp_rank,
        tp_size=eh_tp_size,
        mode="k",
    )
    return MtpView(
        layer_idx=decoder.num_layers,
        enorm=w["mtp_enorm"],
        hnorm=w["mtp_hnorm"],
        eh=eh,
        eh_t=_safe_t(eh),
        norm_in=w["mtp_norm_in"],
        final_norm=w["mtp_final_norm"],
        attn=_build_attention_view(
            w,
            "mtp_",
            has_indexer=(decoder.index_topk is not None),
            shares_previous_index=False,
        ),
        moe=_build_moe_view(w, "mtp_", include_shortcut=False),
        eh_sharded=eh_sharded,
    )


class _TokenEmbeddings(nn.Module):
    """Expose the packed embedding table through standard ``nn.Module`` hooks."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> nn.Parameter:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.long(), self.weight)


def _resolve_step_lengths(
    attn_metadata: Any,
    num_seqs: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve per-request ``(seq_lens, kv_lens)`` ``int32`` tensors on ``device`` without host sync."""
    seq_dev = getattr(attn_metadata, "seq_lens_cuda", None)
    if not isinstance(seq_dev, torch.Tensor) or seq_dev.numel() < num_seqs:
        seq_raw = getattr(attn_metadata, "seq_lens", None)
        if seq_raw is None:
            seq_raw = getattr(attn_metadata, "prompt_lens", None)
        if seq_raw is None:
            raise ValueError("attn_metadata must provide seq_lens or seq_lens_cuda")
        seq_dev = torch.as_tensor(seq_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        seq_slice = seq_dev[:num_seqs]
        seq_dev = (
            seq_slice
            if (seq_slice.dtype == torch.int32 and seq_slice.device == device)
            else seq_slice.to(device=device, dtype=torch.int32)
        )

    kv_dev = getattr(attn_metadata, "kv_lens_cuda_runtime", None)
    if not isinstance(kv_dev, torch.Tensor) or kv_dev.numel() < num_seqs:
        kv_dev = getattr(attn_metadata, "kv_lens_cuda", None)
    if not isinstance(kv_dev, torch.Tensor) or kv_dev.numel() < num_seqs:
        kv_raw = getattr(attn_metadata, "kv_lens_runtime", None)
        if kv_raw is None:
            kv_raw = getattr(attn_metadata, "kv_lens", None)
        if kv_raw is None:
            kv_dev = seq_dev
        else:
            kv_dev = torch.as_tensor(kv_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        kv_slice = kv_dev[:num_seqs]
        kv_dev = (
            kv_slice
            if (kv_slice.dtype == torch.int32 and kv_slice.device == device)
            else kv_slice.to(device=device, dtype=torch.int32)
        )
    return seq_dev, kv_dev


def _resolve_host_lengths(
    attn_metadata: Any,
    num_seqs: int,
    seq_dev: torch.Tensor,
    kv_dev: torch.Tensor,
) -> tuple[list[int], list[int]]:
    """Read host-side per-request ``(seq_lens, kv_lens)`` for eager prefill/mixed steps."""
    seq_host = getattr(attn_metadata, "seq_lens", None)
    if seq_host is None:
        seq_host = getattr(attn_metadata, "prompt_lens", None)
    if (
        isinstance(seq_host, torch.Tensor)
        and seq_host.device.type == "cpu"
        and seq_host.numel() >= num_seqs
    ):
        seq_list = [int(v) for v in seq_host[:num_seqs].tolist()]
    elif (
        seq_host is not None
        and not isinstance(seq_host, torch.Tensor)
        and len(seq_host) >= num_seqs
    ):
        seq_list = [int(v) for v in seq_host[:num_seqs]]
    else:
        seq_list = [int(v) for v in seq_dev[:num_seqs].tolist()]

    kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
    if kv_host is None:
        kv_host = getattr(attn_metadata, "kv_lens", None)
    if (
        isinstance(kv_host, torch.Tensor)
        and kv_host.device.type == "cpu"
        and kv_host.numel() >= num_seqs
    ):
        kv_list = [int(v) for v in kv_host[:num_seqs].tolist()]
    elif kv_host is not None and not isinstance(kv_host, torch.Tensor) and len(kv_host) >= num_seqs:
        kv_list = [int(v) for v in kv_host[:num_seqs]]
    else:
        kv_list = [int(v) for v in kv_dev[:num_seqs].tolist()]
    return seq_list, kv_list


def _verify_conv(
    raw: torch.Tensor,
    weight: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    intermediate_rows: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Keep the committed conv window intact until the executor selects an accepted candidate."""
    from ..ops.ssm.causal_conv import causal_conv_update

    batch, channels = slots.numel(), raw.shape[-1]
    windows = cache.conv.index_select(0, slots.clamp_min(0).long())
    local = torch.arange(batch, device=slots.device, dtype=slots.dtype)
    local = torch.where(slots >= 0, local, -1)
    rows = intermediate_rows.long()
    candidates = raw.reshape(batch, width, channels)
    outputs = []
    for step in range(width):
        token = candidates[:, step].clone(memory_format=torch.contiguous_format)
        causal_conv_update(token.unsqueeze(-1), weight, windows, local)
        cache.intermediate_conv_window[:, step].index_copy_(0, rows, windows)
        outputs.append(token)
    return torch.stack(outputs, dim=1).flatten(0, 1)


def _gdp_prefill_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    from ..ops.ssm.gdp import gdp_recurrent

    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries = q.new_zeros(tokens, steps, heads, key_dim)
    queries[:, -1] = q
    gates = log_decay.new_zeros(tokens, steps, heads)
    gates[:, 0] = log_decay
    initial = torch.where(resumed[:, None, None, None].bool(), pool[slots], 0.0)
    local_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
    output = gdp_recurrent(
        q=queries.flatten(0, 1).unsqueeze(0),
        k=k.flatten(0, 1).unsqueeze(0),
        v=v.flatten(0, 1).unsqueeze(0),
        g=gates.flatten(0, 1).unsqueeze(0),
        beta=beta.flatten(0, 1).float().unsqueeze(0),
        scale=key_dim**-0.5,
        state=initial,
        slots=local_slots,
        cu_seqlens=bounds * steps,
    )
    pool[slots] = initial
    return output.squeeze(0).unflatten(0, (tokens, steps))[:, -1]


class Sm103BaseDecoder(DecoderModel):
    """Shared SM103 decoder base with flat ``LayerView``s and real step-target dispatch.

    Subclasses (``mxfp4__sm_103__tep`` and ``mxfp4__sm_103__dep``) supply their own
    collective paths (``_reduce_mixer``, ``_reduce_shared``, ``_run_moe_routed``) and
    step target classes (``prefill_target_cls``, ``decode_target_cls``).
    """

    supports_prefill_cuda_graph = False
    prefill_target_cls: type[Any]
    decode_target_cls: type[Any]

    def __init__(self, model_config: Any, *, expected_attn_dp: bool) -> None:
        super().__init__(model_config)
        cfg: Mistral5FlashConfig = model_config.pretrained_config
        self.config = cfg
        self.model_config = model_config
        mapping = model_config.mapping
        self.mapping = mapping

        self.attn_dp = bool(mapping.enable_attention_dp)
        if self.attn_dp != expected_attn_dp:
            raise ValueError(
                f"{type(self).__name__} requires enable_attention_dp={expected_attn_dp}; "
                f"got {self.attn_dp}."
            )
        self.world_size = int(mapping.world_size)
        self.rank = int(mapping.rank)
        self.tp_size = 1 if self.attn_dp else int(mapping.tp_size)
        self.tp_rank = 0 if self.attn_dp else int(mapping.tp_rank)
        self.dp_size = int(mapping.tp_size) if self.attn_dp else 1
        self.dp_rank = int(mapping.tp_rank) if self.attn_dp else 0
        self.moe_ep_size = int(mapping.moe_ep_size)
        self.moe_ep_rank = int(mapping.moe_ep_rank)
        self.moe_tp_size = int(mapping.moe_tp_size)
        self.moe_tp_rank = int(mapping.moe_tp_rank)

        self.hidden = cfg.hidden_size
        self.vocab_size = cfg.vocab_size
        self.eps = cfg.rms_norm_eps
        self.activation_clamp_value = cfg.activation_clamp_value
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.streams = cfg.wide_residual_num_streams
        self.max_forget = cfg.wide_residual_retention_max_forget

        # Attention and FP8 DSA indexer dimensions
        self.heads_q = cfg.num_attention_heads // self.tp_size
        self.heads_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.index_topk = cfg.index_topk
        self.index_n_heads = cfg.index_n_heads
        self.index_head_dim = cfg.index_head_dim
        self.indexer_norm_eps = cfg.indexer_norm_eps
        self.index_sharing = list(cfg.index_sharing)

        # GDP dimensions
        self.m = cfg.gdp_num_householder
        self.gdp_heads = cfg.gdp_num_heads // self.tp_size
        self.gdp_groups = cfg.gdp_num_groups // self.tp_size
        self.gdp_dv = cfg.gdp_head_dim
        self.gdp_dk = cfg.gdp_key_head_dim
        self.gdp_eps = cfg.gdp_norm_eps
        self.gdp_g_clamp_value = cfg.gdp_g_clamp_value
        self.gdp_kernel = cfg.gdp_conv_kernel
        self.gdp_v = self.gdp_heads * self.gdp_dv
        self.gdp_k = self.gdp_groups * self.gdp_dk
        self.gdp_conv_sections = [w // self.tp_size for w in cfg.gdp_conv_section_widths]
        self.gdp_conv = sum(self.gdp_conv_sections)
        self.gdp_proj = self.gdp_v + self.gdp_conv + (self.m + 1) * self.gdp_heads

        # Dense MLP and latent shortcut MoE dimensions
        self.inter = cfg.intermediate_size // self.tp_size
        self.shared_inter = cfg.moe_shared_expert_intermediate_size // self.tp_size
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.router_bias_space = cfg.moe_router_bias_space
        self.latent = cfg.moe_latent_size
        self.expert_inter = cfg.moe_intermediate_size // self.moe_tp_size
        self.local_experts = self.num_experts // self.moe_ep_size
        self.mtp_enabled = bool(
            model_config.spec_config is not None and cfg.mtp_num_hidden_layers > 0
        )
        spec_cfg = getattr(model_config, "spec_config", None)
        self.mtp_depth = (
            int(getattr(spec_cfg, "num_nextn_predict_layers", 0) or 0) if self.mtp_enabled else 0
        )
        # Challenger [M1]: capture config-level max decode rows (floor 640 covers B=160 MTP-3
        # [B11 c=160 / 6P2D c=320] = 100 MiB aux, decoupled from 512 MiB 1M logits cap!).
        cfg_max_bs = int(getattr(model_config, "max_batch_size", 0) or 0)
        self._config_max_decode_rows: int = max(640, cfg_max_bs * (self.mtp_depth + 1))

        self._indexer_decode_workspace = DecodeLogitsWorkspace()
        self._sparse_mqa_decode_workspace = Sm103SparseMqaWorkspace()
        self._mtp_index_share = None
        self._indexer_warmed_key: tuple[int, int, int, tuple[int, ...]] | None = None
        self._indexer_warmed_max_rows: int = 0
        self._indexer_warmed_max_seq_len: int = 0
        self._indexer_warmed_aux_rows: int = 0
        self._lowm_bf16_warmed_key: tuple[int, int, bool, bool, bool, bool, bool, bool] | None = (
            None
        )
        self._tep_gdp_v2_warmed: bool = False
        self._post_prefill_spec_barrier_cached: Any = None
        self._fp8_prefill_bf16_ws: torch.Tensor | None = None
        self._fp8_prefill_short_bf16_ws: torch.Tensor | None = None
        self._fp8_prefill_ws_max_rows: int = _DEFAULT_PREFILL_WORKSPACE_ROWS
        self._validate_step_contract: bool = step_contract_enabled()

        self.packed_experts: dict[str, Any] = {}
        self.mtp: dict[str, Any] = {}

        dt = model_config.torch_dtype or torch.bfloat16
        f32 = torch.float32
        h_dim = self.hidden

        def _param(*shape: int, dtype: torch.dtype = dt) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        w = nn.ParameterDict()
        for i, kind in enumerate(self.kinds):
            for conn in _CONNECTIONS[kind]:
                w[f"l{i}_{conn}_read"] = _param(self.streams, dtype=f32)
                w[f"l{i}_{conn}_write"] = _param(self.streams, dtype=f32)
                w[f"l{i}_{conn}_retain"] = _param(self.streams, dtype=f32)
            w[f"l{i}_norm_in"] = _param(h_dim)
            if kind in (BlockKind.GDP, BlockKind.GDP_MOE):
                w[f"l{i}_gdp_in"] = _param(self.gdp_proj, h_dim)
                w[f"l{i}_gdp_conv"] = _param(self.gdp_conv, self.gdp_kernel)
                w[f"l{i}_gdp_a_log"] = _param(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_dt_bias"] = _param(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_norm"] = _param(self.gdp_v)
                w[f"l{i}_gdp_out"] = _param(h_dim, self.gdp_v)
            if kind == BlockKind.ATTN_MOE:
                self._declare_attention(
                    w, f"l{i}_", _param, has_indexer=(self.index_sharing[i] == "full")
                )
            if kind == BlockKind.MLP:
                w[f"l{i}_up"] = _param(self.inter, h_dim)
                w[f"l{i}_down"] = _param(h_dim, self.inter)
            if kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE):
                w[f"l{i}_shortcut_read"] = _param(self.streams, dtype=f32)
                w[f"l{i}_shortcut_norm"] = _param(h_dim)
                self._declare_moe(w, f"l{i}_", _param)

        if self.mtp_enabled:
            for name in ("enorm", "hnorm", "norm_in", "final_norm"):
                w[f"mtp_{name}"] = _param(h_dim)
            w["mtp_eh"] = _param(h_dim, 2 * h_dim)
            self._declare_attention(w, "mtp_", _param, has_indexer=(self.index_topk is not None))
            self._declare_moe(w, "mtp_", _param)

        w["readout"] = _param(self.streams, dtype=f32)
        w["final_norm"] = _param(h_dim)
        w["embed"] = _param(cfg.vocab_size, h_dim)

        self.w = w
        self.embed_tokens = _TokenEmbeddings(self.w)
        self._tp_group = list(mapping.tp_group)

        # Populated idempotently in post_load_weights() (or lazily on first forward).
        self.layer_views: tuple[LayerView, ...] = ()
        self.mtp_view: MtpView | None = None
        self.readout_w: torch.Tensor | None = None
        self._prefill: Any = None
        self._decode: Any = None
        self._derived_device: torch.device | None = None
        self._derived_ready: bool = False
        self._side_stream: torch.cuda.Stream | None = None
        self._shortcut_ready_ev: torch.cuda.Event | None = None
        self._shortcut_done_ev: torch.cuda.Event | None = None
        # Dedicated SM103 non-blocking side stream & events for pure-decode QKV + FP8 KV append
        # overlap with FP8 DSA indexer + top-k (strictly separate from ``_side_stream`` so DEP
        # SM103 push-A2A and TEP shortcut-MoE overlap never collide with QKV/KV append!).
        self._qkv_side_stream: torch.cuda.Stream | None = None
        self._qkv_ready_ev: torch.cuda.Event | None = None
        self._qkv_done_ev: torch.cuda.Event | None = None

    def _declare_attention(
        self,
        w: nn.ParameterDict,
        prefix: str,
        param_fn: Any,
        *,
        has_indexer: bool,
    ) -> None:
        qkv_rows = (self.heads_q + 2 * self.heads_kv) * self.head_dim
        w[f"{prefix}qkv"] = param_fn(qkv_rows, self.hidden)
        w[f"{prefix}o"] = param_fn(self.hidden, self.heads_q * self.head_dim)
        if has_indexer and self.index_topk is not None:
            w[f"{prefix}idx_q_norm_w"] = param_fn(self.hidden)
            w[f"{prefix}idx_q_norm_b"] = param_fn(self.hidden)
            w[f"{prefix}idx_wq_b"] = param_fn(self.index_n_heads * self.index_head_dim, self.hidden)
            w[f"{prefix}idx_wk"] = param_fn(self.index_head_dim, self.hidden)
            w[f"{prefix}idx_k_norm_w"] = param_fn(self.index_head_dim)
            w[f"{prefix}idx_k_norm_b"] = param_fn(self.index_head_dim)
            w[f"{prefix}idx_weights_proj"] = param_fn(self.index_n_heads, self.hidden)

    def _declare_moe(self, w: nn.ParameterDict, prefix: str, param_fn: Any) -> None:
        h_dim = self.hidden
        w[f"{prefix}pre_moe_norm"] = param_fn(h_dim)
        w[f"{prefix}router"] = param_fn(self.num_experts, h_dim)
        w[f"{prefix}router_bias"] = param_fn(self.num_experts, dtype=torch.float32)
        w[f"{prefix}fc1_latent"] = param_fn(self.latent, h_dim)
        w[f"{prefix}fc2_norm"] = param_fn(self.latent)
        w[f"{prefix}fc2_latent"] = param_fn(h_dim, self.latent)
        w[f"{prefix}shared_up"] = param_fn(self.shared_inter, h_dim)
        w[f"{prefix}shared_down"] = param_fn(h_dim, self.shared_inter)

    def invalidate_derived_views(self) -> None:
        """Mark derived views stale and drop cached LayerView/MtpView refs (Challenger M2)."""
        self._derived_ready = False
        self._lowm_bf16_warmed_key = None
        self._tep_gdp_v2_warmed = False
        self.layer_views = ()
        self.mtp_view = None
        self.readout_w = None

    def _warmup_low_m_bf16_gemms(self, device: torch.device) -> int:
        """Pre-compile SM103 low-M BF16 GEMM tactics strictly outside CUDA-graph capture."""
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
            or not sm103_low_m_bf16_gemm_enabled()
            or not is_sm103_low_m_bf16_gemm_available(device)
        ):
            return 0
        attn_tp = 1 if self.attn_dp else int(self.tp_size)
        if attn_tp not in (1, 2, 4, 8) or int(self.hidden) != 5632:
            return 0
        dev_id = torch.cuda.current_device() if device.index is None else int(device.index)
        pack_rf = sm103_pack_router_fc1_enabled()
        pack_projs = sm103_pack_bf16_projs_enabled()
        shard_eh = attn_tp > 1 and sm103_shard_mtp_eh_enabled()
        ext_on = sm103_low_m_bf16_extended_enabled()
        prune_on = sm103_low_m_bf16_cublas_prune_enabled()
        v2_on = sm103_highbw_bf16_v2_enabled()
        key = (dev_id, attn_tp, pack_rf, pack_projs, shard_eh, ext_on, prune_on, v2_on)
        if self._lowm_bf16_warmed_key == key:
            return 0
        shapes = ml5_topology_dense_shapes(
            attn_tp=attn_tp,
            include_packed_router_fc1=pack_rf,
            include_packed_bf16_projs=pack_projs,
            include_sharded_mtp_eh=shard_eh,
            include_tep_down_concat=(attn_tp > 1),
            include_transposed=ext_on,
        )
        warmed = warmup_ml5_low_m_bf16_tactics(
            shapes,
            device=device,
            include_transposed=ext_on,
        )
        self._lowm_bf16_warmed_key = key
        return warmed

    def post_load_weights(self) -> None:
        """Idempotently precompute wide-residual/GDP constants, flat LayerViews, and targets."""
        dev = self.w["embed"].device
        if self._derived_ready and self._derived_device == dev:
            return
        self.layer_views = build_layer_views(self)
        self.mtp_view = build_mtp_view(self)
        self.readout_w = torch.sigmoid(self.w["readout"].float()).view(1, -1, 1).contiguous()
        if dev.type == "cuda" and torch.cuda.is_available():
            if self._side_stream is None or self._side_stream.device != dev:
                dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                try:
                    self._side_stream = private_stream(dev_idx, "ml5_shortcut_moe")
                except Exception:
                    self._side_stream = torch.cuda.Stream(device=dev)
                self._shortcut_ready_ev = torch.cuda.Event()
                self._shortcut_done_ev = torch.cuda.Event()
            if self._qkv_side_stream is None or self._qkv_side_stream.device != dev:
                dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                try:
                    self._qkv_side_stream = private_stream(dev_idx, "ml5_decode_qkv_append")
                except Exception:
                    self._qkv_side_stream = torch.cuda.Stream(device=dev)
                self._qkv_ready_ev = torch.cuda.Event()
                self._qkv_done_ev = torch.cuda.Event()
            if (
                not torch.cuda.is_current_stream_capturing()
                and (sm103_ctx_wideres_v2_enabled() or sm103_dep_wideres_decode_v2_enabled())
                and int(self.hidden) % 256 == 0
            ):
                warmup_sm103_wideres_v2(dev, hidden=int(self.hidden))
            if self.index_topk is not None and not torch.cuda.is_current_stream_capturing():
                # Reserve top-k aux and sparse MQA workspaces before memory_profiling and
                # cuda_graph_capture even under skip_capture_warmup=True.
                plw_rows = max(640, int(getattr(self, "_config_max_decode_rows", 640) or 640))
                ensure_sm103_topk_aux_capacity(
                    self._indexer_decode_workspace,
                    max_rows=plw_rows,
                    topk=int(self.index_topk),
                    device=dev,
                )
                if int(self.index_topk) == 2048:
                    from .kernels.attention import (
                        ensure_sm103_zeroskip_decode_topk_workspace,
                        is_sm103_zeroskip_decode_topk_enabled,
                        warmup_sm103_zeroskip_decode_topk,
                    )

                    if is_sm103_zeroskip_decode_topk_enabled():
                        ensure_sm103_zeroskip_decode_topk_workspace(
                            self._indexer_decode_workspace,
                            device=dev,
                            capturing=False,
                        )
                        warmup_sm103_zeroskip_decode_topk(
                            dev,
                            workspace=self._indexer_decode_workspace,
                        )
                if is_sm103_b4_sparse_mqa_decode_enabled():
                    self._sparse_mqa_decode_workspace.ensure_capacity(
                        plw_rows,
                        int(self.heads_q),
                        device=dev,
                        capturing=False,
                    )
                    try:
                        from .kernels.attention import (
                            is_sm103_sparse_mqa_persistent_v3_enabled,
                            warmup_sm103_sparse_mqa_v3,
                        )

                        if is_sm103_sparse_mqa_persistent_v3_enabled():
                            warmup_sm103_sparse_mqa_v3(
                                dev,
                                num_heads=int(self.heads_q),
                                page_size=64,
                            )
                    except Exception:
                        pass
                if is_sm103_indexer_8h_enabled():
                    decode_targets = (1, self.mtp_depth + 1) if self.mtp_depth > 0 else (1,)
                    warmup_decode_mqa_heads(
                        dev,
                        next_n_values=decode_targets,
                        head_dim=int(self.index_head_dim),
                        n_heads=int(self.index_n_heads),
                    )
                if (
                    int(self.heads_q) == 32
                    and int(self.head_dim) == 256
                    and sm103_ctx_smqa_prefill_v3_enabled()
                ):
                    try:
                        warmup_sm103_ctx_smqa_prefill_v3(dev)
                    except Exception:
                        pass
            self._warmup_low_m_bf16_gemms(dev)
            if (
                not torch.cuda.is_current_stream_capturing()
                and int(self.gdp_dk) in (64, 128)
                and int(self.gdp_dv) == 64
            ):
                if int(self.gdp_dk) == 128:
                    from .kernels.ssm.gdp_decode_dep_v4_vsplit import (
                        dep_gdp_decode_v4_enabled,
                        warmup_sm103_dep_gdp_decode_v4,
                    )
                    from .kernels.ssm.gdp_decode_fused import gdp_compact_verify_enabled

                    gdp_widths = (1, int(self.mtp_depth) + 1) if int(self.mtp_depth) > 0 else (1,)
                    gdp_widths = tuple(sorted({w for w in gdp_widths if w in (1, 2, 3, 4)}))
                    if dep_gdp_decode_v4_enabled():
                        warmup_sm103_dep_gdp_decode_v4(
                            heads=int(self.gdp_heads),
                            widths=gdp_widths,
                            state_dtypes=(torch.float32,),
                            out_mxfp8_modes=(False,),
                            compact_verify=gdp_compact_verify_enabled(),
                        )
                    # SM103 Non-Cluster Single-CTA TEP GDP Decode v3: pre-compile verify (W>1)
                    # TVM-FFI variants & reserve ~200 KiB L2 workspace outside CUDA-graph capture!
                    from .kernels.ssm.gdp_decode_tep_v2 import (
                        sm103_tep_gdp_v2_enabled,
                        warmup_sm103_tep_gdp_v2,
                    )

                    if sm103_tep_gdp_v2_enabled() and int(self.mtp_depth) > 0:
                        tep_widths = tuple(
                            sorted({w for w in (int(self.mtp_depth) + 1,) if w in (2, 3, 4)})
                        )
                        if tep_widths:
                            warmup_sm103_tep_gdp_v2(
                                heads=int(self.gdp_heads),
                                widths=tep_widths,
                                v_tiles=(4, 8),
                                state_dtypes=(torch.float32,),
                                compact_verify=gdp_compact_verify_enabled(),
                                device=dev,
                            )
                            self._tep_gdp_v2_warmed = True
                from .kernels.ssm.gdp_promote_v3_tma import (
                    dep_gdp_promote_v3_enabled,
                    warmup_sm103_gdp_promote_v3_tma,
                )

                if dep_gdp_promote_v3_enabled():
                    warmup_sm103_gdp_promote_v3_tma(
                        dev,
                        dks=(int(self.gdp_dk),),
                        has_dummy_modes=(False, True),
                        idx_i64_modes=(False,),
                    )
        else:
            self._side_stream = None
            self._shortcut_ready_ev = None
            self._shortcut_done_ev = None
            self._qkv_side_stream = None
            self._qkv_ready_ev = None
            self._qkv_done_ev = None
        self._prefill = self.prefill_target_cls(self)
        self._decode = self.decode_target_cls(self)
        self._derived_device = dev
        self._derived_ready = True

    def ensure_derived_views(self) -> None:
        """Lazy post-load fallback for unit tests that call ``forward`` directly."""
        dev = self.w["embed"].device
        if not self._derived_ready or self._derived_device != dev:
            self.post_load_weights()

    def _select_target(self, attn_metadata: Any) -> Any:
        """Dispatch pure-decode steps to ``DecodeTarget`` and context/mixed steps to ``PrefillTarget``."""
        self.ensure_derived_views()
        if int(getattr(attn_metadata, "num_contexts", 0)) == 0:
            return self._decode
        return self._prefill

    def _reduce_mixer(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _reduce_shared(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _run_moe_routed(
        self,
        moe: MoeLayerView,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int] | None, local_rows: int) -> list[int]:
        tp_group_size = len(self._tp_group)
        tp_rank = int(self.mapping.tp_rank)
        if all_rank_num_tokens is not None:
            sizes = [int(n) for n in all_rank_num_tokens]
            if len(sizes) != tp_group_size or sizes[tp_rank] != local_rows:
                raise ValueError(
                    f"rank {tp_rank} holds {local_rows} rows; all_rank_num_tokens says {sizes} "
                    f"for tp_group size {tp_group_size}"
                )
            return sizes
        sizes = [0] * tp_group_size
        sizes[tp_rank] = local_rows
        return sizes

    @staticmethod
    def _prepare_attention_requests(
        attn_metadata: Any,
        rows: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        """Compute per-token request IDs and maximum KV length once per step."""
        num_seqs = int(attn_metadata.num_seqs)
        kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
        max_kv_len = (
            fast_max_kv_len_host(kv_host, num_seqs, rows)
            if sm103_dep_fast_step_prep_enabled()
            else (
                int(kv_host[:num_seqs].max().item())
                if kv_host is not None and num_seqs > 0
                else rows
            )
        )
        seq_cuda = getattr(attn_metadata, "seq_lens_cuda", None)
        if isinstance(seq_cuda, torch.Tensor) and seq_cuda.numel() >= num_seqs:
            active_seq = seq_cuda[:num_seqs]
            requests = torch.repeat_interleave(
                torch.arange(num_seqs, dtype=torch.int32, device=active_seq.device),
                active_seq,
                output_size=rows,
            )
        else:
            requests = torch.zeros(rows, dtype=torch.int32, device=device)
        return requests, max_kv_len

    def warmup_indexer(
        self,
        device: torch.device | int,
        *,
        max_seq_len: int | None = None,
        max_rows: int | None = None,
        aux_max_rows: int | None = None,
        next_n_values: Sequence[int] | None = None,
        tokens_per_block: int = 64,
    ) -> dict[str, list[int]]:
        """Pre-warm CuTe-DSL radix decode top-k, 8h MQA head probe cache, and shared workspace."""
        if self.index_topk is None:
            return {"radix": [], "split_radix": []}
        dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        targets = {1}
        if self.mtp_depth > 0:
            targets.add(self.mtp_depth + 1)
        if next_n_values is not None:
            targets.update(int(n) for n in next_n_values if int(n) >= 1)
        sorted_targets = sorted(targets)
        warmed = warmup_radix_topk_decode(
            dev,
            max_seq_len=max_seq_len,
            next_n_values=sorted_targets,
            mtp_depth=self.mtp_depth,
        )
        capturing = (
            dev.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if is_sm103_indexer_8h_enabled() and not capturing:
            warmup_decode_mqa_heads(
                dev,
                next_n_values=sorted_targets,
                tokens_per_block=int(tokens_per_block),
                head_dim=int(self.index_head_dim),
                n_heads=int(self.index_n_heads),
            )
        if (
            max_seq_len is not None
            and max_seq_len > 0
            and max_rows is not None
            and max_rows > 0
            and not capturing
        ):
            self._indexer_decode_workspace.ensure_capacity(
                int(max_rows),
                int(max_seq_len),
                device=dev,
                topk=int(self.index_topk),
            )
        if not capturing:
            cfg_rows = int(getattr(self, "_config_max_decode_rows", 640) or 640)
            eff_aux_rows = max(
                640,
                cfg_rows,
                int(max_rows) if (max_rows is not None and max_rows > 0) else 0,
                int(aux_max_rows) if (aux_max_rows is not None and aux_max_rows > 0) else 0,
            )
            # Size _sparse_mqa_decode_workspace with eff_aux_rows (never shrunk
            # by the 128-row 1M logits cap) so bs > 32 capture never throws under skip_capture_warmup.
            if is_sm103_b4_sparse_mqa_decode_enabled():
                self._sparse_mqa_decode_workspace.ensure_capacity(
                    eff_aux_rows,
                    int(self.heads_q),
                    device=dev,
                    capturing=False,
                )
            if is_sm103_b4_topk_enabled():
                # Challenger [M2]: pass use_pdl=_use_split_radix_pdl(dev) so warmup and runtime
                # cache keys always match even when TRTLLM_ENABLE_PDL=0!
                warmup_sm103_b4_topk(
                    dev,
                    next_n_values=sorted_targets,
                    use_pdl=_use_split_radix_pdl(dev),
                    workspace=self._indexer_decode_workspace,
                    max_rows=eff_aux_rows,
                )
            else:
                # Challenger advisory W1 + GB300 validation P0 fix: when sm103_layer_views
                # (rollback), always pre-size aux for at least eff_aux_rows (>=640) * 10 parts
                # ahead of capture regardless of small initial warmup max_rows!
                self._indexer_decode_workspace.get_aux(
                    eff_aux_rows, 10, int(self.index_topk), device=dev
                )
            if is_sm103_indexer_8h_cutedsl_enabled():
                warmup_sm103_indexer_8h_prefill_cutedsl(dev)
        return warmed

    def _derive_first_step(self, attn_metadata: Any, device: torch.device) -> None:
        """Warm radix top-k, low-M BF16 GEMMs, and shared decode workspace on first eager CUDA step.

        Grows workspace ``max_rows`` and ``max_seq_len`` monotonically across eager warmup calls so a
        tiny initial warmup batch (e.g. ``num_seqs=1`` or ``max_seq_len=0``) never latches a
        undersized workspace ahead of CUDA-graph capture.
        """
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        self._warmup_low_m_bf16_gemms(device)
        # SM103 Non-Cluster Single-CTA TEP GDP Decode v3: ensure verify (W>1) TVM-FFI kernels &
        # workspace are warmed on first eager CUDA step as well (idempotent via compile cache).
        if (
            self.gdp_dk == 128
            and self.gdp_dv == 64
            and self.m == 3
            and self.gdp_kernel == 4
            and int(self.mtp_depth) > 0
            and not getattr(self, "_tep_gdp_v2_warmed", False)
        ):
            try:
                from .kernels.ssm.gdp_decode_fused import gdp_compact_verify_enabled
                from .kernels.ssm.gdp_decode_tep_v2 import (
                    sm103_tep_gdp_v2_enabled,
                    warmup_sm103_tep_gdp_v2,
                )

                if sm103_tep_gdp_v2_enabled():
                    tep_w = tuple(sorted({w for w in (int(self.mtp_depth) + 1,) if w in (2, 3, 4)}))
                    if tep_w:
                        warmup_sm103_tep_gdp_v2(
                            heads=int(self.gdp_heads),
                            widths=tep_w,
                            v_tiles=(4, 8),
                            state_dtypes=(torch.float32,),
                            compact_verify=gdp_compact_verify_enabled(),
                            device=device,
                        )
            except (ImportError, RuntimeError):
                pass
            self._tep_gdp_v2_warmed = True
        if self.index_topk is None:
            return

        raw_seq_len = int(getattr(attn_metadata, "max_seq_len", 0) or 0)
        targets = (1, self.mtp_depth + 1) if self.mtp_depth > 0 else (1,)
        device_id = torch.cuda.current_device() if device.index is None else int(device.index)
        max_num_reqs = max(
            int(getattr(attn_metadata, "max_num_requests", 0) or 0),
            int(getattr(attn_metadata, "num_seqs", 0) or 0),
            1,
        )
        requested_rows = max(1, max_num_reqs * max(targets))
        eff_seq_len = max(self._indexer_warmed_max_seq_len, raw_seq_len)
        if eff_seq_len > 0:
            aligned_cols = align_decode_context_len(eff_seq_len)
            max_reserve_bytes = 512 << 20
            row_bytes = aligned_cols * 4
            capped_rows = max(1, max_reserve_bytes // max(1, row_bytes))
            required_rows = min(requested_rows, capped_rows)
        else:
            required_rows = requested_rows
        eff_max_rows = max(self._indexer_warmed_max_rows, required_rows)
        # Decouple aux + sparse MQA scratch sizing from the 512 MiB logits `capped_rows` limit so
        # aux & sparse MQA ALWAYS cover max(640, config_max_rows, requested_rows) even at 1M ctx!
        prev_aux_rows = int(getattr(self, "_indexer_warmed_aux_rows", 0))
        cfg_rows = int(getattr(self, "_config_max_decode_rows", 640) or 640)
        eff_aux_rows = max(prev_aux_rows, 640, cfg_rows, requested_rows, eff_max_rows)

        key = (device_id, eff_seq_len, eff_max_rows, targets)
        if self._indexer_warmed_key == key and prev_aux_rows >= eff_aux_rows:
            return

        kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
        tokens_per_block = int(getattr(kv_mgr, "tokens_per_block", 64) or 64)
        try:
            self.warmup_indexer(
                device,
                max_seq_len=eff_seq_len if eff_seq_len > 0 else None,
                max_rows=eff_max_rows,
                aux_max_rows=eff_aux_rows,
                next_n_values=targets,
                tokens_per_block=tokens_per_block,
            )
        except TypeError:
            # Backwards-compat for unit tests monkeypatching warmup_indexer without aux_max_rows.
            self.warmup_indexer(
                device,
                max_seq_len=eff_seq_len if eff_seq_len > 0 else None,
                max_rows=eff_max_rows,
                next_n_values=targets,
                tokens_per_block=tokens_per_block,
            )
        # P0 capture-safety guarantee (GB300 validation + Challenger [M1]): unconditionally ensure
        # >=max(640, config_max_rows, requested_rows) aux & sparse MQA capacity!
        ws = getattr(self, "_indexer_decode_workspace", None)
        if ws is not None and hasattr(ws, "get_aux"):
            ensure_sm103_topk_aux_capacity(
                ws,
                max_rows=eff_aux_rows,
                topk=int(self.index_topk),
                device=device,
            )
        mqa_ws = getattr(self, "_sparse_mqa_decode_workspace", None)
        if (
            mqa_ws is not None
            and hasattr(mqa_ws, "ensure_capacity")
            and is_sm103_b4_sparse_mqa_decode_enabled()
        ):
            mqa_ws.ensure_capacity(
                eff_aux_rows,
                int(getattr(self, "heads_q", 1) or 1),
                device=device,
                capturing=False,
            )
        self._indexer_warmed_max_seq_len = eff_seq_len
        self._indexer_warmed_max_rows = eff_max_rows
        self._indexer_warmed_aux_rows = eff_aux_rows
        self._indexer_warmed_key = key

    def _get_fp8_prefill_short_bf16_workspace(
        self,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return a tiny bounded BF16 ``[<=2048, 1, 2*head_dim]`` workspace (<=2 MiB) for short dense prefill."""
        cap = int(self.index_topk) if self.index_topk is not None else _SM103_DENSE_KL_THRESHOLD
        cap = max(1, min(cap, _SM103_DENSE_KL_THRESHOLD))
        if seq_len <= 0 or seq_len > cap:
            return None
        ws = self._fp8_prefill_short_bf16_ws
        if (
            ws is None
            or ws.device != device
            or ws.dtype != torch.bfloat16
            or ws.shape[0] < seq_len
            or ws.shape[2] != 2 * self.head_dim
        ):
            ws = torch.empty((cap, 1, 2 * self.head_dim), dtype=torch.bfloat16, device=device)
            self._fp8_prefill_short_bf16_ws = ws
        return ws

    def _get_fp8_prefill_bf16_workspace(
        self,
        query_len: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return one bounded BF16 ``[cap, 1, 2*head_dim]`` gather workspace shared across layers."""
        max_rows = int(self._fp8_prefill_ws_max_rows)
        if (
            seq_len <= 0
            or seq_len > max_rows
            or query_len * _DEFAULT_GATHER_QUERY_THRESHOLD <= seq_len
        ):
            return self._fp8_prefill_bf16_ws

        ws = self._fp8_prefill_bf16_ws
        if (
            ws is None
            or ws.device != device
            or ws.dtype != torch.bfloat16
            or ws.shape[0] < seq_len
            or ws.shape[2] != 2 * self.head_dim
        ):
            new_rows = min(max_rows, seq_len)
            ws = torch.empty((new_rows, 1, 2 * self.head_dim), dtype=torch.bfloat16, device=device)
            self._fp8_prefill_bf16_ws = ws
        return ws

    def _can_overlap_decode_qkv_and_indexer(
        self,
        *,
        is_pure_decode: bool,
        num_tokens: int,
        has_indexer: bool,
        fp8_kv_buffer: torch.Tensor | None,
        device: torch.device,
        allow_qkv_idx_overlap: bool = True,
    ) -> bool:
        """Return True when SM103 pure-decode QKV + FP8 KV append overlap with Indexer + Top-K is safe.

        Requires:
          - ``allow_qkv_idx_overlap=True`` (explicitly gated OFF inside DEP SM103 push-A2A
            overlap per live GB300 Run ``47d0a9db`` where DEP B07 was neutral/``+23.4 us``),
          - non-ADP (``not self.attn_dp``) so DEP never triggers it even outside SM103,
          - ``sm103_layer_views != '0'`` (default ON),
          - pure decode (``num_ctx_tokens == 0``) with ``1 <= M <= SM103_DECODE_QKV_IDX_OVERLAP_MAX_ROWS``
            (default ``8``, matching TP4/TEP ``B1`` where Run ``47d0a9db`` measured ``-113..-129 us``),
          - full indexer active on this layer and FP8 sparse-MQA KV buffer present,
          - CUDA device with pre-allocated ``_qkv_side_stream`` + ``_qkv_ready_ev`` + ``_qkv_done_ev``
            (strictly distinct from ``_side_stream`` / ``_shortcut_*_ev``), and
          - ``do_multi_stream()`` active (CUDA-graph capture/replay safe; zero dynamic stream/event
            allocations; zero collectives on ``_qkv_side_stream``).
        """
        return (
            allow_qkv_idx_overlap
            and not bool(getattr(self, "attn_dp", False))
            and sm103_decode_qkv_idx_overlap_enabled()
            and is_pure_decode
            and has_indexer
            and fp8_kv_buffer is not None
            and 1 <= int(num_tokens) <= SM103_DECODE_QKV_IDX_OVERLAP_MAX_ROWS
            and device.type == "cuda"
            and self._qkv_side_stream is not None
            and self._qkv_ready_ev is not None
            and self._qkv_done_ev is not None
            and do_multi_stream()
        )

    def _run_indexer_for_layer(
        self,
        *,
        layer_idx: int,
        attn: AttentionLayerView,
        raw_hidden: torch.Tensor,
        kv_mgr: Any,
        attn_metadata: AttentionMetadata,
        use_sparse_attn: bool,
        indexer_step_plan: Sm103IndexerStepPlan | None = None,
        ctx_step_cache: Sm103CtxStepCache | None = None,
    ) -> torch.Tensor | None:
        """Run FP8 DSA indexer + decode/prefill top-k on the current stream."""
        assert attn.indexer_weights is not None and self.index_topk is not None
        k_cache_fp8, k_cache_scales = kv_mgr.get_index_k_buffers(layer_idx)
        if is_sm103_indexer_8h_enabled():
            return run_sm103_fp8_dsa_indexer(
                raw_hidden,
                attn.indexer_weights,
                k_cache_fp8,
                k_cache_scales,
                attn_metadata,
                topk=self.index_topk,
                n_heads=self.index_n_heads,
                head_dim=self.index_head_dim,
                norm_eps=self.indexer_norm_eps,
                layer_idx=layer_idx,
                kv_cache_manager=kv_mgr,
                backend="auto",
                skip_select=not use_sparse_attn,
                decode_logits_workspace=self._indexer_decode_workspace,
                wk_w_t=attn.idx_wk_w_t,
                wq_b_t=attn.idx_wq_b_t,
                step_plan=indexer_step_plan,
                ctx_step_cache=ctx_step_cache,
            )
        return run_fp8_dsa_indexer(
            raw_hidden,
            attn.indexer_weights,
            k_cache_fp8,
            k_cache_scales,
            attn_metadata,
            topk=self.index_topk,
            n_heads=self.index_n_heads,
            head_dim=self.index_head_dim,
            norm_eps=self.indexer_norm_eps,
            layer_idx=layer_idx,
            kv_cache_manager=kv_mgr,
            backend="auto",
            skip_select=not use_sparse_attn,
            decode_logits_workspace=self._indexer_decode_workspace,
        )

    def _resolve_decode_slot_mapping_for_layer(
        self,
        *,
        layer_idx: int,
        num_tokens: int,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        device: torch.device,
        mqa_step_plan: Sm103SparseMqaStepPlan | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        Sm103SparseMqaStepPlan | None,
    ]:
        """Resolve ``(slot_mapping, req_ids, block_table, tokens_per_block, active_plan)`` on ``main_stream``."""
        from ..ops.attention.sparse_mqa_fp8 import (
            build_sparse_mqa_slot_mapping,
            resolve_sparse_mqa_block_table,
        )

        num_seqs = int(attn_metadata.num_seqs)
        kv_mgr = attn_metadata.kv_cache_manager
        block_table, tokens_per_block = resolve_sparse_mqa_block_table(
            attn_metadata,
            layer_idx=layer_idx,
            kv_cache_manager=kv_mgr,
            num_seqs=num_seqs,
        )
        use_b4_decode = is_sm103_b4_sparse_mqa_decode_enabled()
        active_plan: Sm103SparseMqaStepPlan | None = None
        if (
            use_b4_decode
            and mqa_step_plan is not None
            and mqa_step_plan.matches(
                num_tokens=num_tokens,
                num_seqs=num_seqs,
                tokens_per_block=tokens_per_block,
                device=device,
            )
        ):
            active_plan = mqa_step_plan
            slot_mapping = active_plan.slot_mapping_for_block_table(block_table)
            req_ids = active_plan.req_ids
        elif use_b4_decode:
            seq_lens_dev, kv_lens_dev = _resolve_step_lengths(attn_metadata, num_seqs, device)
            verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
            uniform_w = (
                verify_width
                if (verify_width > 0 and num_seqs > 0 and verify_width * num_seqs == num_tokens)
                else None
            )
            active_plan = prepare_sm103_sparse_mqa_step_plan(
                block_table,
                seq_lens_dev,
                kv_lens_dev,
                tokens_per_block=tokens_per_block,
                num_tokens=num_tokens,
                is_pure_decode=True,
                uniform_width=uniform_w,
            )
            slot_mapping = active_plan.slot_mapping
            req_ids = active_plan.req_ids
        else:
            seq_lens_dev, kv_lens_dev = _resolve_step_lengths(attn_metadata, num_seqs, device)
            slot_mapping, req_ids = build_sparse_mqa_slot_mapping(
                block_table,
                seq_lens_dev,
                kv_lens_dev,
                tokens_per_block=tokens_per_block,
                num_tokens=num_tokens,
                is_pure_decode=(num_tokens == num_seqs),
            )
        return slot_mapping, req_ids, block_table, tokens_per_block, active_plan

    def _run_decode_qkv_and_indexer_overlapped(
        self,
        *,
        layer_idx: int,
        attn: AttentionLayerView,
        x_norm: torch.Tensor,
        raw_hidden: torch.Tensor,
        fp8_kv_buffer: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        use_sparse_attn: bool,
        indexer_step_plan: Sm103IndexerStepPlan | None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None,
        qkv_fn: Any,
        ctx_step_cache: Sm103CtxStepCache | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor, int, Sm103SparseMqaStepPlan | None],
    ]:
        """Overlap pure-decode ``QKV + append_sparse_mqa_fp8_kv`` on ``_qkv_side_stream`` with
        ``FP8 DSA Indexer + Decode Top-K`` on ``main_stream`` (100% lossless, CUDA-graph safe).

        Data-flow & stream-safety invariants:
          1. ``slot_mapping`` is resolved on ``main_stream`` BEFORE ``ready_ev.record(main_stream)``
             (typically an O(1) pointer-match lookup into the step-hoisted ``mqa_step_plan``).
          2. ``_qkv_side_stream`` reads ``x_norm`` (optional ``x_norm_mxfp8``), ``attn.qkv``, and
             ``slot_mapping``, and writes ``qkv`` + ``fp8_kv_buffer`` (disjoint from the indexer's
             ``raw_hidden``, ``k_cache_fp8``, and ``_indexer_decode_workspace``!).
          3. ``main_stream`` runs ``_run_indexer_for_layer`` concurrently and rejoins via
             ``main_stream.wait_event(done_ev)`` inside a ``finally`` block strictly before sparse
             MQA decode consumes ``q`` and ``fp8_kv_buffer``.
          4. Zero collectives on ``_qkv_side_stream``; zero dynamic stream/event creation;
             ``_record_stream_safe`` protects cross-stream lifetimes outside capture.
        """
        from ..ops.attention.sparse_mqa_fp8 import append_sparse_mqa_fp8_kv

        num_tokens = int(x_norm.shape[0])
        q_dim = self.heads_q * self.head_dim
        kv_dim = self.heads_kv * self.head_dim
        slot_mapping, req_ids, block_table, tokens_per_block, active_plan = (
            self._resolve_decode_slot_mapping_for_layer(
                layer_idx=layer_idx,
                num_tokens=num_tokens,
                step_args=step_args,
                attn_metadata=attn_metadata,
                device=x_norm.device,
                mqa_step_plan=mqa_step_plan,
            )
        )

        main_stream = torch.cuda.current_stream(x_norm.device)
        side_stream = self._qkv_side_stream
        ready_ev = self._qkv_ready_ev
        done_ev = self._qkv_done_ev
        assert side_stream is not None and ready_ev is not None and done_ev is not None
        assert side_stream is not self._side_stream, (
            "_qkv_side_stream must remain strictly distinct from _side_stream to avoid collisions "
            "with DEP B3-1B push-A2A and TEP shortcut-MoE overlap"
        )
        capturing = torch.cuda.is_current_stream_capturing()

        ready_ev.record(main_stream)
        if not capturing:
            _record_stream_safe(x_norm, side_stream)
            _record_stream_safe(slot_mapping, side_stream)
            _record_stream_safe(fp8_kv_buffer, side_stream)

        qkv: torch.Tensor | None = None
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ready_ev)
            try:
                qkv = qkv_fn()
                k = qkv[:, q_dim : q_dim + kv_dim]
                v = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim]
                append_sparse_mqa_fp8_kv(k, v, fp8_kv_buffer, slot_mapping)
            finally:
                done_ev.record(side_stream)

        try:
            topk_indices = self._run_indexer_for_layer(
                layer_idx=layer_idx,
                attn=attn,
                raw_hidden=raw_hidden,
                kv_mgr=attn_metadata.kv_cache_manager,
                attn_metadata=attn_metadata,
                use_sparse_attn=use_sparse_attn,
                indexer_step_plan=indexer_step_plan,
                ctx_step_cache=ctx_step_cache,
            )
        finally:
            main_stream.wait_event(done_ev)

        assert qkv is not None
        if not capturing:
            _record_stream_safe(qkv, main_stream)
            _record_stream_safe(fp8_kv_buffer, main_stream)
        return qkv, topk_indices, (req_ids, block_table, tokens_per_block, active_plan)

    def _run_fp8_sparse_mqa_attention(
        self,
        *,
        layer_idx: int,
        qkv: torch.Tensor,
        fp8_kv_buffer: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        topk_indices: torch.Tensor | None,
        use_sparse_attn: bool,
        max_kv_len: int,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
        ctx_step_cache: Sm103CtxStepCache | None = None,
        kv_already_appended: bool = False,
        pre_resolved_decode: tuple[torch.Tensor, torch.Tensor, int, Sm103SparseMqaStepPlan | None]
        | None = None,
    ) -> torch.Tensor:
        """Run 528-B FP8 sparse-MQA cache append and attention for pure decode, prefill, and mixed."""
        from ..ops.attention.sparse_mqa_fp8 import (
            append_sparse_mqa_fp8_kv,
            build_sparse_mqa_slot_mapping,
            map_request_indices_to_slots,
            resolve_sparse_mqa_block_table,
            sparse_mqa_fp8_attention,
            sparse_mqa_fp8_prefill_request,
        )

        num_tokens = int(qkv.shape[0])
        q_dim = self.heads_q * self.head_dim
        kv_dim = self.heads_kv * self.head_dim
        q = qkv[:, :q_dim].reshape(num_tokens, self.heads_q, self.head_dim)
        k = qkv[:, q_dim : q_dim + kv_dim]
        v = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim]
        sm_scale = self.head_dim**-0.5

        num_seqs = int(attn_metadata.num_seqs)
        kv_mgr = attn_metadata.kv_cache_manager
        n_ctx = int(step_args.get("num_ctx_tokens", 0))
        num_ctx_seqs = int(step_args.get("num_contexts", 0))
        is_pure_decode = n_ctx == 0
        use_b4_decode = is_pure_decode and is_sm103_b4_sparse_mqa_decode_enabled()
        active_plan: Sm103SparseMqaStepPlan | None = None

        use_ctx_cache = (
            not is_pure_decode
            and ctx_step_cache is not None
            and ctx_step_cache.num_tokens == num_tokens
            and ctx_step_cache.num_seqs == num_seqs
            and ctx_step_cache.device == q.device
        )
        if kv_already_appended and pre_resolved_decode is not None:
            req_ids, block_table, tokens_per_block, active_plan = pre_resolved_decode
            seq_lens_dev: torch.Tensor | None = None
            kv_lens_dev: torch.Tensor | None = None
        elif use_ctx_cache:
            assert ctx_step_cache is not None
            block_table, tokens_per_block, slot_mapping = (
                ctx_step_cache.get_block_table_and_slot_mapping(
                    attn_metadata, layer_idx=layer_idx, kv_mgr=kv_mgr
                )
            )
            seq_lens_dev = ctx_step_cache.seq_lens_dev
            kv_lens_dev = ctx_step_cache.kv_lens_dev
            req_ids = ctx_step_cache.req_ids_dev
            active_plan = None
            use_b4_decode = False
            if not kv_already_appended:
                append_sparse_mqa_fp8_kv(k, v, fp8_kv_buffer, slot_mapping)
        else:
            block_table, tokens_per_block = resolve_sparse_mqa_block_table(
                attn_metadata,
                layer_idx=layer_idx,
                kv_cache_manager=kv_mgr,
                num_seqs=num_seqs,
            )
            seq_lens_dev, kv_lens_dev = _resolve_step_lengths(attn_metadata, num_seqs, q.device)

            plan_matches = mqa_step_plan is not None and mqa_step_plan.matches(
                num_tokens=num_tokens,
                num_seqs=num_seqs,
                tokens_per_block=tokens_per_block,
                device=q.device,
            )
            if plan_matches:
                assert mqa_step_plan is not None
                active_plan = mqa_step_plan
                slot_mapping = active_plan.slot_mapping_for_block_table(block_table)
                req_ids = active_plan.req_ids
            elif use_b4_decode:
                verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
                uniform_w = (
                    verify_width
                    if (verify_width > 0 and num_seqs > 0 and verify_width * num_seqs == num_tokens)
                    else None
                )
                active_plan = prepare_sm103_sparse_mqa_step_plan(
                    block_table,
                    seq_lens_dev,
                    kv_lens_dev,
                    tokens_per_block=tokens_per_block,
                    num_tokens=num_tokens,
                    is_pure_decode=True,
                    uniform_width=uniform_w,
                )
                slot_mapping = active_plan.slot_mapping
                req_ids = active_plan.req_ids
            else:
                slot_mapping, req_ids = build_sparse_mqa_slot_mapping(
                    block_table,
                    seq_lens_dev,
                    kv_lens_dev,
                    tokens_per_block=tokens_per_block,
                    num_tokens=num_tokens,
                    is_pure_decode=(is_pure_decode and num_tokens == num_seqs),
                )
            if not kv_already_appended:
                append_sparse_mqa_fp8_kv(k, v, fp8_kv_buffer, slot_mapping)

        num_pool_slots = int(fp8_kv_buffer.shape[0]) * int(fp8_kv_buffer.shape[1])
        out_3d = torch.empty(
            (num_tokens, self.heads_q, self.head_dim), dtype=q.dtype, device=q.device
        )

        if is_pure_decode:
            if use_sparse_attn and topk_indices is not None:
                if use_b4_decode:
                    run_sm103_sparse_mqa_fp8_decode(
                        q,
                        fp8_kv_buffer,
                        topk_indices,
                        block_table,
                        step_plan=active_plan,
                        req_ids=req_ids,
                        sm_scale=sm_scale,
                        page_size=tokens_per_block,
                        out=out_3d,
                        workspace=self._sparse_mqa_decode_workspace,
                    )
                else:
                    gen_slots = map_request_indices_to_slots(
                        topk_indices,
                        req_ids,
                        block_table,
                        tokens_per_block=tokens_per_block,
                        num_pool_slots=num_pool_slots,
                    )
                    sparse_mqa_fp8_attention(
                        q,
                        fp8_kv_buffer,
                        gen_slots,
                        sm_scale=sm_scale,
                        out=out_3d,
                    )
            else:
                capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()
                if active_plan is not None:
                    causal_lens = (active_plan.token_positions + 1).clamp(min=0).to(torch.int32)
                else:
                    if seq_lens_dev is None or kv_lens_dev is None:
                        seq_lens_dev, kv_lens_dev = _resolve_step_lengths(
                            attn_metadata, num_seqs, q.device
                        )
                    if num_tokens == num_seqs:
                        causal_lens = kv_lens_dev[:num_seqs].to(dtype=torch.int32)
                    else:
                        seq_i64 = seq_lens_dev[:num_seqs].to(torch.int64)
                        kv_i64 = kv_lens_dev[:num_seqs].to(torch.int64)
                        starts = torch.cumsum(seq_i64, dim=0) - seq_i64
                        token_rows = torch.arange(num_tokens, dtype=torch.int64, device=q.device)
                        req_i64 = req_ids.to(torch.int64)
                        causal_lens = (
                            (kv_i64 - seq_i64)[req_i64] + (token_rows - starts[req_i64]) + 1
                        ).to(torch.int32)
                k_width = (
                    max(1, int(attn_metadata.max_seq_len))
                    if capturing or max_kv_len <= 0
                    else int(max_kv_len)
                )
                cols = torch.arange(k_width, dtype=torch.int32, device=q.device).unsqueeze(0)
                dense_req_idx = torch.where(cols < causal_lens.unsqueeze(1), cols, -1)
                if use_b4_decode:
                    run_sm103_sparse_mqa_fp8_decode(
                        q,
                        fp8_kv_buffer,
                        dense_req_idx,
                        block_table,
                        step_plan=active_plan,
                        req_ids=req_ids,
                        sm_scale=sm_scale,
                        page_size=tokens_per_block,
                        topk_length=causal_lens,
                        out=out_3d,
                        workspace=self._sparse_mqa_decode_workspace,
                    )
                else:
                    gen_slots = map_request_indices_to_slots(
                        dense_req_idx,
                        req_ids,
                        block_table,
                        tokens_per_block=tokens_per_block,
                        num_pool_slots=num_pool_slots,
                    )
                    sparse_mqa_fp8_attention(
                        q,
                        fp8_kv_buffer,
                        gen_slots,
                        sm_scale=sm_scale,
                        topk_length=causal_lens,
                        out=out_3d,
                    )
            return out_3d.reshape(num_tokens, q_dim)

        if use_ctx_cache:
            assert ctx_step_cache is not None
            seq_host = ctx_step_cache.seq_lens_host
            kv_host = ctx_step_cache.kv_lens_host
            req_ids_i32_ctx = ctx_step_cache.req_ids_i32[:n_ctx]
        elif (
            active_plan is not None
            and active_plan.seq_lens_host is not None
            and active_plan.kv_lens_host is not None
            and len(active_plan.seq_lens_host) >= num_seqs
            and len(active_plan.kv_lens_host) >= num_seqs
        ):
            seq_host = active_plan.seq_lens_host
            kv_host = active_plan.kv_lens_host
            req_ids_i32_ctx = req_ids[:n_ctx].to(torch.int32)
        else:
            seq_host, kv_host = _resolve_host_lengths(
                attn_metadata, num_seqs, seq_lens_dev, kv_lens_dev
            )
            req_ids_i32_ctx = req_ids[:n_ctx].to(torch.int32)

        dense_kl_threshold = (
            min(int(self.index_topk), _SM103_DENSE_KL_THRESHOLD)
            if self.index_topk is not None
            else _SM103_DENSE_KL_THRESHOLD
        )
        # SM103 (default ON via sm103_layer_views for H_q == 32, strictly
        # shape-gated inside run_sm103_ctx_smqa_prefill_v3_batch to the live-certified 1.09x..4.37x
        # small/batched-Q win zone so Q >= 1280 cleanly falls back to baseline Triton BF16!).
        if (
            sm103_ctx_smqa_prefill_v3_enabled()
            and int(self.heads_q) == 32
            and num_ctx_seqs > 0
            and n_ctx > 0
        ):
            v3_ctx_handled = run_sm103_ctx_smqa_prefill_v3_batch(
                q[:n_ctx],
                fp8_kv_buffer,
                num_ctx_seqs=num_ctx_seqs,
                seq_lens_host=seq_host,
                kv_lens_host=kv_host,
                kv_lens_dev=kv_lens_dev,
                req_ids_ctx=req_ids_i32_ctx,
                block_table=block_table,
                tokens_per_block=tokens_per_block,
                topk_indices_ctx=(topk_indices[:n_ctx] if topk_indices is not None else None),
                use_sparse_attn=use_sparse_attn,
                index_topk=self.index_topk,
                sm_scale=sm_scale,
                out_ctx=out_3d[:n_ctx],
                short_bf16_ws_fn=self._get_fp8_prefill_short_bf16_workspace,
                full_bf16_ws_fn=self._get_fp8_prefill_bf16_workspace,
                max_workspace_rows=self._fp8_prefill_ws_max_rows,
                dense_kl_threshold=dense_kl_threshold,
            )
            if v3_ctx_handled:
                num_ctx_seqs = 0

        page_offsets: torch.Tensor | None = None
        tok_offset = 0
        for req_idx in range(num_ctx_seqs):
            sl = seq_host[req_idx]
            kl = kv_host[req_idx]
            if sl <= 0:
                continue
            q_req = q[tok_offset : tok_offset + sl]
            out_req = out_3d[tok_offset : tok_offset + sl]
            is_sparse_req = (
                use_sparse_attn
                and topk_indices is not None
                and (self.index_topk is None or kl > self.index_topk)
            )
            if use_ctx_cache:
                assert ctx_step_cache is not None
                seq_slot_rows = ctx_step_cache.get_seq_slot_rows(
                    attn_metadata,
                    layer_idx=layer_idx,
                    kv_mgr=kv_mgr,
                    block_table=block_table,
                    req_idx=req_idx,
                    kl=kl,
                )
            else:
                if page_offsets is None:
                    page_offsets = torch.arange(
                        tokens_per_block, dtype=torch.int64, device=q.device
                    )
                num_req_pages = (kl + tokens_per_block - 1) // tokens_per_block
                req_pages = block_table[req_idx, :num_req_pages].to(torch.int64)
                seq_slot_rows = (
                    req_pages.unsqueeze(1) * tokens_per_block + page_offsets.unsqueeze(0)
                ).reshape(-1)[:kl]

            bf16_ws = self._get_fp8_prefill_bf16_workspace(sl, kl, q.device)
            if is_sparse_req:
                req_indices = topk_indices[tok_offset : tok_offset + sl]
                sparse_mqa_fp8_prefill_request(
                    q_req,
                    fp8_kv_buffer,
                    seq_slot_rows,
                    req_indices,
                    sm_scale=sm_scale,
                    out=out_req,
                    bf16_workspace=bf16_ws,
                    max_workspace_rows=self._fp8_prefill_ws_max_rows,
                )
            else:
                start_pos = kl - sl
                tile_rows = max(1, (4 << 20) // max(1, kl))
                cols = torch.arange(kl, dtype=torch.int32, device=q.device).unsqueeze(0)
                for lo in range(0, sl, tile_rows):
                    hi = min(lo + tile_rows, sl)
                    causal_lens = torch.arange(
                        start_pos + lo + 1,
                        start_pos + hi + 1,
                        dtype=torch.int32,
                        device=q.device,
                    )
                    req_indices = torch.where(cols < causal_lens.unsqueeze(1), cols, -1)
                    sparse_mqa_fp8_prefill_request(
                        q_req[lo:hi],
                        fp8_kv_buffer,
                        seq_slot_rows,
                        req_indices,
                        sm_scale=sm_scale,
                        topk_length=causal_lens,
                        out=out_req[lo:hi],
                        bf16_workspace=bf16_ws,
                        max_workspace_rows=self._fp8_prefill_ws_max_rows,
                    )
            tok_offset += sl

        if n_ctx < num_tokens:
            q_gen = q[n_ctx:]
            out_gen = out_3d[n_ctx:]
            gen_req_ids = req_ids[n_ctx:]
            if use_sparse_attn and topk_indices is not None:
                gen_req_idx = topk_indices[n_ctx:]
                gen_topk_len = None
            else:
                gen_causal_parts = [
                    torch.arange(
                        kv_host[r] - seq_host[r] + 1,
                        kv_host[r] + 1,
                        dtype=torch.int32,
                        device=q.device,
                    )
                    for r in range(num_ctx_seqs, num_seqs)
                    if seq_host[r] > 0
                ]
                gen_topk_len = torch.cat(gen_causal_parts)
                gen_max_kv = max((kv_host[r] for r in range(num_ctx_seqs, num_seqs)), default=1)
                cols = torch.arange(
                    max(1, gen_max_kv), dtype=torch.int32, device=q.device
                ).unsqueeze(0)
                gen_req_idx = torch.where(cols < gen_topk_len.unsqueeze(1), cols, -1)
            gen_slots = map_request_indices_to_slots(
                gen_req_idx,
                gen_req_ids,
                block_table,
                tokens_per_block=tokens_per_block,
                num_pool_slots=num_pool_slots,
            )
            sparse_mqa_fp8_attention(
                q_gen,
                fp8_kv_buffer,
                gen_slots,
                sm_scale=sm_scale,
                topk_length=gen_topk_len,
                out=out_gen,
            )

        return out_3d.reshape(num_tokens, q_dim)

    def _run_attention_view(
        self,
        layer_idx: int,
        attn: AttentionLayerView,
        x_norm: torch.Tensor,
        raw_hidden: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor | None = None,
        max_kv_len: int = 0,
        shared_topk_indices: torch.Tensor | None = None,
        indexer_step_plan: Sm103IndexerStepPlan | None = None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
        reduce_output: bool = True,
        ctx_step_cache: Sm103CtxStepCache | None = None,
        allow_qkv_idx_overlap: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run sparse MQA attention using a pre-packed ``AttentionLayerView``."""
        verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
        is_pure_decode = int(step_args.get("num_ctx_tokens", 0)) == 0
        kv_mgr = attn_metadata.kv_cache_manager
        fp8_kv_buffer = (
            kv_mgr.get_sparse_mqa_fp8_kv_buffer(layer_idx)
            if getattr(kv_mgr, "use_fp8_sparse_mqa", False)
            and hasattr(kv_mgr, "get_sparse_mqa_fp8_kv_buffer")
            else None
        )
        needs_bf16_paged_ctx_sparse = (
            fp8_kv_buffer is None
            and not is_pure_decode
            and bool(step_args.get("use_paged_context_fmha", False))
        )
        use_sparse_attn = self.index_topk is not None and (
            max_kv_len > self.index_topk
            or verify_width > 1
            or (is_pure_decode and int(attn_metadata.max_seq_len) > self.index_topk)
            or needs_bf16_paged_ctx_sparse
        )
        topk_indices = shared_topk_indices
        has_indexer = self.index_topk is not None and attn.indexer_weights is not None
        kv_already_appended = False
        pre_resolved_decode: (
            tuple[torch.Tensor, torch.Tensor, int, Sm103SparseMqaStepPlan | None] | None
        ) = None
        if self._can_overlap_decode_qkv_and_indexer(
            is_pure_decode=is_pure_decode,
            num_tokens=int(x_norm.shape[0]),
            has_indexer=has_indexer,
            fp8_kv_buffer=fp8_kv_buffer,
            device=x_norm.device,
            allow_qkv_idx_overlap=allow_qkv_idx_overlap,
        ):
            assert fp8_kv_buffer is not None
            qkv, topk_indices, pre_resolved_decode = self._run_decode_qkv_and_indexer_overlapped(
                layer_idx=layer_idx,
                attn=attn,
                x_norm=x_norm,
                raw_hidden=raw_hidden,
                fp8_kv_buffer=fp8_kv_buffer,
                step_args=step_args,
                attn_metadata=attn_metadata,
                use_sparse_attn=use_sparse_attn,
                indexer_step_plan=indexer_step_plan,
                mqa_step_plan=mqa_step_plan,
                ctx_step_cache=ctx_step_cache,
                qkv_fn=lambda: linear_bf16_or_ref(
                    x_norm,
                    attn.qkv,
                    weight_t=attn.qkv_t,
                ),
            )
            kv_already_appended = True
        else:
            if has_indexer:
                topk_indices = self._run_indexer_for_layer(
                    layer_idx=layer_idx,
                    attn=attn,
                    raw_hidden=raw_hidden,
                    kv_mgr=kv_mgr,
                    attn_metadata=attn_metadata,
                    use_sparse_attn=use_sparse_attn,
                    indexer_step_plan=indexer_step_plan,
                    ctx_step_cache=ctx_step_cache,
                )

            qkv = linear_bf16_or_ref(
                x_norm,
                attn.qkv,
                weight_t=attn.qkv_t,
            )
        if fp8_kv_buffer is not None:
            out = self._run_fp8_sparse_mqa_attention(
                layer_idx=layer_idx,
                qkv=qkv,
                fp8_kv_buffer=fp8_kv_buffer,
                step_args=step_args,
                attn_metadata=attn_metadata,
                topk_indices=topk_indices,
                use_sparse_attn=use_sparse_attn,
                max_kv_len=max_kv_len,
                mqa_step_plan=mqa_step_plan,
                ctx_step_cache=ctx_step_cache,
                kv_already_appended=kv_already_appended,
                pre_resolved_decode=pre_resolved_decode,
            )
            proj = linear_bf16_or_ref(out, attn.o, weight_t=attn.o_t)
            return (self._reduce_mixer(proj) if reduce_output else proj), topk_indices

        out = torch.empty(
            (x_norm.shape[0], self.heads_q * self.head_dim),
            dtype=x_norm.dtype,
            device=x_norm.device,
        )
        local_layer = kv_mgr.layer_offsets[layer_idx]
        args = {
            **_ATTENTION_CALL_CONSTANTS,
            **step_args,
            "local_layer_idx": local_layer,
            "num_heads": self.heads_q,
            "num_kv_heads": self.heads_kv,
            "head_size": self.head_dim,
            "attention_window_size": attn_metadata.max_seq_len,
        }
        if use_sparse_attn and topk_indices is not None:
            from ..ops.attention.index_pool_rows import index_pool_rows

            pool, layer_in_pool = attn_metadata.host_kv_cache_pool_mapping[local_layer].tolist()
            if requests is None:
                requests, _ = self._prepare_attention_requests(
                    attn_metadata, x_norm.shape[0], x_norm.device
                )
            pool_rows = index_pool_rows(
                topk_indices.contiguous(),
                requests,
                attn_metadata.kv_cache_block_offsets[int(pool)],
                int(layer_in_pool),
                int(step_args["tokens_per_block"]),
            )
            n_ctx = int(step_args["num_ctx_tokens"])
            qkv = qkv.contiguous()
            sparse = dict(
                args,
                use_paged_context_fmha=True,
                sparse_attn_indices_block_size=1,
                num_sparse_topk=self.index_topk,
            )
            if n_ctx:
                thop_attention(
                    q=qkv[:n_ctx],
                    output=out[:n_ctx],
                    **dict(
                        sparse, attention_input_type=1, sparse_attn_indices=pool_rows[:, :n_ctx]
                    ),
                )
            if n_ctx < qkv.shape[0]:
                thop_attention(
                    q=qkv[n_ctx:],
                    output=out[n_ctx:],
                    **dict(
                        sparse, attention_input_type=2, sparse_attn_indices=pool_rows[:, n_ctx:]
                    ),
                )
        else:
            thop_attention(q=qkv, output=out, **args)
        proj = linear_bf16_or_ref(out, attn.o, weight_t=attn.o_t)
        return (self._reduce_mixer(proj) if reduce_output else proj), topk_indices

    def _run_gdp_view(
        self,
        layer_idx: int,
        gdp: GdpLayerView,
        x_norm: torch.Tensor,
        gdp_step: Sm103GdpStep,
        attn_metadata: AttentionMetadata,
        *,
        reduce_output: bool = True,
    ) -> torch.Tensor:
        """Run GDP linear attention with SM103 chunkwise prefill and fused decode kernels."""
        if x_norm.shape[0] == 0:
            return x_norm.new_empty((0, self.hidden))
        from ..ops.ssm.causal_conv import causal_conv_prefill, causal_conv_update
        from ..ops.ssm.gdp import gdp_decode
        from .kernels.ssm.gdp_decode_fused import can_use_fused_gdp_decode, fused_gdp_decode_step
        from .ops.ssm.gdp_prefill_chunk import (
            can_use_flashinfer_chunk_prefill,
            gdp_post_gate_rmsnorm,
            gdp_prefill_flashinfer_chunk,
            save_midchunk_conv_snapshots,
        )

        projection = linear_bf16_or_ref(
            x_norm,
            gdp.gdp_in,
            weight_t=gdp.gdp_in_t,
        )
        contexts, ctx_tokens, decodes = gdp_step.contexts, gdp_step.ctx_tokens, gdp_step.decodes
        tokens_per_decode, slots = gdp_step.width, gdp_step.slots
        cache = attn_metadata.kv_cache_manager.mamba_layer_cache(layer_idx)
        h, m, dv, dk = self.gdp_heads, self.m, self.gdp_dv, self.gdp_dk
        total_tokens = x_norm.shape[0]

        use_compact_verify_fallback = (
            bool(decodes)
            and tokens_per_decode > 1
            and bool(getattr(cache, "uses_compact_verify", False))
            and getattr(cache, "compact_verify_k", None) is not None
        )
        use_fused_decode = bool(decodes) and (
            can_use_fused_gdp_decode(projection, dk=dk, dv=dv, kernel_w=self.gdp_kernel)
            or use_compact_verify_fallback
        )

        # Fast path 1: pure decode/verify (CUDA-graph captured DecodeTarget) -> 1-2 launches total.
        if not contexts and use_fused_decode:
            mixed = fused_gdp_decode_step(
                projection,
                gdp.gdp_conv,
                gdp.neg_exp_a_log,
                gdp.gdp_dt_bias,
                gdp.gdp_norm,
                cache,
                slots,
                width=tokens_per_decode,
                heads=h,
                m=m,
                dv=dv,
                dk=dk,
                g_clamp_value=self.gdp_g_clamp_value,
                gdp_eps=self.gdp_eps,
                intermediate_rows=gdp_step.intermediate_rows,
            )
            proj = linear_bf16_or_ref(mixed, gdp.gdp_out, weight_t=gdp.gdp_out_t)
            return self._reduce_mixer(proj) if reduce_output else proj

        gate, raw, beta_raw, time_raw = projection.split(
            (self.gdp_v, self.gdp_conv, m * h, h), dim=-1
        )
        use_chunk_prefill = bool(contexts) and can_use_flashinfer_chunk_prefill(
            raw, num_tokens=ctx_tokens, m=m, dk=dk, dv=dv
        )
        midchunk_plan = gdp_step.midchunk_plan if use_chunk_prefill else None

        # Fast path 2: chunkwise FlashInfer GDN prefill and/or fused decode (pure prefill or mixed).
        if use_chunk_prefill or use_fused_decode:
            mixed = torch.empty(
                (total_tokens, self.gdp_v), dtype=x_norm.dtype, device=x_norm.device
            )
            if contexts:
                offsets = gdp_step.bounds
                resumed = gdp_step.resumed
                raw_ctx = raw[:ctx_tokens]
                convolved_ctx = get_ctx_scratch_buffer(
                    "gdp_convolved_ctx",
                    (ctx_tokens, int(raw_ctx.shape[1])),
                    dtype=raw_ctx.dtype,
                    device=raw_ctx.device,
                )
                if midchunk_plan is not None:
                    # Save conv snapshots before causal_conv_prefill overwrites cache.conv in place.
                    save_midchunk_conv_snapshots(
                        raw_ctx,
                        cache.conv,
                        slots[:contexts],
                        resumed,
                        midchunk_plan,
                    )
                causal_conv_prefill(
                    raw_ctx.T,
                    gdp.gdp_conv,
                    cache.conv,
                    offsets,
                    slots[:contexts],
                    resumed,
                    convolved_ctx.T,
                )
                if use_chunk_prefill:
                    bounds_3x = (
                        gdp_step.bounds_3x_i32
                        if gdp_step.bounds_3x_i32 is not None
                        else (offsets * m).to(torch.int32).contiguous()
                    )
                    gdp_prefill_flashinfer_chunk(
                        convolved_ctx,
                        gate[:ctx_tokens],
                        beta_raw[:ctx_tokens],
                        time_raw[:ctx_tokens],
                        gdp.neg_exp_a_log,
                        gdp.gdp_dt_bias,
                        gdp.gdp_norm,
                        cache.temporal,
                        slots[:contexts],
                        resumed,
                        bounds_3x,
                        heads=h,
                        g_clamp_value=self.gdp_g_clamp_value,
                        gdp_eps=self.gdp_eps,
                        max_ctx_seqlen_3x=gdp_step.max_ctx_seqlen_3x,
                        cu_seqlens_3x_cpu=gdp_step.cu_seqlens_3x_cpu,
                        mixed_out=mixed[:ctx_tokens],
                        midchunk_plan=midchunk_plan,
                        cutedsl_chunk_plan=gdp_step.cutedsl_chunk_plan,
                        cutedsl_slots_i32=gdp_step.ctx_slots_i32,
                        cutedsl_resumed_i32=gdp_step.ctx_resumed_i32,
                    )
                else:
                    v_ctx, k_ctx, q_ctx = convolved_ctx.split(
                        (m * h * dv, m * h * dk, h * dk), dim=-1
                    )
                    log_decay_ctx = (
                        gdp.neg_exp_a_log
                        * F.softplus(time_raw[:ctx_tokens].float() + gdp.gdp_dt_bias)
                    ).clamp_min(-self.gdp_g_clamp_value)
                    beta_ctx = beta_raw[:ctx_tokens].sigmoid().view(-1, m, h)
                    out_ctx = _gdp_prefill_recurrence(
                        q_ctx.reshape(-1, h, dk),
                        k_ctx.reshape(-1, m, h, dk),
                        v_ctx.reshape(-1, m, h, dv),
                        log_decay_ctx,
                        beta_ctx,
                        cache.temporal,
                        slots[:contexts].long(),
                        resumed,
                        gdp_step.long_bounds,
                    )
                    gdp_post_gate_rmsnorm(
                        out_ctx,
                        gate[:ctx_tokens],
                        gdp.gdp_norm,
                        self.gdp_eps,
                        heads=h,
                        dv=dv,
                        mixed_out=mixed[:ctx_tokens],
                    )
            if decodes:
                if use_fused_decode:
                    fused_gdp_decode_step(
                        projection[ctx_tokens:],
                        gdp.gdp_conv,
                        gdp.neg_exp_a_log,
                        gdp.gdp_dt_bias,
                        gdp.gdp_norm,
                        cache,
                        slots[contexts:],
                        width=tokens_per_decode,
                        heads=h,
                        m=m,
                        dv=dv,
                        dk=dk,
                        g_clamp_value=self.gdp_g_clamp_value,
                        gdp_eps=self.gdp_eps,
                        intermediate_rows=gdp_step.intermediate_rows,
                        mixed_out=mixed[ctx_tokens:],
                    )
                else:
                    tail = raw[ctx_tokens:]
                    if tokens_per_decode > 1:
                        tail = _verify_conv(
                            tail,
                            gdp.gdp_conv,
                            cache,
                            slots[contexts:],
                            gdp_step.intermediate_rows,
                            tokens_per_decode,
                        )
                    else:
                        causal_conv_update(
                            tail.unsqueeze(-1), gdp.gdp_conv, cache.conv, slots[contexts:]
                        )
                    v_d, k_d, q_d = tail.split((m * h * dv, m * h * dk, h * dk), dim=-1)
                    log_decay_d = (
                        gdp.neg_exp_a_log
                        * F.softplus(time_raw[ctx_tokens:].float() + gdp.gdp_dt_bias)
                    ).clamp_min(-self.gdp_g_clamp_value)
                    beta_d = beta_raw[ctx_tokens:].sigmoid().view(-1, m, h)
                    out_d = x_norm.new_empty((total_tokens - ctx_tokens, h, dv))
                    gdp_decode(
                        q_d.reshape(-1, h, dk).contiguous(),
                        k_d.reshape(-1, m, h, dk).contiguous(),
                        v_d.reshape(-1, m, h, dv).contiguous(),
                        log_decay_d.exp().contiguous(),
                        beta_d.contiguous(),
                        cache.temporal,
                        slots[contexts:],
                        out_d,
                        cache.intermediate_ssm if tokens_per_decode > 1 else None,
                        gdp_step.intermediate_rows if tokens_per_decode > 1 else None,
                        tokens_per_decode,
                    )
                    gdp_post_gate_rmsnorm(
                        out_d,
                        gate[ctx_tokens:],
                        gdp.gdp_norm,
                        self.gdp_eps,
                        heads=h,
                        dv=dv,
                        mixed_out=mixed[ctx_tokens:],
                    )
            proj = linear_bf16_or_ref(mixed, gdp.gdp_out, weight_t=gdp.gdp_out_t)
            return self._reduce_mixer(proj) if reduce_output else proj

        # Fallback path (CPU tests or sm103_layer_views*=off / tiny T_ctx <= 4 without fused decode).
        rows = raw
        if contexts:
            offsets = gdp_step.bounds
            resumed = gdp_step.resumed
            convolved = torch.empty_like(raw[:ctx_tokens], memory_format=torch.contiguous_format)
            causal_conv_prefill(
                raw[:ctx_tokens].T,
                gdp.gdp_conv,
                cache.conv,
                offsets,
                slots[:contexts],
                resumed,
                convolved.T,
            )
            rows = convolved
        if decodes:
            tail = raw[ctx_tokens:]
            if tokens_per_decode > 1:
                intermediate_rows = gdp_step.intermediate_rows
                tail = _verify_conv(
                    tail,
                    gdp.gdp_conv,
                    cache,
                    slots[contexts:],
                    intermediate_rows,
                    tokens_per_decode,
                )
            else:
                causal_conv_update(tail.unsqueeze(-1), gdp.gdp_conv, cache.conv, slots[contexts:])
            rows = torch.cat((convolved, tail)) if contexts else tail

        v, k, q = rows.split((m * h * dv, m * h * dk, h * dk), dim=-1)
        v = v.reshape(-1, m, h, dv)
        k = k.reshape(-1, m, h, dk)
        q = q.reshape(-1, h, dk)
        log_decay = gdp.neg_exp_a_log * F.softplus(time_raw.float() + gdp.gdp_dt_bias)
        log_decay = log_decay.clamp_min(-self.gdp_g_clamp_value)
        beta = beta_raw.sigmoid().view(-1, m, h)
        out = x_norm.new_empty((total_tokens, h, dv))
        if contexts:
            out[:ctx_tokens] = _gdp_prefill_recurrence(
                q[:ctx_tokens],
                k[:ctx_tokens],
                v[:ctx_tokens],
                log_decay[:ctx_tokens],
                beta[:ctx_tokens],
                cache.temporal,
                slots[:contexts].long(),
                gdp_step.resumed,
                gdp_step.long_bounds,
            )
        if decodes:
            state = cache.temporal
            intermediate = cache.intermediate_ssm if tokens_per_decode > 1 else None
            gdp_decode(
                q[ctx_tokens:].contiguous(),
                k[ctx_tokens:].contiguous(),
                v[ctx_tokens:].contiguous(),
                log_decay[ctx_tokens:].exp().contiguous(),
                beta[ctx_tokens:].contiguous(),
                state,
                slots[contexts:],
                out[ctx_tokens:],
                intermediate,
                gdp_step.intermediate_rows if tokens_per_decode > 1 else None,
                tokens_per_decode,
            )
        gated = out.float() * F.silu(gate.float().reshape_as(out))
        normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + self.gdp_eps)
        mixed = (normalized.flatten(1) * gdp.gdp_norm.float()).to(x_norm.dtype)
        proj = linear_bf16_or_ref(mixed, gdp.gdp_out, weight_t=gdp.gdp_out_t)
        return self._reduce_mixer(proj) if reduce_output else proj

    def _run_moe_tail(
        self,
        moe: MoeLayerView,
        routed_latent: torch.Tensor,
        shared_input: torch.Tensor,
        *,
        shared_up_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Finish MoE from reduced ``routed_latent [T, L]`` and ``shared_input [T, H]``."""
        from .kernels.wide_residual import fast_rmsnorm

        routed_normed = fast_rmsnorm(routed_latent, moe.fc2_norm, self.eps)
        routed_out = linear_bf16_or_ref(routed_normed, moe.fc2_latent, weight_t=moe.fc2_latent_t)

        if shared_up_raw is None:
            shared_up_raw = linear_bf16_or_ref(
                shared_input,
                moe.shared_up,
                weight_t=moe.shared_up_t,
            )
        shared_up = clamped_relu2(shared_up_raw, clamp_value=self.activation_clamp_value)
        shared_out = self._reduce_shared(
            linear_bf16_or_ref(shared_up, moe.shared_down, weight_t=moe.shared_down_t)
        )
        return routed_out + shared_out

    def _can_use_packed_router_fc1_shared_up(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
    ) -> bool:
        """True iff 3-way ``[router; fc1_latent; shared_up]`` packing is strictly lossless and safe."""
        return (
            routed_input is shared_input
            and getattr(moe, "router_fc1_shared_up_packed", None) is not None
            and sm103_pack_bf16_projs_enabled()
            and sm103_pack_router_fc1_enabled()
        )

    def _run_router_and_fc1_latent(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        *,
        contiguous_router: bool = False,
        contiguous_latent: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(router_logits, latent_in)`` via pre-quantized MXFP8 fc1_latent, packed GEMM, or BF16.

        Live GB300 Run ``8e375a92`` showed unfused ``fc1_latent`` MXFP8 (when ``routed_input_mxfp8``
        is ``None``) regresses CG by ``+2.2..+6.3 us/layer`` vs BF16. Gate ``fc1_latent_mxfp8``
        strictly to pre-quantized inputs (``routed_input_mxfp8 is not None``) unless the BF16
        weight was explicitly released.
        """
        packed = getattr(moe, "router_fc1_packed", None)
        if packed is not None and sm103_pack_router_fc1_enabled():
            return run_packed_router_fc1_latent(
                routed_input,
                packed,
                contiguous_router=contiguous_router,
                contiguous_latent=contiguous_latent,
                linear_fn=linear_bf16_or_ref,
            )
        router_logits = linear_bf16_or_ref(routed_input, moe.router, weight_t=moe.router_t)
        latent_in = linear_bf16_or_ref(routed_input, moe.fc1_latent, weight_t=moe.fc1_latent_t)
        return router_logits, latent_in

    def _run_moe_view(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> torch.Tensor:
        """Run latent shortcut MoE using pre-packed ``MoeLayerView`` and target collectives."""
        local_rows = routed_input.shape[0]
        shared_up_raw: torch.Tensor | None = None
        if local_rows > 0 and self._can_use_packed_router_fc1_shared_up(
            moe, routed_input, shared_input
        ):
            packed3 = moe.router_fc1_shared_up_packed
            assert packed3 is not None
            router_logits, latent_in, shared_up_raw = run_packed_router_fc1_shared_up(
                routed_input,
                packed3,
                contiguous_router=False,
                contiguous_latent=True,
                contiguous_shared_up=False,
                linear_fn=linear_bf16_or_ref,
            )
        else:
            router_logits, latent_in = self._run_router_and_fc1_latent(moe, routed_input)
        selected_experts, final_scales = sigmoid_logit_bias_routing(
            router_logits,
            moe.router_bias,
            self.topk,
            self.routed_scale,
            bias_space=self.router_bias_space,
        )
        routed_latent = self._run_moe_routed(
            moe, latent_in, selected_experts, final_scales, dp_sizes
        )
        if local_rows == 0:
            return routed_input
        return self._run_moe_tail(
            moe,
            routed_latent,
            shared_input,
            shared_up_raw=shared_up_raw,
        )

    def _should_use_sm103_cutedsl_moe(
        self,
        packed: Any,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> tuple[bool, bool]:
        """Return ``(use_cutedsl, force_cutedsl)`` for the current SM103 MoE dispatch."""
        backend = sm103_moe_backend()
        if backend == "baseline":
            return False, False
        if backend == "cutedsl":
            return True, True
        # backend == "auto": use custom SM103 CuTe-DSL W4A8 MoE on all supported SM100+/SM103
        # CUDA shapes (L=1536, E<=512, top_k<=12, inter_local % 128 == 0), falling back cleanly
        # to baseline mxfp4_clamped_relu2 on CPU or unsupported geometries.
        top_k = selected_experts.shape[1] if selected_experts.ndim == 2 else 0
        supported = (
            1 <= top_k <= _SM103_MOE_TOP_K_PAD
            and packed.num_local_experts * self.moe_ep_size <= _SM103_MOE_MAX_EXPERTS
            and is_sm103_cutedsl_moe_available(latent_in.device, packed)
        )
        return supported, False

    def _run_local_mxfp4_moe(
        self,
        prefix: str,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        *,
        prequant_x_fp8: torch.Tensor | None = None,
        prequant_x_sf: torch.Tensor | None = None,
        lamport_tail_push: dict[str, Any] | None = None,
        output: torch.Tensor | None = None,
        use_streamk: bool | None = None,
    ) -> torch.Tensor | None:
        """Execute rank-local MXFP4 clamped-ReLU2 experts for ``prefix``.

        Dispatches to the dedicated SM103 CuTe-DSL ungated W4A8 ``clamped_relu2`` kernel on
        supported SM100+/SM103 CUDA tensors by default (``sm103_layer_views``),
        with automatic fallback to baseline ``run_mxfp4_clamped_relu2_moe`` for unsupported or
        CPU shapes, and clean A/B isolation via ``sm103_layer_views|cutedsl``.
        When ``lamport_tail_push`` is supplied on supported CuTe-DSL CUDA shapes, fuses
        ``Ml5LamportTailPushKernel`` directly into ``MoeFinalizeFp32``'s epilogue (returning
        ``None`` because the sanitized partial was pushed straight into the Lamport slot!).
        Pass ``use_streamk=False`` when running on a concurrent side stream so inter-CTA Stream-K
        or full-SM grid barriers cannot spin-deadlock against ``main_stream``.
        """
        packed = self.packed_experts[prefix]
        use_cutedsl, force_cutedsl = self._should_use_sm103_cutedsl_moe(
            packed, latent_in, selected_experts
        )
        if use_cutedsl:
            return run_sm103_w4a8_clamped_relu2_moe(
                latent_in,
                packed,
                selected_experts,
                final_scales,
                clamp_value=self.activation_clamp_value,
                ep_rank=self.moe_ep_rank,
                ep_size=self.moe_ep_size,
                tp_rank=self.moe_tp_rank,
                tp_size=self.moe_tp_size,
                use_streamk=use_streamk,
                fallback_on_unsupported=not force_cutedsl,
                prequant_x_fp8=prequant_x_fp8,
                prequant_x_sf=prequant_x_sf,
                lamport_tail_push=lamport_tail_push,
                output=output,
            )
        out = run_mxfp4_clamped_relu2_moe(
            latent_in,
            packed,
            selected_experts,
            final_scales,
            clamp_value=self.activation_clamp_value,
            ep_rank=self.moe_ep_rank,
            ep_size=self.moe_ep_size,
            tp_rank=self.moe_tp_rank,
            tp_size=self.moe_tp_size,
            mapping=None,
            backend="auto",
        )
        if output is not None:
            output.copy_(out.to(output.dtype))
            return output
        return out

    def _block_entry_spec(
        self, layer: LayerView
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, bool]:
        """Return ``(read_w, norm_w, short_read_w, short_norm_w, return_raw)`` for block entry."""
        kind = layer.kind
        if kind in (BlockKind.GDP, BlockKind.MLP):
            assert layer.res_conn is not None
            return layer.res_conn.read_w, layer.norm_in, None, None, False
        if kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE):
            assert layer.mix_conn is not None and layer.moe is not None
            assert layer.moe.shortcut_read_w is not None and layer.moe.shortcut_norm is not None
            return (
                layer.mix_conn.read_w,
                layer.norm_in,
                layer.moe.shortcut_read_w,
                layer.moe.shortcut_norm,
                kind == BlockKind.ATTN_MOE,
            )
        raise ValueError(f"Unsupported block kind {kind!r} at block {layer.index}.")

    def _can_run_gdp_chunk_prefill_for_step(self, hidden: torch.Tensor) -> bool:
        """Whether GDP layers in this decoder will use the chunked prefill path on ``hidden``."""
        return (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and self.m == 3
            and self.gdp_dk == 128
            and self.gdp_dv == 64
        )

    def _prepare_indexer_step_plan(
        self,
        attn_metadata: Any,
        rows: int,
        step_args: dict[str, Any],
        device: torch.device,
    ) -> Sm103IndexerStepPlan | None:
        """Hoist SM103 logical slot coordinates once per step across all 12 full-indexer layers."""
        if self.index_topk is None or not is_sm103_indexer_8h_enabled():
            return None
        kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
        tokens_per_block = int(
            step_args.get("tokens_per_block") or getattr(kv_mgr, "tokens_per_block", 0) or 0
        )
        if tokens_per_block <= 0:
            return None
        return prepare_sm103_indexer_step_plan(
            attn_metadata,
            rows,
            tokens_per_block=tokens_per_block,
            device=device,
        )

    def _prepare_sparse_mqa_step_plan(
        self,
        attn_metadata: Any,
        rows: int,
        step_args: dict[str, Any],
        device: torch.device,
    ) -> Sm103SparseMqaStepPlan | None:
        """Hoist B4-MQA slot_mapping, request-grouping, and prefill host lengths once per step.

        Fix 1B: also hoists ``slot_mapping``, ``req_ids``, and ``(seq_lens_host, kv_lens_host)``
        for eager prefill/mixed steps so all 24 sparse-MQA layers share one slot-mapping compute
        and one host-length read (when ``ctx_step_cache`` is inactive or disabled) instead of
        re-executing ``build_sparse_mqa_slot_mapping`` and ``_resolve_host_lengths`` 24x per step.
        """
        is_pure_decode = int(step_args.get("num_ctx_tokens", 0)) == 0
        if is_pure_decode and not is_sm103_b4_sparse_mqa_decode_enabled():
            return None
        kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
        if not getattr(kv_mgr, "use_fp8_sparse_mqa", False):
            return None
        num_seqs = int(getattr(attn_metadata, "num_seqs", 0))
        if rows <= 0 or num_seqs <= 0:
            return None
        first_attn_layer = next(
            (layer.index for layer in self.layer_views if layer.kind == BlockKind.ATTN_MOE),
            None,
        )
        if first_attn_layer is None:
            return None
        from ..ops.attention.sparse_mqa_fp8 import resolve_sparse_mqa_block_table

        block_table, tokens_per_block = resolve_sparse_mqa_block_table(
            attn_metadata,
            layer_idx=first_attn_layer,
            kv_cache_manager=kv_mgr,
            num_seqs=num_seqs,
        )
        seq_lens_dev, kv_lens_dev = _resolve_step_lengths(attn_metadata, num_seqs, device)
        if is_pure_decode:
            verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
            uniform_w = (
                verify_width if (verify_width > 0 and verify_width * num_seqs == rows) else None
            )
            return prepare_sm103_sparse_mqa_step_plan(
                block_table,
                seq_lens_dev,
                kv_lens_dev,
                tokens_per_block=tokens_per_block,
                num_tokens=rows,
                is_pure_decode=True,
                uniform_width=uniform_w,
            )
        seq_host_list, kv_host_list = _resolve_host_lengths(
            attn_metadata, num_seqs, seq_lens_dev, kv_lens_dev
        )
        return prepare_sm103_sparse_mqa_step_plan(
            block_table,
            seq_lens_dev,
            kv_lens_dev,
            tokens_per_block=tokens_per_block,
            num_tokens=rows,
            is_pure_decode=False,
            uniform_width=None,
            seq_lens_host=tuple(seq_host_list),
            kv_lens_host=tuple(kv_host_list),
        )

    def _wide_init_entry(
        self,
        hidden: torch.Tensor,
        read_w: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        short_read_w: torch.Tensor | None,
        short_norm_w: torch.Tensor | None,
        return_raw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run block-0 wide-residual init + RMSNorm."""
        from .kernels.wide_residual import fused_wide_init_and_read_rmsnorm

        return fused_wide_init_and_read_rmsnorm(
            hidden,
            self.streams,
            read_w,
            norm_w,
            self.eps,
            short_read_w=short_read_w,
            short_norm_w=short_norm_w,
            return_raw=return_raw,
        )

    def _wide_write_read_entry(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        write_w: torch.Tensor,
        retain_w: torch.Tensor,
        next_r: torch.Tensor,
        next_n: torch.Tensor,
        *,
        short_read_w: torch.Tensor | None = None,
        short_norm_w: torch.Tensor | None = None,
        return_raw: bool = False,
        write_streams: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run wide-residual write + next RMSNorm."""
        from .kernels.wide_residual import fused_wide_write_and_read_rmsnorm

        return fused_wide_write_and_read_rmsnorm(
            streams,
            update,
            write_w,
            retain_w,
            next_r,
            next_n,
            self.eps,
            short_read_w=short_read_w,
            short_norm_w=short_norm_w,
            return_raw=return_raw,
            write_streams=write_streams,
        )

    def _run_shortcut_moe_block(
        self,
        layer: LayerView,
        streams: torch.Tensor,
        x_norm: torch.Tensor,
        x_raw: torch.Tensor | None,
        shortcut_input: torch.Tensor,
        step_args: dict[str, Any],
        gdp_step: Sm103GdpStep,
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor,
        max_kv_len: int,
        last_topk_indices: torch.Tensor | None,
        indexer_step_plan: Sm103IndexerStepPlan | None = None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
        ctx_step_cache: Sm103CtxStepCache | None = None,
        dp_sizes: list[int] | None,
        next_r: torch.Tensor,
        next_n: torch.Tensor,
        next_sr: torch.Tensor | None,
        next_sn: torch.Tensor | None,
        next_raw: bool,
        is_last: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Execute one Position-1 shortcut MoE block (``ATTN_MOE`` or ``GDP_MOE``)."""
        assert layer.mix_conn is not None and layer.moe_conn is not None
        assert layer.moe is not None
        moe = layer.moe
        if layer.kind == BlockKind.ATTN_MOE:
            assert layer.attn is not None and x_raw is not None
            shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
            mix_out, last_topk_indices = self._run_attention_view(
                layer.index,
                layer.attn,
                x_norm,
                x_raw,
                step_args,
                attn_metadata,
                requests=requests,
                max_kv_len=max_kv_len,
                shared_topk_indices=shared_idx,
                indexer_step_plan=indexer_step_plan,
                mqa_step_plan=mqa_step_plan,
                ctx_step_cache=ctx_step_cache,
            )
        else:
            assert layer.gdp is not None
            mix_out = self._run_gdp_view(
                layer.index,
                layer.gdp,
                x_norm,
                gdp_step,
                attn_metadata,
            )
        # Fuse mix_conn.write + moe_conn.read + pre_moe_norm (+ MXFP8 quant for shared_up).
        streams, shared_input, _, _, shared_mx = self._wide_write_read_entry(
            streams,
            mix_out,
            layer.mix_conn.write_w,
            layer.mix_conn.retain_w,
            layer.moe_conn.read_w,
            moe.pre_moe_norm,
        )
        moe_out = self._run_moe_view(
            moe,
            shortcut_input,
            shared_input,
            dp_sizes,
        )
        # Fuse moe_conn.write + next block's entry read + RMSNorm (+ MXFP8 quant when active).
        streams, next_x_norm, next_x_raw, next_shortcut = self._wide_write_read_entry(
            streams,
            moe_out,
            layer.moe_conn.write_w,
            layer.moe_conn.retain_w,
            next_r,
            next_n,
            short_read_w=next_sr,
            short_norm_w=next_sn,
            return_raw=next_raw,
            write_streams=not is_last,
        )
        return streams, next_x_norm, next_x_raw, next_shortcut, last_topk_indices

    def _run_blocks(
        self,
        hidden: torch.Tensor,
        attn_metadata: AttentionMetadata,
        *,
        is_decode: bool,
        all_rank_num_tokens: Sequence[int] | None,
    ) -> torch.Tensor:
        """Execute all folded wide-residual blocks with boundary-fused wide-residual + RMSNorm."""
        from .kernels.wide_residual import fused_wide_read_rmsnorm

        rows = hidden.shape[0]
        if self._validate_step_contract:
            self.validate_attention_metadata(attn_metadata, rows)

        self._derive_first_step(attn_metadata, hidden.device)
        dp_sizes = self._dp_sizes(all_rank_num_tokens, rows) if self.attn_dp else None
        peer_active = self.attn_dp and any(dp_sizes or ())

        out_dtype = hidden.dtype
        views = self.layer_views
        num_blocks = len(views)
        assert self.readout_w is not None
        final_norm_w = self.w["final_norm"]

        if rows == 0:
            for layer in views:
                if layer.kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE) and peer_active:
                    assert layer.moe is not None
                    self._run_moe_view(layer.moe, hidden, hidden, dp_sizes)
            return hidden

        step_args = attention_step_args(attn_metadata, decode=is_decode, n_rows=rows)
        gdp_step = (
            prepare_sm103_gdp_step(attn_metadata, rows)
            if self._can_run_gdp_chunk_prefill_for_step(hidden)
            else (
                prepare_sm103_gdp_step(attn_metadata, rows, allow_midchunk_plan=False)
                if prepare_sm103_gdp_step is _DEFAULT_PREPARE_SM103_GDP_STEP
                else prepare_sm103_gdp_step(attn_metadata, rows)
            )
        )
        ctx_step_cache = (
            None
            if is_decode
            else prepare_sm103_ctx_step_cache(attn_metadata, rows, step_args, hidden.device)
        )
        indexer_step_plan = self._prepare_indexer_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        mqa_step_plan = self._prepare_sparse_mqa_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        # SM103 Component B + #5 Component C: reuse hoisted step request IDs & max_kv_len without
        # redundant _prepare_attention_requests(arange + repeat_interleave) micro-launches!
        if ctx_step_cache is not None:
            requests, max_kv_len = ctx_step_cache.req_ids_i32, ctx_step_cache.max_kv_len
        elif mqa_step_plan is not None:
            num_seqs = int(getattr(attn_metadata, "num_seqs", 0) or 0)
            kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
            max_kv_len = (
                fast_max_kv_len_host(kv_host, num_seqs, rows)
                if sm103_dep_fast_step_prep_enabled()
                else (
                    int(kv_host[:num_seqs].max().item())
                    if kv_host is not None and num_seqs > 0
                    else rows
                )
            )
            requests = mqa_step_plan.req_ids
        else:
            requests, max_kv_len = self._prepare_attention_requests(
                attn_metadata, rows, hidden.device
            )
        last_topk_indices: torch.Tensor | None = None

        if num_blocks == 0:
            streams = hidden.float().unsqueeze(1).expand(-1, self.streams, -1).contiguous()
            out_final, _ = fused_wide_read_rmsnorm(
                streams, self.readout_w, final_norm_w, self.eps, out_dtype=out_dtype
            )
            return out_final

        # Block 0 entry: fuse streams init + block 0 read + RMSNorm (+ MXFP8 quant when active).
        r0, n0, sr0, sn0, raw0 = self._block_entry_spec(views[0])
        streams, x_norm, x_raw, shortcut_input = self._wide_init_entry(
            hidden,
            r0,
            n0,
            short_read_w=sr0,
            short_norm_w=sn0,
            return_raw=raw0,
        )

        final_out: torch.Tensor | None = None
        for idx, layer in enumerate(views):
            kind = layer.kind
            is_last = idx + 1 == num_blocks
            if is_last:
                next_r, next_n, next_sr, next_sn, next_raw = (
                    self.readout_w,
                    final_norm_w,
                    None,
                    None,
                    False,
                )
            else:
                next_r, next_n, next_sr, next_sn, next_raw = self._block_entry_spec(views[idx + 1])

            if kind == BlockKind.GDP:
                assert layer.res_conn is not None and layer.gdp is not None
                update = self._run_gdp_view(
                    layer.index,
                    layer.gdp,
                    x_norm,
                    gdp_step,
                    attn_metadata,
                )
                streams, x_norm, x_raw, shortcut_input = self._wide_write_read_entry(
                    streams,
                    update,
                    layer.res_conn.write_w,
                    layer.res_conn.retain_w,
                    next_r,
                    next_n,
                    short_read_w=next_sr,
                    short_norm_w=next_sn,
                    return_raw=next_raw,
                    write_streams=not is_last,
                )
                if is_last:
                    final_out = x_norm
            elif kind == BlockKind.MLP:
                assert layer.res_conn is not None
                assert layer.mlp_up is not None and layer.mlp_down is not None
                up_raw = linear_bf16_or_ref(
                    x_norm,
                    layer.mlp_up,
                    weight_t=layer.mlp_up_t,
                )
                up = clamped_relu2(up_raw, clamp_value=self.activation_clamp_value)
                update = self._reduce_mixer(
                    linear_bf16_or_ref(up, layer.mlp_down, weight_t=layer.mlp_down_t)
                )
                streams, x_norm, x_raw, shortcut_input = self._wide_write_read_entry(
                    streams,
                    update,
                    layer.res_conn.write_w,
                    layer.res_conn.retain_w,
                    next_r,
                    next_n,
                    short_read_w=next_sr,
                    short_norm_w=next_sn,
                    return_raw=next_raw,
                    write_streams=not is_last,
                )
                if is_last:
                    final_out = x_norm
            elif kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE):
                assert shortcut_input is not None
                streams, x_norm, x_raw, shortcut_input, last_topk_indices = (
                    self._run_shortcut_moe_block(
                        layer,
                        streams,
                        x_norm,
                        x_raw,
                        shortcut_input,
                        step_args,
                        gdp_step,
                        attn_metadata,
                        requests=requests,
                        max_kv_len=max_kv_len,
                        last_topk_indices=last_topk_indices,
                        indexer_step_plan=indexer_step_plan,
                        mqa_step_plan=mqa_step_plan,
                        ctx_step_cache=ctx_step_cache,
                        dp_sizes=dp_sizes,
                        next_r=next_r,
                        next_n=next_n,
                        next_sr=next_sr,
                        next_sn=next_sn,
                        next_raw=next_raw,
                        is_last=is_last,
                    )
                )
                if is_last:
                    final_out = x_norm
            else:
                raise ValueError(f"Unsupported block kind {kind!r} at block {layer.index}.")

        assert final_out is not None
        return final_out

    def validate_attention_metadata(self, attn_metadata: Any, rows: int) -> None:
        """Validate step attention metadata invariants when ``TRTLLM_MODELING_V2_VALIDATE=1``."""
        if attn_metadata is None:
            raise ValueError("attn_metadata must not be None")

        required = ("num_seqs", "num_contexts", "num_ctx_tokens", "max_seq_len")
        missing = [name for name in required if getattr(attn_metadata, name, None) is None]
        if missing:
            raise ValueError(f"attn_metadata missing required fields: {', '.join(missing)}")

        num_seqs = int(attn_metadata.num_seqs)
        num_contexts = int(attn_metadata.num_contexts)
        num_ctx_tokens = int(attn_metadata.num_ctx_tokens)
        max_seq_len = int(attn_metadata.max_seq_len)

        if num_seqs < 0 or num_contexts < 0 or num_contexts > num_seqs:
            raise ValueError(
                f"Invalid batch counts: num_contexts={num_contexts}, num_seqs={num_seqs}"
            )
        if num_ctx_tokens < 0 or num_ctx_tokens > rows:
            raise ValueError(
                f"Invalid context token count: num_ctx_tokens={num_ctx_tokens}, rows={rows}"
            )
        if rows > 0 and num_seqs == 0:
            raise ValueError(f"Non-empty step has rows={rows} with num_seqs=0")
        if rows > 0 and max_seq_len <= 0:
            raise ValueError(f"attn_metadata.max_seq_len must be positive; got {max_seq_len}")

        num_gens = num_seqs - num_contexts
        gen_tokens = rows - num_ctx_tokens
        if num_gens == 0 and gen_tokens != 0:
            raise ValueError(
                f"Context-only batch has rows={rows} != num_ctx_tokens={num_ctx_tokens}"
            )
        if num_gens > 0 and gen_tokens <= 0:
            raise ValueError(
                f"Batch has {num_gens} generation sequences but only {gen_tokens} generation tokens"
            )

        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if rows > 0 and not capturing:
            seq_raw = getattr(attn_metadata, "seq_lens", None)
            if seq_raw is None:
                seq_raw = getattr(attn_metadata, "prompt_lens", None)
            seq_list: list[int] | None = None
            if isinstance(seq_raw, torch.Tensor) and seq_raw.device.type == "cpu":
                if seq_raw.numel() < num_seqs:
                    raise ValueError(
                        f"attn_metadata.seq_lens has {seq_raw.numel()} entries for num_seqs={num_seqs}"
                    )
                seq_list = [int(v) for v in seq_raw[:num_seqs].tolist()]
            elif seq_raw is not None and not isinstance(seq_raw, torch.Tensor):
                if len(seq_raw) < num_seqs:
                    raise ValueError(
                        f"attn_metadata.seq_lens has {len(seq_raw)} entries for num_seqs={num_seqs}"
                    )
                seq_list = [int(v) for v in seq_raw[:num_seqs]]
            if seq_list is not None:
                if any(v < 0 for v in seq_list):
                    raise ValueError(f"attn_metadata.seq_lens contains negative length: {seq_list}")
                if sum(seq_list) != rows:
                    raise ValueError(
                        f"sum(attn_metadata.seq_lens[:{num_seqs}])={sum(seq_list)} != rows={rows}"
                    )

            kv_raw = getattr(attn_metadata, "kv_lens_runtime", None)
            if kv_raw is None:
                kv_raw = getattr(attn_metadata, "kv_lens", None)
            kv_list: list[int] | None = None
            if isinstance(kv_raw, torch.Tensor) and kv_raw.device.type == "cpu":
                if kv_raw.numel() < num_seqs:
                    raise ValueError(
                        f"attn_metadata.kv_lens has {kv_raw.numel()} entries for num_seqs={num_seqs}"
                    )
                kv_list = [int(v) for v in kv_raw[:num_seqs].tolist()]
            elif kv_raw is not None and not isinstance(kv_raw, torch.Tensor):
                if len(kv_raw) < num_seqs:
                    raise ValueError(
                        f"attn_metadata.kv_lens has {len(kv_raw)} entries for num_seqs={num_seqs}"
                    )
                kv_list = [int(v) for v in kv_raw[:num_seqs]]
            if kv_list is not None:
                if any(v <= 0 or v > max_seq_len for v in kv_list):
                    raise ValueError(
                        f"attn_metadata.kv_lens out of range (0, {max_seq_len}]: {kv_list}"
                    )
                if seq_list is not None and any(kv < sl for kv, sl in zip(kv_list, seq_list)):
                    raise ValueError(
                        f"attn_metadata.kv_lens {kv_list} has entry smaller than seq_lens {seq_list}"
                    )

        if self.index_topk is not None:
            if self.index_topk <= 0 or self.index_topk % 4 != 0:
                raise ValueError(
                    f"Sparse attention requires positive index_topk divisible by 4; got {self.index_topk}"
                )
            meta_topk = getattr(attn_metadata, "num_sparse_topk", None)
            if meta_topk is not None and int(meta_topk) > 0 and int(meta_topk) != self.index_topk:
                raise ValueError(
                    f"attn_metadata.num_sparse_topk ({meta_topk}) != model index_topk ({self.index_topk})"
                )

        if rows == 0:
            return

        kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
        if kv_mgr is None:
            raise ValueError("attn_metadata.kv_cache_manager must not be None for non-empty steps")

        index_scales = getattr(kv_mgr, "index_scales", None)
        if isinstance(index_scales, Mapping):
            for layer_key, scale in index_scales.items():
                if int(scale) <= 0:
                    raise ValueError(
                        f"kv_cache_manager.index_scales[{layer_key!r}] must be positive; got {scale}"
                    )
        elif index_scales is not None:
            for idx_pos, scale in enumerate(index_scales):
                if int(scale) <= 0:
                    raise ValueError(
                        f"kv_cache_manager.index_scales[{idx_pos}] must be positive; got {scale}"
                    )

        use_fp8 = bool(getattr(kv_mgr, "use_fp8_sparse_mqa", False))
        attn_layers = [i for i, k in enumerate(self.kinds) if k == BlockKind.ATTN_MOE]
        if use_fp8:
            if not hasattr(kv_mgr, "get_sparse_mqa_fp8_kv_buffer"):
                raise ValueError(
                    "FP8 sparse-MQA kv_cache_manager must provide get_sparse_mqa_fp8_kv_buffer"
                )
            for layer_idx in attn_layers:
                buf = kv_mgr.get_sparse_mqa_fp8_kv_buffer(layer_idx)
                if (
                    buf is None
                    or buf.ndim != 3
                    or buf.dtype != torch.uint8
                    or buf.shape[2] != _FP8_ROW_BYTES
                ):
                    raise ValueError(
                        f"Layer {layer_idx} FP8 sparse-MQA KV buffer must be 3D uint8 "
                        f"[..., {_FP8_ROW_BYTES}]; got "
                        f"{None if buf is None else (buf.dtype, tuple(buf.shape))}"
                    )
            if (
                self.mtp_enabled
                and kv_mgr.get_sparse_mqa_fp8_kv_buffer(self.num_layers) is not None
            ):
                raise ValueError(
                    f"MTP layer {self.num_layers} must use BF16 KV cache, not FP8 sparse-MQA buffer"
                )
        else:
            if getattr(kv_mgr, "layer_offsets", None) is None:
                raise ValueError("BF16 kv_cache_manager must provide layer_offsets")
            if getattr(attn_metadata, "kv_cache_block_offsets", None) is None:
                raise ValueError("BF16 attention requires attn_metadata.kv_cache_block_offsets")
            if getattr(attn_metadata, "host_kv_cache_pool_mapping", None) is None:
                raise ValueError("BF16 attention requires attn_metadata.host_kv_cache_pool_mapping")

        if self.index_topk is not None:
            full_indexer_layers = [i for i in attn_layers if self.index_sharing[i] == "full"]
            if full_indexer_layers and hasattr(kv_mgr, "get_index_k_buffers"):
                first_idx = full_indexer_layers[0]
                k_buf, k_scales = kv_mgr.get_index_k_buffers(first_idx)
                if k_buf is None:
                    raise ValueError(f"Indexer layer {first_idx} missing index K cache buffer")
                if k_scales is None:
                    if (
                        k_buf.dtype != torch.uint8
                        or k_buf.shape[-1] != INDEXER_CACHE_BYTES_PER_TOKEN
                    ):
                        raise ValueError(
                            f"Fused indexer K cache at layer {first_idx} must be uint8 with "
                            f"last dim {INDEXER_CACHE_BYTES_PER_TOKEN}; got "
                            f"{k_buf.dtype} {tuple(k_buf.shape)}"
                        )
                else:
                    if (
                        k_buf.dtype != torch.float8_e4m3fn
                        or k_buf.shape[-1] != self.index_head_dim
                        or k_scales.dtype != torch.float32
                    ):
                        raise ValueError(
                            f"Separate indexer K cache at layer {first_idx} must be "
                            f"(float8_e4m3fn [..., {self.index_head_dim}], float32); got "
                            f"({k_buf.dtype} {tuple(k_buf.shape)}, {k_scales.dtype} {tuple(k_scales.shape)})"
                        )

        if any(k in (BlockKind.GDP, BlockKind.GDP_MOE) for k in self.kinds):
            mamba_meta = getattr(attn_metadata, "mamba_metadata", None)
            state_indices = getattr(mamba_meta, "state_indices", None)
            if state_indices is None or len(state_indices) < num_seqs:
                raise ValueError(
                    f"GDP layers require attn_metadata.mamba_metadata.state_indices "
                    f"with at least {num_seqs} entries"
                )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Select ``DecodeTarget`` or ``PrefillTarget`` and execute the step."""
        target = self._select_target(attn_metadata)
        return target.forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


def _sm103_key_exchange_max_rows(model_config: Any, spec_config: Any) -> int:
    """Compute bounded ``max_rows`` for ``create_tp_key_exchange`` (matching ``modeling_speculative``)."""
    max_rows = int(getattr(model_config, "max_num_tokens", None) or 512)
    max_batch_size = getattr(spec_config, "_max_batch_size", None)
    if max_batch_size is None:
        max_batch_size = getattr(model_config, "max_batch_size", None)
    if max_batch_size is not None and int(max_batch_size) > 0:
        tokens_per_gen_step = getattr(spec_config, "tokens_per_gen_step", None)
        if tokens_per_gen_step is None:
            num_nextn = int(getattr(spec_config, "num_nextn_predict_layers", 0) or 0)
            tokens_per_gen_step = max(1, num_nextn + 1)
        max_rows = min(max_rows, int(max_batch_size) * int(tokens_per_gen_step))
    return max(1, max_rows)


class _Sm103RuntimeHooksDescriptor:
    """Non-data descriptor returning a ``RuntimeHooks`` instance on BOTH class and instance access.

    Ensures ``class_runtime_hooks(Sm103BaseForCausalLM)`` (which inspects
    ``getattr(cls, 'runtime_hooks')`` on the class) receives an actual ``RuntimeHooks`` instance
    rather than a ``property`` object, while still resolving ``sm103_layer_views``
    and ``sm103_layer_views`` dynamically at access/instantiation time.
    """

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        del objtype
        if obj is None:
            return get_sm103_runtime_hooks()
        hooks = obj.__dict__.get("_runtime_hooks")
        if hooks is None:
            hooks = get_sm103_runtime_hooks()
            obj.__dict__["_runtime_hooks"] = hooks
        return hooks


class Sm103BaseForCausalLM(DecoderModelForCausalLM):
    """Shared SM103 CausalLM shell providing FP32 logits, repeated MTP, and V2 hooks."""

    decoder_cls: type[Sm103BaseDecoder]
    spec_worker_cls: type[Any] | None = None
    moe_impls_honored: frozenset[str] = frozenset()
    draft_moe_impls_honored: frozenset[str] = frozenset()
    resets_recurrent_state_in_context = True
    supports_periodic_conversation_snapshots = True
    # Engine-level spec_decode_fast_paths stays False (prevents unwanted steady_mtp +
    # sharded-temperature graph activation without Mamba steady prepare / plain LogitsProcessor);
    # worker-level fast paths (step0_epilogue + zero-concat input_ids + token_buffer) are opted
    # into via sm103_layer_views directly on worker_cls(...).
    spec_decode_fast_paths: bool = False
    runtime_hooks = _Sm103RuntimeHooksDescriptor()

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        del pretrained_config
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        del pretrained_config
        return True

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> str:
        del pretrained_config
        return "PYTHON"

    @staticmethod
    def get_num_mtp_layers(pretrained_config: Any) -> int | None:
        num_layers = getattr(pretrained_config, "mtp_num_hidden_layers", None)
        if num_layers is None:
            num_layers = getattr(pretrained_config, "num_nextn_predict_layers", None)
        if (
            num_layers is not None
            and num_layers > 0
            and getattr(pretrained_config, "mtp_use_repeated_layer", False)
        ):
            return 1
        return None

    def __init__(self, model_config: Any) -> None:
        cfg = model_config.pretrained_config
        if not isinstance(cfg, Mistral5FlashConfig) and hasattr(cfg, "text_config"):
            cfg = cfg.text_config
            model_config.pretrained_config = cfg
        super().__init__(
            self.decoder_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        if getattr(cfg, "unemb_logits_in_fp32", True):
            self.logits_processor = Sm103Fp32LogitsProcessor()
            if getattr(self, "lm_head", None) is not None and hasattr(self.lm_head, "output_dtype"):
                self.lm_head.output_dtype = torch.float32

        self.draft_model = None
        self.spec_worker = None
        if self.model.mtp_enabled:
            from tensorrt_llm._torch.speculative import (
                get_spec_worker,
                should_use_separate_draft_kv_cache,
            )

            from .mtp import Sm103DraftModel, Sm103MTPEagleWorker, sm103_spec_fast_paths_enabled

            spec = model_config.spec_config
            self.draft_model = Sm103DraftModel(self.model, self.lm_head, self.logits_processor)
            use_sep_kv = should_use_separate_draft_kv_cache(spec)
            spec_mode = getattr(spec, "spec_dec_mode", None)
            is_linear_mtp_eagle = (
                spec_mode is not None
                and hasattr(spec_mode, "is_mtp_eagle_one_model")
                and spec_mode.is_mtp_eagle_one_model()
                and not getattr(spec, "use_dynamic_tree", False)
            )
            if is_linear_mtp_eagle:
                mapping = model_config.mapping
                key_exchange = None
                if (
                    mapping is not None
                    and getattr(mapping, "tp_size", 1) > 1
                    and not getattr(mapping, "enable_attention_dp", False)
                    and not mapping.has_pp()
                    and getattr(mapping, "cp_size", 1) == 1
                    and torch.cuda.is_available()
                ):
                    from tensorrt_llm._torch.distributed import ll_exchange

                    max_rows = _sm103_key_exchange_max_rows(model_config, spec)
                    key_exchange = ll_exchange.create_tp_key_exchange(mapping, max_rows)
                worker_cls = (
                    self.spec_worker_cls
                    if self.spec_worker_cls is not None
                    else Sm103MTPEagleWorker
                )
                self.spec_worker = worker_cls(
                    spec,
                    model_config,
                    use_sep_kv,
                    mapping=mapping,
                    key_exchange=key_exchange,
                    spec_decode_fast_paths=sm103_spec_fast_paths_enabled(),
                )
                from tensorrt_llm._torch.speculative.vocab_parallel import (
                    is_vocab_sharded_lm_head,
                    vocab_parallel_argmax_enabled,
                )

                if (
                    vocab_parallel_argmax_enabled()
                    and mapping is not None
                    and not mapping.has_pp()
                    and getattr(mapping, "cp_size", 1) == 1
                    and is_vocab_sharded_lm_head(self.lm_head)
                ):
                    self.spec_worker.enable_vocab_parallel_argmax(self.lm_head, key_exchange)
                self.spec_worker.set_draft_model(self.draft_model)
                self.spec_worker.set_target_model(self)
            else:
                self.spec_worker = get_spec_worker(
                    spec,
                    model_config,
                    model_config.mapping,
                    use_separate_draft_kv_cache=use_sep_kv,
                )

    def _build_mxfp8_draft_head_for_tep(self) -> None:
        """Instantiate or clear ``MXFP8DraftHead`` on TEP ``Sm103MTPEagleWorker``.

        Target BF16 ``self.lm_head`` stays 100% untouched (zero accuracy/GSM8K/Passkey impact).
        Skipped cleanly on DEP (``mapping.enable_attention_dp=True``), non-MTP-Eagle workers,
        unsupported shapes, non-CUDA weights, or when ``sm103_layer_views``.
        """
        worker = self.spec_worker
        if worker is None or not getattr(worker, "is_mtp_eagle", False):
            return
        mapping = getattr(self.model_config, "mapping", None)
        if mapping is not None and getattr(mapping, "enable_attention_dp", False):
            # DEP manages its own ADP draft head (Ml5AdpDraftHead); never touch worker.draft_head.
            return
        if not sm103_mxfp8_draft_head_enabled():
            if getattr(worker, "draft_head", None) is not None and (
                type(worker.draft_head).__name__ in ("MXFP8DraftHead", "Sm103MXFP8DraftHead")
            ):
                worker.draft_head = None
            return
        draft_lm_head = getattr(self.draft_model, "lm_head", None)
        lm_head = self.lm_head if draft_lm_head is None else draft_lm_head
        weight = getattr(lm_head, "weight", None)
        if (
            weight is None
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or not torch.cuda.is_available()
        ):
            return
        tp_size = int(getattr(lm_head, "tp_size", getattr(mapping, "tp_size", 1)))
        local_vocab = int(getattr(lm_head, "out_features", weight.shape[0]))
        num_embeddings = int(getattr(lm_head, "num_embeddings", local_vocab * tp_size))
        hidden_size = int(weight.shape[1])
        if not sm103_mxfp8_draft_head_shape_supported(
            num_embeddings, hidden_size, tp_size, local_vocab=local_vocab
        ):
            return
        # Ensure MTP shared_head applies no extra preprocessing before LM head projection.
        mtp_layers = getattr(self.draft_model, "mtp_layers", None)
        if mtp_layers and not all(
            getattr(getattr(layer, "shared_head", None), "plain_lm_head_projection", False)
            for layer in mtp_layers
        ):
            return
        try:
            from tensorrt_llm._torch.modules.mxfp8_draft_head import build_mxfp8_draft_head
        except Exception:
            return
        # Rebuild idempotently from current BF16 weights (supports weight refit / reload),
        # wrapping in Sm103MXFP8DraftHead to avoid P0 SMEM overflow at K=5632, M in [9..16].
        # Also ensure worker.key_exchange is wrapped with SM103 Component A fast PTX exchange
        # when enabled (and unwrapped cleanly if sm103_layer_views).
        worker.draft_head = None
        built = build_mxfp8_draft_head(
            lm_head,
            mapping,
            getattr(worker, "key_exchange", None),
        )
        worker.draft_head = Sm103MXFP8DraftHead(built) if built is not None else None

    def _prewarm_mxfp8_and_fused_heads(
        self,
        max_num_tokens: int | None = None,
        *,
        verify_batches: bool = True,
    ) -> int:
        """Pre-compile reachable MXFP8 draft & BF16 fused target argmax buckets outside capture."""
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return 0
        worker = self.spec_worker
        if worker is None:
            return 0
        mapping = getattr(self.model_config, "mapping", None)
        if mapping is not None and not mapping.is_last_pp_rank():
            return 0
        compiled = 0
        spec = getattr(self.model_config, "spec_config", None)
        max_batch = getattr(spec, "_max_batch_size", None)
        if max_batch is None:
            max_batch = getattr(self.model_config, "max_batch_size", None)
        if max_num_tokens is None:
            max_num_tokens = _sm103_key_exchange_max_rows(self.model_config, spec)
        max_requests = min(int(max_num_tokens), int(max_batch or max_num_tokens))
        draft_head = getattr(worker, "draft_head", None)
        if draft_head is not None and hasattr(draft_head, "prewarm_fused_gemm"):
            try:
                compiled += int(draft_head.prewarm_fused_gemm(max_requests))
            except Exception as exc:
                logger.warning(
                    "SM103 MXFP8DraftHead persistent GEMM prewarm skipped: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        if verify_batches and hasattr(worker, "prewarm_fused_heads"):
            try:
                compiled += int(
                    worker.prewarm_fused_heads(
                        self.lm_head,
                        int(max_num_tokens),
                        max_requests=max_requests,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "SM103 fused target argmax prewarm skipped: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        return compiled

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """Engine warmup hook (``warmup.py:_prewarm_model_decode_kernels``) for SM103 heads."""
        return self._prewarm_mxfp8_and_fused_heads(
            max_num_tokens=max_num_tokens,
            verify_batches=verify_batches,
        )

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if self.spec_worker is not None:
            if hasattr(self.spec_worker, "cache_derived_state"):
                self.spec_worker.cache_derived_state()
            if self.draft_model is not None and hasattr(self.spec_worker, "build_fused_draft_head"):
                self.spec_worker.build_fused_draft_head(self.draft_model)
            self._build_mxfp8_draft_head_for_tep()

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load_weights()
        # Reserve fused key workspaces and pre-compile reachable buckets once weights are on CUDA
        # so CUDA graph capture never hits a lazy compile or dynamic allocation.
        if (
            self.spec_worker is not None
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            mapping = getattr(self.model_config, "mapping", None)
            if mapping is None or not getattr(mapping, "enable_attention_dp", False):
                if getattr(self.spec_worker, "draft_head", None) is None:
                    self._build_mxfp8_draft_head_for_tep()
                if sm103_mxfp8_draft_head_enabled() or sm103_fused_target_argmax_enabled():
                    self._prewarm_mxfp8_and_fused_heads()

    @property
    def samples_from_vocab_shards(self) -> bool:
        return bool(
            self.spec_worker is not None
            and getattr(self.spec_worker, "samples_from_vocab_shards", False)
        )

    @property
    def spec_samples_sharded_temperature(self) -> bool:
        return bool(
            self.spec_worker is not None
            and getattr(self.spec_worker, "samples_sharded_temperature", False)
            and isinstance(self.logits_processor, Sm103Fp32LogitsProcessor)
        )

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.spec_worker is not None and self.spec_worker.set_guided_decoder(guided_decoder)

    @staticmethod
    def _gather_verify_hidden(
        hidden: torch.Tensor, attn_metadata: Any, spec_metadata: Any
    ) -> torch.Tensor:
        """Select verification hidden rows, skipping identity gather on pure-decode verify steps.

        Shared by both TEP (``Sm103BaseForCausalLM.forward``) and DEP
        (``Mistral5FlashMxfp4Sm103DepForCausalLM.forward``) so ``RuntimeHooks.skip_verify_row_gather``
        avoids the redundant ``hidden[gather_ids]`` copy on every pure-decode verify step.
        """
        if hidden.shape[0] == 0:
            return hidden
        gather_ids = getattr(spec_metadata, "gather_ids", None)
        if (
            getattr(spec_metadata, "skip_verify_row_gather", False)
            and getattr(attn_metadata, "num_contexts", None) == 0
            and gather_ids is not None
            and gather_ids.shape[0] == hidden.shape[0]
        ):
            # Generation-only verify step verifies every row in order (RuntimeHooks.skip_verify_row_gather).
            return hidden
        return hidden[gather_ids]

    def _maybe_run_post_prefill_spec_barrier(self, attn_metadata: Any) -> bool:
        """Fix 1A v2: capture-guarded pure-CPU TP host barrier right after eager prefill + spec_worker."""
        core = getattr(self, "model", None)
        if core is None or bool(getattr(core, "attn_dp", False)):
            return False
        if int(getattr(core, "tp_size", 1)) <= 1:
            return False
        if not post_prefill_spec_barrier_enabled():
            return False
        if not _is_eager_prefill_step(attn_metadata):
            return False
        if _is_cuda_stream_capturing():
            return False
        return _run_post_prefill_spec_tp_host_barrier(self)

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if self.spec_worker is None:
            result = super().forward(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                return_context_logits,
                spec_metadata,
                lora_params,
                **kwargs,
            )
            self._maybe_run_post_prefill_spec_barrier(attn_metadata)
            return result
        if spec_metadata is None:
            raise ValueError("MTP requires speculative decoding metadata.")
        hidden = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        gathered_hidden = self._gather_verify_hidden(hidden, attn_metadata, spec_metadata)
        if hasattr(self.spec_worker, "target_logits"):
            logits = self.spec_worker.target_logits(
                gathered_hidden,
                self.lm_head,
                self.logits_processor,
                attn_metadata,
                spec_metadata,
                self.draft_model,
            )
        else:
            logits = self.logits_processor(gathered_hidden, self.lm_head, attn_metadata, True)
        result = self.spec_worker(
            input_ids=input_ids if input_ids is not None else raw_input_ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )
        # Fix 1A v2 (solves GB300 validation root cause; verified -3.595 ms / -39.1% TP4 TTST p50 in
        # GB300 validation): align all TP ranks' host threads via a pure-CPU barrier RIGHT AFTER
        # target_logits + 3 eager MTP draft steps in spec_worker so cross-rank eager prefill+MTP
        # CPU skew cannot leak into first-decode (`d1`) CUDA-graph launch skew and Layer-0 Lamport
        # spin! Strictly skipped on pure decode, capture, tp_size <= 1, ADP (DEP), or
        # sm103_layer_views.
        self._maybe_run_post_prefill_spec_barrier(attn_metadata)
        return result
