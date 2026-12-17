# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/qwen3_next.py
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import math
import os
import weakref
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple, cast

import torch
import triton
import triton.language as tl
from torch import nn
from transformers import Qwen3NextConfig

from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modules.fla.flashinfer_cached_replay import flashinfer_cached_replay_update
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import chunk_gated_delta_rule_indexed_direct
from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update
from tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent import (
    _can_use_flashinfer_gdn_verify,
    _flashinfer_gdn_verify,
    flashinfer_gdn_decode_direct_available,
    flashinfer_gdn_decode_t1,
    fused_sigmoid_gating_delta_rule_update,
)
from tensorrt_llm._torch.modules.fla.utils import tensor_cache
from tensorrt_llm._utils import (
    is_flashinfer_gdn_decode_supported_arch,
    is_flashinfer_gdn_prefill_supported_arch,
    is_sm_100f,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...attention.backends import AttentionMetadata
from ...autotuner import AutoTuner
from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from ...distributed import AllReduceParams
from ...model_config import ModelConfig
from ...pyexecutor import device_copy
from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ...pyexecutor.kv_cache.mamba_cache_manager.common import _stack_state_views
from ...speculative import SpecMetadata
from ...utils import (
    EventType,
    Fp8PerTokenQuantizedTensor,
    get_model_extra_attrs,
    is_gdn_replay_enabled,
    is_torch_compiling,
)
from ..fla.gdn_metadata import GDNMambaMetadata, InforwardSnapshotSplit
from ..fla.periodic_snapshot import SNAPSHOT_CONV, SNAPSHOT_STATE, PeriodicSnapshotBatch
from ..linear import (
    FP8QDQLinearMethod,
    FP8RowwiseLinearMethod,
    Linear,
    TensorParallelMode,
    UnquantizedLinearMethod,
)
from ..low_m_gemm import low_m_gemm_dispatcher
from ..low_m_mma_gemm import conv_supported, low_m_mma_gemm, warp_mma_supported
from ..multi_stream_utils import maybe_execute_in_parallel, maybe_execute_in_parallel_deferred_join
from ..rms_norm_fp8_per_token import (
    rms_norm_gated_fp8_per_token,
    rms_norm_gated_fp8_per_token_eligible,
)
from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from .causal_conv1d_triton import causal_conv1d_update as causal_conv1d_update_triton
from .fuse_elementwise_ops import (
    extract_transpose_prefill_slice,
    fused_gdn_post_conv,
    pack_gdn_decode_qkv,
)
from .fused_gdn_conv import fused_gdn_conv_post_conv
from .gdn_inforward_split import (
    gather_tail_tokens,
    scatter_tail,
    split_conv_states,
    split_conv_states_ok,
    split_core_ok,
    split_state_rows,
)
from .gdn_prefill_conv import (
    gdn_prefill_conv_eligible,
    gdn_prefill_conv_post,
    gdn_prefill_conv_supported,
)
from .layernorm_gated import RMSNorm as RMSNormGated
from .layernorm_gated import rms_norm_gated_token_major
from .mamba2_mixer import _cached_arange
from .recurrent_state_cache import reset_recurrent_state_rows

if TYPE_CHECKING:
    from ..fla.cache_manager import Qwen35HybridCacheManager

# Shapes trtllm::gdn_verify covers besides the 128-wide heads (see gdnVerifyKernels.h).
_FUSED_VERIFY_MIN_TOKENS = 2
_FUSED_VERIFY_MAX_TOKENS = 8
_FUSED_VERIFY_HISTORY = 16

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_gdn_mtp_replay import gdn_mtp_replay
else:
    gdn_mtp_replay = None


class GdnIterationContext(NamedTuple):
    """Metadata-derived arguments of forward_extend / forward_decode, shared by every GDN layer of one iteration.

    Built by the first GDN layer of the iteration (Qwen3NextGatedDeltaNet._iteration_context, which needs the
    speculative metadata that GDNMambaMetadata.prepare does not see), stored on
    ``GDNMambaMetadata.gdn_iteration_context`` and cleared by every GDNMambaMetadata.prepare /
    prepare_steady_gen_step. Layers only read it; per-layer state and
    scratch are passed separately.
    """

    has_initial_states: Optional[torch.Tensor]
    has_initial_states_bs: Optional[torch.Tensor]
    has_initial_states_p: Optional[torch.Tensor]
    cache_indices: torch.Tensor
    query_start_loc: Optional[torch.Tensor]
    query_start_loc_p: Optional[torch.Tensor]
    query_start_loc_long: Optional[torch.Tensor]
    batch_size: int
    num_prefill_tokens: int
    num_decode_tokens: int
    state_indices_p: torch.Tensor
    state_indices_d: torch.Tensor
    replay_state_indices_d: torch.Tensor
    num_prefill: int
    num_decodes: int
    is_target_verify: bool
    intermediate_state_indices: Optional[torch.Tensor]
    use_replay: bool
    replay_metadata: object
    replay_work_items: Optional[torch.Tensor]
    replay_n_writes: Optional[torch.Tensor]
    use_cached_replay_all_layer_commit: bool
    # GDN MTP replay (the manager's GDNMtpReplayState) and the decode rows'
    # dummy mask it reads; otherwise False / None.
    use_mtp_replay: bool
    replay_is_dummy: Optional[torch.Tensor]
    scan_state_indices: Optional[torch.Tensor]
    scan_cu_seqlens: Optional[torch.Tensor]
    scan_prefill_layout: object
    decode_cu_seqlens_long: torch.Tensor
    decode_state_indices: Optional[torch.Tensor]
    g_linear: bool


class FusedVerifyPlan(NamedTuple):
    """Per-call state of a fused target-verify step (Qwen3NextGatedDeltaNet._fused_verify_plan).

    With fused_verify, a decode-only cached-replay MTP verify step runs the low-M in_proj with the conv1d update in
    its epilogue, or the conv1d update kernel, then one fused replay + gated RMSNorm launch (trtllm::gdn_verify).
    """

    kv_cache_manager: object
    num_decodes: int
    draft_token_num: int
    replay_metadata: object
    layer_cache: object
    state_indices: torch.Tensor
    # Rows of the replay history and its bookkeeping; the state slots unless the manager keeps them apart.
    replay_indices: torch.Tensor
    conv_weight: torch.Tensor


# One GEMM for both GDN input projections ([Q|K|V|Z] and [b|a]) instead of two
# column-parallel Linears run side by side: at decode the pair is two cuBLAS
# split-K launches on two streams that slow each other down and a cross-stream
# join before the GDN kernel; the fused [qkvz | ba] weight makes it one launch.
# Only taken for plain bf16 (unquantized, no bias) projections.


# FlashInfer GDN prefill is ON by default; set TLLM_USE_FLASHINFER_GDN_PREFILL=0
# to force the vendored Triton chunk_gated_delta_rule everywhere. FlashInfer
# ships the GDN prefill kernel for Hopper (SM90), the SM100 family
# (SM100/SM103/SM107) and consumer Blackwell (SM120/SM121); on other archs it aborts
# at launch, so we fall back to Triton there. Resolution is deferred to first call
# (and cached) so importing this module never initializes CUDA.
def _use_flashinfer_gdn_prefill() -> bool:
    """Check the prefill backend setting and supported GPU architecture."""
    return (
        os.getenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1") == "1"
        and is_flashinfer_gdn_prefill_supported_arch()
    )


# Upper bound for each of the two persistent FlashInfer prefill state buffers.
# Only prefill requests stage their states there, and a batch with more prefill
# requests than fit runs in sequence groups, so this scratch does not grow with
# max_num_sequences and take memory from the KV cache. A Qwen3.5-122B-A10B state
# at TP4 is 16 heads x 128 x 128 x fp32 = 1 MiB, so 32 prefill requests fit;
# only batches of many short prompts with a large max_num_tokens hold more.
_PREFILL_STATE_WORKSPACE_BYTES = 32 * 2**20


def _prefill_cu_seqlens_cpu(seq_lens: torch.Tensor, num_prefills: int) -> torch.Tensor:
    """Host copy of the prefill offsets in ``Mamba2Metadata.query_start_loc``."""
    cu_seqlens = torch.zeros(num_prefills + 1, dtype=torch.int64)
    cu_seqlens[1:] = torch.cumsum(seq_lens[:num_prefills], dim=0)
    return cu_seqlens


@functools.lru_cache(maxsize=1)
def _resolve_chunk_gated_delta_rule():
    """Resolve and cache the selected prefill implementation."""
    if _use_flashinfer_gdn_prefill():
        from tensorrt_llm._torch.modules.fla.flashinfer_chunk import chunk_gated_delta_rule as impl
    else:
        from tensorrt_llm._torch.modules.fla.chunk import chunk_gated_delta_rule as impl
    return impl


@torch.compiler.disable
def chunk_gated_delta_rule(
    *args,
    state_workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Dispatch prefill, omitting unused FlashInfer-only workspace arguments."""
    if state_workspace is not None:
        kwargs["state_workspace"] = state_workspace
        if cu_seqlens_cpu is not None:
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
    return _resolve_chunk_gated_delta_rule()(*args, **kwargs)


@tensor_cache
def _prefill_query_start_loc(query_start_loc: torch.Tensor, num_prefill: int) -> torch.Tensor:
    # FLA caches chunk metadata by tensor identity. Keep this view stable across
    # warmup and CUDA graph capture so preparing the metadata needs no host copy.
    return query_start_loc[: num_prefill + 1]


def _periodic_snapshot_conv_states(
    mixed_qkv: torch.Tensor,
    periodic: PeriodicSnapshotBatch,
    stage_conv: torch.Tensor,
) -> None:
    """Save raw ``[tokens, channels]`` inputs as ``[rows, channels, window]`` histories."""
    width = stage_conv.shape[-1]
    for row, point in enumerate(periodic.entry.points):
        offset = point - periodic.entry.start
        if offset < width or offset >= mixed_qkv.shape[0]:
            raise RuntimeError("Periodic convolution checkpoint is outside the context chunk")
        device_copy.copy(SNAPSHOT_CONV, stage_conv[row], mixed_qkv[offset - width : offset].T)
        device_copy.flush()
        if device_copy.CHECK_MODE:
            device_copy.expect_landed(SNAPSHOT_CONV, stage_conv[row])


def _periodic_snapshot_prefill_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    periodic: PeriodicSnapshotBatch,
    stage_ssm: torch.Tensor,
    output: torch.Tensor | None,
    *,
    g_is_linear: bool,
    state_workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Scan one context through its checkpoints without ending the model forward.

    Each segment reads and writes the live ``[slots, heads, value_dim, key_dim]``
    state pool, including its storage dtype conversion. Interior states are copied
    to ``stage_ssm``; the live slot retains the state at the full chunk's end.
    """
    entry = periodic.entry
    if len(periodic.cu_seqlens) != len(entry.points) + 1:
        raise RuntimeError("Periodic GDN scan metadata has the wrong number of segments")
    if output is None:
        output = value.new_empty((1, entry.end - entry.start, *value.shape[2:]))
    begin = 0
    for row, point in enumerate((*entry.points, entry.end)):
        end = point - entry.start
        chunk_gated_delta_rule(
            q=query[:, begin:end],
            k=key[:, begin:end],
            v=value[:, begin:end],
            g=g[:, begin:end],
            beta=beta[:, begin:end],
            initial_state=ssm_states,
            initial_state_indices=state_indices,
            inplace_indexed_state_update=True,
            output_final_state=False,
            cu_seqlens=periodic.cu_seqlens[row],
            head_first=False,
            use_qk_l2norm_in_kernel=False,
            output=output[:, begin:end],
            use_cp=_gdn_prefill_use_cp(end - begin),
            state_workspace=state_workspace,
            g_is_linear=g_is_linear,
        )
        if row < len(entry.points):
            device_copy.copy(SNAPSHOT_STATE, stage_ssm[row], ssm_states[periodic.live_slot])
            device_copy.flush()
            if device_copy.CHECK_MODE:
                device_copy.expect_landed(SNAPSHOT_STATE, stage_ssm[row])
        begin = end
    return output


def _inforward_split_prefill_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    split: InforwardSnapshotSplit,
    stage_ssm: torch.Tensor,
    output: Optional[torch.Tensor],
    *,
    g_is_linear: bool,
    fused_copies: bool = False,
) -> torch.Tensor:
    """Chunked GDN prefill of a context-only batch with in-forward Mamba snapshots.

    Each planned sequence is split into [.., P) and its tail. One chunked prefill over all sequences
    (initial states gathered, final states returned) gives every sequence's final state, written to the
    live slots: the state at P for the planned requests. The tails are then recomputed from the state at
    P, as a separate context iteration of the tail would; their outputs replace the first pass's and their
    final states (the state at the prompt end) go to the staging rows, from which the cache manager
    restores the live slots after committing the snapshot at P.

    Args:
        query, key, value, g, beta: Post-convolution GDN inputs, ``[1, num_tokens, heads, dim]``.
        ssm_states: The layer's SSM state pool, ``[slots, H, V, K]``.
        split: This step's split (``GDNMambaMetadata.inforward_split``).
        stage_ssm: The layer's SSM staging rows, ``[rows, H, V, K]``.
        output: Optional preallocated output.
        g_is_linear: ``g`` holds ``alpha = exp(g)`` (the FlashInfer gate convention) instead of log space;
            applies to both scans. Required: the wrong convention gives wrong outputs and states silently.
        fused_copies: Run the state / token copies as the bit-identical Triton launches of gdn_inforward_split.py.
    """
    initial = ssm_states.index_select(0, split.gather)
    core_out, final = chunk_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=split.cu,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        output=output,
        g_is_linear=g_is_linear,
    )
    final = final.to(ssm_states.dtype)
    tail = split.tail_tok
    fused = fused_copies and split_core_ok(
        query, key, value, g, beta, final, ssm_states, stage_ssm, core_out
    )
    if fused:
        tail_initial = split_state_rows(final, ssm_states, split)
        tail_q, tail_k, tail_v, tail_g, tail_beta = gather_tail_tokens(
            query, key, value, g, beta, split
        )
    else:
        ssm_states.index_copy_(0, split.live, final.index_select(0, split.main_rows))
        tail_q, tail_k, tail_v, tail_g, tail_beta = (
            x.index_select(1, tail) for x in (query, key, value, g, beta)
        )
        tail_initial = final.index_select(0, split.split_rows)
    tail_out, tail_final = chunk_gated_delta_rule(
        q=tail_q,
        k=tail_k,
        v=tail_v,
        g=tail_g,
        beta=tail_beta,
        initial_state=tail_initial,
        output_final_state=True,
        cu_seqlens=split.cu_tail,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        g_is_linear=g_is_linear,
    )
    tail_final = tail_final.to(stage_ssm.dtype)
    tail_out = tail_out.to(core_out.dtype)
    if not (fused and scatter_tail(tail_final, stage_ssm, tail_out, core_out, split)):
        stage_ssm.index_copy_(0, split.stage_rows, tail_final)
        core_out[0].index_copy_(0, tail, tail_out[0])
    return core_out


def _inforward_split_conv_states(
    conv_states: torch.Tensor,
    window: torch.Tensor,
    split: InforwardSnapshotSplit,
    stage_conv: torch.Tensor,
) -> None:
    """Swap the convolution states of the split requests after the prefill convolution.

    The convolution ran over whole chunks, so the live slots hold the window that ends at the prompt end:
    stage it and put the window that ends at P (``window``, the raw ``[k * (d_conv - 1), conv_dim]``
    inputs before P, oldest first) into the live slots.
    """
    stage_conv.index_copy_(0, split.stage_rows, conv_states.index_select(0, split.tail_slots))
    conv_states.index_copy_(
        0,
        split.tail_slots,
        window.view(split.k, conv_states.shape[-1], -1)
        .transpose(1, 2)
        .contiguous()
        .to(conv_states.dtype),
    )


def _gdn_prefill_uses_flashinfer() -> bool:
    """Whether ``chunk_gated_delta_rule`` resolves to the FlashInfer adapter.

    Decides the gate convention handed to it: the FlashInfer kernel consumes
    ``alpha = exp(g)``, which ``fused_gdn_post_conv(g_linear=True)`` emits
    directly (no torch.exp launch per scan); the Triton kernels want log space.
    """
    return _resolve_chunk_gated_delta_rule().__module__.rsplit(".", 1)[-1] == "flashinfer_chunk"


# Packed prefill tokens per iteration up to which the main scan pins FlashInfer's
# plain chunked kernel (``use_cp=False``): one launch with indexed pool I/O
# instead of the chunk-parallel kernel's four launches plus gather and scatter.
# The plain kernel is also faster on the GPU up to this size. Above the
# threshold the adapter's default ("auto") leaves the choice to FlashInfer. The
# pin applies on SM90/SM100/SM103 only; FlashInfer's prefill path also runs on
# SM120/SM121, which keep its own "auto" routing.
_GDN_PREFILL_CP_MIN_TOKENS = 4096


@functools.lru_cache(maxsize=1)
def _gdn_prefill_plain_pin_applies() -> bool:
    """Whether this GPU is one the plain-kernel pin was chosen for."""
    return is_flashinfer_gdn_decode_supported_arch()


def _gdn_prefill_use_cp(num_prefill_tokens: int):
    """``use_cp`` for the main prefill scan of an iteration with this many packed tokens."""
    if num_prefill_tokens > _GDN_PREFILL_CP_MIN_TOKENS or not _gdn_prefill_plain_pin_applies():
        return "auto"
    return False


# Mixed iterations (context chunks + decode requests in one batch): run the
# decode requests' tokens through the recurrent decode kernel, as pure-decode
# iterations do, instead of scanning them as one-token sequences in the chunked
# prefill kernel. The scan pays 70-110 us per layer for the ~190 one-token
# sequences a typical mixed iteration carries (gdn_prefill_mixedbatch_bench.py:
# one 512-token chunk 69 us alone, 143-175 us with 192-256 decode sequences),
# the decode kernel ~10 us.


def _mixed_scan_prefill_layout(
    num_prefill: int, scan_state_indices: torch.Tensor, scan_cu_seqlens: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The prefill-only prefix of a mixed scan layout.

    The layout (``query_start_loc`` / ``cache_indices``) lists the context
    requests' segments first and the decode requests, one token each, after them.
    """
    return scan_state_indices[:num_prefill], _prefill_query_start_loc(scan_cu_seqlens, num_prefill)


def _extract_gdn_extra_attrs(layer_idx: str):
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata", None)
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata)

    gdn_layers = extra_attrs.get("gdn_layers", None)
    assert gdn_layers is not None, "GDN layer is not registered"
    gdn_layer_ref = gdn_layers.get(layer_idx, None)
    assert gdn_layer_ref is not None, f"Cannot find GDN layer for layer {layer_idx}"
    gdn_layer = gdn_layer_ref()
    assert isinstance(gdn_layer, Qwen3NextGatedDeltaNet)

    return metadata, gdn_layer, extra_attrs.get("spec_metadata", None)


@triton.jit
def _reset_gdn_states_all_layers_kernel(
    ssm_states,
    conv_states,
    state_indices,
    has_initial_states,
    ssm_layer_stride,
    ssm_slot_stride,
    conv_layer_stride,
    conv_slot_stride,
    NUM_CACHE_LINES: tl.constexpr,
    SSM_STATE_SIZE: tl.constexpr,
    CONV_STATE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One launch clears the slots of every local GDN layer: grid (request, layer, block)."""
    request_idx = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    offsets = tl.program_id(2) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    state_idx = tl.load(state_indices + request_idx).to(tl.int64)
    needs_reset = ~tl.load(has_initial_states + request_idx).to(tl.int1)
    valid_state = (state_idx >= 0) & (state_idx < NUM_CACHE_LINES)
    ssm_base = layer * ssm_layer_stride.to(tl.int64) + state_idx * ssm_slot_stride.to(tl.int64)
    conv_base = layer * conv_layer_stride.to(tl.int64) + state_idx * conv_slot_stride.to(tl.int64)
    tl.store(
        ssm_states + ssm_base + offsets,
        0.0,
        mask=needs_reset & valid_state & (offsets < SSM_STATE_SIZE),
    )
    tl.store(
        conv_states + conv_base + offsets,
        0.0,
        mask=needs_reset & valid_state & (offsets < CONV_STATE_SIZE),
    )


def _all_layer_state_pools(kv_cache_manager) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(ssm [layers, slots, ...], conv [layers, slots, ...])`` spanning every local GDN layer.

    The C++ hybrid manager keeps both as regular-stride views of one pool
    (``all_ssm_states`` / ``all_conv_states``); the V2 manager keeps them as lists of
    per-layer views, stacked here when their layer spacing is constant; the Python
    manager keeps them as the ``temporal`` / ``conv`` tensors of its state container.
    ``None`` when the manager exposes none of these, in which case the caller falls
    back to the per-layer reset.
    """
    ssm = getattr(kv_cache_manager, "all_ssm_states", None)
    conv = getattr(kv_cache_manager, "all_conv_states", None)
    if isinstance(ssm, torch.Tensor) and isinstance(conv, torch.Tensor):
        return ssm, conv
    if isinstance(ssm, list) and isinstance(conv, list) and ssm and len(ssm) == len(conv):
        # The V2 manager keeps one logical-slot-indexed view per layer; stack them when affine.
        key = (len(ssm), ssm[0].data_ptr(), conv[0].data_ptr())
        cached = getattr(kv_cache_manager, "_gdn_stacked_pools", None)
        if cached is None or cached[0] != key:
            stacked_ssm, stacked_conv = _stack_state_views(ssm), _stack_state_views(conv)
            pools = (
                (stacked_ssm, stacked_conv)
                if stacked_ssm is not None and stacked_conv is not None
                else None
            )
            cached = kv_cache_manager._gdn_stacked_pools = (key, pools)
        return cached[1]
    impl = getattr(kv_cache_manager, "_impl", None)
    if impl is not None and impl is not kv_cache_manager:
        pools = _all_layer_state_pools(impl)
        if pools is not None:
            return pools
    cache = getattr(kv_cache_manager, "mamba_cache", None)
    ssm = getattr(cache, "temporal", None)
    conv = getattr(cache, "conv", None)
    if (
        isinstance(ssm, torch.Tensor)
        and isinstance(conv, torch.Tensor)
        and ssm.dim() == 5
        and conv.dim() == 4
        and ssm.shape[0] == conv.shape[0]
    ):
        return ssm, conv
    return None


def _reset_gdn_states_all_layers(
    ssm_states: torch.Tensor,
    conv_states: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
) -> None:
    """Zero the slots of ``state_indices`` whose request has no initial state, in every layer.

    ``ssm_states`` is ``[layers, slots, heads, head_dim, d_state]`` and
    ``conv_states`` ``[layers, slots, conv_dim, d_conv - 1]``; both may be
    strided along the layer and slot dims (pool views) but each slot's state
    must be contiguous.
    """
    num_requests = state_indices.shape[0]
    if num_requests == 0:
        return
    num_layers = ssm_states.shape[0]
    assert conv_states.shape[0] == num_layers, (ssm_states.shape, conv_states.shape)
    assert ssm_states.shape[1] == conv_states.shape[1], (ssm_states.shape, conv_states.shape)
    assert ssm_states[0, 0].is_contiguous() and conv_states[0, 0].is_contiguous()
    ssm_state_size = ssm_states[0, 0].numel()
    conv_state_size = conv_states[0, 0].numel()
    block_size = 1024
    grid = (
        num_requests,
        num_layers,
        triton.cdiv(max(ssm_state_size, conv_state_size), block_size),
    )
    _reset_gdn_states_all_layers_kernel[grid](
        ssm_states,
        conv_states,
        state_indices,
        has_initial_states,
        ssm_states.stride(0),
        ssm_states.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        ssm_states.shape[1],
        ssm_state_size,
        conv_state_size,
        block_size,
    )


class _PackedPostConv(tuple):
    """``(q3, k3, v3, g2, beta2)``: the ``[T, H, D]`` / ``[T, HV]`` views FlashInfer's
    launchers take of the post-conv scratch buffers (same storage as the
    ``[1, T, ...]`` views ``fused_gdn_post_conv`` fills) for
    chunk_gated_delta_rule_indexed_direct."""


class _GdnPrefillScratch:
    """Buffers of the eager GDN prefill path, shared by the layers of one iteration.

    Every GDN layer of a mixed / prefill iteration allocated its transposed conv
    input and the five post-conv outputs (q, k, v, g, beta) per call, six
    allocator round trips (~25 us of host time per layer, ~1 ms per iteration
    on the 45-layer engine). The layers run back to back on one stream and a
    layer's buffers are dead once its scans and its decode update have been
    issued, so one set per device, grown on demand, serves all of them. Flat
    storage viewed as a prefix keeps every view contiguous.
    """

    def __init__(self) -> None:
        self._bufs: dict = {}
        # Views handed out for the last shapes: the 45 layers of one iteration
        # ask for the same shapes, so each set of views is built once per
        # iteration instead of once per layer. Cleared whenever a buffer grows.
        self._views: dict = {}

    def _flat(self, key, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty(numel, dtype=dtype, device=device)
            self._bufs[key] = buf
            self._views.clear()
        return buf

    def conv_input(
        self, conv_dim: int, num_tokens: int, dtype: torch.dtype, device
    ) -> torch.Tensor:
        """``[conv_dim, num_tokens]`` for extract_transpose_prefill_slice / the in-place conv."""
        key = ("conv", conv_dim, num_tokens, dtype, device)
        view = self._views.get(key)
        if view is None:
            buf = self._flat(("conv", device, dtype), conv_dim * num_tokens, dtype, device)
            view = buf[: conv_dim * num_tokens].view(conv_dim, num_tokens)
            self._views[key] = view
        return view

    def conv_out(self, conv_dim: int, num_tokens: int, dtype: torch.dtype, device) -> torch.Tensor:
        """``[num_tokens, conv_dim]`` token-major output of the channel-last prefill conv."""
        key = ("convout", conv_dim, num_tokens, dtype, device)
        view = self._views.get(key)
        if view is None:
            buf = self._flat(("convout", device, dtype), conv_dim * num_tokens, dtype, device)
            view = buf[: conv_dim * num_tokens].view(num_tokens, conv_dim)
            self._views[key] = view
        return view

    def post_conv(
        self,
        num_tokens: int,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device,
        beta_dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(q, k, v, g, beta)`` of fused_gdn_post_conv's shapes for ``num_tokens``."""
        key = (
            "post",
            num_tokens,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            dtype,
            beta_dtype,
            device,
        )
        views = self._views.get(key)
        if views is None:
            nk = num_tokens * num_k_heads * head_k_dim
            nv = num_tokens * num_v_heads * head_v_dim
            ng = num_tokens * num_v_heads
            q = self._flat(("q", device, dtype), nk, dtype, device)[:nk].view(
                1, num_tokens, num_k_heads, head_k_dim
            )
            k = self._flat(("k", device, dtype), nk, dtype, device)[:nk].view(
                1, num_tokens, num_k_heads, head_k_dim
            )
            v = self._flat(("v", device, dtype), nv, dtype, device)[:nv].view(
                1, num_tokens, num_v_heads, head_v_dim
            )
            g = self._flat(("g", device), ng, torch.float32, device)[:ng].view(
                1, num_tokens, num_v_heads
            )
            beta = self._flat(("beta", device, beta_dtype), ng, beta_dtype, device)[:ng]
            beta = beta.view(1, num_tokens, num_v_heads)
            views = (q, k, v, g, beta)
            self._views[key] = views
            self._views[("packed",) + key[1:]] = _PackedPostConv(t.squeeze(0) for t in views)
        return views

    def log_gate(self, num_tokens: int, num_v_heads: int, device) -> torch.Tensor:
        """``[1, num_tokens, num_v_heads]`` FP32 for a log-space gate nobody reads: gdn_prefill_conv_post's g when
        its linear-space alpha goes into ``post_conv``'s g (the buffer FlashInfer's packed views read)."""
        key = ("glog", num_tokens, num_v_heads, device)
        view = self._views.get(key)
        if view is None:
            n = num_tokens * num_v_heads
            buf = self._flat(("glog", device), n, torch.float32, device)
            view = buf[:n].view(1, num_tokens, num_v_heads)
            self._views[key] = view
        return view

    def post_conv_packed(
        self,
        num_tokens: int,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device,
        beta_dtype: torch.dtype = torch.float32,
    ) -> Optional[_PackedPostConv]:
        """The ``_PackedPostConv`` views of the buffers ``post_conv`` returned for the same arguments.

        Call ``post_conv`` first."""
        return self._views.get(
            (
                "packed",
                num_tokens,
                num_k_heads,
                head_k_dim,
                num_v_heads,
                head_v_dim,
                dtype,
                beta_dtype,
                device,
            )
        )


_gdn_prefill_scratch = _GdnPrefillScratch()


def _prefill_scratch() -> _GdnPrefillScratch:
    """The scratch buffers of the prefill path for the current stream.

    The shared scratch grows on demand and frees the buffer it replaces, so a CUDA
    graph captured against it would replay on freed memory once a larger one grows
    the scratch. A capture gets buffers of its own (they live in its memory pool)
    and otherwise runs the same launches.
    """
    if torch.cuda.is_current_stream_capturing():
        return _GdnPrefillScratch()
    return _gdn_prefill_scratch


# TLLM_PWCG_NVTX_PROBE=1 brackets the eager GDN op body in an NVTX range (host attribution).
_GDN_NVTX_PROBE = os.environ.get("TLLM_PWCG_NVTX_PROBE", "0") == "1"


@torch.library.custom_op("trtllm::gdn_custom_op_inplace", mutates_args=("output",))
def gdn_custom_op_inplace(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    if _GDN_NVTX_PROBE:
        torch.cuda.nvtx.range_push("gdn_op")
    attn_metadata, gdn_layer, spec_metadata = _extract_gdn_extra_attrs(layer_idx)
    num_tokens = attn_metadata.num_tokens
    gdn_layer.forward_core(
        mixed_qkv[:num_tokens],
        a[:num_tokens],
        b[:num_tokens],
        attn_metadata,
        attn_metadata.mamba_metadata,
        spec_metadata=spec_metadata,
        output=output[:, :num_tokens, :, :],
    )
    if _GDN_NVTX_PROBE:
        torch.cuda.nvtx.range_pop()


def _gdn_prefill_graph_key(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> Optional[tuple]:
    attn_metadata, gdn_layer, _ = _extract_gdn_extra_attrs(layer_idx)
    return gdn_layer.prefill_graph_key(attn_metadata)


def _gdn_prefill_graph_body(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    """The core of a context-only batch over all its padded rows, whose launches
    depend only on its prefill graph key."""
    attn_metadata, gdn_layer, spec_metadata = _extract_gdn_extra_attrs(layer_idx)
    mamba_metadata = attn_metadata.mamba_metadata
    # FlashInfer's chunked prefill lets a NaN / Inf row past the last sequence
    # that shares a chunk with real tokens reach their outputs and final state.
    padded = (
        _cached_arange(mixed_qkv.shape[0], mixed_qkv.device)
        >= mamba_metadata.query_start_loc[attn_metadata.num_contexts]
    ).unsqueeze(-1)
    for rows in (mixed_qkv, a, b):
        rows.masked_fill_(padded, 0)
    gdn_layer.forward_core(
        mixed_qkv, a, b, attn_metadata, mamba_metadata, spec_metadata=spec_metadata, output=output
    )


# Under a breakable prefill CUDA graph the GDN core is an eager break; a
# context-only batch's core replays as a CUDA graph per prefill graph key.
maybe_bcg_gdn_custom_op_inplace = eager_on_graph(
    gdn_custom_op_inplace,
    graph_key=_gdn_prefill_graph_key,
    graph_body=_gdn_prefill_graph_body,
)


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(numerator, denominator)


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


# g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
@triton.jit
def fused_gdn_gating_kernel(
    g,
    A_log,
    a,
    dt_bias,
    stride_a_row,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_d = tl.program_id(0), tl.program_id(1)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    # a may be a row-strided view sliced out of the packed ba projection;
    # g is always allocated packed.
    off_a = i_b * stride_a_row + head_off
    off_g = i_b * NUM_HEADS + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + off_a, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off_g, blk_g.to(g.dtype.element_ty), mask=mask)


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> torch.Tensor:
    batch, num_heads = a.shape
    grid = (batch, triton.cdiv(num_heads, 8))
    g = torch.empty(batch, num_heads, dtype=torch.float32, device=a.device)
    fused_gdn_gating_kernel[grid](
        g, A_log, a, dt_bias, a.stride(0), num_heads, beta, threshold, 8, num_warps=1
    )
    return g


# The verify path writes each decode request's per-draft-token states into the
# batch-scoped ``intermediate_conv_window`` / ``intermediate_ssm`` buffers at rows
# ``[0, num_decodes)``; ``MambaCacheManager.update_mamba_states()`` reads them
# back from the same rows. The row-index vector is therefore ``arange(num_decodes)``
# for every GDN layer of a step, so build it once per process instead of once
# per layer: prefer the cache-manager-owned arange (allocated together with the
# intermediate buffers), else a cached arange sized to the pool. Slicing a
# persistent buffer is a view, i.e. no allocation and no kernel launch inside the
# CUDA graph. `_cached_arange` is shared with Mamba2Mixer so that both mixers
# hit the same `functools.cache` entry instead of each holding its own copy.


def _verify_intermediate_state_indices(
    kv_cache_manager, num_decodes: int, device: torch.device
) -> torch.Tensor:
    indices = getattr(kv_cache_manager, "intermediate_state_indices", None)
    if indices is None or indices.shape[0] < num_decodes:
        indices = _cached_arange(
            max(kv_cache_manager.get_max_resource_count(), num_decodes), device
        )
    return indices[:num_decodes]


def _verify_conv_launch(num_decodes: int, conv_dim: int) -> tuple[Optional[int], Optional[int]]:
    """(BLOCK_N, num_warps) of the verify step's conv1d update, or (None, None) for the kernel's default (128, 4).

    Every launch shape computes the same values; steps of many requests take 64-channel programs, whose serial
    store chains are half as long.
    """
    programs = num_decodes * triton.cdiv(conv_dim, 128)
    if num_decodes >= 24 and programs <= 1024:
        return 64, 4
    if num_decodes >= 12 and programs <= 1024:
        return 64, 2
    return None, None


class Qwen3NextGatedDeltaNet(nn.Module):
    # Token-major prefill conv, shared with main's Mamba2 switch (default 1).
    _token_major_conv = os.environ.get("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1") == "1"
    # Context-only prefill runs gdn_prefill_conv_post (conv1d + post-conv in one pass over the token-major in_proj
    # output); not bitwise to the stock kernels in q / k / v (SiLU form, FP32 order of the q / k L2 norms) and alpha
    # (libdevice expf vs tl.exp), see gdn_prefill_conv.py.
    fused_prefill_conv: bool = False
    # Prefill rows that do not take gdn_prefill_conv_post, mixed and target-verify batches included, run
    # fused_gdn_conv_post_conv instead of the causal conv and fused_gdn_post_conv (default 0).
    _fused_conv_post_conv = os.environ.get("TRTLLM_GDN_FUSED_CONV", "0") == "1"
    # The in-forward snapshot split runs its state / token copies as bit-identical Triton launches.
    fused_split_copies: bool = False
    # Row gates of the verify step's resident-weight in_proj_qkvz and split-K in_proj_ba (0: never).
    resident_min_rows: int = 0
    resident_ba_min_rows: int = 0
    # Row gate of the verify replay + gated norm on the tcgen05 kernel (0: never), and its draft rows per request.
    verify_tcgen05_min_rows: int = 0
    verify_tcgen05_tokens: int = 0

    def __init__(
        self,
        model_config: ModelConfig[Qwen3NextConfig],
        aux_stream: torch.cuda.Stream,
        layer_idx: Optional[int] = None,
        *,
        fused_verify: bool = False,
        resident_min_rows: int = 0,
        resident_ba_min_rows: int = 0,
        verify_tcgen05_min_rows: int = 0,
        fused_prefill: bool = False,
    ):
        """Gated DeltaNet mixer.

        Args:
            fused_verify: Verify MTP drafts with the fused target-verify kernels where the layer's shapes allow it.
            resident_min_rows: From this many rows (0: never), a verify step with an E4M3 input runs in_proj_qkvz
                on the resident-weight FP8 GEMM with the conv1d update in its epilogue. The caller keeps it above
                the rows the low-M race takes for in_proj_qkvz.
            resident_ba_min_rows: From this many rows (0: never), that step's in_proj_ba runs the split-K replica
                of cuBLAS with its weights loaded before the PDL wait.
            verify_tcgen05_min_rows: From this many rows (0: never), a fused verify step that writes the E4M3
                out_proj input runs the replay + gated RMSNorm on the tcgen05 kernel (gdn_verify_tcgen05).
            fused_prefill: Run context-only prefill on the fused conv1d + post-conv kernel and the in-forward
                snapshot split's copies on the fused copy kernels, where the layer's shapes allow it.
        """
        super().__init__()
        config = model_config.pretrained_config
        self.model_config = model_config
        linear_attention_config = model_config.linear_attention_config
        # Opt-in SM120 b/a projection. Hardware was validated at config load
        # (sm120_decode_gate); capability and shape constraints are resolved here, once.
        self._sm120_ba_kernel = (
            linear_attention_config is not None and linear_attention_config.sm120_ba_kernel
        )
        self._ba_kernel = None
        if self._sm120_ba_kernel:
            from ...kernels import sm120_inproj_ba

            self._ba_kernel = sm120_inproj_ba
            self._ba_kernel.check_hardware()
        self._replay_value_tile = (
            linear_attention_config.replay_value_tile
            if linear_attention_config is not None
            else None
        )
        self.pretrained_config = config
        # FlashInfer's chunked prefill reads the sequence boundaries on the
        # device only; the Triton one plans its chunks on the host, so its core
        # cannot replay as a CUDA graph (prefill_graph_key).
        self.prefill_graphable = _use_flashinfer_gdn_prefill()
        replay_enabled = is_gdn_replay_enabled()
        if replay_enabled:
            logger.info_once(
                "GDN MTP replay is requested; set TRTLLM_USE_GDN_REPLAY=0 to disable it",
                key="gdn_mtp_replay_cached",
            )
        else:
            logger.info_once(
                "GDN MTP replay is disabled; set TRTLLM_USE_GDN_REPLAY=1 to enable it",
                key="gdn_mtp_replay_disabled",
            )

        # tensor parallel
        tp_size = model_config.mapping.tp_size
        pp_size = model_config.mapping.pp_size
        if model_config.mapping.enable_attention_dp:
            tp_size = 1

        mapping = Mapping(
            world_size=tp_size * pp_size,
            tp_size=tp_size,
            pp_size=pp_size,
            rank=model_config.mapping.rank,
            gpus_per_node=model_config.mapping.gpus_per_node,
            enable_attention_dp=model_config.mapping.enable_attention_dp,
        )
        self.mapping = mapping

        self.attn_tp_rank = mapping.tp_rank
        self.attn_tp_size = mapping.tp_size
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.num_k_heads_per_tp = divide(self.num_k_heads, self.attn_tp_size)
        self.num_v_heads_per_tp = divide(self.num_v_heads, self.attn_tp_size)
        self.key_dim_per_tp = self.head_k_dim * self.num_k_heads_per_tp
        self.value_dim_per_tp = self.head_v_dim * self.num_v_heads_per_tp
        self.conv_dim_per_tp = self.key_dim_per_tp * 2 + self.value_dim_per_tp

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.layer_idx_str = str(layer_idx)
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self.register_to_config = False
        if model_config is not None:
            if "gdn_layers" not in model_config.extra_attrs:
                model_config.extra_attrs["gdn_layers"] = {}
            suffix = 0
            while self.layer_idx_str in model_config.extra_attrs["gdn_layers"]:
                self.layer_idx_str = str(layer_idx) + f"_{suffix}"
                suffix += 1
            model_config.extra_attrs["gdn_layers"][self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = Linear(
            self.conv_kernel_size,
            self.conv_dim,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        self.in_proj_qkvz = Linear(
            self.hidden_size,
            self.key_dim * 2 + self.value_dim * 2,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )
        self.in_proj_ba = Linear(
            self.hidden_size,
            self.num_v_heads * 2,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        # Fused [qkvz | b | pad | a | pad] input projection weight, built in
        # cache_derived_state(); column offsets of the b and a gate slices.
        self._in_proj_fused_weight: Optional[torch.Tensor] = None
        self._in_proj_qkvz_rows: int = 0
        self._in_proj_b_col: int = 0
        self._in_proj_a_col: int = 0
        self.dt_bias = nn.Parameter(
            torch.ones(
                (self.num_v_heads // self.attn_tp_size),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

        A = torch.empty(divide(self.num_v_heads, self.attn_tp_size), dtype=torch.float32).uniform_(
            0, 16
        )
        self.A_log = nn.Parameter(
            torch.log(A),
            requires_grad=False,
        )
        self.A_log._no_weight_decay = True

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            device=torch.cuda.current_device(),
            dtype=config.torch_dtype,
        )

        # gemmaNorm is not supported in fused_all_reduce kernel.
        # So, we need to do allReduce in Linear and do gemmaNorm in separate kernel.
        self.out_proj = Linear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=model_config.get_quant_config(),
            reduce_output=True,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        self.event_dict = {key: torch.cuda.Event() for key in [EventType.Main, EventType.Attention]}
        self.aux_stream = aux_stream
        self._out_proj_fp8_per_token = False

        self.resident_min_rows = resident_min_rows
        self.resident_ba_min_rows = resident_ba_min_rows
        self.fused_verify = (
            fused_verify
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
            and self.activation in ("silu", "swish")
            and self.num_v_heads_per_tp % self.num_k_heads_per_tp == 0
            and self.norm.weight.dtype == torch.bfloat16
        )
        # The verify in_proj always runs the warp-MMA GEMM with the conv1d update in its epilogue: its low-M race
        # takes only the tactics that epilogue supports (no split-K), instead of the separate conv1d kernel.
        self.fuse_conv1d_into_in_proj = self.fused_verify and warp_mma_supported()
        if (
            self.fused_verify
            and verify_tcgen05_min_rows > 0
            and model_config.spec_config is not None
        ):
            from ...kernels.blackwell import gdn_verify_tcgen05 as tcgen05

            tokens = model_config.spec_config.tokens_per_gen_step
            hv, hk = self.num_v_heads_per_tp, self.num_k_heads_per_tp
            if tcgen05.gdn_verify_tcgen05_supported(tokens, hv, hk, fp8_out=True):
                # Compiled by cache_derived_state, once the out_proj quantization is known.
                self.verify_tcgen05_min_rows = verify_tcgen05_min_rows
                self.verify_tcgen05_tokens = tokens
        self.fused_split_copies = fused_prefill
        self.fused_prefill_conv = fused_prefill and gdn_prefill_conv_supported(
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.activation,
            self.conv_dim_per_tp,
            self.num_k_heads_per_tp,
        )

    def setup_aliases(self) -> None:
        """Move ``in_proj_qkvz.weight`` into the fused projection buffer.

        Done before any weight address is published, so the address stays
        stable through ``cache_derived_state`` and later reloads.
        """
        self._refresh_fused_in_proj()

    def cache_derived_state(self) -> None:
        """Attach downstream static quantization state after loading weights."""
        self.norm.fp8_scale = None
        # The gated norm emits per-token FP8 directly for an FP8 rowwise out_proj.
        self._out_proj_fp8_per_token = isinstance(
            self.out_proj.quant_method, FP8RowwiseLinearMethod
        )
        if isinstance(self.out_proj.quant_method, FP8QDQLinearMethod):
            scale = self.out_proj.quant_method.get_static_input_scale(self.out_proj)
            # detach() strips the Parameter wrapper so nn.Module.__setattr__
            # does not register the derived scale into norm's state_dict; the
            # detached view still shares storage with out_proj.input_scale.
            self.norm.fp8_scale = scale.detach() if scale is not None else None
        if self.verify_tcgen05_min_rows > 0 and self.norm.fp8_scale is not None:
            # The tcgen05 verify runs only with an E4M3 out_proj input (_fused_verify_replay_norm): compile it here,
            # after loading and before any warm-up step or CUDA-graph capture, for an FP8QDQ out_proj only.
            from ...kernels.blackwell import gdn_verify_tcgen05 as tcgen05

            tcgen05.compile_gdn_verify_tcgen05(
                self.verify_tcgen05_tokens, self.num_v_heads_per_tp, self.num_k_heads_per_tp
            )
        self._refresh_fused_in_proj()

    def _fused_in_proj_eligible(self) -> bool:
        """The fused weight reproduces exactly the plain bf16 F.linear path of the
        two projections: unquantized, no bias, no LoRA, no cuBLAS/CuTe override,
        no locality-domain shards, both weights of one dtype and K."""
        projections = (getattr(self, "in_proj_qkvz", None), getattr(self, "in_proj_ba", None))
        if not all(isinstance(lin, Linear) for lin in projections):
            return False
        for lin in projections:
            # Exact type: FP8QDQLinearMethod subclasses UnquantizedLinearMethod.
            if type(lin.quant_method) is not UnquantizedLinearMethod:
                return False
            if lin.bias is not None or lin.lora is not None:
                return False
            if lin.use_custom_cublas_mm or lin.use_cute_dsl_bf16_gemm:
                return False
            if getattr(lin, "_locality_domain_weight_shards", None) is not None:
                return False
            weight = getattr(lin, "weight", None)
            if weight is None or weight.dim() != 2:
                return False
        wq, wb = self.in_proj_qkvz.weight, self.in_proj_ba.weight
        return wq.dtype == wb.dtype and wq.device == wb.device and wq.shape[1] == wb.shape[1]

    def _refresh_fused_in_proj(self) -> None:
        """Keep one ``[qkvz | b | pad | a | pad]`` weight for the two input projections.

        ``in_proj_qkvz.weight`` aliases the leading row slab, so in-place weight
        (re)loads land in the fused buffer, which keeps one stable address for
        captured CUDA graphs; a parameter whose storage was replaced is copied
        back in and re-aliased. The ``b`` and ``a`` gate rows are copied into
        two slabs that start at 32-byte-aligned columns of the projection: the
        FlashInfer GDN decode kernel takes ``a`` and ``b`` as 32-byte-aligned
        tensors and the wrapper clones a misaligned slice on every call, which
        adjacent 16-byte ``b`` / ``a`` column blocks (8 heads per rank in bf16)
        forced for ``a`` in every decode graph and every mixed iteration. The
        copy (a few hundred KB) reruns on every ``post_load_weights``, i.e. after
        the checkpoint load and after each RL refit.
        """
        if not self._fused_in_proj_eligible():
            self._in_proj_fused_weight = None
            return
        wq, wb = self.in_proj_qkvz.weight, self.in_proj_ba.weight
        rows_q = wq.shape[0]
        n_gate = wb.shape[0] // 2
        assert wb.shape[0] == 2 * n_gate, f"in_proj_ba rows {wb.shape[0]} are not [b | a]"
        align = max(1, 32 // wq.element_size())  # columns per 32 bytes

        def _up(x: int) -> int:
            return -(-x // align) * align

        b_col = _up(rows_q)
        a_col = b_col + _up(n_gate)
        shape = (a_col + _up(n_gate), wq.shape[1])
        fused = self._in_proj_fused_weight
        if (
            fused is None
            or fused.shape != shape
            or fused.dtype != wq.dtype
            or fused.device != wq.device
        ):
            fused = torch.zeros(shape, dtype=wq.dtype, device=wq.device)
            self._in_proj_fused_weight = fused
        slab = fused[:rows_q]
        if wq.data.data_ptr() != slab.data_ptr() or wq.data.stride() != slab.stride():
            slab.copy_(wq.data)
            wq.data = slab
        fused[b_col : b_col + n_gate].copy_(wb.data[:n_gate])
        fused[a_col : a_col + n_gate].copy_(wb.data[n_gate:])
        self._in_proj_qkvz_rows = rows_q
        self._in_proj_b_col = b_col
        self._in_proj_a_col = a_col

    def post_load_weights(self) -> None:
        self.cache_derived_state()
        if self._ba_kernel is not None:
            fw = self._in_proj_fused_weight
            w = fw if fw is not None else getattr(getattr(self, "in_proj_ba", None), "weight", None)
            if w is None or not w.is_cuda:
                raise RuntimeError(
                    "linear_attention_config.sm120_ba_kernel is enabled but this "
                    "layer has no CUDA b/a projection weight"
                )
            self._ba_kernel.check_weight(w)
            self._ba_kernel.prepare(w)

    def _lowm_in_proj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        conv: Optional[dict] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(in_proj_qkvz, in_proj_ba) outputs from one low-M launch, or None when it does not apply.

        Where the low-M race picked the warp-MMA GEMM for ``in_proj_qkvz``, its FP8 rows and the BF16 ``in_proj_ba``
        rows run as two segments of one ``low_m_mma_gemm`` launch with that tactic. The FP8 segment takes ``h_fp8``
        when given, else quantizes ``hidden_states`` in registers with ``in_proj_qkvz.input_scale``. With ``conv``,
        the epilogue also runs the target-verify conv1d update of the q|k|v channels.
        """
        qkvz, ba = self.in_proj_qkvz, self.in_proj_ba
        dispatcher = low_m_gemm_dispatcher(qkvz)
        if (
            dispatcher is None
            or not dispatcher.takes_rows(qkvz, hidden_states.shape[0])
            or not isinstance(qkvz.quant_method, FP8QDQLinearMethod)
            or qkvz.bias is not None
            or ba.bias is not None
            or ba.weight.dtype != torch.bfloat16
            # The BF16 segment runs in whole 8-row CTA tiles (2 * HV per rank).
            or ba.weight.shape[0] % 8 != 0
            or hidden_states.dim() != 2
            or hidden_states.dtype != torch.bfloat16
        ):
            return None
        input_scale = qkvz.quant_method.get_static_input_scale(qkvz)
        if input_scale is None:
            return None
        act = "fp8" if h_fp8 is not None else "quant"
        m = hidden_states.shape[0]
        if self.fuse_conv1d_into_in_proj and AutoTuner.get().is_tuning_mode:
            # Tune the race the fused launch below reads (the plain projection tunes the unrestricted one).
            dispatcher.apply_fp8(
                hidden_states if h_fp8 is None else h_fp8,
                qkvz.weight,
                qkvz.weight_scale,
                input_scale,
                hidden_states.dtype,
                single_cta_k=True,
            )
        tactic = dispatcher.warp_mma_tactic(
            m,
            qkvz.weight,
            qkvz.weight_scale,
            input_scale,
            quantize=h_fp8 is None,
            single_cta_k=self.fuse_conv1d_into_in_proj,
        )
        if tactic is None:
            return None
        if conv is not None and not conv_supported(
            m, tactic, conv["weight"].shape[0], conv["tokens"]
        ):
            return None
        return low_m_mma_gemm(
            x16=hidden_states,
            x8=h_fp8,
            w_fp8=qkvz.weight,
            weight_scale=qkvz.weight_scale,
            input_scale=input_scale,
            fp8_act=act,
            w_bf16=ba.weight,
            split_out=qkvz.weight.shape[0],
            out_dtype=hidden_states.dtype,
            tactic=tactic,
            tactic_bf16=(tactic[0], 1, tactic[2] if len(tactic) > 2 else 1),
            conv=conv,
        )

    def _compute_tokenwise_inputs(
        self,
        hidden_states: torch.Tensor | Fp8PerTokenQuantizedTensor,
        h_fp8: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.cuda.Event]]:
        """Project to (mixed_qkv, z, a, b, ba_ready).

        h_fp8: the same activations already quantized to E4M3 with in_proj_qkvz's static input scale; in_proj_ba
        keeps BF16.
        ba_ready: when in_proj_ba ran on the aux stream, the event the caller waits on before the first read of
        a / b (so the conv1d update does not wait for it); None otherwise.
        """
        fused_weight = self._in_proj_fused_weight
        if fused_weight is not None:
            if self._ba_kernel is not None and self._ba_kernel.supports(
                hidden_states, fused_weight
            ):
                projected = self._ba_kernel.proj(hidden_states, fused_weight)
            else:
                projected = torch.nn.functional.linear(hidden_states, fused_weight)
            num_tokens = projected.shape[0]
            n_gate = self.num_v_heads_per_tp
            mixed_qkv = projected[:, : self.conv_dim_per_tp]
            z = projected[:, self.conv_dim_per_tp : self._in_proj_qkvz_rows].view(
                num_tokens, n_gate, self.head_v_dim
            )
            # 32-byte-aligned column blocks (see _refresh_fused_in_proj).
            b = projected[:, self._in_proj_b_col : self._in_proj_b_col + n_gate]
            a = projected[:, self._in_proj_a_col : self._in_proj_a_col + n_gate]
            return mixed_qkv, z, a, b, None
        fused = self._lowm_in_proj(hidden_states, h_fp8) if not is_torch_compiling() else None
        ba_ready = None
        if fused is not None:
            projected_states_qkvz, projected_states_ba = fused
        else:
            qkvz_input = hidden_states
            if h_fp8 is not None and isinstance(self.in_proj_qkvz.quant_method, FP8QDQLinearMethod):
                qkvz_input = h_fp8

            def _compute_projected_states_qkvz():
                return self.in_proj_qkvz(qkvz_input)

            # The unquantized in_proj_ba reads the BF16 copy of a pre-quantized input.
            hidden_states_ba = hidden_states
            if isinstance(hidden_states, Fp8PerTokenQuantizedTensor):
                hidden_states_ba = hidden_states.unquantized_hidden_states

            def _compute_projected_states_ba():
                if (
                    self._ba_kernel is not None
                    and self.in_proj_ba.bias is None
                    and self._ba_kernel.supports(hidden_states_ba, self.in_proj_ba.weight)
                ):
                    return self._ba_kernel.proj(hidden_states_ba, self.in_proj_ba.weight)
                return self.in_proj_ba(hidden_states_ba)

            if h_fp8 is not None and self.mapping.enable_attention_dp:
                # No quant launch precedes in_proj_qkvz after the post-MoE fold, so in_proj_ba goes first on this
                # stream and in_proj_qkvz on the aux stream; otherwise in_proj_qkvz would take the SMs ahead of it.
                projected_states_ba, projected_states_qkvz = maybe_execute_in_parallel(
                    _compute_projected_states_ba,
                    _compute_projected_states_qkvz,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.Attention],
                    self.aux_stream,
                    disable_on_compile=True,
                )
            else:
                projected_states_qkvz, projected_states_ba, ba_ready = (
                    maybe_execute_in_parallel_deferred_join(
                        _compute_projected_states_qkvz,
                        _compute_projected_states_ba,
                        self.event_dict[EventType.Main],
                        self.event_dict[EventType.Attention],
                        self.aux_stream,
                        disable_on_compile=True,
                    )
                )

        # The weight mapper reorders in_proj rows into the dense per-rank
        # layouts [Q|K|V|Z] and [b|a] (see grouped_to_dense_in_proj_qkvz_perm),
        # so every component is a plain column slice of the projection —
        # no split/reshape kernel. Downstream consumers (causal_conv1d,
        # the GDN decode kernels, the gated norm) read these row-strided
        # views in place.
        num_tokens = projected_states_qkvz.shape[0]
        mixed_qkv = projected_states_qkvz[:, : self.conv_dim_per_tp]
        z = projected_states_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = projected_states_ba[:, : self.num_v_heads_per_tp]
        a = projected_states_ba[:, self.num_v_heads_per_tp :]

        return mixed_qkv, z, a, b, ba_ready

    def _postprocess_gdn_output(
        self,
        attn_out: torch.Tensor,
        z: torch.Tensor,
        all_reduce_params: Optional[AllReduceParams] = None,
    ):
        # z is a [num_tokens, num_v_heads, head_v_dim] view of the in_proj
        # output whose (heads, head_dim) block is contiguous per token; the
        # gated norm reads it through its token stride instead of packing a
        # copy.
        attn_out = attn_out.reshape(-1, self.head_v_dim)
        if self._out_proj_fp8_per_token and (rms_norm_gated_fp8_per_token_eligible(attn_out, z)):
            fp8_out, scale = rms_norm_gated_fp8_per_token(
                attn_out, z, self.norm.weight, self.norm.eps
            )
            return self.out_proj(
                Fp8PerTokenQuantizedTensor(fp8_out, scale), all_reduce_params=all_reduce_params
            )
        attn_out = rms_norm_gated_token_major(
            attn_out,
            z,
            self.norm.weight,
            self.norm.eps,
            fp8_scale=self.norm.fp8_scale,
        )
        attn_out = attn_out.view(-1, self.value_dim_per_tp)
        return self.out_proj(attn_out, all_reduce_params=all_reduce_params)

    def _fused_verify_plan(
        self,
        attn_metadata: AttentionMetadata,
        spec_metadata: Optional[SpecMetadata],
        num_rows: int,
    ) -> Optional[FusedVerifyPlan]:
        """The per-call state of a fused target-verify step, or None when the step does not qualify.

        Same conditions as the replay branch of forward_decode (pure decode, speculative cache manager with the
        cached replay, in-layer checkpoint commit) plus the shapes of the fused kernels.
        """
        if (
            not self.fused_verify
            or spec_metadata is None
            or is_torch_compiling()
            or attn_metadata.num_contexts != 0
        ):
            return None
        kv_cache_manager = attn_metadata.kv_cache_manager
        num_decodes = attn_metadata.seq_lens.shape[0]
        if (
            num_decodes == 0
            # The fused kernels read the Triton replay history, not the FlashInfer
            # ring or the GDN MTP replay history.
            or getattr(kv_cache_manager, "use_gdn_flashinfer_ring_replay", False)
            or getattr(kv_cache_manager, "use_gdn_mtp_replay", False)
            or not kv_cache_manager.is_speculative()
            or kv_cache_manager.gdn_replay_partitioned(num_decodes)
        ):
            return None
        draft_token_num = spec_metadata.runtime_draft_len + 1
        replay_metadata = kv_cache_manager.get_replay_state_update_metadata()
        if (
            replay_metadata is None
            or draft_token_num != replay_metadata.replay_step_width
            or num_rows != num_decodes * draft_token_num
        ):
            return None
        layer_cache = kv_cache_manager.mamba_layer_cache(self.layer_idx)
        if layer_cache is None or layer_cache.intermediate_conv_window is None:
            return None
        mamba_metadata = attn_metadata.mamba_metadata
        state_indices = mamba_metadata.state_indices[:num_decodes]
        # Metadata without replay slots of their own addresses the history by the state slots.
        replay_indices = getattr(
            mamba_metadata, "replay_state_indices", mamba_metadata.state_indices
        )[:num_decodes]
        if not (
            _FUSED_VERIFY_MIN_TOKENS <= draft_token_num <= _FUSED_VERIFY_MAX_TOKENS
            and replay_metadata.replay_history_size == _FUSED_VERIFY_HISTORY
            and layer_cache.temporal.dtype == torch.bfloat16
            and state_indices.dtype == torch.int32
            and replay_indices.dtype == torch.int32
        ):
            return None
        conv_weight = self.conv1d.weight
        if conv_weight.dim() == 3:
            conv_weight = conv_weight.view(conv_weight.shape[0], conv_weight.shape[2])
        return FusedVerifyPlan(
            kv_cache_manager=kv_cache_manager,
            num_decodes=num_decodes,
            draft_token_num=draft_token_num,
            replay_metadata=replay_metadata,
            layer_cache=layer_cache,
            state_indices=state_indices,
            replay_indices=replay_indices,
            conv_weight=conv_weight,
        )

    def _fused_verify_replay_norm(
        self,
        plan: FusedVerifyPlan,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Replay + gated RMSNorm (+ FP8) of convolved q|k|v rows; returns the out_proj input."""
        layer_cache = plan.layer_cache
        verify = torch.ops.trtllm.gdn_verify
        if (
            0 < self.verify_tcgen05_min_rows <= mixed_qkv.shape[0]
            and plan.draft_token_num == self.verify_tcgen05_tokens
            and self.norm.fp8_scale is not None
        ):
            from ...kernels.blackwell.gdn_verify_tcgen05 import gdn_verify_tcgen05 as verify
        return verify(
            mixed_qkv,
            z,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.norm.fp8_scale,
            self.norm.eps,
            layer_cache.temporal,
            plan.state_indices,
            layer_cache.old_x,
            layer_cache.old_B,
            layer_cache.old_dt,
            layer_cache.cache_buf_idx,
            layer_cache.prev_num_accepted_tokens,
            plan.replay_indices,
        )

    def _fused_verify_inproj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        plan: FusedVerifyPlan,
    ) -> Optional[torch.Tensor]:
        """The low-M in_proj with the conv1d update in its epilogue (convolved q|k|v, intermediate windows and conv
        state written by the GEMM), then the fused replay + gated RMSNorm: the out_proj input of the decode-only MTP
        target-verify step ``plan`` describes, or None when the in_proj does not qualify."""
        if low_m_gemm_dispatcher(self.in_proj_qkvz) is None:
            return None
        layer_cache = plan.layer_cache
        res = self._lowm_in_proj(
            hidden_states,
            h_fp8,
            conv=dict(
                weight=plan.conv_weight,
                state=layer_cache.conv,
                slots=plan.state_indices,
                windows=layer_cache.intermediate_conv_window,
                tokens=plan.draft_token_num,
            ),
        )
        if res is None:
            return None
        out_qkvz, out_ba = res
        num_tokens = out_qkvz.shape[0]
        mixed_qkv = out_qkvz[:, : self.conv_dim_per_tp]
        z = out_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = out_ba[:, : self.num_v_heads_per_tp]
        a = out_ba[:, self.num_v_heads_per_tp :]
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def _resident_verify_inproj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        plan: FusedVerifyPlan,
    ) -> Optional[torch.Tensor]:
        """in_proj_qkvz on the resident-weight FP8 GEMM with the conv1d update in its epilogue (convolved q|k|v,
        intermediate windows and conv state written by the GEMM), in_proj_ba on the aux stream, then the fused replay
        + gated RMSNorm: the out_proj input of the decode-only MTP target-verify step ``plan`` describes when it has
        at least ``resident_min_rows`` rows, or None when the shapes or the caches do not qualify."""
        if (
            not self.resident_min_rows
            or h_fp8 is None
            or is_torch_compiling()
            or hidden_states.shape[0] < self.resident_min_rows
        ):
            return None
        qkvz = self.in_proj_qkvz
        if (
            not isinstance(qkvz.quant_method, FP8QDQLinearMethod)
            or qkvz.bias is not None
            or h_fp8.dtype != torch.float8_e4m3fn
            or h_fp8.dim() != 2
            or not h_fp8.is_contiguous()
            or qkvz.weight.dtype != torch.float8_e4m3fn
        ):
            return None
        from ...kernels.blackwell import resident_fp8_gemm as resident

        layer_cache = plan.layer_cache
        conv = resident.ConvUpdate(
            weight=plan.conv_weight,
            state=layer_cache.conv,
            slots=plan.state_indices,
            windows=layer_cache.intermediate_conv_window,
            tokens=plan.draft_token_num,
        )
        weight = qkvz.weight
        if plan.conv_weight.shape[0] != self.conv_dim_per_tp or not resident.supports_conv(
            h_fp8, weight, conv
        ):
            return None
        input_scale = qkvz.quant_method.get_static_input_scale(qkvz)
        if input_scale is None:
            return None

        def _qkvz():
            return resident.resident_fp8_gemm(
                h_fp8, weight, input_scale, qkvz.weight_scale, conv=conv
            )

        ba = self.in_proj_ba
        ba_replica = None
        if 0 < self.resident_ba_min_rows <= hidden_states.shape[0] and ba.bias is None:
            from ...kernels.blackwell import inproj_ba_splitk

            if inproj_ba_splitk.supports(hidden_states, ba.weight):
                ba_replica = inproj_ba_splitk.ba_splitk

        def _ba():
            if ba_replica is not None:
                return ba_replica(hidden_states, ba.weight)
            return ba(hidden_states)

        out_qkvz, out_ba, ba_ready = maybe_execute_in_parallel_deferred_join(
            _qkvz,
            _ba,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.Attention],
            self.aux_stream,
            disable_on_compile=True,
        )
        num_tokens = out_qkvz.shape[0]
        mixed_qkv = out_qkvz[:, : self.conv_dim_per_tp]
        z = out_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = out_ba[:, : self.num_v_heads_per_tp]
        a = out_ba[:, self.num_v_heads_per_tp :]
        if ba_ready is not None:
            ba_ready.wait()
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def _fused_verify(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ba_ready: Optional[torch.cuda.Event],
        plan: FusedVerifyPlan,
    ) -> torch.Tensor:
        """The conv1d update kernel, then the fused replay + gated RMSNorm: the out_proj input of the decode-only MTP
        target-verify step ``plan`` describes, when its in_proj did not take the low-M kernel."""
        num_decodes = plan.num_decodes
        draft_token_num = plan.draft_token_num
        layer_cache = plan.layer_cache
        # As forward_decode's replay branch: PDL chain conv1d -> fused replay.
        block_n, num_warps = _verify_conv_launch(num_decodes, mixed_qkv.shape[-1])
        conv_out = causal_conv1d_update_triton(
            mixed_qkv.reshape(num_decodes, draft_token_num, -1).transpose(1, 2),
            layer_cache.conv,
            self.conv1d.weight,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=plan.state_indices,
            intermediate_conv_window=layer_cache.intermediate_conv_window,
            intermediate_state_indices=_verify_intermediate_state_indices(
                plan.kv_cache_manager, num_decodes, plan.state_indices.device
            ),
            launch_dependent_kernels=True,
            launch_with_pdl_wait=True,
            hoist_x=True,
            _block_n=block_n,
            _num_warps=num_warps,
        )
        mixed_qkv = conv_out.transpose(1, 2).reshape(num_decodes * draft_token_num, -1)
        if ba_ready is not None:
            ba_ready.wait()
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def _replay_verify(
        self,
        raw_x: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        num_decodes: int,
        draft_token_num: int,
        replay_metadata,
        layer_cache,
        is_dummy: torch.Tensor,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """MTP target verification through the GDN MTP replay kernel.

        One launch per layer runs the Conv4 update of the raw q|k|v rows and
        the gated delta-rule replay of the accepted history plus the new
        candidates; neither checkpoint changes. The raw candidates are kept for
        the all-layer commit the cache manager issues after acceptance.
        ``raw_x`` holds the pre-conv q|k|v rows and ``b`` / ``a`` the beta and
        decay gate inputs, which may be padded column views of the fused input
        projection; returns [num_decodes, draft_token_num, HV, V].
        """
        assert replay_metadata is not None, (
            "GDN replay enabled but replay metadata was not allocated."
        )
        assert draft_token_num == replay_metadata.replay_step_width, (
            "GDN replay does not support dynamic draft length: "
            f"{draft_token_num} != {replay_metadata.replay_step_width}"
        )
        if gdn_mtp_replay is None:
            raise RuntimeError("GDN MTP replay requires CUTLASS DSL")
        if self.conv1d.bias is not None or self.activation not in ("silu", "swish"):
            raise RuntimeError("GDN MTP replay requires a bias-free SiLU Conv4")
        if output is None:
            output = raw_x.new_empty(
                num_decodes, draft_token_num, self.num_v_heads_per_tp, self.head_v_dim
            )
        row_stride = raw_x.stride(0)
        gdn_mtp_replay(
            raw_x=raw_x.as_strided(
                (num_decodes, draft_token_num, self.conv_dim_per_tp),
                (draft_token_num * row_stride, row_stride, 1),
            ),
            conv_weight=self.conv1d.weight,
            conv_state=conv_states,
            b=b,
            a=a,
            checkpoint=ssm_states,
            state_indices=state_indices[:num_decodes],
            replay_indices=replay_indices[:num_decodes],
            is_dummy=is_dummy,
            history_u=layer_cache.old_x,
            history_k=layer_cache.old_B,
            history_G=layer_cache.old_dt,
            history_len=layer_cache.prev_num_accepted_tokens,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            output=output,
            candidate_x=layer_cache.intermediate_conv_window[:num_decodes],
        )
        return output

    def _replay_verify_recurrent(
        self,
        query,
        key,
        value,
        a,
        b,
        ssm_states,
        state_indices_d,
        num_decodes,
        draft_token_num,
        replay_metadata,
        layer_cache,
        replay_work_items,
        replay_n_writes,
        output_d=None,
        packed_qkv=None,
        use_all_layer_commit=False,
        replay_indices_d=None,
    ):
        """Run MTP target verification via the replay kernel.

        This avoids intermediate-state writes and accepted-state copies; commits
        are deferred via the compact history cache. Cached replay reuses the
        Mamba2 fields as old_x<->U, old_B<->normalized k, and
        old_dt<->cumulative G.
        With FlashInfer ring replay, the history lives in per-layer rings and
        each slot's ring start (cache_base) instead.
        The checkpoint is addressed by ``state_indices_d``; the history and its
        bookkeeping by ``replay_indices_d``, which default to the state slots.
        """
        assert replay_metadata is not None, (
            "GDN replay enabled but replay metadata was not allocated."
        )
        assert draft_token_num == replay_metadata.replay_step_width, (
            "GDN replay does not support dynamic draft length yet: "
            f"{draft_token_num} != {replay_metadata.replay_step_width}"
        )
        if draft_token_num > 8 or replay_metadata.replay_history_size > 16:
            raise RuntimeError(
                "GDN cached replay requires draft_token_num <= 8 and replay_history_size <= 16."
            )
        state_indices = state_indices_d[:num_decodes]
        replay_indices = (
            state_indices if replay_indices_d is None else replay_indices_d[:num_decodes]
        )
        if layer_cache.cache_base is not None:
            # FlashInfer reads the history length and ring start per batch row.
            # It addresses the rings by the state slot, so ring buffers share
            # the recurrent-state slots and the replay slots equal them.
            slots = replay_indices.long()
            return flashinfer_cached_replay_update(
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                ssm_states=ssm_states,
                state_indices=state_indices,
                k_ring=layer_cache.k_ring,
                u_ring=layer_cache.u_ring,
                g_ring=layer_cache.g_ring,
                hist_len=layer_cache.prev_num_accepted_tokens[slots],
                cache_base=layer_cache.cache_base[slots],
                history_size=replay_metadata.replay_history_size,
                output=output_d,
            )
        return fused_recurrent_gated_delta_rule_cached_replay_update(
            q=query,
            k=key,
            v=value,
            g=a,
            beta=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            launch_with_pdl=True,
            ssm_states=ssm_states,
            state_indices=state_indices,
            old_u=layer_cache.old_x,
            old_k=layer_cache.old_B,
            old_G=layer_cache.old_dt,
            old_beta=layer_cache.old_dA_cumsum,
            cache_buf_idx=layer_cache.cache_buf_idx,
            prev_num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
            history_size=replay_metadata.replay_history_size,
            replay_work_items=replay_work_items,
            n_writes=replay_n_writes,
            use_qk_l2norm_in_kernel=True,
            packed_qkv=packed_qkv,
            use_all_layer_commit=use_all_layer_commit,
            output=output_d,
            replay_indices=replay_indices,
            replay_value_tile=self._replay_value_tile,
        )

    def forward_decode(
        self,
        conv_states,
        ssm_states,
        query_start_loc_long,
        spec_metadata: Optional[SpecMetadata] = None,
        intermediate_conv_states: Optional[torch.Tensor] = None,
        intermediate_ssm_states: Optional[torch.Tensor] = None,
        is_target_verify: bool = False,
        output: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        mixed_qkv = kwargs["mixed_qkv"]
        a = kwargs["a"]
        b = kwargs["b"]
        cache_indices = kwargs["cache_indices"]
        num_decodes = kwargs["num_decodes"]

        if is_target_verify:
            draft_token_num = spec_metadata.runtime_draft_len + 1
            assert num_decodes > 0
            assert mixed_qkv.shape[0] == num_decodes * draft_token_num
            assert a.shape[0] == num_decodes * draft_token_num
            assert b.shape[0] == num_decodes * draft_token_num
            assert intermediate_conv_states is not None
            assert kwargs.get("use_replay", False) or intermediate_ssm_states is not None

            if kwargs.get("use_mtp_replay", False):
                # The GDN MTP replay kernel runs the Conv4 update itself.
                output_d = None
                if output is not None:
                    output_d = output.view(
                        num_decodes, draft_token_num, self.num_v_heads_per_tp, self.head_v_dim
                    )
                return self._replay_verify(
                    raw_x=mixed_qkv,
                    b=b,
                    a=a,
                    conv_states=conv_states,
                    ssm_states=ssm_states,
                    state_indices=cache_indices,
                    replay_indices=kwargs["replay_state_indices_d"],
                    num_decodes=num_decodes,
                    draft_token_num=draft_token_num,
                    replay_metadata=kwargs.get("replay_metadata"),
                    layer_cache=kwargs.get("layer_cache"),
                    is_dummy=kwargs["replay_is_dummy"],
                    output=output_d,
                ).view(1, num_decodes * draft_token_num, self.num_v_heads_per_tp, self.head_v_dim)

            # Speculative verification path:
            # 1. run conv update with per-step intermediate cache writes
            # 2. run recurrent delta rule with intermediate SSM-state cache writes
            # 3. defer final state selection to kv_cache_manager.update_mamba_states()
            intermediate_state_indices = kwargs["intermediate_state_indices"]

            mixed_qkv_reshaped = mixed_qkv.reshape(num_decodes, draft_token_num, -1).transpose(1, 2)
            mixed_qkv_processed = causal_conv1d_update_triton(
                mixed_qkv_reshaped,
                conv_states,
                self.conv1d.weight,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=cache_indices[:num_decodes],
                intermediate_conv_window=intermediate_conv_states,
                intermediate_state_indices=intermediate_state_indices,
                # PDL chain: in_proj GEMM -> conv1d -> replay verify kernel (replay only)
                launch_dependent_kernels=kwargs.get("use_replay", False),
                launch_with_pdl_wait=kwargs.get("use_replay", False),
                hoist_x=True,
            )
            mixed_qkv = mixed_qkv_processed.transpose(1, 2).reshape(
                num_decodes * draft_token_num, -1
            )

            key_size = self.key_dim // self.attn_tp_size
            query = mixed_qkv[..., :key_size]
            key = mixed_qkv[..., key_size : key_size * 2]
            value = mixed_qkv[..., key_size * 2 :]

            query = query.reshape(
                num_decodes, draft_token_num, self.num_k_heads // self.attn_tp_size, self.head_k_dim
            )
            key = key.reshape(
                num_decodes, draft_token_num, self.num_k_heads // self.attn_tp_size, self.head_k_dim
            )
            value = value.reshape(
                num_decodes, draft_token_num, self.num_v_heads // self.attn_tp_size, self.head_v_dim
            )

            a = a.reshape(num_decodes, draft_token_num, -1)
            b = b.reshape(num_decodes, draft_token_num, -1)

            # Prefer the FlashInfer MTP kernel (raw a/b gating in-kernel,
            # initial state gathered from the pool via cache indices, per-step
            # intermediate states written to the batch-scoped [:num_decodes]
            # prefix consumed by update_mamba_states()); fall back to the
            # Triton recurrent kernel when unavailable.
            if kwargs.get("use_replay", False):
                output_d = None
                if output is not None:
                    output_d = output.view(
                        num_decodes,
                        draft_token_num,
                        self.num_v_heads // self.attn_tp_size,
                        self.head_v_dim,
                    )
                return self._replay_verify_recurrent(
                    query,
                    key,
                    value,
                    a,
                    b,
                    ssm_states,
                    cache_indices,
                    num_decodes,
                    draft_token_num,
                    kwargs.get("replay_metadata"),
                    kwargs.get("layer_cache"),
                    kwargs.get("replay_work_items"),
                    kwargs.get("replay_n_writes"),
                    output_d,
                    packed_qkv=mixed_qkv,
                    use_all_layer_commit=kwargs.get("use_cached_replay_all_layer_commit", False),
                    replay_indices_d=kwargs.get("replay_state_indices_d"),
                ).view(
                    1,
                    num_decodes * draft_token_num,
                    self.num_v_heads // self.attn_tp_size,
                    self.head_v_dim,
                )

            if _can_use_flashinfer_gdn_verify(
                ssm_states, self.head_k_dim, self.head_v_dim, draft_token_num
            ):
                output_d = None
                if output is not None:
                    output_d = output.view(
                        num_decodes,
                        draft_token_num,
                        self.num_v_heads // self.attn_tp_size,
                        self.head_v_dim,
                    )
                return _flashinfer_gdn_verify(
                    A_log=self.A_log,
                    a=a,
                    dt_bias=self.dt_bias,
                    softplus_beta=1.0,
                    softplus_threshold=20.0,
                    q=query,
                    k=key,
                    v=value,
                    b=b,
                    initial_state_source=ssm_states,
                    initial_state_indices=cache_indices[:num_decodes],
                    intermediate_states_buffer=intermediate_ssm_states[:num_decodes],
                    scale=self.head_k_dim**-0.5,
                    use_qk_l2norm_in_kernel=True,
                    output=output_d,
                ).view(
                    1,
                    num_decodes * draft_token_num,
                    self.num_v_heads // self.attn_tp_size,
                    self.head_v_dim,
                )

            beta = b.sigmoid()
            g = fused_gdn_gating(
                self.A_log,
                a.view(num_decodes * draft_token_num, -1),
                self.dt_bias,
            ).reshape(num_decodes, draft_token_num, -1)

            # Keep intermediate-state indexing consistent with Mamba2Mixer:
            # cache slots [0..num_decodes-1] are consumed by
            # MambaCacheManager.update_mamba_states(), while initial states are
            # gathered from real slot indices.
            recurrent_state_source = ssm_states[cache_indices[:num_decodes]]
            recurrent_state_indices = kwargs["intermediate_state_indices"]

            output_d = None
            if output is not None:
                output_d = output.view(
                    num_decodes,
                    draft_token_num,
                    self.num_v_heads // self.attn_tp_size,
                    self.head_v_dim,
                )

            attn_out = fused_recurrent_gated_delta_rule_update(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                initial_state_source=recurrent_state_source,
                initial_state_indices=recurrent_state_indices,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                intermediate_states_buffer=intermediate_ssm_states,
                cache_steps=draft_token_num,
                output=output_d,
            )
            return attn_out.view(
                1,
                num_decodes * draft_token_num,
                self.num_v_heads // self.attn_tp_size,
                self.head_v_dim,
            )

        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            self.conv1d.weight,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=cache_indices,
        )

        return self._recurrent_update(
            mixed_qkv, a, b, ssm_states, cache_indices, query_start_loc_long, output
        )

    def _recurrent_update(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc_long: torch.Tensor,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Keep q/k/v as views over mixed_qkv so the fused decode kernel can
        # consume their native strides without forcing packed copies.
        query = mixed_qkv[..., : self.key_dim_per_tp]
        key = mixed_qkv[..., self.key_dim_per_tp : self.key_dim_per_tp * 2]
        value = mixed_qkv[..., self.key_dim_per_tp * 2 :]
        seq_len = query.shape[0]
        query = query.view(1, seq_len, self.num_k_heads_per_tp, self.head_k_dim)
        key = key.view(1, seq_len, self.num_k_heads_per_tp, self.head_k_dim)
        value = value.view(1, seq_len, self.num_v_heads_per_tp, self.head_v_dim)

        core_attn_out = fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc_long,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            output=output,
        )

        return core_attn_out

    def forward_extend(
        self,
        conv_states,
        ssm_states,
        spec_metadata: Optional[SpecMetadata] = None,
        intermediate_conv_states: Optional[torch.Tensor] = None,
        intermediate_ssm_states: Optional[torch.Tensor] = None,
        is_target_verify: bool = False,
        output: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        mixed_qkv = kwargs["mixed_qkv"]
        a = kwargs["a"]
        b = kwargs["b"]
        batch_size = kwargs["batch_size"]
        has_initial_states = kwargs.get("has_initial_states_bs")
        if has_initial_states is None:
            has_initial_states = kwargs["has_initial_states"][:batch_size]
        cache_indices = kwargs["cache_indices"]
        query_start_loc = kwargs["query_start_loc"]
        query_start_loc_long = kwargs["query_start_loc_long"]
        num_prefill_tokens = kwargs["num_prefill_tokens"]
        num_decode_tokens = kwargs["num_decode_tokens"]
        state_indices_p = kwargs["state_indices_p"]
        state_indices_d = kwargs["state_indices_d"]
        num_prefill = kwargs["num_prefill"]
        num_decodes = kwargs["num_decodes"]
        state_workspace = kwargs.get("state_workspace")
        cu_seqlens_cpu = kwargs.get("cu_seqlens_cpu")
        inforward_split = kwargs.get("inforward_split")
        periodic = kwargs.get("periodic_snapshot")
        if periodic is not None:
            if (
                batch_size != 1
                or num_prefill != 1
                or num_decode_tokens
                or num_decodes
                or is_target_verify
                or inforward_split is not None
                or not _use_flashinfer_gdn_prefill()
                or mixed_qkv.shape[0] != periodic.entry.end - periodic.entry.start
            ):
                raise RuntimeError("Periodic GDN snapshots require one context and no decode rows")
            _periodic_snapshot_conv_states(mixed_qkv, periodic, kwargs["periodic_stage"][1])
        # Gate convention of the resolved prefill scan (see _gdn_prefill_uses_flashinfer).
        g_linear = kwargs.get("g_linear")
        if g_linear is None:
            g_linear = _gdn_prefill_uses_flashinfer()
        # (post-conv decode rows, a, b) when they take the recurrent kernel instead of the scan.
        decode_recurrent: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        # FlashInfer's packed views of the scratch-backed post-conv outputs.
        packed: Optional[_PackedPostConv] = None

        conv_states_to_use = conv_states
        use_mtp_replay = kwargs.get("use_mtp_replay", False)
        # Context-only batches may take the fused prefill conv, which leaves mixed_qkv untouched. Not under
        # FORCE_DETERMINISTIC: its q / k L2 norms differ from the stock kernels that prefill next to decodes.
        fused_conv = (
            num_decode_tokens == 0
            and self.fused_prefill_conv
            and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
            and gdn_prefill_conv_eligible(
                mixed_qkv,
                self.conv1d.weight,
                conv_states_to_use,
                query_start_loc,
                cache_indices,
                has_initial_states,
            )
        )
        if periodic is not None:
            if fused_conv:
                query, key, value, g, beta, _ = self._fused_prefill_conv_post(
                    mixed_qkv,
                    conv_states_to_use,
                    query_start_loc,
                    cache_indices,
                    has_initial_states,
                    a,
                    b,
                    g_linear,
                )
            else:
                query, key, value, g, beta, _ = self._prefill_conv_post_conv(
                    mixed_qkv,
                    conv_states_to_use,
                    has_initial_states,
                    cache_indices,
                    query_start_loc,
                    a,
                    b,
                    g_linear,
                )
            return _periodic_snapshot_prefill_core(
                query,
                key,
                value,
                g,
                beta,
                ssm_states,
                cache_indices,
                periodic,
                kwargs["periodic_stage"][0],
                output,
                g_is_linear=g_linear,
                state_workspace=state_workspace,
            )

        inforward_window = None
        if inforward_split is not None:
            if num_decode_tokens > 0 or is_target_verify:
                raise RuntimeError("In-forward Mamba snapshots need a context-only batch")
            if not (
                fused_conv
                and self.fused_split_copies
                and split_conv_states_ok(conv_states, mixed_qkv, kwargs["inforward_stage"][1])
            ):
                # The convolution state at P: the d_conv - 1 raw inputs before P.
                inforward_window = mixed_qkv.index_select(0, inforward_split.conv_win)

        if num_decode_tokens > 0:
            mixed_qkv_p = mixed_qkv[:num_prefill_tokens]
            mixed_qkv_d = mixed_qkv[num_prefill_tokens:]
            query_start_loc_p = kwargs.get("query_start_loc_p")
            if query_start_loc_p is None:
                query_start_loc_p = query_start_loc[: num_prefill + 1]
            has_initial_states_p = kwargs.get("has_initial_states_p")
            if has_initial_states_p is None:
                has_initial_states_p = has_initial_states[:num_prefill]

            if is_target_verify:
                a_d = a[num_prefill_tokens:]
                b_d = b[num_prefill_tokens:]
                draft_token_num = spec_metadata.runtime_draft_len + 1
                assert num_decodes > 0
                assert mixed_qkv_d.shape[0] == num_decodes * draft_token_num
                assert a_d.shape[0] == num_decodes * draft_token_num
                assert b_d.shape[0] == num_decodes * draft_token_num
                assert intermediate_conv_states is not None
                assert kwargs.get("use_replay", False) or intermediate_ssm_states is not None

                # The GDN MTP replay kernel runs the Conv4 update itself.
                if not use_mtp_replay:
                    intermediate_state_indices = kwargs["intermediate_state_indices"]
                    mixed_qkv_d = mixed_qkv_d.reshape(num_decodes, draft_token_num, -1).transpose(
                        1, 2
                    )
                    mixed_qkv_d = causal_conv1d_update_triton(
                        mixed_qkv_d,
                        conv_states_to_use,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        activation=self.activation,
                        conv_state_indices=state_indices_d,
                        intermediate_conv_window=intermediate_conv_states,
                        intermediate_state_indices=intermediate_state_indices,
                        # PDL chain: conv1d -> replay verify kernel (replay only)
                        launch_dependent_kernels=kwargs.get("use_replay", False),
                        hoist_x=True,
                    )
                    mixed_qkv_d = mixed_qkv_d.transpose(1, 2).reshape(num_decode_tokens, -1)
            else:
                mixed_qkv_d = causal_conv1d_update(
                    mixed_qkv_d,
                    conv_states_to_use,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    activation=self.activation,
                    conv_state_indices=state_indices_d,
                )
            if is_target_verify:
                if num_prefill_tokens > 0:
                    query_p, key_p, value_p, g_p, beta_p, _ = self._prefill_conv_post_conv(
                        mixed_qkv_p,
                        conv_states_to_use,
                        has_initial_states_p,
                        state_indices_p,
                        query_start_loc_p,
                        a[:num_prefill_tokens],
                        b[:num_prefill_tokens],
                        g_linear,
                        beta_dtype=b.dtype,
                        scratch=False,
                    )
                layer_cache = kwargs.get("layer_cache")
                if use_mtp_replay:
                    pass  # The replay kernel reads the raw q|k|v rows.
                elif (
                    kwargs.get("use_replay", False)
                    and layer_cache is not None
                    and layer_cache.cache_base is not None
                ):
                    # FlashInfer ring replay needs q/k/v as slices of one buffer
                    # (strided mode), so slice the conv output like forward_decode.
                    key_size = self.key_dim // self.attn_tp_size
                    query_d = mixed_qkv_d[..., :key_size]
                    key_d = mixed_qkv_d[..., key_size : key_size * 2]
                    value_d = mixed_qkv_d[..., key_size * 2 :]
                else:
                    # Copies q/k/v into separate contiguous tensors.
                    query_d, key_d, value_d = pack_gdn_decode_qkv(
                        mixed_qkv_d,
                        self.num_k_heads_per_tp,
                        self.head_k_dim,
                        self.num_v_heads_per_tp,
                        self.head_v_dim,
                    )
            else:
                # Prefill rows only; the decode rows go through the recurrent
                # kernel after the scan (see _mixed_decode_recurrent), so a bounded
                # prefill state workspace holds prefill requests only.
                assert num_decode_tokens == num_decodes, "mixed decode rows are one token each"
                decode_recurrent = (mixed_qkv_d, a[num_prefill_tokens:], b[num_prefill_tokens:])
                query, key, value, g, beta, packed = self._prefill_conv_post_conv(
                    mixed_qkv_p,
                    conv_states_to_use,
                    has_initial_states_p,
                    state_indices_p,
                    query_start_loc_p,
                    a[:num_prefill_tokens],
                    b[:num_prefill_tokens],
                    g_linear,
                )
        elif fused_conv:
            query, key, value, g, beta, packed = self._fused_prefill_conv_post(
                mixed_qkv,
                conv_states_to_use,
                query_start_loc,
                cache_indices,
                has_initial_states,
                a,
                b,
                g_linear,
            )
            if inforward_split is not None:
                if inforward_window is None:
                    # One launch: stage the live states, then load the window at P straight from mixed_qkv.
                    split_conv_states(
                        conv_states, mixed_qkv, inforward_split, kwargs["inforward_stage"][1]
                    )
                else:
                    _inforward_split_conv_states(
                        conv_states, inforward_window, inforward_split, kwargs["inforward_stage"][1]
                    )
        else:
            query, key, value, g, beta, packed = self._prefill_conv_post_conv(
                mixed_qkv,
                conv_states_to_use,
                has_initial_states,
                cache_indices,
                query_start_loc,
                a,
                b,
                g_linear,
            )
            if inforward_split is not None:
                _inforward_split_conv_states(
                    conv_states, inforward_window, inforward_split, kwargs["inforward_stage"][1]
                )

        if is_target_verify and num_decode_tokens > 0:
            attn_out_prefill = None
            if num_prefill_tokens > 0:
                output_p = output[:, :num_prefill_tokens, :, :] if output is not None else None
                # Same indexed, in-place state I/O as the non-verify prefill path
                # below: read each request's initial state from its pool slot and
                # write the final state back to it inside the kernel, instead of
                # gathering a [num_prefill, H, V, K] copy and scattering it back.
                # Preconditions match that path: fresh slots were zeroed in
                # forward_core, and prefill slots never alias the decode slots
                # verified in the same step.
                attn_out_prefill, _ = chunk_gated_delta_rule(
                    q=query_p,
                    k=key_p,
                    v=value_p,
                    g=g_p,
                    beta=beta_p,
                    initial_state=ssm_states,
                    initial_state_indices=state_indices_p,
                    inplace_indexed_state_update=True,
                    output_final_state=False,
                    cu_seqlens=query_start_loc_long[: num_prefill + 1],
                    head_first=False,
                    use_qk_l2norm_in_kernel=False,
                    output=output_p,
                    state_workspace=state_workspace,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    g_is_linear=g_linear,
                )

            draft_token_num = spec_metadata.runtime_draft_len + 1
            if use_mtp_replay:
                output_d = None
                if output is not None:
                    output_d = output[:, num_prefill_tokens:, :, :].view(
                        num_decodes, draft_token_num, self.num_v_heads_per_tp, self.head_v_dim
                    )
                attn_out_decode = self._replay_verify(
                    raw_x=mixed_qkv_d,
                    b=b_d,
                    a=a_d,
                    conv_states=conv_states_to_use,
                    ssm_states=ssm_states,
                    state_indices=state_indices_d,
                    replay_indices=kwargs["replay_state_indices_d"],
                    num_decodes=num_decodes,
                    draft_token_num=draft_token_num,
                    replay_metadata=kwargs.get("replay_metadata"),
                    layer_cache=kwargs.get("layer_cache"),
                    is_dummy=kwargs["replay_is_dummy"],
                    output=output_d,
                ).reshape(1, num_decode_tokens, self.num_v_heads_per_tp, self.head_v_dim)
                if output is not None:
                    return output
                if attn_out_prefill is None:
                    return attn_out_decode
                return torch.cat((attn_out_prefill, attn_out_decode), dim=1)

            query_d = query_d.reshape(
                num_decodes, draft_token_num, self.num_k_heads // self.attn_tp_size, self.head_k_dim
            )
            key_d = key_d.reshape(
                num_decodes, draft_token_num, self.num_k_heads // self.attn_tp_size, self.head_k_dim
            )
            value_d = value_d.reshape(
                num_decodes, draft_token_num, self.num_v_heads // self.attn_tp_size, self.head_v_dim
            )

            a_d = a_d.reshape(num_decodes, draft_token_num, -1)
            b_d = b_d.reshape(num_decodes, draft_token_num, -1)
            out_v_heads = self.num_v_heads // self.attn_tp_size

            output_d = None
            if output is not None:
                output_d = output[:, num_prefill_tokens:, :, :].view(
                    num_decodes,
                    draft_token_num,
                    out_v_heads,
                    self.head_v_dim,
                )

            if kwargs.get("use_replay", False):
                attn_out_decode = self._replay_verify_recurrent(
                    query_d,
                    key_d,
                    value_d,
                    a_d,
                    b_d,
                    ssm_states,
                    state_indices_d,
                    num_decodes,
                    draft_token_num,
                    kwargs.get("replay_metadata"),
                    kwargs.get("layer_cache"),
                    kwargs.get("replay_work_items"),
                    kwargs.get("replay_n_writes"),
                    output_d,
                    use_all_layer_commit=kwargs.get("use_cached_replay_all_layer_commit", False),
                    replay_indices_d=kwargs.get("replay_state_indices_d"),
                ).reshape(1, num_decode_tokens, out_v_heads, self.head_v_dim)
            elif _can_use_flashinfer_gdn_verify(
                ssm_states, self.head_k_dim, self.head_v_dim, draft_token_num
            ):
                # FI gathers the initial state from the pool via state_indices_d
                # (no host gather) and writes batch-scoped intermediate states;
                # the [:num_decodes] prefix matches update_mamba_states()'s rows.
                attn_out_decode = _flashinfer_gdn_verify(
                    A_log=self.A_log,
                    a=a_d,
                    dt_bias=self.dt_bias,
                    softplus_beta=1.0,
                    softplus_threshold=20.0,
                    q=query_d,
                    k=key_d,
                    v=value_d,
                    b=b_d,
                    initial_state_source=ssm_states,
                    initial_state_indices=state_indices_d,
                    intermediate_states_buffer=intermediate_ssm_states[:num_decodes],
                    scale=self.head_k_dim**-0.5,
                    use_qk_l2norm_in_kernel=True,
                    output=output_d,
                ).reshape(1, num_decode_tokens, out_v_heads, self.head_v_dim)
            else:
                beta_d = b_d.sigmoid()
                g_d = fused_gdn_gating(
                    self.A_log,
                    a_d.view(num_decodes * draft_token_num, -1),
                    self.dt_bias,
                ).reshape(num_decodes, draft_token_num, -1)

                recurrent_state_source = ssm_states[state_indices_d]
                recurrent_state_indices = kwargs["intermediate_state_indices"]

                attn_out_decode = fused_recurrent_gated_delta_rule_update(
                    q=query_d,
                    k=key_d,
                    v=value_d,
                    g=g_d,
                    beta=beta_d,
                    initial_state_source=recurrent_state_source,
                    initial_state_indices=recurrent_state_indices,
                    use_qk_l2norm_in_kernel=True,
                    disable_state_update=True,
                    intermediate_states_buffer=intermediate_ssm_states,
                    cache_steps=draft_token_num,
                    output=output_d,
                ).view(1, num_decode_tokens, out_v_heads, self.head_v_dim)

            if output is not None:
                return output
            if attn_out_prefill is None:
                return attn_out_decode
            return torch.cat((attn_out_prefill, attn_out_decode), dim=1)

        if inforward_split is not None:
            return _inforward_split_prefill_core(
                query,
                key,
                value,
                g,
                beta,
                ssm_states,
                inforward_split,
                kwargs["inforward_stage"][0],
                output,
                g_is_linear=g_linear,
                fused_copies=self.fused_split_copies,
            )

        if (
            kwargs.get("scan_state_indices") is not None
            and kwargs.get("scan_cu_seqlens") is not None
        ):
            scan_state_indices = kwargs["scan_state_indices"]
            scan_cu_seqlens = kwargs["scan_cu_seqlens"]
        else:
            scan_state_indices = cache_indices
            scan_cu_seqlens = query_start_loc_long
        output_p = output
        if decode_recurrent is not None:
            # The scan covers the context rows only; its output lands in the
            # leading rows of ``output`` (context tokens are packed first).
            layout = kwargs.get("scan_prefill_layout")
            if layout is None:
                layout = _mixed_scan_prefill_layout(
                    num_prefill, scan_state_indices, scan_cu_seqlens
                )
            scan_state_indices, scan_cu_seqlens = layout
            if output is not None:
                output_p = output[:, :num_prefill_tokens]
        # Plain chunked kernel with indexed pool I/O for short prefills (one
        # launch); FlashInfer's own heuristic above the threshold.
        use_cp = _gdn_prefill_use_cp(num_prefill_tokens)
        core_attn_out = None
        if packed is not None and g_linear and use_cp is False and output_p is not None:
            # FlashInfer's layouts straight from the scratch views: the launch
            # only, none of the adapter's layout / dtype / validation work.
            if chunk_gated_delta_rule_indexed_direct(
                *packed, output_p.squeeze(0), scan_cu_seqlens, ssm_states, scan_state_indices
            ):
                core_attn_out = output_p
        if core_attn_out is None:
            core_attn_out, _ = chunk_gated_delta_rule(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                initial_state=ssm_states,
                initial_state_indices=scan_state_indices,
                # This path writes recurrent state directly back into the shared
                # pool; callers **must** ensure cache_indices do not alias live slots.
                inplace_indexed_state_update=True,
                output_final_state=False,
                cu_seqlens=scan_cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output=output_p,
                use_cp=use_cp,
                state_workspace=state_workspace,
                cu_seqlens_cpu=cu_seqlens_cpu,
                g_is_linear=g_linear,
            )
        if decode_recurrent is not None:
            mixed_qkv_d, a_d, b_d = decode_recurrent
            decode_slots = kwargs.get("decode_state_indices")
            if decode_slots is None:
                decode_slots = state_indices_d
            elif decode_slots.shape[0] != num_decodes:
                decode_slots = decode_slots[:num_decodes]
            decode_cu_seqlens_long = kwargs.get("decode_cu_seqlens_long")
            attn_out_decode = self._mixed_decode_recurrent(
                mixed_qkv_d,
                a_d,
                b_d,
                ssm_states,
                decode_slots,
                decode_cu_seqlens_long
                if decode_cu_seqlens_long is not None
                else query_start_loc_long[num_prefill:] - num_prefill_tokens,
                output[:, num_prefill_tokens:] if output is not None else None,
            )
            if output is not None:
                return output
            return torch.cat((core_attn_out, attn_out_decode), dim=1)

        return core_attn_out

    def _get_prefill_state_workspace(
        self, attn_metadata: AttentionMetadata, ssm_states: torch.Tensor
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Reserve bounded state scratch on first use and reuse it across layers."""
        # Blackwell uses indexed pool I/O directly, without state scratch.
        if not _use_flashinfer_gdn_prefill() or is_sm_100f():
            return None
        key = (ssm_states.device, ssm_states.shape[1:])
        # First use during warmup reserves the configured capacity, not the current batch.
        # Sequential layers share this persistent input/output scratch.
        workspaces = self.model_config.extra_attrs.setdefault("gdn_state_workspaces", {})
        workspace = workspaces.get(key)
        state_bytes = math.prod(ssm_states.shape[1:]) * torch.float32.itemsize
        capacity = min(
            attn_metadata.max_num_sequences or attn_metadata.max_num_requests,
            attn_metadata.max_num_tokens,
            max(1, _PREFILL_STATE_WORKSPACE_BYTES // state_bytes),
        )
        if workspace is None or workspace[0].shape[0] < capacity:
            state_in = torch.empty(
                (capacity, *ssm_states.shape[1:]), dtype=torch.float32, device=ssm_states.device
            )
            workspace = workspaces[key] = (state_in, torch.empty_like(state_in))
        return workspace

    def _mixed_decode_recurrent(
        self,
        mixed_qkv_d: torch.Tensor,
        a_d: torch.Tensor,
        b_d: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices_d: torch.Tensor,
        cu_seqlens_long: torch.Tensor,
        output_d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The decode rows of a mixed iteration through the standard decode kernel.

        Same kernel and same raw inputs (post-conv q/k/v views, raw ``a``/``b``
        gates, in-kernel L2 norm) as ``forward_decode``'s standard path, so the
        decode requests of a mixed iteration follow exactly the numerics of a
        pure-decode iteration. Updates the pool slots ``state_indices_d`` in place.

        With a preallocated output, a bf16 pool and 32-byte aligned gate columns
        and slot buffer (the fused in_proj layout and GDNMambaMetadata's decode slot
        buffer provide both) the batched views go straight to FlashInfer's
        launcher (flashinfer_gdn_decode_t1); the same kernel, without the two
        adapter layers.
        """
        n = mixed_qkv_d.shape[0]
        kd = self.key_dim_per_tp
        hk, dk, hv, dv = (
            self.num_k_heads_per_tp,
            self.head_k_dim,
            self.num_v_heads_per_tp,
            self.head_v_dim,
        )
        if (
            output_d is not None
            and flashinfer_gdn_decode_direct_available(ssm_states.dtype, dk, dv)
            and state_indices_d.dtype == torch.int32
            and a_d.data_ptr() % 32 == 0
            and b_d.data_ptr() % 32 == 0
            and state_indices_d.data_ptr() % 32 == 0
        ):
            flashinfer_gdn_decode_t1(
                self.A_log,
                self.dt_bias,
                mixed_qkv_d[:, :kd].view(n, 1, hk, dk),
                mixed_qkv_d[:, kd : 2 * kd].view(n, 1, hk, dk),
                mixed_qkv_d[:, 2 * kd :].view(n, 1, hv, dv),
                a_d.view(n, 1, hv),
                b_d.view(n, 1, hv),
                ssm_states,
                state_indices_d,
                output_d.view(n, 1, hv, dv),
                dk**-0.5,
            )
            return output_d
        query = mixed_qkv_d[..., : self.key_dim_per_tp].view(
            1, n, self.num_k_heads_per_tp, self.head_k_dim
        )
        key = mixed_qkv_d[..., self.key_dim_per_tp : self.key_dim_per_tp * 2].view(
            1, n, self.num_k_heads_per_tp, self.head_k_dim
        )
        value = mixed_qkv_d[..., self.key_dim_per_tp * 2 :].view(
            1, n, self.num_v_heads_per_tp, self.head_v_dim
        )
        return fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a_d,
            b=b_d,
            initial_state_source=ssm_states,
            initial_state_indices=state_indices_d,
            cu_seqlens=cu_seqlens_long,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            output=output_d,
        )

    def _prefill_conv_input(self, mixed_qkv_p: torch.Tensor) -> torch.Tensor:
        """Transposed ``[conv_dim, num_prefill_tokens]`` conv input of the prefill rows."""
        num_tokens, width = mixed_qkv_p.shape
        out = _prefill_scratch().conv_input(
            width, num_tokens, mixed_qkv_p.dtype, mixed_qkv_p.device
        )
        return extract_transpose_prefill_slice(
            mixed_qkv_p, num_tokens, 0, width, out=out, check=False
        )

    def _prefill_conv(
        self,
        mixed_qkv_p: torch.Tensor,
        conv_states: torch.Tensor,
        has_initial_state: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ):
        """The prefill causal conv. Token-major (``TRTLLM_MAMBA_TOKEN_MAJOR_CONV``): the
        [tokens, conv_dim] projection slice is handed to the kernel as its transposed
        view and the result is written token-major into the scratch (no extract-transpose
        launch, no copy). Returns the ``[conv_dim, tokens]`` conv output view."""
        if self._token_major_conv and mixed_qkv_p.stride(1) == 1:
            num_tokens, width = mixed_qkv_p.shape
            out = _prefill_scratch().conv_out(
                width, num_tokens, mixed_qkv_p.dtype, mixed_qkv_p.device
            )
            return causal_conv1d_fn(
                mixed_qkv_p.t(),
                self.conv1d.weight,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_states,
                has_initial_state=has_initial_state,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                out=out.t(),
            )
        x_t = self._prefill_conv_input(mixed_qkv_p)
        return causal_conv1d_fn(
            x_t,
            self.conv1d.weight,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=conv_states,
            has_initial_state=has_initial_state,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

    def _prefill_conv_post_conv(
        self,
        mixed_qkv_p: torch.Tensor,
        conv_states: torch.Tensor,
        has_initial_state: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        g_linear: bool,
        beta_dtype: torch.dtype = torch.float32,
        scratch: bool = True,
    ):
        """The prefill causal conv, then fused_gdn_post_conv: ``(q, k, v, g, beta, packed)``.

        With ``scratch`` the outputs are scratch-backed and ``packed`` is their
        ``_PackedPostConv``; otherwise they are new tensors and ``packed`` is None.
        With ``_fused_conv_post_conv`` one kernel does both steps and the conv
        output is never stored; not under FORCE_DETERMINISTIC, like
        gdn_prefill_conv_post."""
        out = packed = None
        if scratch:
            shape = (
                mixed_qkv_p.shape[0],
                self.num_k_heads_per_tp,
                self.head_k_dim,
                self.num_v_heads_per_tp,
                self.head_v_dim,
                mixed_qkv_p.dtype,
                mixed_qkv_p.device,
                beta_dtype,
            )
            buffers = _prefill_scratch()
            out = buffers.post_conv(*shape)
            packed = buffers.post_conv_packed(*shape)
        heads = (self.num_k_heads_per_tp, self.head_k_dim, self.num_v_heads_per_tp, self.head_v_dim)
        if (
            self._fused_conv_post_conv
            and self.activation in ("silu", "swish")
            and mixed_qkv_p.stride(1) == 1
            and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
        ):
            q, k, v, g, beta = fused_gdn_conv_post_conv(
                mixed_qkv_p,
                self.conv1d.weight,
                self.conv1d.bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                a,
                b,
                self.A_log,
                self.dt_bias,
                *heads,
                beta_dtype=beta_dtype,
                g_linear=g_linear,
                out=out,
                check=False,
            )
        else:
            conv_out = self._prefill_conv(
                mixed_qkv_p, conv_states, has_initial_state, cache_indices, query_start_loc
            )
            q, k, v, g, beta = fused_gdn_post_conv(
                conv_out,
                None,
                a,
                b,
                self.A_log,
                self.dt_bias,
                *heads,
                beta_dtype=beta_dtype,
                g_linear=g_linear,
                out=out,
                check=False,
            )
        return q, k, v, g, beta, packed

    def _fused_prefill_conv_post(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        g_linear: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[_PackedPostConv],
    ]:
        """gdn_prefill_conv_post on the scratch buffers ``_post_conv`` fills: ``(q, k, v, g, beta, packed)`` with
        ``packed`` the ``_PackedPostConv`` of the same buffers. With ``g_linear`` the kernel writes alpha = exp(g)
        into the scratch g (what the scans and ``packed`` read) and its log-space g into a scratch nobody reads."""
        num_tokens = mixed_qkv.shape[0]
        shape = (
            num_tokens,
            self.num_k_heads_per_tp,
            self.head_k_dim,
            self.num_v_heads_per_tp,
            self.head_v_dim,
            mixed_qkv.dtype,
            mixed_qkv.device,
        )
        scratch = _prefill_scratch()
        log_g = (
            scratch.log_gate(num_tokens, self.num_v_heads_per_tp, mixed_qkv.device)
            if g_linear
            else None
        )
        q, k, v, g, beta = scratch.post_conv(*shape)
        packed = scratch.post_conv_packed(*shape)
        gdn_prefill_conv_post(
            mixed_qkv,
            self.conv1d.weight,
            self.conv1d.bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_states,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.num_k_heads_per_tp,
            self.head_k_dim,
            self.num_v_heads_per_tp,
            self.head_v_dim,
            activation=self.activation,
            alpha_out=g if g_linear else None,
            out=(q, k, v, log_g if g_linear else g, beta),
        )
        return q, k, v, g, beta, packed

    def _reset_prefill_states(
        self,
        attn_metadata: AttentionMetadata,
        mamba_metadata,
        ssm_states: torch.Tensor,
        conv_states: torch.Tensor,
        state_indices_p: torch.Tensor,
        has_initial_states_p: torch.Tensor,
    ) -> None:
        """Zero the recurrent and conv state of context requests that start without one.

        Host-gated and hoisted: ``GDNMambaMetadata.prepare`` records whether any
        context request of the iteration needs a reset (continuation chunks
        under prefix reuse never do), and the first GDN layer that runs clears
        the slots of every local layer in one launch. Each layer used to launch
        its own masked kernel unconditionally: 45 launches and ~5 ms of host time
        per mixed iteration on the aggregated engine, almost all of it for nothing.
        Managers that expose no all-layer pool keep the per-layer reset.
        """
        if torch.cuda.is_current_stream_capturing():
            # A captured graph replays on later iterations, whose host-side gating
            # (``prefill_needs_state_reset`` / ``state_reset_done``) differs from this
            # one's: it records its own masked reset, which the device-side
            # ``has_initial_states`` mask makes a no-op where none is needed.
            reset_recurrent_state_rows(
                ssm_states, state_indices_p, has_initial_states_p, conv_states
            )
            return
        if not getattr(mamba_metadata, "prefill_needs_state_reset", True):
            return
        if getattr(mamba_metadata, "state_reset_done", False):
            return
        pools = _all_layer_state_pools(attn_metadata.kv_cache_manager)
        if pools is None:
            reset_recurrent_state_rows(
                ssm_states, state_indices_p, has_initial_states_p, conv_states
            )
            return
        _reset_gdn_states_all_layers(pools[0], pools[1], state_indices_p, has_initial_states_p)
        mamba_metadata.state_reset_done = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        all_reduce_params: Optional[AllReduceParams] = None,
        h_fp8: Optional[torch.Tensor] = None,
    ):
        # Built once per layer and step; the three fused verify paths below share it.
        plan = self._fused_verify_plan(attn_metadata, spec_metadata, hidden_states.shape[0])
        if plan is not None:
            fused = self._fused_verify_inproj(hidden_states, h_fp8, plan)
            if fused is None:
                fused = self._resident_verify_inproj(hidden_states, h_fp8, plan)
            if fused is not None:
                return self.out_proj(fused, all_reduce_params=all_reduce_params)

        mixed_qkv, z, a, b, ba_ready = self._compute_tokenwise_inputs(hidden_states, h_fp8)
        if plan is not None:
            fused = self._fused_verify(mixed_qkv, z, a, b, ba_ready, plan)
            return self.out_proj(fused, all_reduce_params=all_reduce_params)
        # Every path below reads a / b.
        if ba_ready is not None:
            ba_ready.wait()
        # Have prefill and decode write into disjoint slices of the same buffer, avoiding
        # concatenation when eager execution mixes both kinds of requests.
        attn_out = mixed_qkv.new_empty(
            (1, mixed_qkv.shape[0], self.num_v_heads_per_tp, self.head_v_dim)
        )

        use_breakable_cuda_graph = not is_torch_compiling() and is_in_breakable_cuda_graph()
        if self.register_to_config and (is_torch_compiling() or use_breakable_cuda_graph):
            maybe_bcg_gdn_custom_op_inplace(mixed_qkv, a, b, self.layer_idx_str, attn_out)
        else:
            attn_out = self.forward_core(
                mixed_qkv,
                a,
                b,
                attn_metadata,
                mamba_metadata,
                spec_metadata=spec_metadata,
                output=attn_out,
            )

        return self._postprocess_gdn_output(attn_out, z, all_reduce_params)

    def prefill_graph_key(self, attn_metadata: AttentionMetadata) -> Optional[tuple]:
        """Key of the CUDA graph of this layer's core under a breakable prefill
        graph, or None to run it eagerly.

        Only context-only batches qualify. Besides the token inputs, the core's
        launches depend on the request count and the in-forward snapshot
        split's shape; the key also names the metadata and state buffers the
        graph reads, so it never replays against moved ones.
        """
        num_contexts = attn_metadata.num_contexts
        if (
            not self.prefill_graphable
            or num_contexts == 0
            or attn_metadata.seq_lens.shape[0] != num_contexts
        ):
            return None
        mamba_metadata = attn_metadata.mamba_metadata
        if getattr(mamba_metadata, "periodic_snapshot", None) is not None:
            return None
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        key = (
            num_contexts,
            mamba_metadata.query_start_loc.data_ptr(),
            mamba_metadata.query_start_loc_long.data_ptr(),
            mamba_metadata.state_indices.data_ptr(),
            mamba_metadata.has_initial_states.data_ptr(),
            layer_cache.conv.data_ptr(),
            layer_cache.temporal.data_ptr(),
        )
        split = mamba_metadata.inforward_split
        if split is not None:
            key += (split.k, split.num_tail_tokens, split.cu.data_ptr())
        return key

    def _iteration_context(
        self,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata],
        has_layer_cache: bool,
    ) -> GdnIterationContext:
        """The metadata-derived arguments of forward_extend / forward_decode for
        one iteration: batch split, request-slot and initial-state views, scan
        layout, replay bookkeeping. Built once per iteration by the first GDN
        layer (each tensor view costs a few microseconds of host time, and the
        45 layers of a mixed iteration used to rebuild all of them)."""
        num_prefills = attn_metadata.num_contexts
        batch_size = attn_metadata.seq_lens.shape[0]
        num_decodes = batch_size - num_prefills
        num_prefill_tokens = attn_metadata.num_ctx_tokens
        num_decode_tokens = attn_metadata.num_tokens - num_prefill_tokens
        has_initial_states = mamba_metadata.has_initial_states
        state_indices = mamba_metadata.state_indices[:batch_size]
        state_indices_p, state_indices_d = torch.split(state_indices, [num_prefills, num_decodes])
        # Metadata without replay slots of their own addresses the history by the state slots.
        replay_state_indices_d = getattr(
            mamba_metadata, "replay_state_indices", mamba_metadata.state_indices
        )[num_prefills : num_prefills + num_decodes]
        kv_cache_manager = attn_metadata.kv_cache_manager
        is_target_verify = (
            num_decodes > 0
            and spec_metadata is not None
            and kv_cache_manager.is_speculative()
            and has_layer_cache
        )
        intermediate_state_indices = (
            _verify_intermediate_state_indices(kv_cache_manager, num_decodes, state_indices.device)
            if is_target_verify
            else None
        )
        replay_metadata = (
            kv_cache_manager.get_replay_state_update_metadata() if is_target_verify else None
        )
        use_replay = replay_metadata is not None
        use_mtp_replay = use_replay and getattr(kv_cache_manager, "use_gdn_mtp_replay", False)
        replay_is_dummy = None
        if use_mtp_replay:
            dummy_mask = kv_cache_manager.get_replay_dummy_request_mask()
            replay_is_dummy = dummy_mask[num_prefills : num_prefills + num_decodes]
        # Work items only feed Triton's large-batch replay + all-layer commit;
        # the FlashInfer ring kernel always folds in-kernel.
        partitioned_replay = (
            use_replay
            and not use_mtp_replay
            and kv_cache_manager.gdn_replay_partitioned(num_decodes)
        )
        pass_replay_work_items = partitioned_replay and not getattr(
            kv_cache_manager, "use_gdn_flashinfer_ring_replay", False
        )
        use_cached_replay_all_layer_commit = partitioned_replay and getattr(
            kv_cache_manager, "use_gdn_cached_replay_all_layer_commit", False
        )
        decode_state_indices = getattr(mamba_metadata, "state_indices_decode", None)
        if decode_state_indices is not None:
            decode_state_indices = decode_state_indices[:num_decodes]
        # Decode-only iterations carry no prefill layout (Mamba2Metadata.prepare
        # leaves query_start_loc None); the prefill-side views exist only when
        # there are context requests.
        query_start_loc = mamba_metadata.query_start_loc
        query_start_loc_long = mamba_metadata.query_start_loc_long
        query_start_loc_p = scan_state_indices = scan_cu_seqlens = scan_prefill_layout = None
        if num_prefills > 0:
            if query_start_loc is not None:
                query_start_loc_p = query_start_loc[: num_prefills + 1]
            scan_state_indices, scan_cu_seqlens = state_indices, query_start_loc_long
            if scan_cu_seqlens is not None:
                scan_prefill_layout = _mixed_scan_prefill_layout(
                    num_prefills, scan_state_indices, scan_cu_seqlens
                )
        has_initial_states_bs = has_initial_states_p = None
        if has_initial_states is not None:
            has_initial_states_bs = has_initial_states[:batch_size]
            has_initial_states_p = has_initial_states[:num_prefills]
        return GdnIterationContext(
            has_initial_states=has_initial_states,
            has_initial_states_bs=has_initial_states_bs,
            has_initial_states_p=has_initial_states_p,
            cache_indices=state_indices,
            query_start_loc=query_start_loc,
            query_start_loc_p=query_start_loc_p,
            query_start_loc_long=query_start_loc_long,
            batch_size=batch_size,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            state_indices_p=state_indices_p,
            state_indices_d=state_indices_d,
            replay_state_indices_d=replay_state_indices_d,
            num_prefill=num_prefills,
            num_decodes=num_decodes,
            is_target_verify=is_target_verify,
            intermediate_state_indices=intermediate_state_indices,
            use_replay=use_replay,
            replay_metadata=replay_metadata,
            replay_work_items=mamba_metadata.replay_work_items[:num_decodes]
            if pass_replay_work_items
            else None,
            replay_n_writes=mamba_metadata.replay_n_writes if pass_replay_work_items else None,
            use_cached_replay_all_layer_commit=use_cached_replay_all_layer_commit,
            use_mtp_replay=use_mtp_replay,
            replay_is_dummy=replay_is_dummy,
            # The main scan's layout: the context segments first, then the decode
            # requests as one-token sequences; its prefill-only prefix serves the
            # mixed-iteration scan.
            scan_state_indices=scan_state_indices,
            scan_cu_seqlens=scan_cu_seqlens,
            scan_prefill_layout=scan_prefill_layout,
            # cu_seqlens of the decode requests as one-token sequences and their
            # slots in an aligned buffer (mixed iterations, see _mixed_decode_recurrent).
            decode_cu_seqlens_long=mamba_metadata.arange_long(num_decodes),
            decode_state_indices=decode_state_indices,
            # Gate convention of the resolved prefill scan (see _gdn_prefill_uses_flashinfer).
            g_linear=_gdn_prefill_uses_flashinfer(),
        )

    def forward_core(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        output: Optional[torch.Tensor] = None,
    ):
        ### sglang linear attn
        # has_initial_states = None
        # if forward_batch.extend_prefix_lens is not None:
        #     has_initial_states = forward_batch.extend_prefix_lens > 0

        ### mamba2_mixer layer
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_states = layer_cache.conv
        ssm_states = layer_cache.temporal

        # Everything below that derives from the metadata alone is the same for
        # every GDN layer of the iteration: the first layer builds it, the
        # others reuse it (GDNMambaMetadata.prepare clears the slot).
        common = getattr(mamba_metadata, "gdn_iteration_context", None)
        if common is None:
            common = self._iteration_context(
                attn_metadata, mamba_metadata, spec_metadata, layer_cache is not None
            )
            if hasattr(mamba_metadata, "gdn_iteration_context"):
                mamba_metadata.gdn_iteration_context = common
        num_prefills = common.num_prefill
        if num_prefills > 0:
            # PyExecutor guarantees prefill requests are placed before decode requests
            self._reset_prefill_states(
                attn_metadata,
                mamba_metadata,
                ssm_states,
                conv_states,
                common.state_indices_p,
                common.has_initial_states_p,
            )
        kwargs = common._asdict()
        # forward_extend / forward_decode take is_target_verify as a named argument.
        is_target_verify = kwargs.pop("is_target_verify")
        intermediate_conv_states = (
            layer_cache.intermediate_conv_window if is_target_verify else None
        )
        intermediate_ssm_states = layer_cache.intermediate_ssm if is_target_verify else None
        kwargs["mixed_qkv"] = mixed_qkv
        kwargs["a"] = a
        kwargs["b"] = b
        kwargs["layer_cache"] = layer_cache
        inforward_split = (
            getattr(mamba_metadata, "inforward_split", None) if num_prefills > 0 else None
        )
        if inforward_split is not None:
            kwargs["inforward_split"] = inforward_split
            kwargs["inforward_stage"] = (
                attn_metadata.kv_cache_manager.inforward_snapshot_stage_views(self.layer_idx)
            )
        periodic = getattr(mamba_metadata, "periodic_snapshot", None)
        periodic_manager = None
        if periodic is not None:
            periodic_manager = cast("Qwen35HybridCacheManager", attn_metadata.kv_cache_manager)
            kwargs["periodic_snapshot"] = periodic
            kwargs["periodic_stage"] = periodic_manager.periodic_snapshot_stage_views(
                self.layer_idx
            )
        if num_prefills > 0:
            state_workspace = self._get_prefill_state_workspace(attn_metadata, ssm_states)
            if state_workspace is not None and num_prefills > state_workspace[0].shape[0]:
                kwargs["cu_seqlens_cpu"] = _prefill_cu_seqlens_cpu(
                    attn_metadata.seq_lens, num_prefills
                )
            attn_out = self.forward_extend(
                conv_states,
                ssm_states,
                spec_metadata=spec_metadata,
                intermediate_conv_states=intermediate_conv_states,
                intermediate_ssm_states=intermediate_ssm_states,
                is_target_verify=is_target_verify,
                output=output,
                state_workspace=state_workspace,
                **kwargs,
            )
            if periodic_manager is not None:
                periodic_manager.mark_periodic_snapshot_layer_staged(self.layer_idx)
        else:
            attn_out = self.forward_decode(
                conv_states,
                ssm_states,
                spec_metadata=spec_metadata,
                intermediate_conv_states=intermediate_conv_states,
                intermediate_ssm_states=intermediate_ssm_states,
                is_target_verify=is_target_verify,
                output=output,
                **kwargs,
            )

        return attn_out
