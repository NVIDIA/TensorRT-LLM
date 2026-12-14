# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared MLA FP4 KV-cache helpers.

The high-precision (HP) BF16 KV pool is a standalone circular buffer used
alongside the paged FP4 KV pool when MLA models run with NVFP4 KV cache.
The pool retains one 16-token quantization tile plus speculative-rewind slack
per sequence.

Used by the TRTLLM attention backend FP4 MLA FMHA path.
"""

import importlib.util
import os
from enum import Enum
from typing import Any, Literal, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.memory_buffer_utils import (
    CUDA_GRAPH_SHARE_SCRATCH_ENV,
    cuda_graph_share_scratch_enabled,
    cuda_graph_share_scratch_requested,
    get_shared_pool,
    get_size_in_byte,
)
from tensorrt_llm._utils import get_env_flag, get_sm_version, mpi_allgather, prefer_pinned
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger

from ..mla_plan_aux import wait_step_mla_plans
from .fp4_mla_kernels import (
    _fp4_mla_chunked_cache_gather_kernel,
    _fp4_mla_context_cache_update_kernel,
    _fp4_mla_generation_fused_qk_rope_cache_update_kernel,
    _fp4_mla_rebuild_v_scale_from_k_scale_kernel,
)

HP_BLOCK_SIZE: int = 16
FP4_BLOCK_SIZE: int = 16
FP4_MLA_TOKENS_PER_BLOCK: int = 128
FP4_MLA_SCALE_ROW_GROUP: int = 128
FP4_MLA_SCALE_COL_GROUP: int = 4
FP4_MLA_P_GLOBAL_SCALE: float = 448.0 * 6.0
FP4_MLA_Q_STATIC_AMAX: float = 400.0
FP4_MLA_KV_STATIC_AMAX: float = 30.0
FP4_MLA_Q_GLOBAL_SCALE: float = FP4_MLA_P_GLOBAL_SCALE / FP4_MLA_Q_STATIC_AMAX
FP4_MLA_KV_GLOBAL_SCALE: float = FP4_MLA_P_GLOBAL_SCALE / FP4_MLA_KV_STATIC_AMAX
# Max finite e4m3 magnitude for FP4 MLA block-scale clamping.
FP4_MLA_E4M3_MAX: float = 448.0
# Data-free global scales, opt in (read once, here). Off (default): the static constants above.
# On: the Q and KV global scales are 1, so the per-16 E4M3 block scales that every cache write
# computes from the live tensor carry the whole magnitude, and the P global scale comes from the
# number formats instead of an offline amax. The KV pages store no global scale, so every rank
# and both the context and the generation worker must use the same mode.
FP4_MLA_DATA_FREE_SCALES_ENV = "TRTLLM_FP4_MLA_DATA_FREE_SCALES"
# The CuTe DSL decode stores the PV block scale of softmax probabilities p as saturating E4M3:
# (p_block_max / 6) * P_GLOBAL_SCALE / kv_global_scale. p is relative to the row's lazy anchor
# and reaches at most 2 ** (rebase threshold), so with kv_global_scale 1 the largest P global
# scale that never saturates is 448 * 6 / 2 ** headroom. The kernel modules check their
# threshold against the headroom (check_fp4_mla_p_anchor_headroom).
FP4_MLA_P_ANCHOR_HEADROOM_LOG2: float = 1.0
FP4_MLA_DATA_FREE_P_GLOBAL_SCALE: float = (
    FP4_MLA_E4M3_MAX * 6.0 / 2.0**FP4_MLA_P_ANCHOR_HEADROOM_LOG2
)
FP4_MLA_DATA_FREE_SCALES: bool = bool(get_env_flag(FP4_MLA_DATA_FREE_SCALES_ENV, False))
if FP4_MLA_DATA_FREE_SCALES:
    FP4_MLA_Q_GLOBAL_SCALE = 1.0
    FP4_MLA_KV_GLOBAL_SCALE = 1.0
    FP4_MLA_P_GLOBAL_SCALE = FP4_MLA_DATA_FREE_P_GLOBAL_SCALE
FP4_MLA_Q_RESIDUAL_DIM: int = 64
FP4_MLA_K_RESIDUAL_DIM: int = FP4_MLA_Q_RESIDUAL_DIM
FP4_MLA_Q_PREFIX_DIM: int = 512
FP4_MLA_Q_PREFIX_BLOCK_DIM: int = 256
FP4_MLA_Q1_PREFIX_BLOCK_DIM: int = 512
FP4_MLA_Q_LOGICAL_DIM: int = FP4_MLA_Q_PREFIX_DIM + 2 * FP4_MLA_Q_RESIDUAL_DIM
FP4_MLA_Q_PACKED_DIM: int = FP4_MLA_Q_LOGICAL_DIM // 2
FP4_MLA_Q_SF_GROUPS: int = FP4_MLA_Q_LOGICAL_DIM // FP4_BLOCK_SIZE
FP4_MLA_ATTENTION_BACKEND_ENV = "TRTLLM_FP4_MLA_ATTENTION_BACKEND"
# Retained for compatibility; mufu16 is now the only non-fused CuTeDSL variant.
FP4_MLA_CUTEDSL_MUFU16_ENV = "TRTLLM_FP4_MLA_CUTEDSL_MUFU16"
FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV = "TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE"
# Single-copy V: 1/true/yes/on drops the V^T sidecar pool (MLA_V_PACKED), 392 instead of 648 B
# per token per FP4 layer; the packed CuTe DSL decode reads the PV operand from the latent
# bytes of the K cache and transposes it in shared memory. The FP4 codes and scales are the
# same, so the output is bitwise unchanged. Unset or 0 (default): the sidecar. The KV cache
# manager resolves it once (resolve_fp4_mla_v_layout).
FP4_MLA_PACKED_SINGLE_COPY_ENV = "TRTLLM_FP4_MLA_PACKED_SINGLE_COPY"
_FP4_MLA_CUTEDSL_BACKEND = "cutedsl"
_FP4_MLA_K_RESIDUAL_BACKENDS = ("triton", _FP4_MLA_CUTEDSL_BACKEND)
# Architectures on which the K-residual Triton path can run the fused Q-quant
# cache update. SM107 is not listed because it selects CuTeDSL instead, which
# carries its own check at launch; SM103 (Blackwell-Ultra, GB300) is the part
# this was first exercised on.
_FP4_MLA_TRITON_Q_QUANT_FUSION_SMS = (103,)
_FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH = 4
_FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH = 16
_FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH = 32
_FP4_MLA_Q1_KV_MEDIUM_BATCH_THRESHOLD = 256
_FP4_MLA_Q1_KV_LARGE_BATCH_THRESHOLD = 512
_FP4_MLA_Q1_PREFIX_PAIR_BATCH_THRESHOLD = 640
_FP4_MLA_Q1_PREFIX_GROUP4_BATCH_THRESHOLD = 768
_HPUpdatePhase = Literal["context", "generation"]
_FP4_MLA_TRITON_PRELOAD_KEYS = "_fp4_mla_triton_preload_keys"
_FP4_MLA_PAGE_TABLE_TILE_SIZE = 128
_FP4_MLA_MAX_GRID_Z = 65_535


# Environment helpers


def _env_enabled_default(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


FP4_MLA_PACKED_Q_ENV = "TRTLLM_FP4_MLA_PACKED_Q"
# Packed decode: each request owns a 128-row-padded block of [query token, head]
# Q rows, the kernel splits KV across grid.z tasks and reads per-row causal
# bounds, so no Q padding/copies, no Q replication, and Helix stays split.
_FP4_MLA_PACKED_MAX_M = 1024
# Task slots per request. A lone request may need every cluster of a wave
# (106 one-M-tile tasks on 212 SMs): 16 slots left a single 32K request at 16
# tasks of 8 KV tiles (128K: 32 tiles) with 90 clusters idle.
_FP4_MLA_PACKED_MAX_SPLITS = 128
_FP4_MLA_PACKED_MIN_TILES_PER_SPLIT = 2
_FP4_MLA_SPLIT_KV_ENV = "TRTLLM_FP4_MLA_SPLIT_KV"
# Rollback switch (default on): 0 makes the packed plan keep the rule's task length
# and run the tasks in request order instead of simulating the waves.
FP4_MLA_PACKED_WAVE_PLAN_ENV = "TRTLLM_FP4_MLA_PACKED_WAVE_PLAN"
# Rollback switch (default on): 0 keeps the equal-length wave plan instead of letting
# variable-length wrap-around plans compete (fp4_mla_packed_reduce.packed_plan_kernel).
FP4_MLA_PACKED_VAR_PLAN_ENV = "TRTLLM_FP4_MLA_PACKED_VAR_PLAN"
# Rollback switch (default on): 0 launches the packed decode in stream order instead of
# as a programmatic dependent of the generation cache update (_packed_decode_uses_pdl).
FP4_MLA_PACKED_DECODE_PDL_ENV = "TRTLLM_FP4_MLA_PACKED_DECODE_PDL"
# Rollback switch (default on): the generation cache update takes the batch's uniform
# generation length as an argument instead of loading it per request.
FP4_MLA_UPDATE_UNIFORM_GEN_LEN_ENV = "TRTLLM_FP4_MLA_UPDATE_UNIFORM_GEN_LEN"


def _packed_wave_tasks(device: torch.device, m_tiles: int) -> int:
    """Tasks that fill one wave of 2-CTA clusters."""
    clusters_per_wave = max(1, _get_sm_count(device) // 2)
    return max(1, clusters_per_wave // max(1, m_tiles))


class Fp4MlaVLayout(Enum):
    """Where the CuTe DSL decode reads its PV operand, the latent transposed per page (V^T).

    - DUAL_COPY: a persistent V^T sidecar pool (MLA_V_PACKED), kept in step with every K
      write.
    - FUSED_V: no sidecar; the fused-V-transpose kernel module transposes the K latent.
    - PACKED_SINGLE_COPY: no sidecar; the packed decode transposes the K latent in shared
      memory.

    The KV cache manager resolves the layout once and stores it as ``fp4_mla_v_layout``.
    The cache update and the decode read it from there, never from the environment.
    """

    DUAL_COPY = "dual_copy"
    FUSED_V = "fused_v"
    PACKED_SINGLE_COPY = "packed_single_copy"


def resolve_fp4_mla_v_layout(backend: str, *, context_only: bool = False) -> Fp4MlaVLayout:
    """Return the V layout the environment selects for ``backend``.

    Only the CuTe DSL backend has a choice. The Triton backend keeps its own
    process-local V-packed cache and resolves to DUAL_COPY. Single copy needs
    the CuTe DSL packed decode; a context-only cache (the disaggregated CTX
    side) never decodes, so those requirements are not checked for it and a
    CTX worker may share the generation workers' environment.
    """
    single_copy = _env_enabled_default(FP4_MLA_PACKED_SINGLE_COPY_ENV, False)
    fused_v = _env_enabled_default(FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV, False)
    if single_copy and fused_v:
        raise ValueError(
            f"{FP4_MLA_PACKED_SINGLE_COPY_ENV} and {FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV} "
            "select different FP4 MLA V layouts; set at most one."
        )
    if single_copy:
        if context_only:
            return Fp4MlaVLayout.PACKED_SINGLE_COPY
        if backend != _FP4_MLA_CUTEDSL_BACKEND:
            raise ValueError(
                f"{FP4_MLA_PACKED_SINGLE_COPY_ENV} requires the cutedsl FP4 MLA backend, "
                f"got {backend!r}."
            )
        if not _env_enabled_default(FP4_MLA_PACKED_Q_ENV, True):
            raise ValueError(
                f"{FP4_MLA_PACKED_SINGLE_COPY_ENV} requires the packed decode "
                f"({FP4_MLA_PACKED_Q_ENV} unset or 1)."
            )
        return Fp4MlaVLayout.PACKED_SINGLE_COPY
    if fused_v and backend == _FP4_MLA_CUTEDSL_BACKEND:
        return Fp4MlaVLayout.FUSED_V
    return Fp4MlaVLayout.DUAL_COPY


def _fp4_mla_v_layout(kv_cache_manager: Any) -> Fp4MlaVLayout:
    """Return the V layout ``kv_cache_manager`` was configured with."""
    v_layout = getattr(kv_cache_manager, "fp4_mla_v_layout", None)
    if not isinstance(v_layout, Fp4MlaVLayout):
        raise RuntimeError(
            "FP4 MLA requires a KV cache manager configured with an FP4 MLA V layout "
            f"(Fp4MlaV2CacheLayoutPolicy.configure_manager), got {v_layout!r}."
        )
    return v_layout


def _fp4_mla_has_v_sidecar(kv_cache_manager: Any) -> bool:
    """Whether the manager owns a persistent V^T sidecar pool to keep in step with K.

    Only a dual-copy CuTe DSL cache does; a context-only cache never does.
    """
    return getattr(kv_cache_manager, "mla_v_head_dim", None) is not None


def _fp4_mla_packed_q_enabled(v_layout: Fp4MlaVLayout) -> bool:
    """Whether decode uses the packed per-request Q layout (mufu16 CuTe DSL only)."""
    return (
        _env_enabled_default(FP4_MLA_PACKED_Q_ENV, True)
        and _fp4_mla_attention_backend() == _FP4_MLA_CUTEDSL_BACKEND
        and v_layout is not Fp4MlaVLayout.FUSED_V
    )


def _fp4_mla_packed_rows_per_seq(num_heads: int, query_len: int, v_layout: Fp4MlaVLayout) -> int:
    """Rows one request owns in the packed Q layout, or 0 when packing is off."""
    if not _fp4_mla_packed_q_enabled(v_layout) or num_heads <= 0 or query_len <= 0:
        return 0
    rows = _ceil_div(num_heads * query_len, FP4_MLA_SCALE_ROW_GROUP) * FP4_MLA_SCALE_ROW_GROUP
    return rows if rows <= _FP4_MLA_PACKED_MAX_M else 0


def _select_packed_split_count(
    num_requests: int,
    m_tiles: int,
    device: torch.device,
    *,
    max_kv_len: int,
    is_cuda_graph: bool,
) -> int:
    """Task slots per request (grid.z = requests * splits): enough for two
    waves of 2-CTA clusters plus one task per request, and never fewer than
    two so a long request in a large batch can still be split (the kernel
    shares the slots by KV length and leaves them unused when the batch is
    even).

    The count depends only on the request count and tile count, so a CUDA
    graph bucket always replays the same geometry. Eager calls know the real
    longest KV and keep at least _FP4_MLA_PACKED_MIN_TILES_PER_SPLIT KV tiles
    per split. ``TRTLLM_FP4_MLA_SPLIT_KV`` overrides the count for testing.
    """
    override = os.getenv(_FP4_MLA_SPLIT_KV_ENV, "auto")
    if override != "auto":
        return max(1, min(int(override), _FP4_MLA_PACKED_MAX_SPLITS))
    # Slots for two waves of tasks (the plan's finest target) plus one rounding
    # task per request, so the target share fits whenever the batch is skewed.
    wave_tasks = _packed_wave_tasks(device, m_tiles)
    splits = _ceil_div(2 * wave_tasks, max(1, num_requests)) + 1
    splits = max(2, min(_FP4_MLA_PACKED_MAX_SPLITS, splits))
    if not is_cuda_graph:
        kv_tiles = _ceil_div(max(max_kv_len, 1), 256)
        splits = max(1, min(splits, _ceil_div(kv_tiles, _FP4_MLA_PACKED_MIN_TILES_PER_SPLIT)))
    return splits


class _PackedPlanGeometry(NamedTuple):
    """Per-step launch geometry of the packed split-KV decode."""

    num_requests: int
    query_len: int
    splits: int
    wave_tasks: int
    profile_tiles: int
    task_capacity: int
    split_kv_len: int
    helix_kv_bounds: Optional[torch.Tensor]
    plan: Optional[torch.Tensor]
    key: Optional[tuple]
    # M tiles per request: the plan's cost model scales the reduction cost with it.
    m_tiles: int = 1


def _fp4_mla_packed_plan_geometry(
    metadata: Any,
    *,
    num_heads: int,
    query_len: int,
    num_requests: int,
    device: torch.device,
    helix_kv_bounds: Optional[torch.Tensor],
) -> Optional[_PackedPlanGeometry]:
    """Slots, task-length cap and plan buffer of this step's packed decode.

    None when the packed path is off. The geometry depends only on the batch
    shape and the page-table capacity, so the generation cache update (the
    first FP4 MLA kernel of a step) and the attention decode derive the same
    one, and whichever runs first writes the step's plan fused with the
    generation lengths (``_fp4_mla_uniform_generation_lengths``). ``key`` is
    None when every request keeps a single task and no plan is needed.
    """
    v_layout = _fp4_mla_v_layout(metadata.kv_cache_manager)
    rows_per_seq = _fp4_mla_packed_rows_per_seq(num_heads, query_len, v_layout)
    if rows_per_seq == 0 or num_requests <= 0:
        return None
    if not getattr(metadata, "_fp4_mla_device_page_table", False):
        return None
    # The fixed-stride generation page-table capacity (see _max_generation_pages).
    max_pages = int(getattr(metadata, "fp4_mla_page_table_stride", 0))
    if max_pages <= 0:
        return None
    max_kv_len = max_pages * metadata.page_size
    is_cuda_graph = bool(getattr(metadata, "is_cuda_graph", False))
    m_tiles = rows_per_seq // FP4_MLA_SCALE_ROW_GROUP
    splits = _select_packed_split_count(
        num_requests,
        m_tiles,
        device,
        max_kv_len=max_kv_len,
        is_cuda_graph=is_cuda_graph,
    )
    # Tasks that fill one wave of 2-CTA clusters: the plan's task-length reference.
    wave_tasks = _packed_wave_tasks(device, m_tiles)
    # The runtime KV profile only has to cover one task: the kernel clamps the
    # plan's task length to it, and ceil(longest / (splits - 1)) tiles per task
    # always fits the splits * requests slots. A batch that fills the machine
    # with one task per request keeps the full profile so even batches never
    # have to split.
    kv_tiles = _ceil_div(max(max_kv_len, 1), 256)
    if splits == 1 or wave_tasks <= 2 * num_requests:
        task_tiles = kv_tiles
    else:
        task_tiles = min(kv_tiles, max(_ceil_div(kv_tiles, splits - 1), 2))
    split_kv_len = max(task_tiles * 256, 256)
    # The kernels clamp the plan to the compiled profile (a bucket >= split_kv_len).
    module = _fp4_mla_cutedsl_kernel_module(v_layout)
    profile_tiles = module._select_runtime_kv_profile(split_kv_len) // 256
    if splits == 1:
        return _PackedPlanGeometry(
            num_requests,
            query_len,
            1,
            wave_tasks,
            profile_tiles,
            num_requests,
            split_kv_len,
            helix_kv_bounds,
            None,
            None,
            m_tiles,
        )
    from .fp4_mla_packed_reduce import packed_plan_length

    tasks = splits * num_requests
    # Graph buckets hold exactly their tasks; eager metadata grows on demand.
    task_capacity = tasks if is_cuda_graph else max(tasks, 32)
    plan = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_packed_plan",
        (packed_plan_length(num_requests, task_capacity),),
        dtype=torch.int32,
        device=device,
    )
    kv_lens = getattr(metadata, "fp4_mla_generation_kv_lens", None)
    key = (
        num_requests,
        splits,
        wave_tasks,
        profile_tiles,
        query_len,
        task_capacity,
        kv_lens.data_ptr() if isinstance(kv_lens, torch.Tensor) else 0,
        helix_kv_bounds.data_ptr() if helix_kv_bounds is not None else 0,
        plan.data_ptr(),
    )
    return _PackedPlanGeometry(
        num_requests,
        query_len,
        splits,
        wave_tasks,
        profile_tiles,
        task_capacity,
        split_kv_len,
        helix_kv_bounds,
        plan,
        key,
        m_tiles,
    )


def _fp4_mla_helix_plan_bounds(
    metadata: Any, num_tokens: int, *, use_helix: bool
) -> Optional[torch.Tensor]:
    """Per-token Helix KV bounds the decode plans on, or None (validated at decode)."""
    if not use_helix or not bool(getattr(metadata, "_helix_spec_tokens_valid", False)):
        return None
    bounds = getattr(metadata, "helix_kv_bounds", None)
    if (
        not isinstance(bounds, torch.Tensor)
        or bounds.dtype != torch.int32
        or bounds.ndim != 1
        or bounds.numel() < num_tokens
        or not bounds.is_contiguous()
    ):
        return None
    return bounds[:num_tokens]


def _launch_fp4_mla_packed_plan(
    geometry: _PackedPlanGeometry,
    kv_lens: torch.Tensor,
    metadata: Any,
    *,
    generation_lengths: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
) -> None:
    """Write the step's packed split plan, fused with the generation lengths when given.

    With the fixed-stride device page table the decode indptr is ``r * stride`` by
    construction, so the plan records carry each task's page window from the stride
    (the table itself may be materialized after this launch); without it the decode
    kernel reads its indptr.
    """
    from .fp4_mla_packed_reduce import launch_packed_plan

    page_stride = 0
    if bool(getattr(metadata, "_fp4_mla_device_page_table", False)):
        page_stride = int(metadata.fp4_mla_page_table_stride)
    launch_packed_plan(
        kv_lens,
        geometry.plan,
        page_stride=page_stride,
        num_requests=geometry.num_requests,
        num_splits=geometry.splits,
        wave_tasks=geometry.wave_tasks,
        max_tiles_per_task=geometry.profile_tiles,
        query_len=geometry.query_len,
        helix_kv_bounds=geometry.helix_kv_bounds,
        generation_lengths=generation_lengths,
        wave_plan=_env_enabled_default(FP4_MLA_PACKED_WAVE_PLAN_ENV, True),
        var_plan=_env_enabled_default(FP4_MLA_PACKED_VAR_PLAN_ENV, True),
        m_tiles=geometry.m_tiles,
    )
    metadata._fp4_mla_packed_plan_key = geometry.key
    metadata._fp4_mla_metadata_launch_pending = True


def _packed_decode_uses_pdl(metadata: Any) -> bool:
    """Launch the packed decode as a programmatic dependent of the previous kernel.

    The decode reads its plan, generation lengths, device page table and global
    scales before ``griddepcontrol.wait``, and a task's first K tile too when that
    tile ends before the request's first new token (Q and the rest of the KV cache
    after it), so the previous kernel must not write those. The generation cache
    update does not: it writes Q and only the new tokens' KV. A plan, length or
    page-table kernel launched after it (``_fp4_mla_metadata_launch_pending``)
    does. Follows ``TRTLLM_ENABLE_PDL`` and ``TRTLLM_FP4_MLA_PACKED_DECODE_PDL``
    (default on).
    """
    from .fp4_mla_packed_reduce import reduce_uses_pdl

    if not reduce_uses_pdl() or not _env_enabled_default(FP4_MLA_PACKED_DECODE_PDL_ENV, True):
        return False
    return not bool(getattr(metadata, "_fp4_mla_metadata_launch_pending", False))


def _env_int(name: str) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return int(value)


def _fp4_mla_attention_backend() -> str:
    backend = os.getenv(FP4_MLA_ATTENTION_BACKEND_ENV)
    if backend:
        return backend.lower()
    return _FP4_MLA_CUTEDSL_BACKEND if get_sm_version() == 107 else "triton"


def _q_quant_fusion_supported() -> bool:
    """Whether the selected backend can fuse Q quantization on this GPU.

    The backend selector already encodes the architecture: SM107 gets CuTeDSL,
    everything else gets the Triton K-residual path, and the CuTeDSL launch
    re-checks SM107 for itself. Gating this predicate on SM107 as well ruled
    out the Triton path on architectures that select it, which is not a
    no-op: ``uses_fp4_mla_attention`` carries no SM check, so on GB300
    (SM103) it stayed true while this returned false, and the caller treats
    that disagreement as a hard error ("FP4 MLA fused Q quantization
    eligibility changed before launch") rather than a fallback.
    """
    backend = _fp4_mla_attention_backend()
    if backend == _FP4_MLA_CUTEDSL_BACKEND:
        return get_sm_version() == 107
    return get_sm_version() in _FP4_MLA_TRITON_Q_QUANT_FUSION_SMS


def _cutedsl_backend_available() -> bool:
    try:
        return all(
            importlib.util.find_spec(module) is not None
            for module in ("cutlass", "cuda.bindings.driver")
        )
    except ModuleNotFoundError:
        return False


def _fp4_mla_cutedsl_kernel_module(v_layout: Fp4MlaVLayout) -> Any:
    if v_layout is Fp4MlaVLayout.FUSED_V:
        from . import fp4_mla_cutedsl_mufu16_fused_v_transpose

        return fp4_mla_cutedsl_mufu16_fused_v_transpose

    from . import fp4_mla_cutedsl_mufu16

    return fp4_mla_cutedsl_mufu16


# Data-free global scales (FP4_MLA_DATA_FREE_SCALES)


def check_fp4_mla_p_anchor_headroom(rebase_threshold_log2: float) -> None:
    """Raise if a lazy-anchor rebase threshold lets p exceed the data-free P headroom.

    A no-op in the static mode, where the PV block scales stay far below the E4M3 limit.

    Args:
        rebase_threshold_log2: The decode kernel's lazy-anchor rebase threshold, in log2 units.
    """
    if FP4_MLA_DATA_FREE_SCALES and rebase_threshold_log2 > FP4_MLA_P_ANCHOR_HEADROOM_LOG2:
        raise ValueError(
            f"Lazy-anchor rebase threshold {rebase_threshold_log2} log2 exceeds the data-free "
            f"P headroom {FP4_MLA_P_ANCHOR_HEADROOM_LOG2} log2: the PV block scale would "
            f"saturate. Lower the threshold or unset {FP4_MLA_DATA_FREE_SCALES_ENV}."
        )


def fp4_mla_scale_mode_name() -> str:
    """Return this process's FP4 MLA global-scale mode: ``"data_free"`` or ``"static"``."""
    return "data_free" if FP4_MLA_DATA_FREE_SCALES else "static"


def fp4_mla_scale_mode_fingerprint() -> tuple[str, float, float, float]:
    """Return ``(mode, q_global_scale, kv_global_scale, p_global_scale)`` of this process."""
    return (
        fp4_mla_scale_mode_name(),
        FP4_MLA_Q_GLOBAL_SCALE,
        FP4_MLA_KV_GLOBAL_SCALE,
        FP4_MLA_P_GLOBAL_SCALE,
    )


def check_fp4_mla_scale_mode_consistency(fingerprints: list[tuple]) -> None:
    """Raise if the ranks of one worker disagree on the FP4 MLA global-scale mode.

    Args:
        fingerprints: One ``fp4_mla_scale_mode_fingerprint()`` per rank.
    """
    distinct = {tuple(fingerprint) for fingerprint in fingerprints}
    if len(distinct) > 1:
        raise RuntimeError(
            f"FP4 MLA global-scale mode differs across ranks ({sorted(distinct)}); set "
            f"{FP4_MLA_DATA_FREE_SCALES_ENV} identically on every rank and on both the context "
            "and generation workers."
        )


def validate_fp4_mla_data_free_scales(backend: str, *, context_only: bool) -> None:
    """Check a worker that runs the data-free global scales; call it only in that mode.

    Logs the mode, compares it across the ranks of this worker (an MPI allgather, so every rank
    must call this) and rejects the Triton decode: the data-free P global scale is derived from
    the CuTe DSL decode's lazy anchor, and only that decode was validated with it. A context-only
    cache runs no decode. The disaggregated peers compare the mode when they register
    (``AttentionInfo.fp4_mla_scale_mode``).

    Args:
        backend: The FP4 MLA attention backend of this worker.
        context_only: Whether the cache belongs to a context-only (disaggregated) worker.
    """
    fingerprint = fp4_mla_scale_mode_fingerprint()
    mode, q_global_scale, kv_global_scale, p_global_scale = fingerprint
    logger.info(
        f"FP4 MLA global-scale mode: {mode} (q={q_global_scale:g}, kv={kv_global_scale:g}, "
        f"p={p_global_scale:g}; {FP4_MLA_DATA_FREE_SCALES_ENV}). Context and generation "
        "workers must use the same mode."
    )
    gathered = mpi_allgather(fingerprint)
    if gathered is fingerprint:
        # Without multi-device MPI the gather returns its argument, not a one-element list.
        gathered = [fingerprint]
    check_fp4_mla_scale_mode_consistency(gathered)
    if not context_only and backend != _FP4_MLA_CUTEDSL_BACKEND:
        raise ValueError(
            f"{FP4_MLA_DATA_FREE_SCALES_ENV}=1 requires the cutedsl FP4 MLA decode backend, "
            f"got {backend!r}."
        )


def _ceil_div(lhs: int, rhs: int) -> int:
    return (lhs + rhs - 1) // rhs


def _fp4_mla_q1_kv_blocks_per_program(num_gen: int, v_head_dim: int) -> int:
    """Select the Q1 KV work per program without changing the launch boundary."""
    large_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH * FP4_BLOCK_SIZE
    if num_gen >= _FP4_MLA_Q1_KV_LARGE_BATCH_THRESHOLD and v_head_dim % large_batch_block_dim == 0:
        return _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH
    medium_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH * FP4_BLOCK_SIZE
    if (
        num_gen >= _FP4_MLA_Q1_KV_MEDIUM_BATCH_THRESHOLD
        and v_head_dim % medium_batch_block_dim == 0
    ):
        return _FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH
    small_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH * FP4_BLOCK_SIZE
    if v_head_dim % small_batch_block_dim == 0:
        return _FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH
    return 1


def _fp4_mla_q1_prefix_blocks_per_program(
    num_gen: int,
    q1_kv_blocks_per_program: int,
) -> int:
    """Select rolled Q-prefix work only when the batch keeps it efficient."""
    max_prefix_blocks = FP4_MLA_Q_PREFIX_DIM // FP4_MLA_Q1_PREFIX_BLOCK_DIM
    if (
        num_gen >= _FP4_MLA_Q1_PREFIX_PAIR_BATCH_THRESHOLD
        and q1_kv_blocks_per_program == _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH
    ):
        if num_gen >= _FP4_MLA_Q1_PREFIX_GROUP4_BATCH_THRESHOLD:
            return min(4, max_prefix_blocks)
        return min(2, max_prefix_blocks)
    return 1


def _fp4_mla_q1_preload_variants(
    max_num_sequences: int,
    v_head_dim: int,
) -> tuple[tuple[int, int], ...]:
    """Return every Q1 tuning variant reachable by the configured batch limit."""
    batch_sizes = [1]
    for threshold in (
        _FP4_MLA_Q1_KV_MEDIUM_BATCH_THRESHOLD,
        _FP4_MLA_Q1_KV_LARGE_BATCH_THRESHOLD,
        _FP4_MLA_Q1_PREFIX_PAIR_BATCH_THRESHOLD,
        _FP4_MLA_Q1_PREFIX_GROUP4_BATCH_THRESHOLD,
    ):
        if threshold <= max_num_sequences:
            batch_sizes.append(threshold)

    variants = []
    for batch_size in batch_sizes:
        kv_blocks = _fp4_mla_q1_kv_blocks_per_program(batch_size, v_head_dim)
        prefix_blocks = _fp4_mla_q1_prefix_blocks_per_program(
            batch_size,
            kv_blocks,
        )
        variant = (kv_blocks, prefix_blocks)
        if variant not in variants:
            variants.append(variant)
    return tuple(variants)


def _fp4_mla_triton_preload_key_set(metadata: Any) -> set[tuple[object, ...]]:
    """Return the engine-scoped set of Triton variants loaded during warmup."""
    owner = getattr(metadata, "kv_cache_manager", None)
    if owner is None:
        owner = metadata
    preload_keys = getattr(owner, _FP4_MLA_TRITON_PRELOAD_KEYS, None)
    if preload_keys is None:
        preload_keys = set()
        setattr(owner, _FP4_MLA_TRITON_PRELOAD_KEYS, preload_keys)
    return preload_keys


@triton.jit
def _fp4_mla_store_sequence_append_metadata(
    append_lens_ptr,
    kv_lens_ptr,
    batch_indices_ptr,
    positions_ptr,
    sequence_idx,
    num_tokens,
    PREFIX_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
):
    append_len = tl.load(append_lens_ptr + sequence_idx)
    prefix_offsets = tl.arange(0, PREFIX_BLOCK)
    token_start = append_len - append_len
    for prefix_start in tl.range(0, sequence_idx, PREFIX_BLOCK):
        preceding_sequences = prefix_start + prefix_offsets
        preceding_lens = tl.load(
            append_lens_ptr + preceding_sequences,
            mask=preceding_sequences < sequence_idx,
            other=0,
        )
        token_start += tl.sum(preceding_lens)

    cached_len = tl.load(kv_lens_ptr + sequence_idx) - append_len

    token_offsets = tl.arange(0, TOKEN_BLOCK)
    for block_start in tl.range(0, append_len, TOKEN_BLOCK):
        local_offsets = block_start + token_offsets
        token_mask = (local_offsets < append_len) & (token_start + local_offsets < num_tokens)
        output_offsets = token_start + local_offsets
        tl.store(
            batch_indices_ptr + output_offsets,
            sequence_idx,
            mask=token_mask,
        )
        tl.store(
            positions_ptr + output_offsets,
            cached_len + local_offsets,
            mask=token_mask,
        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_contexts",
        "num_generation_sequences",
    ],
    do_not_specialize_on_alignment=[
        "num_tokens",
        "num_contexts",
        "num_generation_sequences",
    ],
)
def _fp4_mla_append_metadata_kernel(
    append_lens_ptr,
    kv_lens_ptr,
    batch_indices_ptr,
    positions_ptr,
    num_tokens,
    num_contexts,
    num_generation_sequences,
    ONE_TOKEN_GENERATION: tl.constexpr,
    PREFIX_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    GENERATION_BLOCK: tl.constexpr,
):
    program_idx = tl.program_id(0)
    if ONE_TOKEN_GENERATION:
        if program_idx < num_contexts:
            _fp4_mla_store_sequence_append_metadata(
                append_lens_ptr,
                kv_lens_ptr,
                batch_indices_ptr,
                positions_ptr,
                program_idx,
                num_tokens,
                PREFIX_BLOCK,
                TOKEN_BLOCK,
            )
        else:
            generation_offsets = (program_idx - num_contexts) * GENERATION_BLOCK + tl.arange(
                0, GENERATION_BLOCK
            )
            generation_mask = generation_offsets < num_generation_sequences
            sequence_indices = num_contexts + generation_offsets
            output_offsets = num_tokens - num_generation_sequences + generation_offsets
            generation_mask = generation_mask & (output_offsets < num_tokens)
            generation_positions = (
                tl.load(
                    kv_lens_ptr + sequence_indices,
                    mask=generation_mask,
                    other=1,
                )
                - 1
            )
            tl.store(
                batch_indices_ptr + output_offsets,
                sequence_indices,
                mask=generation_mask,
            )
            tl.store(
                positions_ptr + output_offsets,
                generation_positions,
                mask=generation_mask,
            )
    else:
        _fp4_mla_store_sequence_append_metadata(
            append_lens_ptr,
            kv_lens_ptr,
            batch_indices_ptr,
            positions_ptr,
            program_idx,
            num_tokens,
            PREFIX_BLOCK,
            TOKEN_BLOCK,
        )


def populate_fp4_mla_append_metadata(
    append_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_tokens: int,
    num_sequences: int,
    num_contexts: int,
    num_context_tokens: int,
) -> None:
    """Populate FP4 MLA token-to-sequence metadata in one Triton launch.

    Mixed batches vectorize their one-token generation rows. Multi-token MTP
    and fallback shapes use the generic per-sequence path in the same kernel.
    """
    if num_sequences <= 0 or num_tokens <= 0:
        return
    if not 0 <= num_contexts <= num_sequences:
        raise ValueError(
            f"FP4 MLA num_contexts must be in [0, {num_sequences}], got {num_contexts}."
        )
    if not 0 <= num_context_tokens <= num_tokens:
        raise ValueError(
            f"FP4 MLA num_context_tokens must be in [0, {num_tokens}], got {num_context_tokens}."
        )

    tensors = (
        append_lens,
        kv_lens,
        batch_indices,
        positions,
    )
    if any(tensor.ndim != 1 or tensor.stride(0) != 1 for tensor in tensors):
        raise ValueError("FP4 MLA append metadata tensors must be contiguous and one-dimensional.")
    if any(tensor.dtype != torch.int32 for tensor in tensors):
        raise TypeError("FP4 MLA append metadata tensors must use int32.")
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("FP4 MLA append metadata tensors must be CUDA tensors.")
    if any(tensor.device != append_lens.device for tensor in tensors[1:]):
        raise ValueError("FP4 MLA append metadata tensors must be on the same device.")
    sequence_tensors = (append_lens, kv_lens)
    if any(tensor.numel() < num_sequences for tensor in sequence_tensors):
        raise ValueError(
            f"FP4 MLA sequence metadata tensors need at least {num_sequences} entries."
        )
    token_tensors = (batch_indices, positions)
    if any(tensor.numel() < num_tokens for tensor in token_tensors):
        raise ValueError(f"FP4 MLA token metadata tensors need at least {num_tokens} entries.")

    num_generation_sequences = num_sequences - num_contexts
    # Each scheduled generation sequence appends at least one token. Equality
    # therefore identifies the common mixed batch with one token per decode
    # row without reading the device append lengths back on the host.
    one_token_generation = num_tokens == num_context_tokens + num_generation_sequences
    generation_block = 128
    grid = num_sequences
    if one_token_generation:
        grid = num_contexts + triton.cdiv(num_generation_sequences, generation_block)

    _fp4_mla_append_metadata_kernel[(grid,)](
        append_lens,
        kv_lens,
        batch_indices,
        positions,
        num_tokens,
        num_contexts,
        num_generation_sequences,
        ONE_TOKEN_GENERATION=one_token_generation,
        PREFIX_BLOCK=128,
        TOKEN_BLOCK=256,
        GENERATION_BLOCK=generation_block,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=["num_gen", "generation_len"],
    do_not_specialize_on_alignment=["num_gen", "generation_len"],
)
def _fp4_mla_generation_lengths_kernel(
    kv_lens_ptr,
    prompt_lens_ptr,
    corrected_kv_lens_ptr,
    generation_lens_ptr,
    num_gen,
    generation_len,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_gen
    kv_lens = tl.load(kv_lens_ptr + offsets, mask=mask, other=0)
    prompt_lens = tl.load(prompt_lens_ptr + offsets, mask=mask, other=0)
    tl.store(
        corrected_kv_lens_ptr + offsets,
        kv_lens - prompt_lens + generation_len,
        mask=mask,
    )
    tl.store(generation_lens_ptr + offsets, generation_len, mask=mask)


def populate_fp4_mla_generation_lengths(
    kv_lens: torch.Tensor,
    prompt_lens: torch.Tensor,
    corrected_kv_lens: torch.Tensor,
    generation_lens: torch.Tensor,
    *,
    num_gen_tokens: int,
    num_gen: int,
) -> None:
    """Populate reusable FP4 MLA generation lengths in one Triton launch."""
    if num_gen <= 0 or num_gen_tokens % num_gen != 0:
        raise ValueError(
            "FP4 MLA generation lengths require a positive sequence count and "
            f"uniform token count, got {num_gen_tokens} tokens for {num_gen} sequences."
        )
    tensors = (kv_lens, prompt_lens, corrected_kv_lens, generation_lens)
    if any(tensor.ndim != 1 or tensor.stride(0) != 1 for tensor in tensors):
        raise ValueError(
            "FP4 MLA generation length tensors must be contiguous and one-dimensional."
        )
    if any(tensor.dtype != torch.int32 for tensor in tensors):
        raise TypeError("FP4 MLA generation length tensors must use int32.")
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("FP4 MLA generation length tensors must be CUDA tensors.")
    if any(tensor.device != kv_lens.device for tensor in tensors[1:]):
        raise ValueError("FP4 MLA generation length tensors must be on the same device.")
    if any(tensor.numel() < num_gen for tensor in tensors):
        raise ValueError(f"FP4 MLA generation length tensors need at least {num_gen} entries.")

    block = 128
    _fp4_mla_generation_lengths_kernel[(triton.cdiv(num_gen, block),)](
        kv_lens,
        prompt_lens,
        corrected_kv_lens,
        generation_lens,
        num_gen,
        num_gen_tokens // num_gen,
        BLOCK=block,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=["num_tokens", "tokens_per_seq"],
    do_not_specialize_on_alignment=["num_tokens", "tokens_per_seq"],
)
def _helix_spec_buffers_kernel(
    positions_ptr,
    local_slots_ptr,
    kv_bounds_ptr,
    kv_lens_ptr,
    num_tokens,
    tokens_per_seq,
    tokens_per_block,
    cp_size,
    cp_rank,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_tokens
    position = tl.load(positions_ptr + offsets, mask=mask, other=0)
    # Rank-local prefix length of the first g global tokens: ledger page b lives
    # on CP rank b % cp_size, so count the full ledgers plus this rank's clamped
    # share of the partial one (mirrors KVCacheManagerV2._helix_local_len).
    ledger = tokens_per_block * cp_size
    rank_base = cp_rank * tokens_per_block
    full_before = position // ledger
    local_before = full_before * tokens_per_block + tl.minimum(
        tl.maximum(position - full_before * ledger - rank_base, 0), tokens_per_block
    )
    after = position + 1
    full_after = after // ledger
    bound = full_after * tokens_per_block + tl.minimum(
        tl.maximum(after - full_after * ledger - rank_base, 0), tokens_per_block
    )
    owned = (position // tokens_per_block) % cp_size == cp_rank
    tl.store(local_slots_ptr + offsets, tl.where(owned, local_before, -1), mask=mask)
    tl.store(kv_bounds_ptr + offsets, bound, mask=mask)
    # The last token of each verify group sets its sequence's rank-local KV length.
    last_of_seq = offsets % tokens_per_seq == tokens_per_seq - 1
    tl.store(kv_lens_ptr + offsets // tokens_per_seq, bound, mask=mask & last_of_seq)


def populate_helix_spec_buffers(
    positions: torch.Tensor,
    local_slots: torch.Tensor,
    kv_bounds: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    num_tokens: int,
    tokens_per_seq: int,
    tokens_per_block: int,
    cp_size: int,
    cp_rank: int,
) -> None:
    """Derive the Helix speculative per-token buffers in one launch.

    For generation token ``t`` at global position ``positions[t]``:
    ``local_slots[t]`` is its rank-local KV write slot (-1 when another CP rank
    owns the page), ``kv_bounds[t]`` the rank-local KV entries it attends to
    (the local length of ``position + 1``) and ``kv_lens[s]`` the bound of
    sequence ``s``'s last token. Static shapes, safe under CUDA graph capture.
    """
    if num_tokens <= 0:
        return
    if tokens_per_seq <= 0 or num_tokens % tokens_per_seq != 0:
        raise ValueError(
            f"Helix verify groups must be uniform: {num_tokens} tokens for groups of "
            f"{tokens_per_seq}."
        )
    if tokens_per_block <= 0 or cp_size <= 0 or not 0 <= cp_rank < cp_size:
        raise ValueError("Helix spec buffers need a positive page size and a valid CP rank.")
    num_seqs = num_tokens // tokens_per_seq
    tensors = (positions, local_slots, kv_bounds, kv_lens)
    if any(tensor.ndim != 1 or tensor.stride(0) != 1 for tensor in tensors):
        raise ValueError("Helix spec buffers must be contiguous and one-dimensional.")
    if any(tensor.dtype != torch.int32 for tensor in tensors):
        raise TypeError("Helix spec buffers must use int32.")
    if any(not tensor.is_cuda or tensor.device != positions.device for tensor in tensors):
        raise ValueError("Helix spec buffers must be CUDA tensors on one device.")
    if any(tensor.numel() < num_tokens for tensor in tensors[:3]) or kv_lens.numel() < num_seqs:
        raise ValueError("Helix spec buffers are too small for the generation tokens.")

    block = 256
    _helix_spec_buffers_kernel[(triton.cdiv(num_tokens, block),)](
        positions,
        local_slots,
        kv_bounds,
        kv_lens,
        num_tokens,
        tokens_per_seq,
        tokens_per_block,
        cp_size,
        cp_rank,
        BLOCK=block,
        num_warps=4,
    )


def _fp4_mla_page_table_spec(kv_cache_manager: Any) -> Any:
    get_spec = getattr(kv_cache_manager, "get_fp4_mla_page_table_spec", None)
    if not callable(get_spec):
        raise RuntimeError("FP4 MLA requires V2 cache-layout page metadata.")
    spec = get_spec()
    for field_name in (
        "cache_pool_id",
        "cache_page_index_scale",
        "hp_pool_id",
        "hp_page_index_scale",
    ):
        value = getattr(spec, field_name, None)
        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"FP4 MLA page-table spec requires non-negative {field_name}, got {value}."
            )
    if spec.cache_page_index_scale <= 0 or spec.hp_page_index_scale <= 0:
        raise ValueError("FP4 MLA page-index scales must be positive.")
    return spec


# Mixed batches frequently vary by one sequence. Keep per-forward dimensions
# out of Triton's specialization key and tile page rows at one fixed width so
# those shape changes cannot trigger JIT compilation on the critical path.
@triton.jit(
    do_not_specialize=["num_sequences", "num_contexts", "max_pages"],
    do_not_specialize_on_alignment=["num_sequences", "num_contexts", "max_pages"],
)
def _fp4_mla_materialize_page_table_kernel(
    page_ids_ptr,
    paged_kv_indptr_ptr,
    paged_kv_indptr_decode_ptr,
    block_offsets_ptr,
    kv_lens_ptr,
    generation_kv_lens_ptr,
    block_offsets_stride,
    num_sequences,
    num_contexts,
    max_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_INDEX_SCALE: tl.constexpr,
    PAGE_TILE_SIZE: tl.constexpr,
):
    sequence_idx = tl.program_id(0)
    page_tile_idx = tl.program_id(1)
    page_offsets = page_tile_idx * PAGE_TILE_SIZE + tl.arange(0, PAGE_TILE_SIZE)
    generation_idx = sequence_idx - num_contexts
    is_generation = generation_idx >= 0
    context_kv_len = tl.load(kv_lens_ptr + sequence_idx)
    generation_kv_len = tl.load(
        generation_kv_lens_ptr + generation_idx,
        mask=is_generation,
        other=0,
    )
    kv_len = tl.maximum(tl.where(is_generation, generation_kv_len, context_kv_len), 0)
    num_active_pages = tl.minimum(
        (kv_len + PAGE_SIZE - 1) // PAGE_SIZE,
        max_pages,
    )
    active_page_mask = page_offsets < num_active_pages
    encoded_page_offsets = tl.load(
        block_offsets_ptr + sequence_idx * block_offsets_stride + page_offsets,
        mask=active_page_mask,
        other=-1,
    )
    decoded_page_ids = tl.where(
        encoded_page_offsets >= 0,
        encoded_page_offsets // PAGE_INDEX_SCALE,
        encoded_page_offsets,
    )
    page_ids = tl.where(active_page_mask, decoded_page_ids, 0)
    table_offset = sequence_idx * max_pages + page_offsets
    # Fixed-stride indptrs expose the whole row. Initialize inactive slots so
    # masked or prefetched page-table reads cannot observe stale page IDs.
    tl.store(
        page_ids_ptr + table_offset,
        page_ids,
        mask=page_offsets < max_pages,
    )

    first_lane = page_offsets == 0
    sequence_start = sequence_idx * max_pages
    tl.store(
        paged_kv_indptr_ptr + sequence_idx + page_offsets,
        sequence_start,
        mask=first_lane,
    )
    tl.store(
        paged_kv_indptr_decode_ptr + generation_idx + page_offsets,
        generation_idx * max_pages,
        mask=first_lane & is_generation,
    )
    final_sequence = sequence_idx == num_sequences - 1
    table_end = num_sequences * max_pages
    num_generation_sequences = num_sequences - num_contexts
    tl.store(
        paged_kv_indptr_ptr + num_sequences + page_offsets,
        table_end,
        mask=first_lane & final_sequence,
    )
    tl.store(
        paged_kv_indptr_decode_ptr + num_generation_sequences + page_offsets,
        num_generation_sequences * max_pages,
        mask=first_lane & final_sequence,
    )


def _fp4_mla_context_repack_touched_pages(kv_lens: torch.Tensor, append_lens: torch.Tensor) -> int:
    """Return a power-of-two bound on the pages one context forward appends to per sequence.

    The CuTe DSL V repack compiles one kernel per bound, which sizes its grid
    and splits it per sequence. A sequence's append touches pages
    ``(kv_len - append_len) // page`` through ``(kv_len - 1) // page``, so the
    bound follows the chunk, not the cached prefix, and the power of two keeps
    the compiles to one per bucket. The repack skips pages past each
    sequence's last one.
    """
    kv_lens = kv_lens.to(torch.int64)
    first_pages = (kv_lens - append_lens.to(torch.int64)).clamp(min=0) // FP4_MLA_TOKENS_PER_BLOCK
    last_pages = (kv_lens - 1).clamp(min=0) // FP4_MLA_TOKENS_PER_BLOCK
    touched_pages = int((last_pages - first_pages + 1).max().item()) if kv_lens.numel() else 1
    return triton.next_power_of_2(max(1, touched_pages))


def _fp4_mla_context_repack_bucket_limit(max_num_tokens: int) -> int:
    """Return the largest repack bound one context forward can need.

    A forward appends at most ``max_num_tokens`` tokens to a sequence, which
    touch at most ``ceil(max_num_tokens / page) + 1`` pages when the append
    starts mid-page.
    """
    return triton.next_power_of_2(_ceil_div(max(1, max_num_tokens), FP4_MLA_TOKENS_PER_BLOCK) + 1)


def _fp4_mla_context_resumes_inside_tile(kv_lens: torch.Tensor, append_lens: torch.Tensor) -> bool:
    """Return whether a context in this forward starts inside a 16-token tile.

    Only such a context has a lead tile to requantize from the HP ring, so the
    context scatter skips its lead-tile launch when every start is aligned.
    """
    starts = kv_lens.to(torch.int64) - append_lens.to(torch.int64)
    return bool((starts % FP4_BLOCK_SIZE != 0).any().item())


def configure_fp4_mla_device_page_table(
    metadata: Any,
    kv_lens: Optional[torch.Tensor] = None,
) -> bool:
    """Configure the fixed-stride, device-materialized page table.

    Eager context and generation batches receive the full block-offset
    table on the GPU. The materialization kernel decodes V2 page indices and
    refreshes rows from the final device KV lengths before cache update.
    """
    metadata._fp4_mla_device_page_table = False
    metadata._fp4_mla_device_page_table_valid = False
    metadata.fp4_mla_page_table_stride = 0
    metadata.fp4_mla_context_repack_max_touched_pages = 1
    # The context scatter runs its lead-tile launch unless the host lengths
    # below show that every context starts on a tile boundary.
    metadata.fp4_mla_context_resumes_inside_tile = True

    kv_cache_manager = getattr(metadata, "kv_cache_manager", None)
    num_contexts = int(getattr(metadata, "num_contexts", 0))
    num_sequences = int(getattr(metadata, "num_seqs", 0))
    num_generation_sequences = num_sequences - num_contexts
    num_tokens = int(getattr(metadata, "num_tokens", 0))
    num_context_tokens = int(getattr(metadata, "num_ctx_tokens", 0))
    num_generation_tokens = num_tokens - num_context_tokens
    block_offsets = getattr(metadata, "kv_cache_block_offsets", None)
    page_ids = getattr(metadata, "_paged_kv_indices", None)
    paged_kv_indptr = getattr(metadata, "_paged_kv_indptr", None)
    paged_kv_indptr_decode = getattr(metadata, "paged_kv_indptr_decode", None)
    max_page_capacity = int(getattr(kv_cache_manager, "max_blocks_per_seq", 0) or 0)
    page_spec = _fp4_mla_page_table_spec(kv_cache_manager)
    page_index_scale = int(page_spec.cache_page_index_scale)

    tensors = (block_offsets, page_ids, paged_kv_indptr, paged_kv_indptr_decode)
    is_cuda_graph = bool(getattr(metadata, "is_cuda_graph", False))
    generation_only = num_contexts == 0
    eager_context = not is_cuda_graph and num_contexts > 0
    has_valid_generation = num_generation_sequences == 0 or (
        num_generation_tokens >= num_generation_sequences
        and num_generation_tokens % num_generation_sequences == 0
    )
    # NVFP4 exposes one data pool plus its paired block-scale pool. The
    # materializer reads encoded data offsets from pool 0.
    supported = (
        (generation_only or eager_context)
        and kv_cache_manager is not None
        and has_valid_generation
        and int(getattr(metadata, "beam_width", 1)) == 1
        and not bool(getattr(metadata, "is_spec_dec_tree", False))
        and not bool(getattr(metadata, "locality_domain_enabled", False))
        and int(getattr(kv_cache_manager, "tokens_per_block", 0) or 0) == FP4_MLA_TOKENS_PER_BLOCK
        and max_page_capacity > 0
        and page_index_scale > 0
        and all(isinstance(tensor, torch.Tensor) for tensor in tensors)
        and all(tensor.dtype == torch.int32 for tensor in tensors)
        and all(tensor.is_cuda for tensor in tensors)
    )
    if not supported:
        return False

    hp_page_ids = getattr(metadata, "_fp4_mla_hp_page_indices", None)
    max_pool_id = max(page_spec.cache_pool_id, page_spec.hp_pool_id)
    if (
        not isinstance(hp_page_ids, torch.Tensor)
        or hp_page_ids.dtype != torch.int32
        or not hp_page_ids.is_cuda
        or block_offsets.shape[0] <= max_pool_id
    ):
        return False
    metadata._fp4_mla_cache_pool_id = int(page_spec.cache_pool_id)
    metadata._fp4_mla_cache_page_index_scale = int(page_spec.cache_page_index_scale)
    metadata._fp4_mla_hp_pool_id = int(page_spec.hp_pool_id)
    metadata._fp4_mla_hp_page_index_scale = int(page_spec.hp_page_index_scale)

    max_pages = max_page_capacity
    host_kv_lens_available = (
        isinstance(kv_lens, torch.Tensor)
        and kv_lens.device.type == "cpu"
        and kv_lens.ndim == 1
        and kv_lens.numel() >= num_sequences
    )
    if eager_context and num_generation_sequences > 0 and not host_kv_lens_available:
        return False
    if not is_cuda_graph and host_kv_lens_available:
        generation_tokens_per_sequence = (
            num_generation_tokens // num_generation_sequences if num_generation_sequences > 0 else 0
        )
        # Eager execution can narrow the fixed row stride to the current
        # batch. CUDA Graph metadata retains full configured capacity so a
        # replay never changes tensor addresses or launch dimensions.
        max_kv_len = int(kv_lens[:num_sequences].max().item()) + max(
            0,
            generation_tokens_per_sequence - 1,
        )
        max_pages = min(
            max_page_capacity,
            max(1, _ceil_div(max_kv_len, FP4_MLA_TOKENS_PER_BLOCK)),
        )
        if num_contexts > 0:
            append_lens = getattr(metadata, "prompt_lens_cpu_runtime", None)
            if (
                not isinstance(append_lens, torch.Tensor)
                or append_lens.device.type != "cpu"
                or append_lens.numel() < num_contexts
            ):
                raise RuntimeError(
                    "FP4 MLA context V repack needs the host append lengths "
                    "(prompt_lens_cpu_runtime) bound before the page table."
                )
            metadata.fp4_mla_context_repack_max_touched_pages = (
                _fp4_mla_context_repack_touched_pages(
                    kv_lens[:num_contexts], append_lens[:num_contexts]
                )
            )
            metadata.fp4_mla_context_resumes_inside_tile = _fp4_mla_context_resumes_inside_tile(
                kv_lens[:num_contexts], append_lens[:num_contexts]
            )

    assert isinstance(block_offsets, torch.Tensor)
    assert isinstance(page_ids, torch.Tensor)
    assert isinstance(paged_kv_indptr, torch.Tensor)
    assert isinstance(paged_kv_indptr_decode, torch.Tensor)
    required_page_ids = num_sequences * max_pages
    buffers_cover_table = (
        block_offsets.ndim == 4
        and block_offsets.shape[0] >= 1
        and block_offsets.shape[1] >= num_sequences
        and block_offsets.shape[2] >= 1
        and block_offsets.shape[3] >= max_pages
        and page_ids.ndim == 1
        and page_ids.numel() >= required_page_ids
        and paged_kv_indptr.ndim == 1
        and paged_kv_indptr.numel() >= num_sequences + 1
        and paged_kv_indptr_decode.ndim == 1
        and paged_kv_indptr_decode.numel() >= num_generation_sequences + 1
    )
    if not buffers_cover_table:
        return False
    if metadata._fp4_mla_hp_page_indices.numel() < required_page_ids:
        return False

    metadata._fp4_mla_device_page_table = True
    metadata.fp4_mla_page_table_stride = max_pages
    metadata.num_blocks = None
    metadata.num_context_blocks = num_contexts * max_pages
    metadata.num_generation_blocks = num_generation_sequences * max_pages
    return True


def materialize_fp4_mla_device_page_table(
    metadata: Any,
    kv_lens: torch.Tensor,
    generation_kv_lens: Optional[torch.Tensor] = None,
) -> None:
    """Refresh the fixed-stride context and generation page table once per forward."""
    if not bool(getattr(metadata, "_fp4_mla_device_page_table", False)):
        raise RuntimeError("FP4 MLA requires fixed-stride device page metadata.")
    if bool(getattr(metadata, "_fp4_mla_device_page_table_valid", False)):
        return

    num_contexts = int(metadata.num_contexts)
    num_sequences = int(metadata.num_seqs)
    num_generation_sequences = num_sequences - num_contexts
    max_pages = int(metadata.fp4_mla_page_table_stride)
    if num_sequences <= 0 or max_pages <= 0:
        raise RuntimeError(
            "FP4 MLA device page metadata requires positive sequence and page capacities."
        )
    if (
        kv_lens.dtype != torch.int32
        or not kv_lens.is_cuda
        or kv_lens.ndim != 1
        or kv_lens.stride(0) != 1
        or kv_lens.numel() < num_sequences
    ):
        raise ValueError(
            "FP4 MLA device page metadata requires a contiguous CUDA int32 "
            f"KV-length tensor with at least {num_sequences} entries."
        )

    if generation_kv_lens is None:
        generation_kv_lens = kv_lens[num_contexts:num_sequences]
    if (
        generation_kv_lens.dtype != torch.int32
        or not generation_kv_lens.is_cuda
        or generation_kv_lens.ndim != 1
        or generation_kv_lens.stride(0) != 1
        or generation_kv_lens.numel() < num_generation_sequences
    ):
        raise ValueError(
            "FP4 MLA device page metadata requires a contiguous CUDA int32 "
            "generation KV-length tensor with at least "
            f"{num_generation_sequences} entries."
        )

    cache_pool_id = int(getattr(metadata, "_fp4_mla_cache_pool_id", 0))
    block_offsets = metadata.kv_cache_block_offsets[
        cache_pool_id,
        :num_sequences,
        0,
        :max_pages,
    ]
    page_ids = metadata._paged_kv_indices[: num_sequences * max_pages]
    page_index_scale = int(metadata._fp4_mla_cache_page_index_scale)
    if page_index_scale <= 0:
        raise RuntimeError("FP4 MLA device page metadata requires a positive page-index scale.")
    grid = (
        num_sequences,
        triton.cdiv(max_pages, _FP4_MLA_PAGE_TABLE_TILE_SIZE),
    )
    _fp4_mla_materialize_page_table_kernel[grid](
        page_ids,
        metadata._paged_kv_indptr,
        metadata.paged_kv_indptr_decode,
        block_offsets,
        kv_lens,
        generation_kv_lens,
        block_offsets.stride(0),
        num_sequences,
        num_contexts,
        max_pages,
        PAGE_SIZE=metadata.page_size,
        PAGE_INDEX_SCALE=page_index_scale,
        PAGE_TILE_SIZE=_FP4_MLA_PAGE_TABLE_TILE_SIZE,
        num_warps=4,
    )
    hp_page_ids = getattr(metadata, "_fp4_mla_hp_page_indices", None)
    if not isinstance(hp_page_ids, torch.Tensor):
        raise RuntimeError("FP4 MLA requires an HP page-table output tensor.")
    hp_pool_id = int(metadata._fp4_mla_hp_pool_id)
    hp_page_index_scale = int(metadata._fp4_mla_hp_page_index_scale)
    hp_block_offsets = metadata.kv_cache_block_offsets[
        hp_pool_id,
        :num_sequences,
        0,
        :max_pages,
    ]
    _fp4_mla_materialize_page_table_kernel[grid](
        hp_page_ids,
        metadata._paged_kv_indptr,
        metadata.paged_kv_indptr_decode,
        hp_block_offsets,
        kv_lens,
        generation_kv_lens,
        hp_block_offsets.stride(0),
        num_sequences,
        num_contexts,
        max_pages,
        PAGE_SIZE=metadata.page_size,
        PAGE_INDEX_SCALE=hp_page_index_scale,
        PAGE_TILE_SIZE=_FP4_MLA_PAGE_TABLE_TILE_SIZE,
        num_warps=4,
    )
    metadata._fp4_mla_device_page_table_valid = True
    metadata._fp4_mla_metadata_launch_pending = True


@triton.jit
def _cutedsl_swizzled_sf_offset(row_idx, col_idx, sf_cols: tl.constexpr):
    padded_cols = ((sf_cols + 3) // 4) * 4
    return (
        col_idx % 4
        + (col_idx // 4) * (4 * 128)
        + (row_idx % 32) * 16
        + ((row_idx % 128) // 32) * 4
        + (row_idx // 128) * (128 * padded_cols)
    )


@triton.jit
def _cutedsl_pad_q_and_sf_kernel(
    q_padded_ptr,
    q_ptr,
    q_sf_padded_ptr,
    q_sf_ptr,
    num_heads,
    output_heads: tl.constexpr,
    packed_dim: tl.constexpr,
    block_bytes: tl.constexpr,
    sf_cols: tl.constexpr,
    sf_cols_per_byte_block: tl.constexpr,
):
    query_idx = tl.program_id(0)
    byte_block = tl.program_id(1)
    head_offsets = tl.arange(0, output_heads)
    byte_offsets = byte_block * block_bytes + tl.arange(0, block_bytes)
    head_mask = head_offsets < num_heads
    byte_mask = byte_offsets < packed_dim
    source_rows = query_idx * num_heads + head_offsets
    destination_rows = query_idx * output_heads + head_offsets
    values = tl.load(
        q_ptr + source_rows[:, None] * packed_dim + byte_offsets[None, :],
        mask=head_mask[:, None] & byte_mask[None, :],
        other=0,
    )
    tl.store(
        q_padded_ptr + destination_rows[:, None] * packed_dim + byte_offsets[None, :],
        values,
        mask=byte_mask[None, :],
    )
    sf_col_offsets = byte_block * sf_cols_per_byte_block + tl.arange(0, sf_cols_per_byte_block)
    sf_col_mask = sf_col_offsets < sf_cols
    source_offsets = _cutedsl_swizzled_sf_offset(
        source_rows[:, None], sf_col_offsets[None, :], sf_cols
    )
    destination_offsets = _cutedsl_swizzled_sf_offset(
        destination_rows[:, None], sf_col_offsets[None, :], sf_cols
    )
    sf_values = tl.load(
        q_sf_ptr + source_offsets,
        mask=head_mask[:, None] & sf_col_mask[None, :],
        other=1.0,
    )
    tl.store(
        q_sf_padded_ptr + destination_offsets,
        sf_values,
        mask=sf_col_mask[None, :],
    )


_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    """Return the SM (multiprocessor) count for ``device``, cached per index."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(index)
    if count is None:
        count = torch.cuda.get_device_properties(index).multi_processor_count
        _SM_COUNT_CACHE[index] = count
    return count


def _validate_fp4_mla_context_rope(
    latent_cache: torch.Tensor,
    rotary_cos_sin: torch.Tensor,
    v_head_dim: int,
) -> int:
    head_dim = latent_cache.shape[-1]
    rope_dim = head_dim - v_head_dim
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(
            "FP4 MLA fused context K-RoPE requires a positive even RoPE dimension, "
            f"got head_dim={head_dim}, v_head_dim={v_head_dim}."
        )
    if rotary_cos_sin.device != latent_cache.device:
        raise ValueError("FP4 MLA context latent cache and RoPE table must use the same device.")
    if rotary_cos_sin.dtype != torch.float32:
        raise TypeError(
            f"FP4 MLA fused context K-RoPE requires a float32 table, got {rotary_cos_sin.dtype}."
        )
    if not rotary_cos_sin.is_contiguous():
        raise ValueError("FP4 MLA fused context K-RoPE requires a contiguous RoPE table.")
    table_row_size = rope_dim * 2
    if rotary_cos_sin.numel() < table_row_size or rotary_cos_sin.numel() % table_row_size != 0:
        raise ValueError(
            "FP4 MLA context RoPE table size must be a positive multiple of "
            f"{table_row_size}, got {rotary_cos_sin.numel()}."
        )
    return rope_dim


def _host_int_list_during_forward(value: Any, start: int, end: int) -> Optional[list[int]]:
    if torch.cuda.is_current_stream_capturing():
        return None
    return _host_int_list(value, start, end)


# FP4 MLA scale-layout helpers


def get_fp4_mla_v_scale_pool_size(v_head_dim: int, page_size: int) -> int:
    """Return elements per page for the swizzled FP4 MLA V-scale pool.

    The PV matmul treats V as a RHS matrix shaped ``[v_head_dim, kv_tokens]``.
    NVFP4 block scales therefore group along the token/K axis, not along the
    latent dimension as the K-view cache does.  The physical layout matches the
    Triton block-scaled matmul scale layout:
    ``[ceil(v_head_dim / 128), ceil(page_size / 16 / 4), 32, 16]``.
    """
    return _get_fp4_mla_swizzled_scale_size(v_head_dim, page_size)


def _get_fp4_mla_swizzled_scale_size(rows: int, cols: int) -> int:
    scale_cols = _ceil_div(cols, FP4_BLOCK_SIZE)
    row_groups = _ceil_div(rows, FP4_MLA_SCALE_ROW_GROUP)
    col_groups = _ceil_div(scale_cols, FP4_MLA_SCALE_COL_GROUP)
    return row_groups * col_groups * 32 * 16


def can_fuse_fp4_mla_q_quant(
    metadata: Any,
    q: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
) -> bool:
    """Return whether generation can quantize Q in the fused cache update."""
    num_gen = metadata.num_seqs - metadata.num_contexts
    return bool(
        _fp4_mla_attention_backend() in _FP4_MLA_K_RESIDUAL_BACKENDS
        and _q_quant_fusion_supported()
        and num_gen > 0
        and getattr(metadata, "kv_cache_manager", None) is not None
        and q.shape[0] > 0
        and q.shape[0] % num_gen == 0
        and q.is_cuda
        and q_pe.is_cuda
        and latent_cache.is_cuda
        and q.device == q_pe.device == latent_cache.device
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.ndim == 3
        and 0 < q.shape[1] <= 128
        and q.shape[2] == FP4_MLA_Q_PREFIX_DIM + FP4_MLA_Q_RESIDUAL_DIM
        and q_pe.dtype == torch.bfloat16
        and tuple(q_pe.shape) == (q.shape[0], q.shape[1], FP4_MLA_Q_RESIDUAL_DIM)
        and latent_cache.dtype == torch.bfloat16
        and tuple(latent_cache.shape) == (q.shape[0], FP4_MLA_Q_PREFIX_DIM + FP4_MLA_Q_RESIDUAL_DIM)
        and metadata.page_size == FP4_MLA_TOKENS_PER_BLOCK
    )


def _prepare_fp4_mla_q_buffers(
    metadata: Any,
    num_queries: int,
    num_heads: int,
    device: torch.device,
    rows_per_seq: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return manager-owned, fixed-capacity packed-Q staging buffers.

    With ``rows_per_seq`` the buffers hold ``max_num_sequences`` request blocks
    of that many rows (zero-filled so padded rows stay finite); otherwise one
    row per (token, head) up to the token capacity.
    """
    if num_queries <= 0:
        raise ValueError(f"FP4 MLA Q buffer preparation needs queries, got {num_queries}.")
    owner = getattr(metadata, "kv_cache_manager", None)
    if owner is None:
        raise RuntimeError("Fused FP4 MLA Q quantization requires a KV cache manager.")
    if num_heads <= 0 or num_heads > 128:
        raise ValueError(f"FP4 MLA Q buffers require 1-128 local heads, got {num_heads}.")
    buffers = getattr(owner, "_fp4_mla_q_buffers", None)
    if buffers is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot create FP4 MLA Q buffers while capturing a CUDA graph. "
                "Run a warmup forward first."
            )
        buffers = {}
        setattr(owner, "_fp4_mla_q_buffers", buffers)

    max_num_tokens = int(getattr(metadata, "max_num_tokens", num_queries) or num_queries)
    max_num_sequences = int(
        getattr(metadata, "max_num_sequences", None)
        or getattr(metadata, "max_num_requests", num_queries)
        or num_queries
    )
    max_query_width = 1 + int(getattr(metadata, "max_total_draft_tokens", None) or 0)
    capacity = min(
        max_num_tokens,
        max_num_sequences * max_query_width,
        _FP4_MLA_MAX_GRID_Z,
    )
    if num_queries > capacity:
        raise ValueError(
            f"FP4 MLA active queries exceed the configured Q capacity: {num_queries} > {capacity}."
        )

    device_index = device.index if device.index is not None else torch.cuda.current_device()
    canonical_device = torch.device("cuda", device_index)
    if rows_per_seq > 0:
        q_rows = max_num_sequences * rows_per_seq
        q_key = f"q_{num_heads}_p{rows_per_seq}"
        q_sf_key = f"q_sf_{num_heads}_p{rows_per_seq}"
    else:
        q_rows = capacity * num_heads
        q_key = f"q_{num_heads}"
        q_sf_key = f"q_sf_{num_heads}"
    expected_q_shape = (q_rows, FP4_MLA_Q_PACKED_DIM)
    expected_q_sf_shape = (_get_fp4_mla_swizzled_scale_size(q_rows, FP4_MLA_Q_LOGICAL_DIM),)
    q_storage = buffers.get(q_key)
    q_sf_storage = buffers.get(q_sf_key)
    if q_storage is None and q_sf_storage is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot allocate FP4 MLA Q buffers while capturing a CUDA graph. "
                "Run a warmup forward first."
            )
        allocate = torch.zeros if rows_per_seq > 0 else torch.empty
        q_storage = allocate(expected_q_shape, dtype=torch.uint8, device=canonical_device)
        q_sf_storage = allocate(
            expected_q_sf_shape,
            dtype=torch.float8_e4m3fn,
            device=canonical_device,
        )
        buffers[q_key] = q_storage
        buffers[q_sf_key] = q_sf_storage
    if (
        q_storage is None
        or q_storage.dtype != torch.uint8
        or q_storage.device != canonical_device
        or tuple(q_storage.shape) != expected_q_shape
        or not q_storage.is_contiguous()
        or q_sf_storage is None
        or q_sf_storage.dtype != torch.float8_e4m3fn
        or q_sf_storage.device != canonical_device
        or tuple(q_sf_storage.shape) != expected_q_sf_shape
        or not q_sf_storage.is_contiguous()
    ):
        raise RuntimeError("FP4 MLA packed-Q buffers do not match the configured capacity.")
    return q_storage, q_sf_storage, capacity


def get_fp4_mla_v_scale_pool_shape(
    num_layers: int,
    num_pages: int,
    v_head_dim: int,
    page_size: int,
) -> tuple[int, int, int, int, int, int]:
    """Return the logical swizzled V-scale view shape.

    The leading dimensions are ``[layer, physical_page]``.  The remaining
    dimensions are the preshuffled ``[N // 128, K // 16 // 4, 32, 16]`` shape
    consumed by Triton block-scaled matmul for the V/PV RHS operand.
    """
    token_scale_cols = _ceil_div(page_size, FP4_BLOCK_SIZE)
    return (
        num_layers,
        num_pages,
        _ceil_div(v_head_dim, FP4_MLA_SCALE_ROW_GROUP),
        _ceil_div(token_scale_cols, FP4_MLA_SCALE_COL_GROUP),
        32,
        16,
    )


def get_fp4_mla_v_scale_pool_view(
    metadata: Any,
    *,
    v_head_dim: int,
) -> torch.Tensor:
    """View the auxiliary MLA V-scale pool in Triton's block-scaled layout."""
    pool = getattr(metadata, "fp4_mla_v_scale_pool", None)
    if pool is None:
        raise RuntimeError("FP4 MLA V scale pool is not allocated.")

    elems_per_page = get_fp4_mla_v_scale_pool_size(v_head_dim, metadata.page_size)
    if pool.shape[-1] < elems_per_page:
        raise RuntimeError(
            f"FP4 MLA V scale pool page stride is too small: got "
            f"{pool.shape[-1]}, need {elems_per_page}."
        )

    token_scale_cols = _ceil_div(metadata.page_size, FP4_BLOCK_SIZE)
    col_groups = _ceil_div(token_scale_cols, FP4_MLA_SCALE_COL_GROUP)
    shape = get_fp4_mla_v_scale_pool_shape(
        pool.shape[0], pool.shape[1], v_head_dim, metadata.page_size
    )
    strides = (
        pool.stride(0),
        pool.stride(1),
        col_groups * 32 * 16,
        32 * 16,
        16,
        1,
    )
    return torch.as_strided(pool, size=shape, stride=strides)


def _rebuild_fp4_mla_v_scales_from_k_scales(
    sf_cache: torch.Tensor,
    v_scale_pool: torch.Tensor,
    page_ids: torch.Tensor,
    page_valid_tokens: torch.Tensor,
    *,
    local_layer: int,
    v_head_dim: int,
    page_size: int,
) -> None:
    """Bit-exactly rebuild imported MLA V scales from transferred K scales."""
    if page_ids.numel() == 0:
        return
    if page_size != FP4_MLA_TOKENS_PER_BLOCK:
        raise ValueError(
            "FP4 MLA imported V-scale rebuild requires "
            f"tokens_per_block={FP4_MLA_TOKENS_PER_BLOCK}, got {page_size}."
        )
    for name, tensor in (
        ("sf_cache", sf_cache),
        ("v_scale_pool", v_scale_pool),
        ("page_ids", page_ids),
        ("page_valid_tokens", page_valid_tokens),
    ):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor.")
    if page_ids.dtype != torch.int32 or page_valid_tokens.dtype != torch.int32:
        raise TypeError("FP4 MLA imported page IDs and valid-token counts must use int32.")
    if page_ids.ndim != 1 or page_valid_tokens.ndim != 1:
        raise ValueError("FP4 MLA imported page metadata must be one-dimensional.")
    if page_ids.numel() != page_valid_tokens.numel():
        raise ValueError("FP4 MLA imported page IDs and valid-token counts must have equal length.")
    if not page_ids.is_contiguous() or not page_valid_tokens.is_contiguous():
        raise ValueError("FP4 MLA imported page metadata must be contiguous.")
    if not (sf_cache.device == v_scale_pool.device == page_ids.device == page_valid_tokens.device):
        raise ValueError("FP4 MLA imported cache tensors must be on the same device.")

    k_sf_bytes = sf_cache.view(torch.uint8)
    v_sf_bytes = v_scale_pool.view(torch.uint8)
    if k_sf_bytes.ndim < 2 or v_sf_bytes.ndim < 3:
        raise ValueError(
            "FP4 MLA imported scale pools require per-page K storage and "
            "per-layer/per-page V storage."
        )
    num_layers = int(v_sf_bytes.shape[0])
    num_pages = int(v_sf_bytes.shape[1])
    if not 0 <= local_layer < num_layers:
        raise IndexError(
            f"local_layer={local_layer} is outside the V-scale pool with {num_layers} layers."
        )
    if int(k_sf_bytes.shape[0]) != num_pages:
        raise ValueError(
            "FP4 MLA K/V scale pools disagree on their physical page count: "
            f"{int(k_sf_bytes.shape[0])} != {num_pages}."
        )
    sf_per_token = int(k_sf_bytes.shape[-1])
    required_sf_per_token = _ceil_div(v_head_dim, FP4_BLOCK_SIZE)
    if sf_per_token < required_sf_per_token:
        raise ValueError(
            "FP4 MLA K-scale storage is too narrow for the compressed V head: "
            f"{sf_per_token} < {required_sf_per_token}."
        )
    required_v_page_elems = get_fp4_mla_v_scale_pool_size(v_head_dim, page_size)
    if int(v_sf_bytes.shape[-1]) < required_v_page_elems:
        raise ValueError(
            "FP4 MLA V-scale page storage is too small for import rebuild: "
            f"{int(v_sf_bytes.shape[-1])} < {required_v_page_elems}."
        )

    token_groups = page_size // HP_BLOCK_SIZE
    _fp4_mla_rebuild_v_scale_from_k_scale_kernel[
        (page_ids.numel(), triton.cdiv(v_head_dim, FP4_BLOCK_SIZE))
    ](
        k_sf_bytes,
        v_sf_bytes,
        page_ids,
        page_valid_tokens,
        page_ids.numel(),
        num_pages,
        num_layers,
        local_layer,
        page_size,
        k_sf_bytes.stride(0),
        v_sf_bytes.stride(0),
        v_sf_bytes.stride(1),
        V_HEAD_D=v_head_dim,
        HP_BLOCK=HP_BLOCK_SIZE,
        SF_PER_TOKEN=sf_per_token,
        SF_PER_PAGE=token_groups,
        BLOCK_TOKEN_GROUPS=triton.next_power_of_2(token_groups),
        num_warps=4,
    )


def _stage_fp4_mla_import_page_metadata(
    prompt_block_ids: list[int],
    *,
    prompt_len: int,
    page_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage imported page metadata without synchronizing the CUDA stream."""
    if device.type != "cuda":
        raise ValueError("FP4 MLA disaggregated import requires a CUDA device.")
    num_prompt_pages = len(prompt_block_ids)
    pin_memory = prefer_pinned()
    page_ids_host = torch.tensor(
        prompt_block_ids,
        dtype=torch.int32,
        device="cpu",
        pin_memory=pin_memory,
    )
    page_valid_tokens_host = torch.full(
        (num_prompt_pages,),
        page_size,
        dtype=torch.int32,
        device="cpu",
        pin_memory=pin_memory,
    )
    page_valid_tokens_host[-1] = prompt_len - (num_prompt_pages - 1) * page_size
    # Constructing a CUDA tensor directly from a Python list synchronizes the
    # current stream. During overlap scheduling that stream already waits for
    # the previous forward, exposing the import rebuild as an inter-step gap.
    # Explicit non-blocking copies keep the CPU free to enqueue every rebuild
    # and the next forward while preserving their existing stream order.
    page_ids = torch.empty_like(page_ids_host, device=device)
    page_valid_tokens = torch.empty_like(page_valid_tokens_host, device=device)
    page_ids.copy_(page_ids_host, non_blocking=True)
    page_valid_tokens.copy_(page_valid_tokens_host, non_blocking=True)
    return page_ids, page_valid_tokens


def rebuild_fp4_mla_disagg_imported_cache(
    kv_cache_manager: Any,
    request_id: int,
    prompt_len: int,
) -> bool:
    """Rebuild GEN-local FP4 MLA sidecars after a disaggregated KV import.

    The disaggregated payload carries the native V2 K, K-scale, and BF16 HP
    roles. V scales and, for a dual-copy CuTeDSL cache, the V-packed sidecar
    are deterministic process-local views, so rebuilding them here avoids
    transfer bandwidth and guarantees they are ready before a first decode
    step that may execute through a pre-captured CUDA graph.
    """
    if (
        kv_cache_manager is None
        or getattr(kv_cache_manager, "dtype", None) != DataType.NVFP4
        or getattr(kv_cache_manager, "kv_factor", None) != 1
        or getattr(kv_cache_manager, "mla_v_scale_head_dim", None) is None
        or not callable(getattr(kv_cache_manager, "get_fp4_mla_page_table_spec", None))
    ):
        return False
    if not isinstance(prompt_len, int) or prompt_len < 0:
        raise ValueError(
            f"FP4 MLA disaggregated import needs a nonnegative prompt_len, got {prompt_len}."
        )
    # Helix assigns whole pages round-robin, so a rank may own no prompt pages.
    # There are no process-local V sidecars to rebuild on that rank.
    if prompt_len == 0:
        return True

    page_size = int(kv_cache_manager.tokens_per_block)
    if page_size != FP4_MLA_TOKENS_PER_BLOCK:
        raise ValueError(
            "FP4 MLA disaggregated import requires "
            f"tokens_per_block={FP4_MLA_TOKENS_PER_BLOCK}, got {page_size}."
        )
    pp_layers = list(getattr(kv_cache_manager, "pp_layers", ()))
    num_local_layers = int(getattr(kv_cache_manager, "num_local_layers", len(pp_layers)))
    if len(pp_layers) != num_local_layers:
        raise RuntimeError(
            "FP4 MLA disaggregated import cannot map local to global layers: "
            f"{len(pp_layers)} PP layers for {num_local_layers} local layers."
        )
    fp4_local_layers = list(
        getattr(kv_cache_manager, "_fp4_mla_compact_to_local", range(num_local_layers))
    )
    if not fp4_local_layers:
        raise RuntimeError("FP4 MLA disaggregated import found no local MLA layers.")
    if any(local_layer < 0 or local_layer >= num_local_layers for local_layer in fp4_local_layers):
        raise RuntimeError(
            "FP4 MLA disaggregated import has invalid compact-to-local layer mapping: "
            f"{fp4_local_layers}."
        )

    num_prompt_pages = _ceil_div(prompt_len, page_size)
    first_attention_layer = pp_layers[fp4_local_layers[0]]
    block_ids_per_seq = kv_cache_manager.get_batch_cache_indices(
        [int(request_id)], layer_idx=first_attention_layer
    )
    if len(block_ids_per_seq) != 1 or len(block_ids_per_seq[0]) < num_prompt_pages:
        available = len(block_ids_per_seq[0]) if block_ids_per_seq else 0
        raise RuntimeError(
            "FP4 MLA disaggregated import is missing prompt pages for request "
            f"{request_id}: need {num_prompt_pages}, have {available}."
        )
    prompt_block_ids = [int(block_id) for block_id in block_ids_per_seq[0][:num_prompt_pages]]

    v_scale_pool = kv_cache_manager.get_mla_v_scale_pool()
    if not isinstance(v_scale_pool, torch.Tensor):
        raise RuntimeError("FP4 MLA disaggregated import requires the manager V-scale pool.")
    page_ids, page_valid_tokens = _stage_fp4_mla_import_page_metadata(
        prompt_block_ids,
        prompt_len=prompt_len,
        page_size=page_size,
        device=v_scale_pool.device,
    )

    v_scale_head_dim = int(kv_cache_manager.mla_v_scale_head_dim)
    has_v_sidecar = _fp4_mla_has_v_sidecar(kv_cache_manager)
    for compact_layer, local_layer in enumerate(fp4_local_layers):
        layer_idx = pp_layers[local_layer]
        kv_cache, sf_cache = kv_cache_manager.get_fp4_mla_cache_buffers(layer_idx)
        _rebuild_fp4_mla_v_scales_from_k_scales(
            sf_cache,
            v_scale_pool,
            page_ids,
            page_valid_tokens,
            local_layer=compact_layer,
            v_head_dim=v_scale_head_dim,
            page_size=page_size,
        )
        if has_v_sidecar:
            v_packed = kv_cache_manager.get_mla_v_packed_pool(compact_layer)
            if not isinstance(v_packed, torch.Tensor):
                raise RuntimeError(
                    "CuTeDSL FP4 MLA disaggregated import requires the persistent V-packed pool."
                )
            _repack_cutedsl_v_packed_cache(
                v_packed,
                kv_cache,
                page_ids,
                v_head_dim=int(kv_cache_manager.mla_v_head_dim),
                page_size=page_size,
                block_v=FP4_MLA_SCALE_ROW_GROUP,
            )
    return True


# Python launch helpers


def _get_fp4_mla_global_scale(metadata: Any, device: torch.device) -> torch.Tensor:
    global_scale = getattr(metadata, "_fp4_mla_kv_global_scale", None)
    if (
        not isinstance(global_scale, torch.Tensor)
        or global_scale.device != device
        or global_scale.dtype != torch.float32
        or global_scale.numel() != 1
    ):
        raise RuntimeError("FP4 MLA requires a preallocated FP32 KV global-scale tensor.")
    return global_scale


def _get_fp4_mla_q_global_scale(metadata: Any, device: torch.device) -> torch.Tensor:
    global_scale = getattr(metadata, "_fp4_mla_q_global_scale", None)
    if (
        not isinstance(global_scale, torch.Tensor)
        or global_scale.device != device
        or global_scale.dtype != torch.float32
        or global_scale.numel() != 1
    ):
        raise RuntimeError("FP4 MLA requires a preallocated FP32 Q global-scale tensor.")
    return global_scale


def _get_fp4_mla_kv_cache_tensors(
    metadata: Any, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return metadata.kv_cache_manager.get_fp4_mla_cache_buffers(layer_idx)


def _get_fp4_mla_hp_pool_layout(
    metadata: Any,
    pool: torch.Tensor,
) -> tuple[int, int]:
    """Return the manager-owned HP ring size and per-token head dimension."""
    manager = getattr(metadata, "kv_cache_manager", None)
    if manager is None or not hasattr(manager, "_fp4_mla_hp_pool_size"):
        raise ValueError("FP4 MLA requires a V2 manager-owned HP ring.")
    hp_pool_size = int(manager._fp4_mla_hp_pool_size)
    if (
        hp_pool_size < HP_BLOCK_SIZE
        or pool.ndim != 4
        or pool.shape[2] < 1
        or pool.shape[-1] % hp_pool_size != 0
    ):
        raise ValueError(
            "FP4 MLA high-precision KV pool does not match its configured "
            f"ring: shape={tuple(pool.shape)}, ring_size={hp_pool_size}."
        )
    return hp_pool_size, pool.shape[-1] // hp_pool_size


def _validate_fp4_mla_hp_generation_width(
    hp_pool_size: int,
    generation_len: int,
) -> None:
    """Ensure one target plus rewindable drafts fit without clobbering the live tail."""
    max_rewind_len = hp_pool_size - HP_BLOCK_SIZE
    if generation_len <= 0 or generation_len - 1 > max_rewind_len:
        raise RuntimeError(
            "FP4 MLA generation exceeds the HP ring's rewind slack: "
            f"generation={generation_len}, max_rewind={max_rewind_len}."
        )


def _validate_fp4_mla_kv_storage_shape(
    kv_cache: torch.Tensor,
    sf_cache: torch.Tensor,
    *,
    head_dim: int,
    backend: str,
) -> int:
    """Validate the backend-specific physical KV and scale strides."""
    residual_dim = FP4_MLA_K_RESIDUAL_DIM if backend in _FP4_MLA_K_RESIDUAL_BACKENDS else 0
    expected_storage_head_dim = head_dim + residual_dim
    storage_head_dim = kv_cache.shape[-1] * 2
    if storage_head_dim != expected_storage_head_dim:
        raise RuntimeError(
            "FP4 MLA KV cache storage head dimension does not match the selected backend: "
            f"got {storage_head_dim}, expected {expected_storage_head_dim}. Recreate the engine "
            f"after setting {FP4_MLA_ATTENTION_BACKEND_ENV}."
        )

    expected_scale_columns = expected_storage_head_dim // FP4_BLOCK_SIZE
    if sf_cache.shape[-1] != expected_scale_columns:
        raise RuntimeError(
            "FP4 MLA KV cache scale storage does not match the contiguous data layout: "
            f"got {sf_cache.shape[-1]} columns, expected {expected_scale_columns}."
        )
    return storage_head_dim


def _scatter_fp4_mla_kv_cache_2d_context(
    metadata: Any,
    latent_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    sf_cache: torch.Tensor,
    v_sf: Optional[torch.Tensor],
    global_scale: torch.Tensor,
    rotary_cos_sin: Optional[torch.Tensor],
    q_context: Optional[torch.Tensor],
    q_nope_head_dim: Optional[int],
    *,
    token_offset: int,
    local_layer: int,
    v_head_dim: int,
    head_dim: int,
    num_tokens: int,
    num_dim_blocks: int,
    sf_per_token: int,
    sf_per_page: int,
    v_packed_base: Optional[torch.Tensor] = None,
    v_page_offset: int = 0,
) -> bool:
    num_contexts = metadata.num_contexts
    if num_contexts > 0:
        prompt_lens_cpu = metadata.prompt_lens_cpu_runtime[:num_contexts]
        ctx_token_count = int(prompt_lens_cpu.sum().item())
        if num_tokens != ctx_token_count:
            raise RuntimeError(
                f"FP4 MLA 2D context scatter needs {ctx_token_count} context tokens, got "
                f"{num_tokens}."
            )

    apply_k_rope = rotary_cos_sin is not None
    rope_dim = (
        _validate_fp4_mla_context_rope(latent_cache, rotary_cos_sin, v_head_dim)
        if rotary_cos_sin is not None
        else 0
    )
    rotary_cos_sin_ptr = rotary_cos_sin if rotary_cos_sin is not None else latent_cache

    apply_q_rope = q_context is not None
    block_q_heads = 16
    if apply_q_rope:
        if rotary_cos_sin is None or q_nope_head_dim is None:
            raise ValueError("FP4 MLA fused context Q-RoPE requires a rotary table and Q layout.")
        q_head_dim = q_nope_head_dim + rope_dim
        if (
            q_context.dtype != torch.bfloat16
            or q_context.device != latent_cache.device
            or q_context.ndim != 2
            or q_context.shape[0] != num_tokens
            or q_context.shape[1] <= 0
            or q_nope_head_dim <= 0
            or q_context.shape[1] % q_head_dim != 0
            or not q_context.is_contiguous()
        ):
            raise ValueError(
                "FP4 MLA fused context Q-RoPE requires a contiguous same-device BF16 "
                f"tensor shaped [tokens, heads * ({q_nope_head_dim} + {rope_dim})]."
            )
        num_q_heads = q_context.shape[1] // q_head_dim
        q_context_view = q_context.view(num_tokens, num_q_heads, q_head_dim)
        q_head_blocks = triton.cdiv(num_q_heads, block_q_heads)
    else:
        num_q_heads = 0
        q_context_view = latent_cache
        q_head_blocks = 0

    hp_pool = getattr(metadata, "high_precision_kv_pool", None)
    if not isinstance(hp_pool, torch.Tensor):
        raise TypeError("FP4 MLA high-precision KV pool must be a tensor.")
    if hp_pool.device != latent_cache.device:
        raise ValueError("FP4 MLA latent cache and high-precision pool must share a device.")
    if hp_pool.dtype != torch.bfloat16:
        raise TypeError(f"FP4 MLA high-precision KV pool must use BF16, got {hp_pool.dtype}.")
    hp_pool_size, pool_head_dim = _get_fp4_mla_hp_pool_layout(metadata, hp_pool)
    if pool_head_dim < head_dim:
        raise RuntimeError(
            f"FP4 MLA HP pool head dimension is too small: got "
            f"{pool_head_dim}, need at least {head_dim}."
        )
    if local_layer < 0 or local_layer >= hp_pool.shape[1]:
        raise ValueError(
            f"FP4 MLA local layer {local_layer} is outside the HP pool's {hp_pool.shape[1]} layers."
        )
    if hp_pool.stride(-1) != 1:
        raise ValueError("FP4 MLA high-precision KV pool must be contiguous in head_dim.")
    hp_page_ids = metadata._fp4_mla_hp_page_indices
    if not isinstance(hp_page_ids, torch.Tensor):
        raise RuntimeError("FP4 MLA context cache update requires HP page metadata.")
    store_hp_tail = num_contexts > 0
    num_hp_pages = hp_pool.shape[0]
    pool_s0 = hp_pool.stride(0)
    pool_s1 = hp_pool.stride(1)

    write_v_packed = v_packed_base is not None
    v_packed_output = v_packed_base if write_v_packed else kv_cache
    v_packed_s0 = v_packed_output.stride(0) if write_v_packed else 0
    v_packed_s1 = v_packed_output.stride(1) if write_v_packed else 0

    def launch(grid: tuple[int, int], lead_tiles: bool) -> None:
        _fp4_mla_context_cache_update_kernel[grid](
            kv_cache,
            sf_cache,
            v_sf,
            v_packed_output,
            latent_cache,
            q_context_view,
            global_scale,
            rotary_cos_sin_ptr,
            hp_pool,
            hp_page_ids,
            metadata.batch_indices,
            metadata.positions,
            metadata.paged_kv_indices,
            metadata.paged_kv_indptr,
            metadata.paged_kv_indices.shape[0],
            metadata.paged_kv_indptr.shape[0],
            metadata.batch_indices.shape[0],
            v_sf.shape[1] if v_sf is not None else kv_cache.shape[0],
            v_sf.shape[0] if v_sf is not None else hp_pool.shape[1],
            num_contexts,
            num_hp_pages,
            token_offset,
            num_tokens,
            local_layer,
            v_page_offset if write_v_packed else 0,
            metadata.page_size,
            kv_cache.stride(0),
            kv_cache.stride(2),
            kv_cache.stride(4),
            sf_cache.stride(0),
            latent_cache.stride(0),
            latent_cache.stride(1),
            q_context_view.stride(0),
            q_context_view.stride(1) if apply_q_rope else 0,
            q_context_view.stride(2) if apply_q_rope else 0,
            v_sf.stride(0) if v_sf is not None else 0,
            v_sf.stride(1) if v_sf is not None else 0,
            v_packed_s0,
            v_packed_s1,
            pool_s0,
            pool_s1,
            HEAD_D=head_dim,
            V_HEAD_D=v_head_dim,
            HP_BLOCK=FP4_BLOCK_SIZE,
            HP_POOL_SIZE=hp_pool_size,
            FP4_BLOCK=FP4_BLOCK_SIZE,
            SF_PER_TOKEN=sf_per_token,
            SF_PER_PAGE=sf_per_page,
            K_RESIDUAL_D=FP4_MLA_K_RESIDUAL_DIM,
            STORE_K_RESIDUAL=(_fp4_mla_attention_backend() in _FP4_MLA_K_RESIDUAL_BACKENDS),
            ROPE_DIM=rope_dim,
            APPLY_K_ROPE=apply_k_rope,
            APPLY_Q_ROPE=apply_q_rope,
            NUM_DIM_BLOCKS=num_dim_blocks,
            NUM_Q_HEADS=num_q_heads,
            Q_NOPE_DIM=q_nope_head_dim if q_nope_head_dim is not None else 0,
            BLOCK_Q_HEADS=block_q_heads,
            POOL_HEAD_D=pool_head_dim,
            STORE_HP_TAIL=store_hp_tail,
            WRITE_V_PACKED=write_v_packed,
            STORE_V_SCALE=v_sf is not None,
            LEAD_TILES=lead_tiles,
        )

    if store_hp_tail and getattr(metadata, "fp4_mla_context_resumes_inside_tile", True):
        # A context that starts inside a 16-token tile requantizes that tile from
        # the HP ring first: the main launch may overwrite those ring slots with
        # the chunk's final tile.
        launch((num_contexts, num_dim_blocks), True)
    launch((num_tokens, num_dim_blocks + q_head_blocks), False)
    return store_hp_tail


def _fp4_mla_generation_num_blocks_device(metadata: Any) -> torch.Tensor:
    """Device-side scalar view holding the generation page-table capacity.

    ``paged_kv_indptr_decode[num_gen]`` is the fixed-stride generation-table
    endpoint. Device kernels combine it with the live KV lengths, so inactive
    slots are never consumed.
    """
    num_gen = metadata.num_seqs - metadata.num_contexts
    return metadata.paged_kv_indptr_decode[num_gen : num_gen + 1]


def _fp4_mla_uniform_generation_lengths(
    metadata: Any,
    num_gen_tokens: int,
    num_gen: int,
    plan_geometry: Optional[_PackedPlanGeometry] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return preallocated CUDA generation KV and append lengths.

    With ``plan_geometry`` the launch that writes the lengths also writes the
    step's packed split plan (one CuTe DSL kernel instead of two launches), and
    a stale plan is rewritten even when the lengths are already current.
    """
    if num_gen <= 0 or num_gen_tokens % num_gen != 0:
        raise RuntimeError("FP4 MLA generation requires a non-empty uniform request batch.")
    if plan_geometry is not None and plan_geometry.num_requests != num_gen:
        raise RuntimeError("FP4 MLA packed plan geometry does not match the generation batch.")

    num_contexts = metadata.num_contexts
    num_seqs = metadata.num_seqs
    kv_lens_gen = metadata.kv_lens_cuda_runtime[num_contexts:num_seqs]
    prompt_lens_gen = metadata.prompt_lens_cuda_runtime[num_contexts:num_seqs]
    corrected_kv_lens = getattr(metadata, "fp4_mla_generation_kv_lens", None)
    generation_lens = getattr(metadata, "fp4_mla_generation_append_lens", None)
    tensors = (
        kv_lens_gen,
        prompt_lens_gen,
        corrected_kv_lens,
        generation_lens,
    )
    if (
        not all(isinstance(tensor, torch.Tensor) for tensor in tensors)
        or corrected_kv_lens.numel() < num_gen
        or generation_lens.numel() < num_gen
        or not all(tensor.is_cuda for tensor in tensors)
    ):
        raise RuntimeError("FP4 MLA generation lengths require preallocated CUDA buffers.")

    record_for_capture = bool(
        getattr(metadata, "is_cuda_graph", False)
        and torch.cuda.is_current_stream_capturing()
        and not getattr(
            metadata,
            "_fp4_mla_generation_lengths_capture_recorded",
            False,
        )
    )
    precomputed = (
        not record_for_capture
        and metadata.fp4_mla_generation_lengths_num_tokens == num_gen_tokens
        and metadata.fp4_mla_generation_lengths_num_seqs == num_gen
        and metadata.fp4_mla_generation_lengths_num_contexts == num_contexts
    )
    plan_pending = (
        plan_geometry is not None
        and plan_geometry.key is not None
        and getattr(metadata, "_fp4_mla_packed_plan_key", None) != plan_geometry.key
    )
    if not precomputed:
        if plan_pending:
            _launch_fp4_mla_packed_plan(
                plan_geometry,
                kv_lens_gen,
                metadata,
                generation_lengths=(
                    prompt_lens_gen,
                    corrected_kv_lens[:num_gen],
                    generation_lens[:num_gen],
                    num_gen_tokens // num_gen,
                ),
            )
        else:
            populate_fp4_mla_generation_lengths(
                kv_lens_gen,
                prompt_lens_gen,
                corrected_kv_lens[:num_gen],
                generation_lens[:num_gen],
                num_gen_tokens=num_gen_tokens,
                num_gen=num_gen,
            )
        metadata.fp4_mla_generation_lengths_num_tokens = num_gen_tokens
        metadata.fp4_mla_generation_lengths_num_seqs = num_gen
        metadata.fp4_mla_generation_lengths_num_contexts = num_contexts
        metadata._fp4_mla_metadata_launch_pending = True
        if record_for_capture:
            metadata._fp4_mla_generation_lengths_capture_recorded = True
    elif plan_pending:
        _launch_fp4_mla_packed_plan(plan_geometry, corrected_kv_lens[:num_gen], metadata)
    return corrected_kv_lens[:num_gen], generation_lens[:num_gen]


def _materialize_fp4_mla_device_page_table_for_forward(
    metadata: Any,
    generation_kv_lens: Optional[torch.Tensor] = None,
) -> None:
    """Materialize all fixed-stride rows from final per-forward device lengths."""
    if not bool(getattr(metadata, "_fp4_mla_device_page_table", False)):
        raise RuntimeError("FP4 MLA cache update requires fixed-stride device page metadata.")
    if bool(getattr(metadata, "_fp4_mla_device_page_table_valid", False)):
        return

    num_contexts = int(metadata.num_contexts)
    num_sequences = int(metadata.num_seqs)
    num_generation_sequences = num_sequences - num_contexts
    if generation_kv_lens is None:
        if num_generation_sequences > 0:
            num_generation_tokens = int(metadata.num_tokens) - int(metadata.num_ctx_tokens)
            generation_kv_lens, _ = _fp4_mla_uniform_generation_lengths(
                metadata,
                num_generation_tokens,
                num_generation_sequences,
            )
        else:
            generation_kv_lens = metadata.kv_lens_cuda_runtime[num_contexts:num_sequences]
    materialize_fp4_mla_device_page_table(
        metadata,
        metadata.kv_lens_cuda_runtime[:num_sequences],
        generation_kv_lens,
    )


def _fp4_mla_step_plan_geometry(
    metadata: Any,
    num_tokens: int,
    num_gen: int,
    *,
    num_heads: int,
    device: torch.device,
    use_helix: bool,
) -> Optional[_PackedPlanGeometry]:
    """The packed split plan geometry of this generation step (None: no heads or no packed path).

    Sizes the plan buffer on the current stream when this step needs a larger one than any
    earlier step. The step-start aux launch (``launch_step_mla_plans``) calls it on the main
    stream before it forks, so the plan the decode reads is never allocated on the aux stream."""
    if num_heads <= 0:
        return None
    return _fp4_mla_packed_plan_geometry(
        metadata,
        num_heads=num_heads,
        query_len=num_tokens // num_gen,
        num_requests=num_gen,
        device=device,
        helix_kv_bounds=_fp4_mla_helix_plan_bounds(metadata, num_tokens, use_helix=use_helix),
    )


def _fp4_mla_generation_step_metadata(
    metadata: Any,
    num_tokens: int,
    num_gen: int,
    plan_geometry: Optional[_PackedPlanGeometry],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The once-per-step generation metadata: the packed split plan (``plan_geometry``, from
    ``_fp4_mla_step_plan_geometry``) fused with the generation lengths, then the device page
    table. Idempotent within a step. The first FP4 MLA layer runs it, or the step-start aux
    launch (``launch_step_mla_plans``) does."""
    kv_lens_gen, gen_lens_gen = _fp4_mla_uniform_generation_lengths(
        metadata, num_tokens, num_gen, plan_geometry=plan_geometry
    )
    _materialize_fp4_mla_device_page_table_for_forward(metadata, kv_lens_gen)
    return kv_lens_gen, gen_lens_gen


def _scatter_fp4_mla_kv_cache_2d_generation(
    metadata: Any,
    latent_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    sf_cache: torch.Tensor,
    v_sf: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    token_offset: int,
    local_layer: int,
    v_head_dim: int,
    head_dim: int,
    num_tokens: int,
    num_dim_blocks: int,
    sf_per_token: int,
    sf_per_page: int,
    rotary_cos_sin: torch.Tensor,
    q_pe: torch.Tensor,
    q_rope_out: torch.Tensor,
    q_quant_input: torch.Tensor,
    q_fp4_out: torch.Tensor,
    q_sf_out: torch.Tensor,
    v_packed_base: Optional[torch.Tensor],
    v_page_offset: int,
    helix_position_offsets: Optional[torch.Tensor],
    helix_is_inactive_rank: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    num_contexts = metadata.num_contexts
    num_seqs = metadata.num_seqs
    num_gen = num_seqs - num_contexts
    if num_gen <= 0:
        return
    if num_tokens < num_gen:
        raise RuntimeError(
            f"FP4 MLA 2D generation scatter needs at least {num_gen} generation "
            f"tokens, got {num_tokens}."
        )
    if num_tokens % num_gen != 0:
        raise NotImplementedError(
            "FP4 MLA no-dequant generation scatter requires a uniform linear MTP "
            f"generation length, got {num_tokens} tokens for {num_gen} sequences."
        )
    # The prompt_lens/kv_lens runtime aliases can lag at the decode anchor
    # (seq_lens == 1) under CUDA graph / one-engine MTP while each generation
    # sequence really appends num_tokens // num_gen tokens this step. Recover the
    # true per-sequence lengths for the no-dequant kernel below (a no-op when the
    # aliases already match). As the first FP4 MLA kernel of the step, the same
    # launch also writes the packed split plan the decode layers reuse.
    wait_step_mla_plans(metadata)
    plan_geometry = _fp4_mla_step_plan_geometry(
        metadata,
        num_tokens,
        num_gen,
        num_heads=q_pe.shape[1] if q_pe.ndim == 3 else 0,
        device=latent_cache.device,
        use_helix=helix_position_offsets is not None or helix_is_inactive_rank is not None,
    )
    kv_lens_gen, gen_lens_gen = _fp4_mla_generation_step_metadata(
        metadata, num_tokens, num_gen, plan_geometry
    )

    pool = getattr(metadata, "high_precision_kv_pool", None)
    if pool is None:
        raise RuntimeError("FP4 MLA 2D generation scatter requires the HP KV pool.")
    try:
        hp_pool_size, hp_head_dim = _get_fp4_mla_hp_pool_layout(metadata, pool)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    if hp_head_dim < head_dim:
        raise RuntimeError(
            f"FP4 MLA 2D generation scatter needs at least {head_dim} HP channels, got "
            f"{hp_head_dim}."
        )
    hp_page_ids = _fp4_mla_generation_hp_page_ids(metadata, num_gen)
    if not isinstance(hp_page_ids, torch.Tensor):
        raise RuntimeError("FP4 MLA generation requires HP page metadata.")
    num_hp_pages = pool.shape[0]

    max_gen_len = num_tokens // num_gen
    use_helix = helix_position_offsets is not None or helix_is_inactive_rank is not None
    use_helix_local_slots = use_helix and bool(getattr(metadata, "_helix_spec_tokens_valid", False))
    if use_helix:
        if helix_position_offsets is None or helix_is_inactive_rank is None:
            raise RuntimeError(
                "FP4 MLA Helix requires both position-offset and inactive-rank metadata."
            )
        if max_gen_len != 1 and not use_helix_local_slots:
            raise NotImplementedError(
                "FP4 MLA multi-token Helix requires speculative per-token metadata."
            )
        if (
            helix_position_offsets.dtype != torch.int32
            or helix_position_offsets.device != latent_cache.device
            or helix_position_offsets.ndim != 1
            or helix_position_offsets.numel() < num_tokens
            or not helix_position_offsets.is_contiguous()
        ):
            raise ValueError(
                "FP4 MLA Helix position offsets must be a contiguous same-device "
                "int32 tensor covering every generation token."
            )
        if (
            helix_is_inactive_rank.dtype != torch.bool
            or helix_is_inactive_rank.device != latent_cache.device
            or helix_is_inactive_rank.ndim != 1
            or helix_is_inactive_rank.numel() < num_gen
            or not helix_is_inactive_rank.is_contiguous()
        ):
            raise ValueError(
                "FP4 MLA Helix inactive-rank metadata must be a contiguous "
                "same-device bool tensor covering every generation sequence."
            )
        if use_helix_local_slots:
            helix_local_slots = getattr(metadata, "helix_local_slots", None)
            if (
                not isinstance(helix_local_slots, torch.Tensor)
                or helix_local_slots.dtype != torch.int32
                or helix_local_slots.device != latent_cache.device
                or helix_local_slots.ndim != 1
                or helix_local_slots.numel() < num_tokens
                or not helix_local_slots.is_contiguous()
            ):
                raise ValueError(
                    "FP4 MLA speculative Helix local slots must be a contiguous "
                    "same-device int32 tensor covering every generation token."
                )
        else:
            helix_local_slots = helix_position_offsets
    else:
        helix_position_offsets = kv_lens_gen
        helix_local_slots = kv_lens_gen
        helix_is_inactive_rank = gen_lens_gen
    _validate_fp4_mla_hp_generation_width(hp_pool_size, max_gen_len)
    max_rewind_len = hp_pool_size - HP_BLOCK_SIZE
    page_ids = _fp4_mla_generation_page_ids(metadata, num_gen)
    rope_dim = head_dim - v_head_dim
    block_q_heads = 32
    q1_kv_blocks_per_program = 1
    # Grouped Q1 kernels reuse K's packed codes for V. Keep one dimension
    # block per program until their warp-specialized V quantizer is split out.
    if max_gen_len == 1:
        q1_kv_blocks_per_program = _fp4_mla_q1_kv_blocks_per_program(num_gen, v_head_dim)
    q_prefix_block_dim = (
        FP4_MLA_Q1_PREFIX_BLOCK_DIM if max_gen_len == 1 else FP4_MLA_Q_PREFIX_BLOCK_DIM
    )
    q_prefix_blocks = FP4_MLA_Q_PREFIX_DIM // q_prefix_block_dim
    q_prefix_blocks_per_program = _fp4_mla_q1_prefix_blocks_per_program(
        num_gen,
        q1_kv_blocks_per_program,
    )
    q_work_blocks = q_prefix_blocks // q_prefix_blocks_per_program + 1
    if latent_cache.dtype != torch.bfloat16:
        raise TypeError(
            "Fused FP4 MLA Q/K RoPE and cache storage requires BF16 latent KV, "
            f"got {latent_cache.dtype}."
        )
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(
            "Fused FP4 MLA K RoPE requires a positive even K tail, "
            f"got head_dim={head_dim} v_head_dim={v_head_dim}."
        )
    if (
        rotary_cos_sin is None
        or rotary_cos_sin.device != latent_cache.device
        or rotary_cos_sin.dtype != torch.float32
        or rotary_cos_sin.numel() % (rope_dim * 2) != 0
    ):
        raise ValueError(
            "Fused FP4 MLA K RoPE requires a same-device FP32 rotary "
            f"table with rows of {rope_dim * 2} values."
        )
    if (
        q_pe is None
        or q_rope_out is None
        or q_pe.dtype != torch.bfloat16
        or q_rope_out.dtype != torch.bfloat16
        or q_pe.device != latent_cache.device
        or q_rope_out.device != latent_cache.device
        or q_pe.ndim != 3
        or q_rope_out.shape != q_pe.shape
        or q_pe.shape[0] != num_tokens
        or q_pe.shape[1] <= 0
        or q_pe.shape[2] != rope_dim
    ):
        raise ValueError(
            "Fused FP4 MLA Q RoPE requires same-device BF16 q_pe and "
            f"q_rope_out tensors shaped [tokens, heads, {rope_dim}]."
        )
    num_q_heads = q_pe.shape[1]
    q_head_blocks = _ceil_div(num_q_heads, block_q_heads)
    q_rows_per_seq = _fp4_mla_packed_rows_per_seq(
        num_q_heads, max_gen_len, _fp4_mla_v_layout(metadata.kv_cache_manager)
    )
    if q_rows_per_seq and q_fp4_out.shape[0] < num_gen * q_rows_per_seq:
        raise RuntimeError(
            "FP4 MLA packed Q buffer is smaller than the generation batch: "
            f"{q_fp4_out.shape[0]} rows < {num_gen} x {q_rows_per_seq}."
        )
    max_gen_tiles = _ceil_div(max_gen_len + FP4_BLOCK_SIZE - 1, FP4_BLOCK_SIZE)
    rotary_table = rotary_cos_sin
    q_global_scale = _get_fp4_mla_q_global_scale(metadata, latent_cache.device)
    q_pe_input = q_pe
    q_rope_output = q_rope_out
    q_full_input = q_quant_input
    q_fp4_output = q_fp4_out
    q_sf_output = q_sf_out
    write_v_packed = v_packed_base is not None
    v_packed_output = v_packed_base if write_v_packed else kv_cache
    v_packed_s0 = v_packed_output.stride(0) if write_v_packed else 0
    v_packed_s1 = v_packed_output.stride(1) if write_v_packed else 0
    kv_work_blocks = (
        v_head_dim // FP4_BLOCK_SIZE // q1_kv_blocks_per_program + 1
        if max_gen_len == 1
        else num_dim_blocks
    )
    launch_grid = (
        num_gen,
        max(
            kv_work_blocks,
            max_gen_len * q_head_blocks * q_work_blocks,
        ),
    )
    store_k_residual = _fp4_mla_attention_backend() in _FP4_MLA_K_RESIDUAL_BACKENDS
    # Every generation request appends num_tokens // num_gen tokens (checked above; the
    # same value fills gen_lens_gen), so the kernel need not load it per request.
    generation_len = (
        num_tokens // num_gen
        if _env_enabled_default(FP4_MLA_UPDATE_UNIFORM_GEN_LEN_ENV, True)
        else 0
    )

    def launch_generation_update(
        grid: tuple[int, ...],
        *,
        page_ids_len: int,
        indptr_len: int,
        max_gen_tiles_variant: int,
        q_prefix_block_dim_variant: int,
        q_prefix_blocks_variant: int,
        q_prefix_blocks_per_program_variant: int,
        q1_kv_blocks_per_program_variant: int,
    ) -> None:
        q_work_blocks_variant = q_prefix_blocks_variant // q_prefix_blocks_per_program_variant + 1
        _fp4_mla_generation_fused_qk_rope_cache_update_kernel[grid](
            kv_cache,
            sf_cache,
            v_sf,
            v_packed_output,
            pool,
            latent_cache,
            global_scale,
            q_global_scale,
            rotary_table,
            q_pe_input,
            q_rope_output,
            q_full_input,
            q_fp4_output,
            q_sf_output,
            kv_lens_gen,
            gen_lens_gen,
            helix_position_offsets,
            helix_local_slots,
            helix_is_inactive_rank,
            page_ids,
            hp_page_ids,
            metadata.paged_kv_indptr_decode,
            page_ids_len,
            hp_page_ids.numel(),
            indptr_len,
            v_sf.shape[1],
            num_hp_pages,
            v_sf.shape[0],
            local_layer,
            v_page_offset if write_v_packed else 0,
            generation_len,
            metadata.page_size,
            kv_cache.stride(0),
            kv_cache.stride(2),
            kv_cache.stride(4),
            sf_cache.stride(0),
            pool.stride(0),
            pool.stride(1),
            v_sf.stride(0),
            v_sf.stride(1),
            v_packed_s0,
            v_packed_s1,
            q_pe_input.stride(0),
            q_pe_input.stride(1) if q_pe_input.ndim > 1 else 0,
            q_pe_input.stride(2) if q_pe_input.ndim > 2 else 0,
            q_rope_output.stride(0),
            q_rope_output.stride(1) if q_rope_output.ndim > 1 else 0,
            q_rope_output.stride(2) if q_rope_output.ndim > 2 else 0,
            HEAD_D=hp_head_dim,
            V_HEAD_D=v_head_dim,
            HP_BLOCK=FP4_BLOCK_SIZE,
            HP_POOL_SIZE=hp_pool_size,
            FP4_BLOCK=FP4_BLOCK_SIZE,
            SF_PER_TOKEN=sf_per_token,
            SF_PER_PAGE=sf_per_page,
            K_RESIDUAL_D=FP4_MLA_K_RESIDUAL_DIM,
            STORE_K_RESIDUAL=store_k_residual,
            FUSE_ROPE_CACHE_STORE=True,
            USE_HELIX=use_helix,
            USE_HELIX_LOCAL_SLOTS=use_helix_local_slots,
            WRITE_V_PACKED=write_v_packed,
            MAX_GEN_TILES=max_gen_tiles_variant,
            ROPE_DIM=rope_dim,
            ROPE_PAIR_BLOCK=triton.next_power_of_2(rope_dim // 2),
            NUM_DIM_BLOCKS=num_dim_blocks,
            NUM_Q_HEADS=num_q_heads,
            Q_HEAD_BLOCKS=max(q_head_blocks, 1),
            BLOCK_Q_HEADS=block_q_heads,
            Q_PREFIX_D=FP4_MLA_Q_PREFIX_DIM,
            Q_PREFIX_BLOCK_D=q_prefix_block_dim_variant,
            Q_PREFIX_BLOCKS=q_prefix_blocks_variant,
            Q_PREFIX_BLOCKS_PER_PROGRAM=q_prefix_blocks_per_program_variant,
            Q_WORK_BLOCKS=q_work_blocks_variant,
            Q_SF_COLS=FP4_MLA_Q_SF_GROUPS,
            WRITE_Q=True,
            Q1_KV_BLOCKS_PER_PROGRAM=q1_kv_blocks_per_program_variant,
            Q_ROWS_PER_SEQ=q_rows_per_seq,
            maxnreg=56,
        )

    # Triton compiles and loads a CUDA module on first launch. Use runtime-zero
    # work here so every reachable static tuning variant is resident before
    # warmup hands the engine to serving.
    if getattr(metadata, "is_warmup", False) and not torch.cuda.is_current_stream_capturing():
        configured_generation_len = int(getattr(metadata, "max_total_draft_tokens", 0) or 0) + 1
        max_preload_generation_len = max(max_gen_len, configured_generation_len)
        if max_preload_generation_len - 1 > max_rewind_len:
            raise NotImplementedError(
                "FP4 MLA finite Triton preload exceeds the HP ring's rewind slack: "
                f"max_rewind={max_rewind_len}, generation="
                f"{max_preload_generation_len}."
            )
        max_num_sequences = int(getattr(metadata, "max_num_sequences", num_seqs) or num_seqs)
        q1_variants = _fp4_mla_q1_preload_variants(
            max_num_sequences,
            v_head_dim,
        )
        multi_token_tiles = tuple(
            sorted(
                {
                    _ceil_div(gen_len + FP4_BLOCK_SIZE - 1, FP4_BLOCK_SIZE)
                    for gen_len in range(2, max_preload_generation_len + 1)
                }
            )
        )
        preload_key = (
            "generation-cache-update",
            str(latent_cache.device),
            hp_pool_size,
            hp_head_dim,
            v_head_dim,
            num_q_heads,
            q_rows_per_seq,
            metadata.page_size,
            write_v_packed,
            store_k_residual,
            use_helix,
            use_helix_local_slots,
            tuple(q1_variants),
            multi_token_tiles,
            tuple(kv_cache.stride()),
            tuple(sf_cache.stride()),
            tuple(pool.stride()),
            tuple(v_sf.stride()),
            tuple(v_packed_output.stride()),
            tuple(q_pe_input.stride()),
            tuple(q_rope_output.stride()),
            str(kv_cache.dtype),
            str(latent_cache.dtype),
            str(q_pe_input.dtype),
            str(q_fp4_output.dtype),
            str(q_sf_output.dtype),
        )
        preload_keys = _fp4_mla_triton_preload_key_set(metadata)
        if preload_key not in preload_keys:
            context_page_ids = getattr(metadata, "_paged_kv_indices", None)
            if not isinstance(context_page_ids, torch.Tensor):
                context_page_ids = page_ids
            context_indptr = getattr(metadata, "_paged_kv_indptr", None)
            if not isinstance(context_indptr, torch.Tensor):
                context_indptr = metadata.paged_kv_indptr_decode
            context_batch_indices = getattr(metadata, "batch_indices", None)
            if not isinstance(context_batch_indices, torch.Tensor):
                context_batch_indices = hp_page_ids
            context_positions = getattr(metadata, "positions", None)
            if not isinstance(context_positions, torch.Tensor):
                context_positions = hp_page_ids
            # Zero-work launches compile the main and the lead-tile variants.
            for lead_tiles in (False, True):
                _fp4_mla_context_cache_update_kernel[(1, num_dim_blocks)](
                    kv_cache,
                    sf_cache,
                    v_sf,
                    v_packed_output,
                    latent_cache,
                    latent_cache,
                    global_scale,
                    rotary_table,
                    pool,
                    hp_page_ids,
                    context_batch_indices,
                    context_positions,
                    context_page_ids,
                    context_indptr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    metadata.page_size,
                    kv_cache.stride(0),
                    kv_cache.stride(2),
                    kv_cache.stride(4),
                    sf_cache.stride(0),
                    latent_cache.stride(0),
                    latent_cache.stride(1),
                    latent_cache.stride(0),
                    0,
                    0,
                    v_sf.stride(0),
                    v_sf.stride(1),
                    v_packed_s0,
                    v_packed_s1,
                    pool.stride(0),
                    pool.stride(1),
                    HEAD_D=head_dim,
                    V_HEAD_D=v_head_dim,
                    HP_BLOCK=FP4_BLOCK_SIZE,
                    HP_POOL_SIZE=hp_pool_size,
                    FP4_BLOCK=FP4_BLOCK_SIZE,
                    SF_PER_TOKEN=sf_per_token,
                    SF_PER_PAGE=sf_per_page,
                    K_RESIDUAL_D=FP4_MLA_K_RESIDUAL_DIM,
                    STORE_K_RESIDUAL=store_k_residual,
                    ROPE_DIM=rope_dim,
                    APPLY_K_ROPE=True,
                    APPLY_Q_ROPE=False,
                    NUM_DIM_BLOCKS=num_dim_blocks,
                    NUM_Q_HEADS=0,
                    Q_NOPE_DIM=0,
                    BLOCK_Q_HEADS=16,
                    POOL_HEAD_D=hp_head_dim,
                    STORE_HP_TAIL=True,
                    WRITE_V_PACKED=write_v_packed,
                    STORE_V_SCALE=True,
                    LEAD_TILES=lead_tiles,
                )
            q1_prefix_blocks = FP4_MLA_Q_PREFIX_DIM // FP4_MLA_Q1_PREFIX_BLOCK_DIM
            for q1_kv_blocks, q1_prefix_blocks_per_program in q1_variants:
                launch_generation_update(
                    (1, 1),
                    page_ids_len=0,
                    indptr_len=0,
                    max_gen_tiles_variant=1,
                    q_prefix_block_dim_variant=FP4_MLA_Q1_PREFIX_BLOCK_DIM,
                    q_prefix_blocks_variant=q1_prefix_blocks,
                    q_prefix_blocks_per_program_variant=q1_prefix_blocks_per_program,
                    q1_kv_blocks_per_program_variant=q1_kv_blocks,
                )
            multi_prefix_blocks = FP4_MLA_Q_PREFIX_DIM // FP4_MLA_Q_PREFIX_BLOCK_DIM
            for multi_token_tile in multi_token_tiles:
                launch_generation_update(
                    (1, 1),
                    page_ids_len=0,
                    indptr_len=0,
                    max_gen_tiles_variant=multi_token_tile,
                    q_prefix_block_dim_variant=FP4_MLA_Q_PREFIX_BLOCK_DIM,
                    q_prefix_blocks_variant=multi_prefix_blocks,
                    q_prefix_blocks_per_program_variant=1,
                    q1_kv_blocks_per_program_variant=1,
                )
            torch.cuda.synchronize(latent_cache.device)
            preload_keys.add(preload_key)

    launch_generation_update(
        launch_grid,
        page_ids_len=page_ids.shape[0],
        indptr_len=metadata.paged_kv_indptr_decode.shape[0],
        max_gen_tiles_variant=max(max_gen_tiles, 1),
        q_prefix_block_dim_variant=q_prefix_block_dim,
        q_prefix_blocks_variant=q_prefix_blocks,
        q_prefix_blocks_per_program_variant=q_prefix_blocks_per_program,
        q1_kv_blocks_per_program_variant=q1_kv_blocks_per_program,
    )
    # Plan, lengths and page table now precede the last generation cache update,
    # which a programmatic dependent decode may overlap (_packed_decode_uses_pdl).
    metadata._fp4_mla_metadata_launch_pending = False
    return kv_lens_gen, gen_lens_gen, page_ids


# Public cache update and decode entry points


def load_fp4_mla_chunked_kv_cache(
    metadata: Any,
    layer_idx: int,
    *,
    num_ctx_cached_tokens: int,
    cu_chunked_seq_len: torch.Tensor,
    chunked_global_offset: torch.Tensor,
    chunked_max_seq_len: int,
    out_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    output_format: Literal["dense", "mxfp8"] = "dense",
) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Gather one cached-prefix partition from dense FP4 MLA V2 storage.

    ``mxfp8`` preserves BF16 reconstruction, returning ((E4M3 [M,512],
    UE8M0 [pad_up(M,128)*16]), E4M3 [M,64]). Scales use R128c4 K32
    storage with K128 quantization; RoPE output uses unit FMHA scale.
    """
    if output_format not in ("dense", "mxfp8"):
        raise ValueError(f"Unsupported FP4 MLA gather output format: {output_format}.")
    quantize_mxfp8 = output_format == "mxfp8"
    if quantize_mxfp8 and (out_dtype != torch.bfloat16 or kv_lora_rank != 512):
        raise ValueError("MXFP8 gather requires BF16 reconstruction and kv_lora_rank=512.")
    if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"FP4 MLA chunk gather does not support output dtype {out_dtype}.")
    if num_ctx_cached_tokens < 0:
        raise ValueError("FP4 MLA chunk gather token count must be non-negative.")
    if chunked_max_seq_len < 0:
        raise ValueError("FP4 MLA chunk gather max sequence length must be non-negative.")
    if num_ctx_cached_tokens > 0 and chunked_max_seq_len == 0:
        raise ValueError("A non-empty FP4 MLA chunk gather requires a positive max length.")
    if (
        kv_lora_rank <= 0
        or kv_lora_rank % FP4_BLOCK_SIZE != 0
        or qk_rope_head_dim != FP4_MLA_K_RESIDUAL_DIM
    ):
        raise ValueError(
            "FP4 MLA chunk gather requires a positive kv_lora_rank and "
            f"qk_rope_head_dim={FP4_MLA_K_RESIDUAL_DIM}, got "
            f"{kv_lora_rank} and {qk_rope_head_dim}."
        )

    num_contexts = int(metadata.num_contexts)
    if num_ctx_cached_tokens > 0 and num_contexts <= 0:
        raise ValueError("A non-empty FP4 MLA chunk gather requires context requests.")
    tensors = (cu_chunked_seq_len, chunked_global_offset)
    if any(not isinstance(tensor, torch.Tensor) or not tensor.is_cuda for tensor in tensors):
        raise ValueError("FP4 MLA chunk gather metadata must use CUDA tensors.")
    if (
        cu_chunked_seq_len.dtype != torch.int64
        or cu_chunked_seq_len.ndim != 1
        or cu_chunked_seq_len.numel() < num_contexts + 1
        or not cu_chunked_seq_len.is_contiguous()
    ):
        raise ValueError(
            "FP4 MLA chunk gather requires a contiguous int64 cumulative-length tensor."
        )
    if (
        chunked_global_offset.dtype != torch.int64
        or chunked_global_offset.ndim != 1
        or chunked_global_offset.numel() < num_contexts
        or not chunked_global_offset.is_contiguous()
    ):
        raise ValueError("FP4 MLA chunk gather requires contiguous int64 global offsets.")
    if cu_chunked_seq_len.device != chunked_global_offset.device:
        raise ValueError("FP4 MLA chunk gather metadata tensors must share one device.")

    storage_dtype = torch.float8_e4m3fn if quantize_mxfp8 else out_dtype
    compressed_kv = torch.empty(
        (num_ctx_cached_tokens, kv_lora_rank),
        dtype=storage_dtype,
        device=cu_chunked_seq_len.device,
    )
    k_pe = torch.empty(
        (num_ctx_cached_tokens, qk_rope_head_dim),
        dtype=storage_dtype,
        device=cu_chunked_seq_len.device,
    )
    if quantize_mxfp8:
        compressed_sf = torch.empty(
            (triton.cdiv(num_ctx_cached_tokens, 128) * 128 * (kv_lora_rank // 32),),
            dtype=torch.uint8,
            device=cu_chunked_seq_len.device,
        )
    if num_ctx_cached_tokens == 0:
        return ((compressed_kv, compressed_sf), k_pe) if quantize_mxfp8 else (compressed_kv, k_pe)

    if not bool(getattr(metadata, "_fp4_mla_device_page_table", False)):
        raise RuntimeError("FP4 MLA chunk gather requires fixed-stride device page metadata.")
    _materialize_fp4_mla_device_page_table_for_forward(metadata)
    page_table_stride = int(metadata.fp4_mla_page_table_stride)
    page_ids = metadata._paged_kv_indices
    if (
        page_table_stride <= 0
        or not isinstance(page_ids, torch.Tensor)
        or page_ids.dtype != torch.int32
        or not page_ids.is_cuda
        or page_ids.device != cu_chunked_seq_len.device
        or page_ids.numel() < num_contexts * page_table_stride
    ):
        raise RuntimeError("FP4 MLA chunk gather received invalid device page metadata.")

    kv_cache, sf_cache = _get_fp4_mla_kv_cache_tensors(metadata, layer_idx)
    head_dim = kv_lora_rank + qk_rope_head_dim
    storage_head_dim = _validate_fp4_mla_kv_storage_shape(
        kv_cache,
        sf_cache,
        head_dim=head_dim,
        backend=_fp4_mla_attention_backend(),
    )
    if storage_head_dim != head_dim + FP4_MLA_K_RESIDUAL_DIM:
        raise RuntimeError(
            "FP4 MLA chunk gather requires K residual storage for BF16 reconstruction."
        )
    sf_cache = sf_cache.view(torch.float8_e4m3fn)
    global_scale = _get_fp4_mla_global_scale(metadata, kv_cache.device)
    if quantize_mxfp8:
        from tensorrt_llm._torch.cute_dsl_kernels.rubin.fp4_mla_context_gather import gather_mxfp8

        gather_mxfp8(
            compressed_kv,
            compressed_sf,
            k_pe,
            kv_cache,
            sf_cache,
            page_ids,
            cu_chunked_seq_len,
            chunked_global_offset,
            global_scale,
            chunked_max_seq_len,
            metadata.page_size,
            page_table_stride=page_table_stride,
            num_contexts=num_contexts,
        )
        return (compressed_kv, compressed_sf), k_pe
    token_block = 16
    grid = (
        triton.cdiv(chunked_max_seq_len, token_block),
        num_contexts,
        triton.cdiv(head_dim, FP4_BLOCK_SIZE),
    )
    _fp4_mla_chunked_cache_gather_kernel[grid](
        compressed_kv,
        k_pe,
        kv_cache,
        sf_cache,
        page_ids,
        cu_chunked_seq_len,
        chunked_global_offset,
        global_scale,
        chunked_max_seq_len,
        page_table_stride,
        kv_cache.shape[0],
        metadata.page_size,
        kv_cache.stride(0),
        kv_cache.stride(2),
        kv_cache.stride(4),
        sf_cache.stride(0),
        compressed_kv.stride(0),
        k_pe.stride(0),
        KV_LORA_RANK=kv_lora_rank,
        QK_ROPE_HEAD_DIM=qk_rope_head_dim,
        FP4_BLOCK=FP4_BLOCK_SIZE,
        SF_PER_TOKEN=storage_head_dim // FP4_BLOCK_SIZE,
        TOKEN_BLOCK=token_block,
        num_warps=4,
    )
    return compressed_kv, k_pe


def scatter_fp4_mla_kv_cache(
    metadata: Any,
    latent_cache: torch.Tensor,
    layer_idx: int,
    *,
    token_offset: int,
    phase: _HPUpdatePhase,
    local_layer: int,
    v_head_dim: int,
    rotary_cos_sin: Optional[torch.Tensor] = None,
    q_pe: Optional[torch.Tensor] = None,
    q_rope_out: Optional[torch.Tensor] = None,
    q_quant_input: Optional[torch.Tensor] = None,
    helix_position_offsets: Optional[torch.Tensor] = None,
    helix_is_inactive_rank: Optional[torch.Tensor] = None,
    q_context: Optional[torch.Tensor] = None,
    q_nope_head_dim: Optional[int] = None,
) -> bool:
    """Quantize MLA latent tokens and scatter them into the paged FP4 cache.

    Contract: this helper scatters exactly ``latent_cache.shape[0]`` tokens,
    reading index metadata at ``batch_indices[token_offset : token_offset + N]``
    and ``positions[token_offset : token_offset + N]``. Callers must pass a
    latent_cache pre-sliced to the current phase (context or generation) so
    that ``shape[0]`` matches the number of index entries they intend to
    consume. ``MLA.forward_impl`` (tensorrt_llm/_torch/modules/attention.py)
    slices ``latent_cache[:num_ctx_tokens]`` for context and
    ``latent_cache[num_ctx_tokens:]`` for generation before dispatching.

    Callers must pass ``phase``, ``local_layer``, and ``v_head_dim``. Context
    scatter writes the final FP4 tile representation directly. Dimensions
    below ``v_head_dim`` share one 16-token by 16-dim FP4 tile between K
    and V, with the scale written into K's token-major and V's dim-major
    layouts. Tail K-only dimensions use K's per-token 1D scales. For
    exclusively owned pages of a dual-copy CuTeDSL cache, context scatter
    also writes the persistent packed-V sidecar.
    Context scatter can rotate Q in place and rotate the K tail directly from
    the unassembled latent tensor. When context Q is supplied for chunked
    prefill, it also writes rotated K back for current-chunk attention.
    Generation scatter rewrites each touched 16-token tile by reading
    old tokens from the HP pool and new tokens from ``latent_cache``. The
    static-scale generation
    specialization can also rotate Q and new K tails while updating the HP pool.
    The context kernel also stores the final incomplete tile in the BF16 HP
    pool; a context that starts inside a tile (a prefix reused at any token,
    or an earlier chunk that ended mid-tile) requantizes that tile from the
    HP pool's earlier tokens and its own new ones, as a single context over
    the tile would. When ``q_quant_input`` is supplied, the generation kernel also emits
    backend-ready residual FP4 Q. The return value reports whether the current
    phase updated the HP pool.
    """
    if phase == "generation":
        metadata._fp4_mla_prequantized_q = None
        metadata._fp4_mla_prequantized_q_sf = None
        metadata._fp4_mla_q_batch_capacity = None
    if latent_cache.numel() == 0:
        raise ValueError("FP4 MLA cache scatter requires at least one latent token.")
    if q_context is not None and not latent_cache.is_contiguous():
        raise ValueError(
            "FP4 MLA fused context Q/K RoPE requires contiguous latent_cache "
            "storage for in-place current-K update."
        )

    latent_cache = latent_cache.reshape(latent_cache.shape[0], -1).contiguous()
    num_tokens = latent_cache.shape[0]
    head_dim = latent_cache.shape[-1]
    if head_dim % FP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP4 MLA KV head_dim must be divisible by {FP4_BLOCK_SIZE}, got {head_dim}."
        )
    indices_len = metadata.batch_indices.shape[0]
    positions_len = metadata.positions.shape[0]
    if token_offset + num_tokens > indices_len or token_offset + num_tokens > positions_len:
        raise RuntimeError(
            f"FP4 MLA scatter would read batch_indices[{token_offset}:"
            f"{token_offset + num_tokens}] / positions[{token_offset}:"
            f"{token_offset + num_tokens}], but only {indices_len} / "
            f"{positions_len} entries are available. This indicates "
            "latent_cache was not pre-sliced to the current phase's token "
            "range (see MLA.forward_impl)."
        )

    _validate_fp4_mla_cache_shape(metadata.page_size, head_dim)

    backend = _fp4_mla_attention_backend()
    global_scale = _get_fp4_mla_global_scale(metadata, latent_cache.device)
    kv_cache, sf_cache = _get_fp4_mla_kv_cache_tensors(metadata, layer_idx)
    storage_head_dim = _validate_fp4_mla_kv_storage_shape(
        kv_cache,
        sf_cache,
        head_dim=head_dim,
        backend=backend,
    )
    sf_per_token = storage_head_dim // FP4_BLOCK_SIZE

    if phase not in ("context", "generation"):
        raise ValueError("FP4 MLA scatter requires phase='context' or 'generation'.")
    context_only_cache = getattr(metadata.kv_cache_manager, "fp4_mla_context_only_cache", False)
    if context_only_cache and phase != "context":
        raise RuntimeError("FP4 MLA context-only cache cannot execute generation.")
    if not context_only_cache and getattr(metadata, "fp4_mla_v_scale_pool", None) is None:
        raise RuntimeError("FP4 MLA scatter requires the auxiliary V scale pool.")
    if metadata.page_size % FP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP4 MLA scatter requires page_size divisible by "
            f"{FP4_BLOCK_SIZE}, got {metadata.page_size}."
        )
    if v_head_dim > head_dim:
        raise ValueError(f"FP4 MLA v_head_dim={v_head_dim} cannot exceed head_dim={head_dim}.")
    if head_dim - v_head_dim != FP4_MLA_K_RESIDUAL_DIM:
        raise ValueError(
            "FP4 MLA K residual quantization requires the K-only tail to match "
            f"the {FP4_MLA_K_RESIDUAL_DIM}-channel residual, got "
            f"head_dim={head_dim} v_head_dim={v_head_dim}."
        )
    if v_head_dim % FP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP4 MLA v_head_dim must be divisible by {FP4_BLOCK_SIZE}, got {v_head_dim}."
        )

    sf_cache = sf_cache.view(torch.float8_e4m3fn)
    v_sf = (
        None
        if context_only_cache
        else get_fp4_mla_v_scale_pool_view(metadata, v_head_dim=v_head_dim)
    )
    num_dim_blocks = triton.cdiv(head_dim, FP4_BLOCK_SIZE)
    sf_per_page = metadata.page_size // FP4_BLOCK_SIZE

    generation_state = None
    generation_inputs = (rotary_cos_sin, q_pe, q_rope_out, q_quant_input)
    q_fp4_out = None
    q_sf_out = None
    if phase == "context":
        if any(arg is not None for arg in (q_pe, q_rope_out, q_quant_input)):
            raise ValueError("FP4 MLA context cache update does not accept generation Q tensors.")
        if (q_context is None) != (q_nope_head_dim is None):
            raise ValueError("FP4 MLA context Q and q_nope_head_dim must be provided together.")
        hp_pool_updated = False
    else:
        if q_context is not None or q_nope_head_dim is not None:
            raise ValueError("FP4 MLA generation cache update does not accept context Q tensors.")
        if (helix_position_offsets is None) != (helix_is_inactive_rank is None):
            raise ValueError(
                "FP4 MLA Helix position-offset and inactive-rank metadata "
                "must be provided together."
            )
        if not all(arg is not None for arg in generation_inputs):
            raise ValueError(
                "FP4 MLA generation requires rotary_cos_sin, q_pe, q_rope_out, "
                "and q_quant_input for fused RoPE, cache update, and Q quantization."
            )
        if not can_fuse_fp4_mla_q_quant(metadata, q_quant_input, q_pe, latent_cache):
            raise ValueError(
                "Fused FP4 MLA Q quantization received an unsupported shape, dtype, "
                "scale mode, or backend."
            )
        num_gen_for_q = metadata.num_seqs - metadata.num_contexts
        q_rows_per_seq = 0
        if num_gen_for_q > 0 and num_tokens % num_gen_for_q == 0:
            q_rows_per_seq = _fp4_mla_packed_rows_per_seq(
                q_quant_input.shape[1],
                num_tokens // num_gen_for_q,
                _fp4_mla_v_layout(metadata.kv_cache_manager),
            )
        q_fp4_out, q_sf_out, q_batch_capacity = _prepare_fp4_mla_q_buffers(
            metadata,
            num_tokens,
            q_quant_input.shape[1],
            q_quant_input.device,
            rows_per_seq=q_rows_per_seq,
        )
        metadata._fp4_mla_prequantized_q = q_fp4_out
        metadata._fp4_mla_prequantized_q_sf = q_sf_out
        metadata._fp4_mla_q_batch_capacity = q_batch_capacity
        metadata._fp4_mla_prequantized_q_rows_per_seq = q_rows_per_seq
        hp_pool_updated = True
    kv_cache_manager = getattr(metadata, "kv_cache_manager", None)
    # Only a dual-copy CuTe DSL cache keeps a V^T sidecar in step with K; the
    # other layouts read V from the K latent and never write or repack it.
    has_v_sidecar = _fp4_mla_has_v_sidecar(kv_cache_manager)
    persistent_v_packed = None
    v_packed_base = None
    v_page_offset = 0
    direct_v_packed_write = False
    if has_v_sidecar:
        persistent_v_packed = _get_cutedsl_persistent_v_packed_cache(
            metadata,
            local_layer,
            kv_cache,
            v_head_dim=v_head_dim,
            page_size=metadata.page_size,
            block_v=FP4_MLA_SCALE_ROW_GROUP,
        )
        # Reused/imported pages may not carry this process-local sidecar. Write
        # packed V directly only when the cache pages are exclusively owned.
        # The fused generation kernel handles uniform linear-MTP batches and
        # updates every 16-token tile touched by the verification window.
        num_gen = metadata.num_seqs - metadata.num_contexts
        block_reuse = getattr(kv_cache_manager, "enable_block_reuse", True)
        direct_context_v_packed_write = (
            phase == "context"
            and metadata.num_contexts > 0
            and num_tokens > 0
            and block_reuse is False
        )
        direct_generation_v_packed_write = (
            phase == "generation"
            and num_gen > 0
            and num_tokens >= num_gen
            and num_tokens % num_gen == 0
            and block_reuse is False
        )
        direct_v_packed_write = direct_context_v_packed_write or direct_generation_v_packed_write
        if direct_v_packed_write:
            v_packed_base = _get_fp4_mla_v_packed_pool_base(metadata)
            get_v_page_offset = getattr(kv_cache_manager, "get_mla_v_packed_page_offset", None)
            v_page_offset = (
                int(get_v_page_offset(local_layer))
                if callable(get_v_page_offset)
                else local_layer * kv_cache.shape[0]
            )
            expected_row_width = metadata.page_size // 2
            required_base_rows = (v_page_offset + kv_cache.shape[0]) * v_head_dim
            if (
                not isinstance(v_packed_base, torch.Tensor)
                or v_packed_base.dtype != torch.uint8
                or v_packed_base.device != kv_cache.device
                or v_packed_base.ndim != 2
                or v_packed_base.shape[0] < required_base_rows
                or v_packed_base.shape[1] != expected_row_width
                or not v_packed_base.is_contiguous()
            ):
                raise RuntimeError(
                    "FP4 MLA direct V-packed cache update requires the "
                    "stable full-pool base to be a contiguous uint8 tensor "
                    f"with at least {required_base_rows} rows and "
                    f"{expected_row_width} columns on {kv_cache.device}."
                )
            expected_layer_ptr = v_packed_base.data_ptr() + (
                v_page_offset * v_head_dim * expected_row_width
            )
            if expected_layer_ptr != persistent_v_packed.data_ptr():
                raise RuntimeError(
                    "FP4 MLA V-packed layer view does not match its stable "
                    "full-pool base and page offset."
                )
    v_pack_num_valid = None
    if phase == "context":
        _materialize_fp4_mla_device_page_table_for_forward(metadata)
        hp_pool_updated = _scatter_fp4_mla_kv_cache_2d_context(
            metadata,
            latent_cache,
            kv_cache,
            sf_cache,
            v_sf,
            global_scale,
            rotary_cos_sin,
            q_context,
            q_nope_head_dim,
            token_offset=token_offset,
            local_layer=local_layer,
            v_head_dim=v_head_dim,
            head_dim=head_dim,
            num_tokens=num_tokens,
            num_dim_blocks=num_dim_blocks,
            sf_per_token=sf_per_token,
            sf_per_page=sf_per_page,
            v_packed_base=v_packed_base,
            v_page_offset=v_page_offset,
        )
        v_pack_page_ids = metadata.paged_kv_indices
    else:
        generation_state = _scatter_fp4_mla_kv_cache_2d_generation(
            metadata,
            latent_cache,
            kv_cache,
            sf_cache,
            v_sf,
            global_scale,
            token_offset=token_offset,
            local_layer=local_layer,
            v_head_dim=v_head_dim,
            head_dim=head_dim,
            num_tokens=num_tokens,
            num_dim_blocks=num_dim_blocks,
            sf_per_token=sf_per_token,
            sf_per_page=sf_per_page,
            rotary_cos_sin=rotary_cos_sin,
            q_pe=q_pe,
            q_rope_out=q_rope_out,
            q_quant_input=q_quant_input,
            q_fp4_out=q_fp4_out,
            q_sf_out=q_sf_out,
            v_packed_base=v_packed_base,
            v_page_offset=v_page_offset,
            helix_position_offsets=helix_position_offsets,
            helix_is_inactive_rank=helix_is_inactive_rank,
        )
        v_pack_page_ids = _fp4_mla_generation_page_ids(
            metadata, metadata.num_seqs - metadata.num_contexts
        )
        if getattr(metadata, "is_cuda_graph", False):
            # Frozen launch grids cannot follow the per-replay page count;
            # the repack kernels stride over this device-side count instead.
            v_pack_num_valid = _fp4_mla_generation_num_blocks_device(metadata)
    cutedsl_repack_page_indptr = None
    cutedsl_repack_kv_lens = None
    cutedsl_repack_generation_lens = None
    cutedsl_repack_max_touched_pages = 1
    cutedsl_repack_precompile_pages = 0
    if has_v_sidecar and not direct_v_packed_write:
        if phase == "context":
            num_contexts = metadata.num_contexts
            cutedsl_v_pack_page_ids = metadata.paged_kv_indices[: metadata.num_context_blocks]
            cutedsl_repack_page_indptr = metadata.paged_kv_indptr[: num_contexts + 1]
            cutedsl_repack_kv_lens = metadata.kv_lens_cuda_runtime[:num_contexts]
            cutedsl_repack_generation_lens = metadata.prompt_lens_cuda_runtime[:num_contexts]
            cutedsl_repack_max_touched_pages = int(
                metadata.fp4_mla_context_repack_max_touched_pages
            )
            if (
                getattr(metadata, "is_warmup", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Compile every bound a context forward can need before serving:
                # each new bound otherwise compiles inside a forward.
                cutedsl_repack_precompile_pages = _fp4_mla_context_repack_bucket_limit(
                    int(metadata.max_num_tokens)
                )
                logger.info_once(
                    "FP4 MLA context V repack: compiling page bounds 1.."
                    f"{cutedsl_repack_precompile_pages} at warmup.",
                    key="fp4_mla_context_repack_precompile",
                )
        elif generation_state is not None:
            kv_lens_gen, gen_lens_gen, generation_page_ids = generation_state
            num_gen = kv_lens_gen.numel()
            cutedsl_v_pack_page_ids = generation_page_ids
            cutedsl_repack_page_indptr = metadata.paged_kv_indptr_decode
            cutedsl_repack_kv_lens = kv_lens_gen
            cutedsl_repack_generation_lens = gen_lens_gen
            cutedsl_repack_max_touched_pages = _ceil_div(
                num_tokens // num_gen + metadata.page_size - 1,
                metadata.page_size,
            )
        else:
            cutedsl_v_pack_page_ids = v_pack_page_ids
        _repack_cutedsl_v_packed_cache(
            persistent_v_packed,
            kv_cache,
            cutedsl_v_pack_page_ids,
            v_head_dim=v_head_dim,
            page_size=metadata.page_size,
            block_v=FP4_MLA_SCALE_ROW_GROUP,
            page_indptr=cutedsl_repack_page_indptr,
            kv_lens=cutedsl_repack_kv_lens,
            generation_lens=cutedsl_repack_generation_lens,
            max_touched_pages=cutedsl_repack_max_touched_pages,
            precompile_max_touched_pages=cutedsl_repack_precompile_pages,
        )
    if context_only_cache:
        return hp_pool_updated
    _maybe_update_triton_v_packed_cache(
        metadata,
        layer_idx,
        kv_cache,
        v_pack_page_ids,
        num_queries=num_tokens,
        v_head_dim=v_head_dim,
        page_size=metadata.page_size,
        local_layer=local_layer,
        v_sf=v_sf[local_layer],
        num_valid_pages=v_pack_num_valid,
    )
    return hp_pool_updated


def _validate_fp4_mla_cache_shape(page_size: int, head_dim: int) -> None:
    if page_size != FP4_MLA_TOKENS_PER_BLOCK:
        raise ValueError(
            f"FP4 MLA KV cache requires tokens_per_block={FP4_MLA_TOKENS_PER_BLOCK} "
            f"for swizzled block scales, got {page_size}."
        )

    sf_per_token = head_dim // FP4_BLOCK_SIZE
    if head_dim % FP4_BLOCK_SIZE != 0 or sf_per_token % 4 != 0:
        raise ValueError(
            f"FP4 MLA KV head_dim must produce a scale column count divisible by 4; "
            f"got head_dim={head_dim}, scale_columns={sf_per_token}."
        )


def _validate_fp4_mla_attention_q_shape(head_dim: int, q_residual_dim: int) -> None:
    if q_residual_dim % FP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP4 MLA Q residual_dim must be divisible by {FP4_BLOCK_SIZE}, got {q_residual_dim}."
        )
    if q_residual_dim <= 0 or q_residual_dim > head_dim:
        raise ValueError(
            f"FP4 MLA Q residual_dim must be in (0, head_dim], got "
            f"residual_dim={q_residual_dim}, head_dim={head_dim}."
        )

    q_head_dim = head_dim + q_residual_dim
    q_sf_per_token = q_head_dim // FP4_BLOCK_SIZE
    if q_head_dim % FP4_BLOCK_SIZE != 0 or q_sf_per_token % FP4_MLA_SCALE_COL_GROUP != 0:
        raise ValueError(
            f"FP4 MLA residual Q must produce a scale column count divisible "
            f"by {FP4_MLA_SCALE_COL_GROUP}; got q_head_dim={q_head_dim}, "
            f"scale_columns={q_sf_per_token}."
        )


# Split-KV scratch of the packed CuTe DSL decode: the split kernel writes it and the reduce
# of the same call reads it; no call reads what an earlier call left. With
# TRTLLM_CUDA_GRAPH_SHARE_SCRATCH=1 a CUDA-graph metadata takes these from its graph
# runner's reserved buffers, so all captured keys view one block per kind instead of
# each holding its own. The packed plan is not here: it carries a per-metadata key.
_CUDA_GRAPH_SHARED_SCRATCH = frozenset(
    (
        "_fp4_mla_packed_split_partial",
        "_fp4_mla_packed_split_maxima",
        "_fp4_mla_packed_split_sums",
    )
)


_CUDA_GRAPH_SHARED_SCRATCH_LOGGED: set[str] = set()


def _log_shared_scratch_once(kind: str, message: str, *, warning: bool = False) -> None:
    """One line per kind and process; called only where a split-KV scratch is allocated."""
    if kind in _CUDA_GRAPH_SHARED_SCRATCH_LOGGED:
        return
    _CUDA_GRAPH_SHARED_SCRATCH_LOGGED.add(kind)
    if warning:
        logger.warning(message)
    else:
        logger.info(message)


def _cuda_graph_shared_scratch(
    metadata: Any,
    attr_name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """The runner-shared block for a CUDA-graph metadata's split-KV scratch, or None."""
    if attr_name not in _CUDA_GRAPH_SHARED_SCRATCH:
        return None
    buffers = getattr(metadata, "cuda_graph_buffers", None)
    if not getattr(metadata, "is_cuda_graph", False):
        return None
    if buffers is None:
        # Sharing was requested but cannot apply: say so once instead of losing the saving silently.
        if cuda_graph_share_scratch_requested():
            _log_shared_scratch_once(
                "no_buffers",
                f"{CUDA_GRAPH_SHARE_SCRATCH_ENV}=1, but a CUDA-graph attention metadata has no "
                "cuda_graph_buffers: its FP4 MLA split-KV scratch is allocated per graph.",
            )
        return None
    device = torch.device(device)
    if device.type != "cuda" or (
        device.index is not None and device.index != torch.cuda.current_device()
    ):
        if cuda_graph_share_scratch_requested():
            _log_shared_scratch_once(
                "device",
                f"{CUDA_GRAPH_SHARE_SCRATCH_ENV}=1, but an FP4 MLA split-KV scratch is requested "
                f"on {device}, not on the current CUDA device: it is allocated per graph.",
            )
        return None
    if not cuda_graph_share_scratch_enabled():
        return None
    name = f"fp4_mla_graph_scratch:{attr_name}"
    blocks = getattr(buffers, "buffers", None)
    blocks_before = len(blocks.get(name, ())) if isinstance(blocks, dict) else None
    # Reserved: kept by clear_memory_buffers() and reused by the next executor's graphs.
    tensor = buffers.get_buffer(list(shape), dtype, name, True)
    if (
        blocks_before is not None
        and len(blocks.get(name, ())) > blocks_before
        and get_shared_pool() is not None
    ):
        # A request larger than every warmup's added a block inside the active CUDA graph
        # memory pool; being reserved, it stays there for the life of the process.
        _log_shared_scratch_once(
            "late_block",
            f"{name}: a new reserved block of {get_size_in_byte(list(shape), dtype)} bytes was "
            "allocated while a CUDA graph memory pool is active; it stays reserved in that pool.",
            warning=True,
        )
    return tensor


def _ensure_workspace_tensor(
    metadata: Any,
    attr_name: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    tensor = getattr(metadata, attr_name, None)
    needs_alloc = (
        tensor is None
        or tensor.dtype != dtype
        or tensor.device != device
        or len(tensor.shape) != len(shape)
        or any(tensor.shape[idx] < dim for idx, dim in enumerate(shape))
    )
    if needs_alloc:
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                f"Cannot allocate {attr_name} while capturing a CUDA graph. "
                "Run a warmup prepare/forward first."
            )
        tensor = _cuda_graph_shared_scratch(metadata, attr_name, shape, dtype, device)
        if tensor is None:
            tensor = torch.empty(shape, dtype=dtype, device=device)
        setattr(metadata, attr_name, tensor)

    slices = tuple(slice(0, dim) for dim in shape)
    return tensor[slices]


def _shared_v_pack_storage_enabled() -> bool:
    return os.getenv("TRTLLM_FP4_MLA_SHARE_V_PACK_STORAGE", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _select_triton_block_v(num_queries: int, *, prefer_prepacked_v: bool = False) -> int:
    env_block_v = _env_int("TRTLLM_FP4_MLA_BLOCK_V")
    if env_block_v is not None:
        return env_block_v
    if prefer_prepacked_v:
        return 128
    return 32 if num_queries <= 32 else 128


def _v_packed_shape(
    kv_cache: torch.Tensor,
    v_head_dim: int,
    page_size: int,
    block_v: int,
) -> tuple[int, int]:
    return (kv_cache.shape[0] * _ceil_div(v_head_dim, block_v) * block_v, page_size // 2)


def _get_fp4_mla_v_packed_pool(metadata: Any, local_layer: int) -> Optional[torch.Tensor]:
    return metadata.kv_cache_manager.get_mla_v_packed_pool(local_layer)


def _get_fp4_mla_v_packed_pool_base(metadata: Any) -> Optional[torch.Tensor]:
    return metadata.kv_cache_manager.get_mla_v_packed_pool_base()


def _get_fp4_mla_v_scale_pool_base(metadata: Any) -> Optional[torch.Tensor]:
    return metadata.kv_cache_manager.get_mla_v_scale_pool_base()


def _get_cutedsl_persistent_v_packed_cache(
    metadata: Any,
    local_layer: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    block_v: int,
) -> torch.Tensor:
    v_packed = _get_fp4_mla_v_packed_pool(metadata, local_layer)
    if v_packed is None:
        raise RuntimeError(
            "CuTeDSL FP4 MLA requires the manager-owned persistent V-packed "
            "pool; the scratch full-repack fallback has been removed."
        )
    expected_shape = _v_packed_shape(kv_cache, v_head_dim, page_size, block_v)
    if (
        not isinstance(v_packed, torch.Tensor)
        or v_packed.dtype != torch.uint8
        or v_packed.device != kv_cache.device
        or tuple(v_packed.shape) != expected_shape
        or not v_packed.is_contiguous()
    ):
        raise RuntimeError(
            "FP4 MLA persistent V-packed pool must be a contiguous uint8 tensor "
            f"with shape {expected_shape} on {kv_cache.device}; got "
            f"{type(v_packed).__name__}, "
            f"shape={getattr(v_packed, 'shape', None)}, "
            f"dtype={getattr(v_packed, 'dtype', None)}, "
            f"device={getattr(v_packed, 'device', None)}."
        )
    return v_packed


def _repack_cutedsl_v_packed_cache(
    v_packed: torch.Tensor,
    kv_cache: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    block_v: int,
    page_indptr: Optional[torch.Tensor] = None,
    kv_lens: Optional[torch.Tensor] = None,
    generation_lens: Optional[torch.Tensor] = None,
    max_touched_pages: int = 1,
    precompile_max_touched_pages: int = 0,
) -> None:
    if page_ids.numel() == 0:
        return
    from .fp4_mla_cutedsl_v_repack import fp4_mla_repack_v_cache

    fp4_mla_repack_v_cache(
        v_packed,
        kv_cache,
        page_ids,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        page_indptr=page_indptr,
        kv_lens=kv_lens,
        generation_lens=generation_lens,
        max_touched_pages=max_touched_pages,
        precompile_max_touched_pages=precompile_max_touched_pages,
    )


def _v_packed_cache_tag(
    layer_idx: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    page_ids: Optional[torch.Tensor] = None,
    block_v: int = 128,
) -> tuple[Any, ...]:
    v_sf_tag = (
        None
        if v_sf is None
        else (
            int(v_sf.data_ptr()),
            str(v_sf.device),
            str(v_sf.dtype),
            tuple(int(dim) for dim in v_sf.shape),
            tuple(int(stride) for stride in v_sf.stride()),
        )
    )
    page_ids_tag = (
        None
        if page_ids is None
        else (
            int(page_ids.data_ptr()),
            str(page_ids.device),
            str(page_ids.dtype),
            tuple(int(dim) for dim in page_ids.shape),
            tuple(int(stride) for stride in page_ids.stride()),
        )
    )
    return (
        int(layer_idx),
        None if local_layer is None else int(local_layer),
        int(kv_cache.data_ptr()),
        str(kv_cache.device),
        str(kv_cache.dtype),
        tuple(int(dim) for dim in kv_cache.shape),
        tuple(int(stride) for stride in kv_cache.stride()),
        int(v_head_dim),
        int(page_size),
        int(block_v),
        v_sf_tag,
        page_ids_tag,
    )


def _triton_prepack_v_enabled() -> bool:
    if _fp4_mla_attention_backend() != "triton":
        return False
    default = _env_enabled_default("TRTLLM_FP4_MLA_PREPACK_V", True)
    return _env_enabled_default("TRTLLM_FP4_MLA_TRITON_PREPACK_V", default)


def _triton_can_prepack_v(v_head_dim: int, page_size: int, block_v: int) -> bool:
    return (
        _triton_prepack_v_enabled()
        and hasattr(tl, "make_tensor_descriptor")
        and block_v in (32, 128)
        and v_head_dim % block_v == 0
        and page_size == FP4_MLA_TOKENS_PER_BLOCK
    )


def _triton_v_packed_attr(layer_idx: int) -> str:
    if _shared_v_pack_storage_enabled():
        return "_fp4_mla_triton_attention_v_packed_buf"
    return f"_fp4_mla_triton_attention_v_packed_buf_l{layer_idx}"


def _triton_v_packed_valid_attr(layer_idx: int) -> str:
    return f"_fp4_mla_triton_attention_v_packed_valid_l{layer_idx}"


def _triton_shared_v_packed_valid_attr() -> str:
    return "_fp4_mla_triton_attention_v_packed_valid_tag"


def _triton_v_packed_cache_tag(
    layer_idx: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    page_ids: Optional[torch.Tensor] = None,
    block_v: int = 128,
) -> tuple[Any, ...]:
    return (
        "triton",
        _v_packed_cache_tag(
            layer_idx,
            kv_cache,
            v_head_dim=v_head_dim,
            page_size=page_size,
            block_v=block_v,
            local_layer=local_layer,
            v_sf=v_sf,
            page_ids=page_ids,
        ),
    )


def _set_triton_v_packed_cache_valid(
    metadata: Any,
    layer_idx: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    page_ids: Optional[torch.Tensor] = None,
    block_v: int = 128,
) -> None:
    valid_attr = (
        _triton_shared_v_packed_valid_attr()
        if _shared_v_pack_storage_enabled()
        else _triton_v_packed_valid_attr(layer_idx)
    )
    setattr(
        metadata,
        valid_attr,
        _triton_v_packed_cache_tag(
            layer_idx,
            kv_cache,
            v_head_dim=v_head_dim,
            page_size=page_size,
            block_v=block_v,
            local_layer=local_layer,
            v_sf=v_sf,
            page_ids=page_ids,
        ),
    )


def _is_triton_v_packed_cache_valid(
    metadata: Any,
    layer_idx: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    page_ids: Optional[torch.Tensor] = None,
    block_v: int = 128,
) -> bool:
    valid_attr = (
        _triton_shared_v_packed_valid_attr()
        if _shared_v_pack_storage_enabled()
        else _triton_v_packed_valid_attr(layer_idx)
    )
    return getattr(metadata, valid_attr, None) == _triton_v_packed_cache_tag(
        layer_idx,
        kv_cache,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        local_layer=local_layer,
        v_sf=v_sf,
        page_ids=page_ids,
    )


def _get_triton_v_packed_cache(
    metadata: Any,
    layer_idx: int,
    kv_cache: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    page_ids: Optional[torch.Tensor] = None,
    block_v: int = 128,
) -> Optional[torch.Tensor]:
    if not _triton_can_prepack_v(v_head_dim, page_size, block_v):
        return None
    if not _is_triton_v_packed_cache_valid(
        metadata,
        layer_idx,
        kv_cache,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        local_layer=local_layer,
        v_sf=v_sf,
        page_ids=page_ids,
    ):
        return None
    v_packed = getattr(metadata, _triton_v_packed_attr(layer_idx), None)
    expected_shape = _v_packed_shape(kv_cache, v_head_dim, page_size, block_v)
    if (
        v_packed is None
        or v_packed.dtype != torch.uint8
        or v_packed.device != kv_cache.device
        or len(v_packed.shape) != 2
        or v_packed.shape[0] < expected_shape[0]
        or v_packed.shape[1] < expected_shape[1]
    ):
        return None
    return v_packed[: expected_shape[0], : expected_shape[1]]


def _update_triton_v_packed_cache(
    metadata: Any,
    layer_idx: int,
    kv_cache: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    v_head_dim: int,
    page_size: int,
    block_v: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    num_valid_pages: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not _triton_can_prepack_v(v_head_dim, page_size, block_v):
        return None
    if page_ids.numel() == 0:
        return None
    from .fp4_mla_triton import fp4_mla_repack_v_cache

    def _tma_alloc(size: int, alignment: int, stream):
        return torch.empty(size, device=kv_cache.device, dtype=torch.int8)

    triton.set_allocator(_tma_alloc)
    attr_name = _triton_v_packed_attr(layer_idx)
    v_packed = _ensure_workspace_tensor(
        metadata,
        attr_name,
        _v_packed_shape(kv_cache, v_head_dim, page_size, block_v),
        dtype=torch.uint8,
        device=kv_cache.device,
    )
    fp4_mla_repack_v_cache(
        v_packed,
        kv_cache,
        page_ids,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        num_valid_pages=num_valid_pages,
    )
    _set_triton_v_packed_cache_valid(
        metadata,
        layer_idx,
        kv_cache,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        local_layer=local_layer,
        v_sf=v_sf,
        page_ids=page_ids,
    )
    return v_packed


def _maybe_update_triton_v_packed_cache(
    metadata: Any,
    layer_idx: int,
    kv_cache: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    num_queries: int,
    v_head_dim: int,
    page_size: int,
    local_layer: Optional[int] = None,
    v_sf: Optional[torch.Tensor] = None,
    num_valid_pages: Optional[torch.Tensor] = None,
) -> None:
    block_v = _select_triton_block_v(num_queries, prefer_prepacked_v=_triton_prepack_v_enabled())
    _update_triton_v_packed_cache(
        metadata,
        layer_idx,
        kv_cache,
        page_ids,
        v_head_dim=v_head_dim,
        page_size=page_size,
        block_v=block_v,
        local_layer=local_layer,
        v_sf=v_sf,
        num_valid_pages=num_valid_pages,
    )


def _max_generation_pages(metadata: Any) -> int:
    num_gen = metadata.num_seqs - metadata.num_contexts
    if num_gen <= 0:
        return 0
    if not getattr(metadata, "_fp4_mla_device_page_table", False):
        raise RuntimeError("FP4 MLA generation requires fixed-stride device page metadata.")
    max_pages = int(metadata.fp4_mla_page_table_stride)
    if max_pages <= 0:
        raise RuntimeError("FP4 MLA device page-table stride must be positive.")
    return max_pages


def _fp4_mla_generation_page_ids(metadata: Any, num_gen_seqs: int) -> torch.Tensor:
    """Return the fixed-stride generation page-table view."""
    expected_num_gen = metadata.num_seqs - metadata.num_contexts
    if num_gen_seqs != expected_num_gen:
        raise RuntimeError(
            "FP4 MLA generation sequence count does not match metadata: "
            f"{num_gen_seqs} != {expected_num_gen}."
        )
    max_pages = _max_generation_pages(metadata)
    page_ids = getattr(metadata, "_paged_kv_indices", None)
    start = metadata.num_contexts * max_pages
    end = start + num_gen_seqs * max_pages
    if (
        not isinstance(page_ids, torch.Tensor)
        or page_ids.ndim != 1
        or page_ids.dtype != torch.int32
        or not page_ids.is_contiguous()
        or page_ids.numel() < end
    ):
        raise RuntimeError("FP4 MLA fixed-stride generation page-table backing is invalid.")
    return page_ids[start:end]


def _fp4_mla_generation_hp_page_ids(metadata: Any, num_gen_seqs: int) -> torch.Tensor:
    """Return generation rows from the fixed-stride V2 HP page table."""
    expected_num_gen = metadata.num_seqs - metadata.num_contexts
    if num_gen_seqs != expected_num_gen:
        raise RuntimeError(
            "FP4 MLA generation sequence count does not match metadata: "
            f"{num_gen_seqs} != {expected_num_gen}."
        )
    max_pages = _max_generation_pages(metadata)
    page_ids = getattr(metadata, "_fp4_mla_hp_page_indices", None)
    start = metadata.num_contexts * max_pages
    end = start + num_gen_seqs * max_pages
    if (
        not isinstance(page_ids, torch.Tensor)
        or page_ids.ndim != 1
        or page_ids.dtype != torch.int32
        or not page_ids.is_contiguous()
        or page_ids.numel() < end
    ):
        raise RuntimeError("FP4 MLA fixed-stride generation HP page-table backing is invalid.")
    return page_ids[start:end]


def _host_int_list(value: Any, start: int, end: int) -> Optional[list[int]]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            return None
        return [int(item) for item in value[start:end].tolist()]
    try:
        return [int(item) for item in value[start:end]]
    except (TypeError, ValueError):
        return None


def _infer_assume_full_pages(metadata: Any, max_pages: int, page_size: int) -> bool:
    if getattr(metadata, "is_cuda_graph", False):
        return False

    start = metadata.num_contexts
    end = metadata.num_seqs
    block_counts = _host_int_list(getattr(metadata, "num_blocks", None), start, end)
    if block_counts is not None and (
        not block_counts or min(block_counts) != max_pages or max(block_counts) != max_pages
    ):
        return False

    kv_lens_cuda = getattr(metadata, "kv_lens_cuda_runtime", None)
    if isinstance(kv_lens_cuda, torch.Tensor):
        cache_key = (
            start,
            end,
            max_pages,
            page_size,
            tuple(block_counts) if block_counts is not None else None,
            kv_lens_cuda.data_ptr(),
        )
        cache = getattr(metadata, "_fp4_mla_full_pages_cache", None)
        if cache is not None and cache[0] == cache_key:
            return bool(cache[1])
        kv_lens = [int(item) for item in kv_lens_cuda[start:end].detach().cpu().tolist()]
        result = bool(kv_lens) and min(kv_lens) == max(kv_lens) == max_pages * page_size
        setattr(metadata, "_fp4_mla_full_pages_cache", (cache_key, result))
        return result

    kv_cache_params = getattr(metadata, "kv_cache_params", None)
    cached_token_lens = _host_int_list(
        getattr(kv_cache_params, "num_cached_tokens_per_seq", None),
        start,
        end,
    )
    seq_lens_kv = _host_int_list(getattr(metadata, "seq_lens_kv", None), start, end)
    if cached_token_lens is not None and seq_lens_kv is not None:
        if len(cached_token_lens) != len(seq_lens_kv):
            return False
        kv_lens = [
            cached_len + seq_len for cached_len, seq_len in zip(cached_token_lens, seq_lens_kv)
        ]
    elif kv_cache_params is None:
        kv_lens = _host_int_list(getattr(metadata, "prompt_lens_cpu_runtime", None), start, end)
    else:
        return False

    return bool(kv_lens) and min(kv_lens) == max(kv_lens) == max_pages * page_size


def _get_linear_mtp_query_len_per_seq(
    metadata: Any,
    *,
    num_queries: int,
    num_gen_seqs: int,
) -> int:
    """Return the uniform generation query length required by linear MTP.

    Derives the length from the real query-token count (``num_queries``, taken
    from the q shape) and the generation sequence count, which are reliable in
    every representation. The host ``prompt_lens``/``seq_lens`` mirror can lag at
    the decode anchor (== 1) under CUDA graph / one-engine MTP, so it is only
    consulted to produce a precise diagnostic when the counts do not divide
    evenly (a genuinely non-uniform batch, which the no-dequant path does not
    support).
    """
    if num_gen_seqs <= 0:
        return 1

    if num_queries % num_gen_seqs == 0:
        return num_queries // num_gen_seqs

    start = metadata.num_contexts
    end = metadata.num_seqs
    query_lens = _host_int_list_during_forward(
        getattr(metadata, "prompt_lens_cpu_runtime", None), start, end
    )
    if query_lens is None:
        query_lens = _host_int_list_during_forward(getattr(metadata, "seq_lens", None), start, end)
    raise NotImplementedError(
        "FP4 MLA no-dequant attention requires a uniform linear MTP generation "
        f"query length; got {num_queries} query tokens for {num_gen_seqs} "
        f"sequences (per-sequence lengths {query_lens})."
    )


def _run_triton_attention_decode(
    *,
    metadata: Any,
    layer_idx: int,
    local_layer: int,
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    kv_cache: torch.Tensor,
    sf_cache: torch.Tensor,
    v_sf: torch.Tensor,
    global_scale: torch.Tensor,
    src_page_ids: torch.Tensor,
    kv_lens: torch.Tensor,
    p_fp4: torch.Tensor,
    p_sf: torch.Tensor,
    max_scores: torch.Tensor,
    denom: torch.Tensor,
    output: torch.Tensor,
    num_queries: int,
    num_heads: int,
    head_dim: int,
    kv_lora_rank: int,
    q_residual_dim: int,
    query_len_per_seq: int,
    max_pages: int,
    sm_scale: float,
    q_global_scale: torch.Tensor,
) -> None:
    """Dispatch the ``triton`` FP4 MLA decode pipeline.

    Mirrors the four-stage layout used by ``fp4_mla_cutile.py``
    (page-stats with packed P -> reduce-stats -> prob-scale -> PV) but
    routes through the self-contained kernels in
    ``fp4_mla_triton.py``. Threads through the constexpr assume flags,
    TMA descriptors, occupancy/num-warps launch meta, and pipelined PV loop.
    """
    from .fp4_mla_triton import (
        _fp4_mla_attention_group_reduce_stats_kernel as _attn_group_reduce_stats_kernel,
    )
    from .fp4_mla_triton import _fp4_mla_attention_page_stats_kernel as _attn_page_stats_kernel
    from .fp4_mla_triton import _fp4_mla_attention_prob_scale_kernel as _attn_prob_scale_kernel
    from .fp4_mla_triton import _fp4_mla_attention_pv_kernel as _attn_pv_kernel
    from .fp4_mla_triton import (
        _fp4_mla_attention_pv_prepacked_v_kernel as _attn_pv_prepacked_v_kernel,
    )
    from .fp4_mla_triton import _fp4_mla_attention_pv_reduce_kernel as _attn_pv_reduce_kernel
    from .fp4_mla_triton import _fp4_mla_attention_reduce_stats_kernel as _attn_reduce_stats_kernel

    block_h = 128
    block_t = metadata.page_size
    # Adaptive BLOCK_V: the fallback PV path uses a finer V split at small batch
    # on B200 (~148 SMs). PV grid = num_queries * num_head_blocks(1) *
    # (kv_lora_rank / BLOCK_V). We want >= ~2*num_SMs programs so that >1 CTA
    # lands per SM and hides the L1TEX scoreboard stalls. Empirically (sweep):
    #   bs<=32 -> BLOCK_V=32; bs>=64 -> BLOCK_V=128.
    # (BLOCK_V=16 is rejected by the V TMA descriptor min-stride requirement.)
    # With prepacked V, BLOCK_V=128 avoids reloading the same P tile four times
    # and matches the cutile prepacked-V tile shape.
    block_v = _select_triton_block_v(num_queries, prefer_prepacked_v=_triton_prepack_v_enabled())
    q_storage_head_dim = head_dim + q_residual_dim
    # The virtual GEMM tail evaluates QK + Q_r K + Q K_r in one reduction.
    # Q and Q_r still occupy the 640-channel interleaved physical Q buffer;
    # the final Q term reuses Q's main tail groups while K_r comes from the
    # contiguous 64-channel tail of the primary paged KV cache.
    q_head_dim = head_dim + q_residual_dim + FP4_MLA_K_RESIDUAL_DIM
    # BLOCK_K = 512 aligns the K-window with the 512-channel non-residual prefix.
    block_k = 512
    full_block_end = (q_head_dim // block_k) * block_k
    tail_k = q_head_dim - full_block_end
    tail_block_k = 1 << (tail_k - 1).bit_length() if tail_k > 0 else block_k
    q_sf_per_token = q_storage_head_dim // FP4_BLOCK_SIZE
    k_sf_per_token = (head_dim + FP4_MLA_K_RESIDUAL_DIM) // FP4_BLOCK_SIZE
    sf_per_page = metadata.page_size // FP4_BLOCK_SIZE
    num_head_blocks = triton.cdiv(num_heads, block_h)

    assume_full_heads = num_heads % block_h == 0
    assume_full_v = kv_lora_rank % block_v == 0
    # Match the cutile path: only mark pages "full" when we can prove every
    # generation sequence has the same number of cached tokens AND
    # query_len_per_seq == 1 (so the kv_len adjustment is a no-op).
    assume_full_pages = (
        _infer_assume_full_pages(metadata, max_pages, metadata.page_size) and query_len_per_seq == 1
    )
    # Leave validity checks on. Matches cutile's default and is correctness-
    # safe. The perfect-shape PV fast path (tl.ext.make_view + load_view_tko)
    # remains gated off — when measured on the TileIR backend (ENABLE_TILE=1)
    # it was net-slower on the bench, so the cost of enabling it isn't worth
    # the win on the FP4 MLA shapes we care about.
    assume_valid_pages = False
    num_gen_seqs = num_queries // query_len_per_seq
    if (
        not assume_valid_pages
        and assume_full_pages
        and src_page_ids.numel() == num_gen_seqs * max_pages
    ):
        assume_valid_pages = True
    # cutile checks only `make_tensor_descriptor`; on the nvt backend the
    # presence of TMA descriptors implies `tl.ext.make_view` is available too.
    use_tma_data_load = hasattr(triton.language, "make_tensor_descriptor")

    # Install the device-side scratch allocator on every call. Triton stores
    # the allocator in a ContextVar (triton.runtime._allocation), so a single
    # process-wide install is not visible from worker threads / asyncio tasks
    # that run with a different Context — the kernel launch would then hit the
    # default NullAllocator and raise. Matches the cutile path.
    if use_tma_data_load:

        def _tma_alloc(size: int, alignment: int, stream):
            return torch.empty(size, device=q_fp4.device, dtype=torch.int8)

        triton.set_allocator(_tma_alloc)

    # cutile-equivalent launch meta. occupancy=2 lets two CTAs land per SM
    # which improves wave-tail efficiency at the bs=32 hot point.
    # NOTE: num_stages=2 (instead of the Triton 3.6 default of 3) sidesteps
    # the TritonGPUAutomaticWarpSpecialization + NVWSInsertTmemAref pass that
    # ICEs on the page_stats kernel under Triton 3.6.0 / sm_100.
    launch_meta = {"occupancy": 2}
    # The matmul kernels (page-stats QK and PV) are register-limited: at the
    # Triton default of num_warps=4 the [BLOCK_H, BLOCK_T] epilogue spills the
    # register file down to ~2 CTAs/SM (12.5% occupancy), so there are too few
    # warps to hide the QK/PV load latency (ncu: ~0.3 eligible warps/scheduler).
    # Spreading the tile epilogue over num_warps=8 halves the per-thread
    # register need and roughly doubles resident warps. Matches the cutile
    # ("nvt") backend, which launches page-stats at num_warps=8. Both are
    # overridable for tuning.
    sm_count = _get_sm_count(q_fp4.device)
    # page-stats num_warps: the full-pages fast path (uniform q_len==1 decode)
    # benefits from num_warps=8 (more warps hide the QK load latency); the
    # masked path (q_len>1 / ragged lengths) carries extra per-thread state and
    # measured markedly faster at num_warps=4 (e.g. bs256 q_len4: 131->95ms).
    page_stats_num_warps = _env_int("TRTLLM_FP4_MLA_PAGE_STATS_NUM_WARPS")
    if page_stats_num_warps is None:
        page_stats_num_warps = 8 if assume_full_pages else 4
    page_stats_launch_meta = {"occupancy": 2, "num_warps": page_stats_num_warps}
    # PV benefits from num_warps=8 across shapes measured.
    pv_num_warps = _env_int("TRTLLM_FP4_MLA_PV_NUM_WARPS") or 8
    pv_launch_meta = {"occupancy": 2, "num_warps": pv_num_warps}
    # PV loop pipelining. With TMA loads, num_stages>=2 lets the next page's
    # loads overlap with the current MMA via mbarrier. The PV report shows
    # long_scoreboard=4.5 cycles avg on V loads at PV_LOOP_STAGES=2; bumping the
    # depth pays off when the grid is small enough that occupancy can absorb
    # the extra in-flight tile state — i.e. medium batch / large max_pages.
    # Larger pipelines hurt at small batch (more live state, fewer dim blocks).
    if num_queries <= 16 or max_pages <= 4:
        pv_loop_stages = 2
    else:
        pv_loop_stages = 3

    # Page-stats kernel: per (query, head_block, page) program, does QK,
    # softmax stats, and packs probs into FP4 with the per-page local-max
    # scaling trick. The page-max correction is applied later by
    # prob_scale_kernel via p_sf in-place rescaling.
    page_stats_shape = (num_queries, max_pages, num_heads)
    page_max = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_page_max_buf",
        page_stats_shape,
        dtype=torch.float32,
        device=q_fp4.device,
    )
    page_sum = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_page_sum_buf",
        page_stats_shape,
        dtype=torch.float32,
        device=q_fp4.device,
    )

    pack_prob_in_page_stats = True
    _attn_page_stats_kernel[(num_queries, num_head_blocks, max_pages)](
        page_max,
        page_sum,
        p_fp4,
        p_sf,
        q_fp4,
        q_sf,
        kv_cache,
        sf_cache,
        global_scale,
        q_global_scale,
        src_page_ids,
        metadata.paged_kv_indptr_decode,
        kv_lens,
        src_page_ids.shape[0],
        kv_cache.shape[0],
        q_fp4.stride(0),
        q_fp4.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(2),
        kv_cache.stride(4),
        sf_cache.stride(0),
        page_max.stride(0),
        page_max.stride(1),
        p_fp4.stride(0),
        p_fp4.stride(1),
        p_fp4.shape[0],
        q_fp4.shape[0],
        sm_scale,
        NUM_HEADS=num_heads,
        Q_HEAD_D=q_head_dim,
        Q_STORAGE_HEAD_D=q_storage_head_dim,
        K_HEAD_D=head_dim,
        Q_RESIDUAL_D=q_residual_dim,
        K_RESIDUAL_D=FP4_MLA_K_RESIDUAL_DIM,
        PAGE_SIZE=metadata.page_size,
        FP4_BLOCK=FP4_BLOCK_SIZE,
        Q_SF_PER_TOKEN=q_sf_per_token,
        K_SF_PER_TOKEN=k_sf_per_token,
        SF_PER_PAGE=sf_per_page,
        P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
        QUERY_LEN_PER_SEQ=query_len_per_seq,
        MAX_PAGES=max_pages,
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
        FULL_BLOCK_END=full_block_end,
        TAIL_BLOCK_K=tail_block_k,
        USE_TMA_DATA_LOAD=use_tma_data_load,
        PACK_PROBS=pack_prob_in_page_stats,
        ASSUME_FULL_HEADS=assume_full_heads,
        ASSUME_FULL_PAGES=assume_full_pages,
        ASSUME_VALID_PAGES=assume_valid_pages,
        **page_stats_launch_meta,
    )
    # Two-level softmax-stats reduction. The single-level reduce launched only
    # (num_queries * num_head_blocks) CTAs, each serially walking all max_pages
    # twice -- at small batch that handful of CTAs left the GPU almost idle and
    # the reduce cost more than the QK matmul. Level 1 parallelizes the page
    # reduction across a page-group axis (online-softmax partials, pipelined);
    # level 2 reuses the existing reduce kernel to fold the few groups into the
    # global (max, denom). When the (query, head) grid already fills the GPU the
    # group count collapses to 1 and this degenerates to the original reduce.
    seqhead_ctas = num_queries * num_head_blocks
    # Aim for ~3 waves of level-1 CTAs so page loads have enough memory-level
    # parallelism to hide latency, while keeping the group count small enough
    # that the level-2 combine loop stays short.
    target_l1_ctas = 3 * sm_count
    num_reduce_groups = _ceil_div(target_l1_ctas, max(seqhead_ctas, 1))
    num_reduce_groups = max(1, min(num_reduce_groups, max_pages, 64))
    # The grouped (two-level) reduce needs an auxiliary workspace, and
    # _ensure_workspace_tensor can only (re)allocate it outside CUDA graph
    # capture. If a warmup forward did not already size that workspace (e.g. the
    # warmup batch took the single-level path), fall back to the single-level
    # reduce during capture so we never allocate mid-capture. The single-level
    # reduce is numerically identical (it just launches fewer CTAs).
    if num_reduce_groups > 1 and torch.cuda.is_current_stream_capturing():
        gmax = getattr(metadata, "_fp4_mla_attention_group_max_buf", None)
        gsum = getattr(metadata, "_fp4_mla_attention_group_sum_buf", None)
        groups_ready = (
            gmax is not None
            and gsum is not None
            and gmax.shape[0] >= num_queries
            and gmax.shape[1] >= num_reduce_groups
            and gmax.shape[2] >= num_heads
            and gsum.shape[0] >= num_queries
            and gsum.shape[1] >= num_reduce_groups
            and gsum.shape[2] >= num_heads
        )
        if not groups_ready:
            num_reduce_groups = 1
    if num_reduce_groups <= 1:
        _attn_reduce_stats_kernel[(num_queries, num_head_blocks)](
            max_scores,
            denom,
            page_max,
            page_sum,
            max_pages,
            max_scores.stride(0),
            page_max.stride(0),
            page_max.stride(1),
            NUM_HEADS=num_heads,
            MAX_PAGES=max_pages,
            BLOCK_H=block_h,
            **launch_meta,
        )
    else:
        group_pages = _ceil_div(max_pages, num_reduce_groups)
        num_reduce_groups = _ceil_div(max_pages, group_pages)
        group_max = _ensure_workspace_tensor(
            metadata,
            "_fp4_mla_attention_group_max_buf",
            (num_queries, num_reduce_groups, num_heads),
            dtype=torch.float32,
            device=q_fp4.device,
        )
        group_sum = _ensure_workspace_tensor(
            metadata,
            "_fp4_mla_attention_group_sum_buf",
            (num_queries, num_reduce_groups, num_heads),
            dtype=torch.float32,
            device=q_fp4.device,
        )
        _attn_group_reduce_stats_kernel[(num_queries, num_head_blocks, num_reduce_groups)](
            group_max,
            group_sum,
            page_max,
            page_sum,
            max_pages,
            group_max.stride(0),
            group_max.stride(1),
            page_max.stride(0),
            page_max.stride(1),
            NUM_HEADS=num_heads,
            GROUP_PAGES=group_pages,
            BLOCK_H=block_h,
            PIPELINE_STAGES=min(group_pages, 4),
            **launch_meta,
        )
        _attn_reduce_stats_kernel[(num_queries, num_head_blocks)](
            max_scores,
            denom,
            group_max,
            group_sum,
            num_reduce_groups,
            max_scores.stride(0),
            group_max.stride(0),
            group_max.stride(1),
            NUM_HEADS=num_heads,
            MAX_PAGES=num_reduce_groups,
            BLOCK_H=block_h,
            **launch_meta,
        )
    _attn_prob_scale_kernel[(num_queries, num_head_blocks, max_pages)](
        p_sf,
        max_scores,
        denom,
        page_max,
        metadata.paged_kv_indptr_decode,
        kv_lens,
        src_page_ids.shape[0],
        max_scores.stride(0),
        page_max.stride(0),
        page_max.stride(1),
        NUM_HEADS=num_heads,
        PAGE_SIZE=metadata.page_size,
        SF_PER_PAGE=sf_per_page,
        QUERY_LEN_PER_SEQ=query_len_per_seq,
        MAX_PAGES=max_pages,
        BLOCK_H=block_h,
        ASSUME_FULL_HEADS=assume_full_heads,
        ASSUME_FULL_PAGES=assume_full_pages,
        ASSUME_VALID_PAGES=assume_valid_pages,
        **launch_meta,
    )
    num_dim_blocks = triton.cdiv(kv_lora_rank, block_v)
    v_packed = _get_triton_v_packed_cache(
        metadata,
        layer_idx,
        kv_cache,
        v_head_dim=kv_lora_rank,
        page_size=metadata.page_size,
        block_v=block_v,
        local_layer=local_layer,
        v_sf=v_sf,
        page_ids=src_page_ids,
    )
    if (
        v_packed is None
        and _triton_can_prepack_v(kv_lora_rank, metadata.page_size, block_v)
        and not torch.cuda.is_current_stream_capturing()
    ):
        v_packed = _update_triton_v_packed_cache(
            metadata,
            layer_idx,
            kv_cache,
            src_page_ids,
            v_head_dim=kv_lora_rank,
            page_size=metadata.page_size,
            block_v=block_v,
            local_layer=local_layer,
            v_sf=v_sf,
        )
    use_triton_v_packed_cache = v_packed is not None

    # PV page split: partition the page range across additional programs and
    # reduce in a follow-up kernel. ncu showed PV at waves/SM=0.49 for bs=32 —
    # PV is L1-bandwidth bound, so raising in-flight CTAs is the lever.
    # BLOCK_V is bounded below by the 16-byte TMA descriptor min-stride.
    # PV page split: ncu shows that with the current shape (bs=32, max_pages=256)
    # the PV kernel is L1-cache-throughput bound (long_scoreboard=4.5 cycles
    # avg, L1 global LD hit-rate <40%). Increasing the program count via page
    # splitting reduced waves/SM idle time but did NOT improve wall-time at
    # current shapes — the per-CTA L1 thrash is the limit. Gate the split off
    # by default; re-enable only for very small grids where occupancy is the
    # bottleneck rather than per-CTA L1 pressure.
    page_split = 1
    base_grid = num_queries * num_head_blocks * num_dim_blocks
    if max_pages >= 16 and base_grid < 148:
        for p in (8, 4, 2):
            if max_pages % p == 0 and max_pages // p >= 16 and base_grid * p <= 148 * 4:
                page_split = p
                break
    # The page-split PV path needs a partial-output workspace, which
    # _ensure_workspace_tensor can only (re)allocate outside CUDA graph capture.
    # Fall back to the unsplit PV (numerically identical) during capture unless a
    # warmup forward already sized that workspace, so capture never allocates.
    if page_split > 1 and torch.cuda.is_current_stream_capturing():
        pbuf = getattr(metadata, "_fp4_mla_attention_pv_partial_buf", None)
        partial_ready = (
            pbuf is not None
            and pbuf.shape[0] >= num_queries
            and pbuf.shape[1] >= page_split
            and pbuf.shape[2] >= num_heads
            and pbuf.shape[3] >= kv_lora_rank
        )
        if not partial_ready:
            page_split = 1
    if page_split > 1:
        pages_per_split = max_pages // page_split
        partial_out = _ensure_workspace_tensor(
            metadata,
            "_fp4_mla_attention_pv_partial_buf",
            (num_queries, page_split, num_heads, kv_lora_rank),
            dtype=torch.float32,
            device=q_fp4.device,
        )
        if use_triton_v_packed_cache:
            _attn_pv_prepacked_v_kernel[
                (num_queries, num_head_blocks, num_dim_blocks * page_split)
            ](
                output,
                p_fp4,
                p_sf,
                v_packed,
                v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode,
                kv_lens,
                src_page_ids.shape[0],
                kv_cache.shape[0],
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.shape[0] * output.shape[1],
                p_fp4.stride(0),
                p_fp4.stride(1),
                p_fp4.shape[0],
                v_sf.stride(0),
                NUM_HEADS=num_heads,
                V_HEAD_D=kv_lora_rank,
                PAGE_SIZE=metadata.page_size,
                FP4_BLOCK=FP4_BLOCK_SIZE,
                SF_PER_PAGE=sf_per_page,
                QUERY_LEN_PER_SEQ=query_len_per_seq,
                MAX_PAGES=max_pages,
                P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
                BLOCK_H=block_h,
                BLOCK_V=block_v,
                USE_TMA_P_LOAD=use_tma_data_load and assume_full_heads and assume_valid_pages,
                USE_TMA_OUT_STORE=use_tma_data_load and assume_full_heads and assume_full_v,
                PV_LOOP_STAGES=pv_loop_stages,
                ASSUME_FULL_HEADS=assume_full_heads,
                ASSUME_FULL_PAGES=assume_full_pages,
                ASSUME_FULL_V=assume_full_v,
                ASSUME_VALID_PAGES=assume_valid_pages,
                PAGE_SPLIT=page_split,
                PAGES_PER_SPLIT=pages_per_split,
                PARTIAL_OUT=True,
                partial_out_ptr=partial_out,
                partial_s0=partial_out.stride(0),
                partial_s1=partial_out.stride(1),
                partial_s2=partial_out.stride(2),
                partial_s3=partial_out.stride(3),
                **pv_launch_meta,
            )
        else:
            _attn_pv_kernel[(num_queries, num_head_blocks, num_dim_blocks * page_split)](
                output,
                p_fp4,
                p_sf,
                kv_cache,
                kv_cache,
                v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode,
                kv_lens,
                src_page_ids.shape[0],
                kv_cache.shape[0],
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.shape[0] * output.shape[1],
                p_fp4.stride(0),
                p_fp4.stride(1),
                p_fp4.shape[0],
                kv_cache.stride(0),
                kv_cache.stride(2),
                kv_cache.stride(4),
                v_sf.stride(0),
                NUM_HEADS=num_heads,
                V_HEAD_D=kv_lora_rank,
                PAGE_SIZE=metadata.page_size,
                FP4_BLOCK=FP4_BLOCK_SIZE,
                SF_PER_PAGE=sf_per_page,
                QUERY_LEN_PER_SEQ=query_len_per_seq,
                MAX_PAGES=max_pages,
                P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
                BLOCK_H=block_h,
                BLOCK_V=block_v,
                USE_TMA_P_LOAD=use_tma_data_load and assume_full_heads and assume_valid_pages,
                USE_TMA_V_LOAD=use_tma_data_load and kv_lora_rank % block_v == 0,
                USE_PREPACKED_V=False,
                PV_LOOP_STAGES=pv_loop_stages,
                ASSUME_FULL_HEADS=assume_full_heads,
                ASSUME_FULL_PAGES=assume_full_pages,
                ASSUME_FULL_V=assume_full_v,
                ASSUME_VALID_PAGES=assume_valid_pages,
                PAGE_SPLIT=page_split,
                PAGES_PER_SPLIT=pages_per_split,
                PARTIAL_OUT=True,
                partial_out_ptr=partial_out,
                partial_s0=partial_out.stride(0),
                partial_s1=partial_out.stride(1),
                partial_s2=partial_out.stride(2),
                partial_s3=partial_out.stride(3),
                **pv_launch_meta,
            )
        _attn_pv_reduce_kernel[(num_queries, num_head_blocks, num_dim_blocks)](
            output,
            partial_out,
            global_scale,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            NUM_HEADS=num_heads,
            V_HEAD_D=kv_lora_rank,
            PAGE_SPLIT=page_split,
            P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
            BLOCK_H=block_h,
            BLOCK_V=block_v,
            ASSUME_FULL_HEADS=assume_full_heads,
            ASSUME_FULL_V=assume_full_v,
            **launch_meta,
        )
    else:
        if use_triton_v_packed_cache:
            _attn_pv_prepacked_v_kernel[(num_queries, num_head_blocks, num_dim_blocks)](
                output,
                p_fp4,
                p_sf,
                v_packed,
                v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode,
                kv_lens,
                src_page_ids.shape[0],
                kv_cache.shape[0],
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.shape[0] * output.shape[1],
                p_fp4.stride(0),
                p_fp4.stride(1),
                p_fp4.shape[0],
                v_sf.stride(0),
                NUM_HEADS=num_heads,
                V_HEAD_D=kv_lora_rank,
                PAGE_SIZE=metadata.page_size,
                FP4_BLOCK=FP4_BLOCK_SIZE,
                SF_PER_PAGE=sf_per_page,
                QUERY_LEN_PER_SEQ=query_len_per_seq,
                MAX_PAGES=max_pages,
                P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
                BLOCK_H=block_h,
                BLOCK_V=block_v,
                USE_TMA_P_LOAD=use_tma_data_load and assume_full_heads and assume_valid_pages,
                USE_TMA_OUT_STORE=use_tma_data_load and assume_full_heads and assume_full_v,
                PV_LOOP_STAGES=pv_loop_stages,
                ASSUME_FULL_HEADS=assume_full_heads,
                ASSUME_FULL_PAGES=assume_full_pages,
                ASSUME_FULL_V=assume_full_v,
                ASSUME_VALID_PAGES=assume_valid_pages,
                **pv_launch_meta,
            )
        else:
            _attn_pv_kernel[(num_queries, num_head_blocks, num_dim_blocks)](
                output,
                p_fp4,
                p_sf,
                kv_cache,
                kv_cache,
                v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode,
                kv_lens,
                src_page_ids.shape[0],
                kv_cache.shape[0],
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.shape[0] * output.shape[1],
                p_fp4.stride(0),
                p_fp4.stride(1),
                p_fp4.shape[0],
                kv_cache.stride(0),
                kv_cache.stride(2),
                kv_cache.stride(4),
                v_sf.stride(0),
                NUM_HEADS=num_heads,
                V_HEAD_D=kv_lora_rank,
                PAGE_SIZE=metadata.page_size,
                FP4_BLOCK=FP4_BLOCK_SIZE,
                SF_PER_PAGE=sf_per_page,
                QUERY_LEN_PER_SEQ=query_len_per_seq,
                MAX_PAGES=max_pages,
                P_GLOBAL_SCALE=FP4_MLA_P_GLOBAL_SCALE,
                BLOCK_H=block_h,
                BLOCK_V=block_v,
                USE_TMA_P_LOAD=use_tma_data_load and assume_full_heads and assume_valid_pages,
                USE_TMA_V_LOAD=use_tma_data_load and kv_lora_rank % block_v == 0,
                USE_PREPACKED_V=False,
                PV_LOOP_STAGES=pv_loop_stages,
                ASSUME_FULL_HEADS=assume_full_heads,
                ASSUME_FULL_PAGES=assume_full_pages,
                ASSUME_FULL_V=assume_full_v,
                ASSUME_VALID_PAGES=assume_valid_pages,
                **pv_launch_meta,
            )


def _run_cutedsl_packed_decode(
    module: Any,
    metadata: Any,
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    kv_cache: torch.Tensor,
    sf_cache: torch.Tensor,
    v_packed: Optional[torch.Tensor],
    v_sf: torch.Tensor,
    kv_global_scale: torch.Tensor,
    q_global_scale: torch.Tensor,
    src_page_ids: torch.Tensor,
    page_indptr: torch.Tensor,
    kv_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    num_heads: int,
    query_len: int,
    num_requests: int,
    rows_per_seq: int,
    sm_scale: float,
    v_page_offset: int,
    helix_kv_bounds: Optional[torch.Tensor],
    softmax_stats_tensor: Optional[torch.Tensor],
    plan_geometry: Optional[_PackedPlanGeometry] = None,
    single_copy_v: bool = False,
) -> None:
    """Packed CuTe DSL decode: one kernel over (split, request) tasks.

    A single split writes the output (and Helix stats) directly; several
    splits write FP32 partials that one reduction kernel folds into the
    output and stats. Nothing pads, replicates, or copies Q or the output.
    ``single_copy_v`` reads V from the K cache latent instead of the V^T
    sidecar ``v_packed``, which must then be None.
    """
    valid_m, physical_m = module.packed_query_rows(num_heads, query_len)
    if physical_m != rows_per_seq:
        raise RuntimeError(
            f"FP4 MLA packed Q rows {rows_per_seq} do not match the kernel geometry {physical_m}."
        )
    if (v_packed is None) != single_copy_v:
        raise RuntimeError(
            "FP4 MLA packed decode reads V from the persistent packed-V cache, or from the "
            f"K cache with single-copy V (single_copy_v={single_copy_v}, "
            f"v_packed={'None' if v_packed is None else 'given'})."
        )
    if not output.is_contiguous() or output.numel() != num_requests * valid_m * 512:
        raise RuntimeError(
            "FP4 MLA packed decode requires a contiguous [tokens, heads, 512] output."
        )
    device = output.device
    if plan_geometry is None:
        plan_geometry = _fp4_mla_packed_plan_geometry(
            metadata,
            num_heads=num_heads,
            query_len=query_len,
            num_requests=num_requests,
            device=device,
            helix_kv_bounds=helix_kv_bounds,
        )
        if plan_geometry is None:
            raise RuntimeError("FP4 MLA packed decode requires generation cache pages.")
    splits = plan_geometry.splits
    output_rows = output.view(num_requests * valid_m, 512)
    stats_rows = None
    if softmax_stats_tensor is not None:
        stats_rows = softmax_stats_tensor.view(num_requests * valid_m, 2)
    common = dict(
        max_kv_len=plan_geometry.split_kv_len,
        sm_scale=sm_scale,
        num_heads=num_heads,
        query_len=query_len,
        num_requests=num_requests,
        num_splits=splits,
        q_global_scale=q_global_scale,
        v_page_offset=v_page_offset,
        helix_kv_bounds=helix_kv_bounds,
        single_copy_v=single_copy_v,
    )
    if splits == 1:
        module.run_trtllm_fp4_mla_decode_packed(
            q_fp4,
            q_sf,
            kv_cache,
            sf_cache,
            v_packed,
            v_sf,
            kv_global_scale,
            src_page_ids,
            page_indptr,
            kv_lens,
            output_rows,
            softmax_stats=stats_rows,
            use_pdl=_packed_decode_uses_pdl(metadata),
            **common,
        )
        return
    from .fp4_mla_packed_reduce import reduce_packed_splits

    tasks = splits * num_requests
    task_capacity = plan_geometry.task_capacity
    plan = plan_geometry.plan
    # The first FP4 MLA kernel of the step wrote the plan fused with the
    # generation lengths; a stale key means this call plans on other bounds.
    if getattr(metadata, "_fp4_mla_packed_plan_key", None) != plan_geometry.key:
        _launch_fp4_mla_packed_plan(plan_geometry, kv_lens, metadata)
    partial = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_packed_split_partial",
        (task_capacity, physical_m, 512),
        dtype=torch.float32,
        device=device,
    )[:tasks]
    maxima = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_packed_split_maxima",
        (task_capacity, physical_m),
        dtype=torch.float32,
        device=device,
    )[:tasks]
    sums = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_packed_split_sums",
        (task_capacity, physical_m),
        dtype=torch.float32,
        device=device,
    )[:tasks]
    module.run_trtllm_fp4_mla_decode_packed(
        q_fp4,
        q_sf,
        kv_cache,
        sf_cache,
        v_packed,
        v_sf,
        kv_global_scale,
        src_page_ids,
        page_indptr,
        kv_lens,
        output_rows,
        split_kv_buffers=(partial, maxima, sums),
        plan=plan,
        use_pdl=_packed_decode_uses_pdl(metadata),
        **common,
    )
    reduce_packed_splits(
        partial,
        maxima,
        sums,
        output_rows,
        q_global_scale,
        kv_global_scale,
        num_requests=num_requests,
        num_splits=splits,
        valid_m=valid_m,
        physical_m=physical_m,
        sm_scale=sm_scale,
        plan=plan,
        output_scale=1.0 / module.FP4_MLA_P_GLOBAL_SCALE,
        stats=stats_rows,
        sm_count=_get_sm_count(device),
    )


def run_fp4_mla_attention_decode(
    metadata: Any,
    layer_idx: int,
    local_layer: int,
    q: torch.Tensor,
    output: torch.Tensor,
    *,
    sm_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    prequantized_q: torch.Tensor,
    prequantized_q_sf: torch.Tensor,
    q_batch_capacity: int,
    softmax_stats_tensor: Optional[torch.Tensor] = None,
) -> None:
    """Run MLA decode with FP4 QK and FP4 PV tensor-core matmuls.

    Q is supplied in its assembled ``[latent, RoPE]`` layout and quantized to
    FP4 directly. QK reads ``[KV-nope, K-RoPE, K-RoPE-residual]`` contiguously
    from the primary cache with swizzled block scales. Softmax probabilities
    are quantized to FP4 per page, and PV repacks V nibbles from the shared KV
    cache while reading the auxiliary V-view scale pool. No BF16 dequantized
    KV workspace is materialized on this path. Callers must supply the packed Q
    and scales produced by the fused generation cache update.
    """
    head_dim = kv_lora_rank + qk_rope_head_dim
    if qk_rope_head_dim != FP4_MLA_K_RESIDUAL_DIM:
        raise ValueError(
            "FP4 MLA K residual attention requires "
            f"qk_rope_head_dim={FP4_MLA_K_RESIDUAL_DIM}, got {qk_rope_head_dim}."
        )
    _validate_fp4_mla_cache_shape(metadata.page_size, head_dim)
    if metadata.page_size != FP4_MLA_TOKENS_PER_BLOCK:
        raise ValueError(
            f"FP4 MLA attention decode requires page_size={FP4_MLA_TOKENS_PER_BLOCK}, "
            f"got {metadata.page_size}."
        )

    if q.ndim != 3 or q.shape[-1] != head_dim:
        raise ValueError(
            "FP4 MLA attention Q must have shape "
            f"[tokens, heads, {head_dim}], got {tuple(q.shape)}."
        )
    if not q.is_contiguous():
        raise ValueError("FP4 MLA attention Q must be contiguous.")

    num_queries = q.shape[0]
    if num_queries == 0:
        raise ValueError("FP4 MLA attention decode requires at least one query token.")
    num_gen_seqs = metadata.num_seqs - metadata.num_contexts
    query_len_per_seq = _get_linear_mtp_query_len_per_seq(
        metadata,
        num_queries=num_queries,
        num_gen_seqs=num_gen_seqs,
    )

    num_heads = q.shape[1]
    if output.shape[:2] != (num_queries, num_heads):
        raise ValueError("FP4 MLA attention output batch dimensions do not match.")

    backend = _fp4_mla_attention_backend()
    helix_spec_tokens_valid = bool(getattr(metadata, "_helix_spec_tokens_valid", False))
    helix_kv_bounds = None
    if softmax_stats_tensor is not None:
        if backend != _FP4_MLA_CUTEDSL_BACKEND:
            raise NotImplementedError(
                "FP4 MLA Helix softmax stats require the cutedsl attention backend."
            )
        if query_len_per_seq != 1 and not helix_spec_tokens_valid:
            raise NotImplementedError(
                "FP4 MLA multi-token Helix requires speculative per-token metadata."
            )
        expected_stats_shape = (num_queries, num_heads, 2)
        if (
            softmax_stats_tensor.shape != expected_stats_shape
            or softmax_stats_tensor.dtype != torch.float32
            or softmax_stats_tensor.device != q.device
            or not softmax_stats_tensor.is_contiguous()
        ):
            raise ValueError(
                "FP4 MLA Helix requires contiguous same-device float32 softmax "
                f"stats with shape {expected_stats_shape}."
            )
        if helix_spec_tokens_valid:
            helix_kv_bounds = getattr(metadata, "helix_kv_bounds", None)
            if (
                not isinstance(helix_kv_bounds, torch.Tensor)
                or helix_kv_bounds.dtype != torch.int32
                or helix_kv_bounds.device != q.device
                or helix_kv_bounds.ndim != 1
                or helix_kv_bounds.numel() < num_queries
                or not helix_kv_bounds.is_contiguous()
            ):
                raise ValueError(
                    "FP4 MLA speculative Helix KV bounds must be a contiguous "
                    "same-device int32 tensor covering every query token."
                )
            helix_kv_bounds = helix_kv_bounds[:num_queries]
    if getattr(metadata, "fp4_mla_v_scale_pool", None) is None:
        raise RuntimeError(
            "FP4 MLA attention decode requires the auxiliary V scale pool to be allocated."
        )

    global_scale = _get_fp4_mla_global_scale(metadata, q.device)
    q_residual_dim = FP4_MLA_Q_RESIDUAL_DIM
    _validate_fp4_mla_attention_q_shape(head_dim, q_residual_dim)

    if prequantized_q is None or prequantized_q_sf is None or q_batch_capacity is None:
        raise RuntimeError(
            "FP4 MLA decode requires Q prequantized by the fused generation cache update."
        )

    v_layout = _fp4_mla_v_layout(metadata.kv_cache_manager)
    capacity = int(q_batch_capacity)
    # The fused generation update records the Q layout it produced; metadata
    # that never went through it (contract tests) carries the legacy layout.
    recorded_rows_per_seq = getattr(metadata, "_fp4_mla_prequantized_q_rows_per_seq", None)
    packed_rows_per_seq = int(recorded_rows_per_seq or 0)
    if recorded_rows_per_seq is not None and packed_rows_per_seq != _fp4_mla_packed_rows_per_seq(
        num_heads, query_len_per_seq, v_layout
    ):
        raise RuntimeError(
            "FP4 MLA prequantized Q layout does not match the packed decode "
            f"configuration (rows per request {packed_rows_per_seq})."
        )
    if packed_rows_per_seq:
        active_q_rows = num_gen_seqs * packed_rows_per_seq
    else:
        active_q_rows = num_queries * num_heads
    active_q_sf_bytes = _get_fp4_mla_swizzled_scale_size(
        active_q_rows,
        FP4_MLA_Q_LOGICAL_DIM,
    )
    if packed_rows_per_seq:
        q_contract_ok = (
            prequantized_q.ndim == 2
            and prequantized_q.shape[0] >= active_q_rows
            and prequantized_q.shape[1] == FP4_MLA_Q_PACKED_DIM
            and prequantized_q_sf.numel() >= active_q_sf_bytes
        )
    else:
        expected_q_shape = (capacity * num_heads, FP4_MLA_Q_PACKED_DIM)
        expected_q_sf_shape = (
            _get_fp4_mla_swizzled_scale_size(
                capacity * num_heads,
                FP4_MLA_Q_LOGICAL_DIM,
            ),
        )
        q_contract_ok = (
            tuple(prequantized_q.shape) == expected_q_shape
            and tuple(prequantized_q_sf.shape) == expected_q_sf_shape
        )
    if (
        q.dtype != torch.bfloat16
        or capacity <= 0
        or num_queries > capacity
        or not q_contract_ok
        or prequantized_q.dtype != torch.uint8
        or not prequantized_q.is_contiguous()
        or prequantized_q_sf.dtype != torch.float8_e4m3fn
        or not prequantized_q_sf.is_contiguous()
    ):
        raise ValueError("FP4 MLA prequantized Q does not satisfy the fused-Q contract.")
    q_fp4 = prequantized_q[:active_q_rows]
    q_sf = prequantized_q_sf[:active_q_sf_bytes]
    q_global_scale = _get_fp4_mla_q_global_scale(metadata, q.device)

    kv_cache, sf_cache = _get_fp4_mla_kv_cache_tensors(metadata, layer_idx)
    _validate_fp4_mla_kv_storage_shape(
        kv_cache,
        sf_cache,
        head_dim=head_dim,
        backend=backend,
    )
    sf_cache = sf_cache.view(torch.float8_e4m3fn)

    v_sf_pool = metadata.fp4_mla_v_scale_pool
    v_sf = get_fp4_mla_v_scale_pool_view(metadata, v_head_dim=kv_lora_rank)[local_layer].view(
        torch.float8_e4m3fn
    )
    # The kv_lens runtime alias can lag at the decode anchor (seq_lens == 1) under
    # CUDA graph / one-engine MTP; recover the true total per sequence so the
    # per-query causal masking sees the full 1 + draft_len window (no-op when the
    # alias already matches).
    wait_step_mla_plans(metadata)
    plan_geometry = _fp4_mla_packed_plan_geometry(
        metadata,
        num_heads=num_heads,
        query_len=query_len_per_seq,
        num_requests=num_gen_seqs,
        device=q.device,
        helix_kv_bounds=helix_kv_bounds,
    )
    kv_lens, _ = _fp4_mla_uniform_generation_lengths(
        metadata, num_queries, num_gen_seqs, plan_geometry=plan_geometry
    )
    _materialize_fp4_mla_device_page_table_for_forward(metadata, kv_lens)
    src_page_ids = _fp4_mla_generation_page_ids(metadata, num_gen_seqs)
    max_pages = _max_generation_pages(metadata)
    if max_pages == 0:
        raise RuntimeError("FP4 MLA attention decode requires generation cache pages.")
    if backend == _FP4_MLA_CUTEDSL_BACKEND:
        if get_sm_version() != 107:
            raise RuntimeError(
                "FP4 MLA cutedsl attention backend requires Rubin SM107; "
                f"current architecture is SM{get_sm_version()}."
            )
        if not _cutedsl_backend_available():
            raise RuntimeError(
                "FP4 MLA cutedsl attention backend requires the CuTe DSL "
                "(nvidia-cutlass-dsl) and cuda-python runtime packages."
            )
        if not 0 < num_heads <= 128 or kv_lora_rank != 512:
            raise ValueError(
                "FP4 MLA cutedsl attention requires 1-128 local heads and "
                f"kv_lora_rank=512, got num_heads={num_heads}, "
                f"kv_lora_rank={kv_lora_rank}."
            )

        single_copy_v = v_layout is Fp4MlaVLayout.PACKED_SINGLE_COPY
        has_v_sidecar = _fp4_mla_has_v_sidecar(metadata.kv_cache_manager)
        if single_copy_v and not packed_rows_per_seq:
            # The fold-Q and split-KV paths read the V^T sidecar, which a
            # single-copy cache does not have.
            raise RuntimeError(
                "FP4 MLA single-copy V requires the packed decode: "
                f"{num_heads} heads x {query_len_per_seq} queries per request exceed "
                f"its {_FP4_MLA_PACKED_MAX_M} rows, or {FP4_MLA_PACKED_Q_ENV}=0."
            )
        cutedsl_kernel = _fp4_mla_cutedsl_kernel_module(v_layout)
        QK_LOGICAL_DIM = cutedsl_kernel.QK_LOGICAL_DIM
        QK_SF_GROUPS = cutedsl_kernel.QK_SF_GROUPS
        SMEM_P4_V_N_PER_CTA = cutedsl_kernel.SMEM_P4_V_N_PER_CTA
        run_trtllm_fp4_mla_decode_page_native_from_raw = (
            cutedsl_kernel.run_trtllm_fp4_mla_decode_page_native_from_raw
        )

        # Keep general cases on the original path. This specialization uses
        # the prepacked-V mufu16 core and linear six-query MTP only.
        fold_queries = (
            not packed_rows_per_seq
            and num_heads == 6
            and query_len_per_seq == 6
            and num_gen_seqs == 1
            and helix_kv_bounds is None
            and softmax_stats_tensor is None
            and getattr(cutedsl_kernel, "SUPPORTS_FOLDED_QUERIES", False)
            and has_v_sidecar
            and getattr(metadata, "_fp4_mla_fold_q", True)
            and os.environ.get("TRTLLM_FP4_MLA_FOLD_Q", "1") != "0"
        )
        if fold_queries:
            from .fp4_mla_splitkv import select_split_count

            fold_queries = select_split_count(max_pages * metadata.page_size) > 1
        physical_heads = 128
        kernel_q = q_fp4
        kernel_q_sf = q_sf
        if not packed_rows_per_seq and num_heads < physical_heads and not fold_queries:
            kernel_q_storage, kernel_q_sf_storage, q_batch_capacity = _prepare_fp4_mla_q_buffers(
                metadata,
                num_queries,
                physical_heads,
                q.device,
            )
            active_q_rows = num_queries * physical_heads
            active_q_sf_bytes = _get_fp4_mla_swizzled_scale_size(
                active_q_rows,
                QK_LOGICAL_DIM,
            )
            kernel_q = kernel_q_storage[:active_q_rows]
            kernel_q_sf = kernel_q_sf_storage[:active_q_sf_bytes]
            _cutedsl_pad_q_and_sf_kernel[(num_queries, _ceil_div(QK_LOGICAL_DIM // 2, 64))](
                kernel_q,
                q_fp4,
                kernel_q_sf,
                q_sf,
                num_heads,
                output_heads=physical_heads,
                packed_dim=QK_LOGICAL_DIM // 2,
                block_bytes=64,
                sf_cols=QK_SF_GROUPS,
                sf_cols_per_byte_block=8,
            )

        if not has_v_sidecar:
            # Without a V^T sidecar (fused V, single copy) the decode reads V
            # from the canonical KV cache and uses the current layer V scales
            # directly. Keep a None placeholder so every launcher shares one
            # Python call site.
            core_v_packed = None
            core_v_sf = v_sf
            v_page_offset = 0
        else:
            v_packed = _get_cutedsl_persistent_v_packed_cache(
                metadata,
                local_layer,
                kv_cache,
                v_head_dim=kv_lora_rank,
                page_size=metadata.page_size,
                block_v=SMEM_P4_V_N_PER_CTA,
            )
            core_v_packed = _get_fp4_mla_v_packed_pool_base(metadata)
            if core_v_packed is None:
                raise RuntimeError("Persistent FP4 MLA V packing requires a stable full-pool base.")
            get_v_page_offset = getattr(
                metadata.kv_cache_manager, "get_mla_v_packed_page_offset", None
            )
            v_page_offset = (
                int(get_v_page_offset(local_layer))
                if callable(get_v_page_offset)
                else local_layer * kv_cache.shape[0]
            )
            page_bytes = kv_lora_rank * (metadata.page_size // 2)
            expected_layer_ptr = core_v_packed.data_ptr() + v_page_offset * page_bytes
            if expected_layer_ptr != v_packed.data_ptr():
                raise RuntimeError(
                    "Persistent FP4 MLA V-packed layer view does not match its "
                    "full-pool base and page offset."
                )

            v_sf_pool_base = _get_fp4_mla_v_scale_pool_base(metadata)
            if v_sf_pool_base is None:
                v_sf_pool_base = v_sf_pool.flatten(0, 1).view(torch.uint8)
                if v_sf_pool_base.data_ptr() != v_sf_pool.data_ptr():
                    raise RuntimeError(
                        "Persistent FP4 MLA V-scale pool must flatten without a copy."
                    )
            if (
                not isinstance(v_sf_pool_base, torch.Tensor)
                or v_sf_pool_base.dtype != torch.uint8
                or v_sf_pool_base.device != v_sf.device
                or v_sf_pool_base.ndim != 2
                or v_sf_pool_base.shape[1] != v_sf_pool.shape[-1]
                or not v_sf_pool_base.is_contiguous()
            ):
                raise RuntimeError(
                    "Persistent FP4 MLA V-scale pool base must be a contiguous "
                    "two-dimensional uint8 tensor with the configured page stride."
                )
            core_v_sf = v_sf_pool_base.view(torch.float8_e4m3fn)
            get_v_sf_page_offset = getattr(
                metadata.kv_cache_manager, "get_mla_v_scale_page_offset", None
            )
            v_sf_page_offset = (
                int(get_v_sf_page_offset(local_layer))
                if callable(get_v_sf_page_offset)
                else local_layer * kv_cache.shape[0]
            )
            if v_sf_page_offset != v_page_offset:
                raise RuntimeError(
                    "Persistent FP4 MLA V-packed and V-scale pools require "
                    "matching encoded layer offsets."
                )
            expected_v_sf_ptr = (
                core_v_sf.data_ptr()
                + v_sf_page_offset * v_sf_pool.stride(1) * v_sf_pool.element_size()
            )
            if expected_v_sf_ptr != v_sf.data_ptr():
                raise RuntimeError(
                    "Persistent FP4 MLA V-scale layer view does not match its "
                    "full-pool base and page offset."
                )

        if packed_rows_per_seq:
            _run_cutedsl_packed_decode(
                cutedsl_kernel,
                metadata,
                q_fp4,
                q_sf,
                kv_cache,
                sf_cache,
                core_v_packed,
                core_v_sf,
                global_scale,
                q_global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode[: num_gen_seqs + 1],
                kv_lens,
                output,
                num_heads=num_heads,
                query_len=query_len_per_seq,
                num_requests=num_gen_seqs,
                rows_per_seq=packed_rows_per_seq,
                sm_scale=float(sm_scale),
                v_page_offset=v_page_offset,
                helix_kv_bounds=helix_kv_bounds,
                softmax_stats_tensor=softmax_stats_tensor,
                plan_geometry=plan_geometry,
                single_copy_v=single_copy_v,
            )
            return

        from .fp4_mla_splitkv import run_fp4_mla_splitkv, select_split_count

        if fold_queries:
            from .fp4_mla_foldq import run_fp4_mla_foldq

            run_fp4_mla_foldq(
                cutedsl_kernel,
                metadata,
                q_fp4,
                q_sf,
                kv_cache,
                sf_cache,
                core_v_packed,
                core_v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode[: num_gen_seqs + 1],
                kv_lens,
                output,
                splits=select_split_count(max_pages * metadata.page_size),
                max_kv_len=max_pages * metadata.page_size,
                sm_scale=float(sm_scale),
                q_global_scale=q_global_scale,
                query_len_per_seq=query_len_per_seq,
                v_page_offset=v_page_offset,
            )
            return

        # Helix also needs per-query bounds and softmax stats from the native path.
        splits = (
            select_split_count(max_pages * metadata.page_size)
            if helix_kv_bounds is None and softmax_stats_tensor is None
            else 1
        )
        direct_split_output = splits > 1 and getattr(
            metadata, "_fp4_mla_splitkv_direct_output", True
        )
        kernel_output = output
        kernel_softmax_stats = None
        if softmax_stats_tensor is not None:
            kernel_softmax_stats = _ensure_workspace_tensor(
                metadata,
                "_fp4_mla_cutedsl_softmax_stats_buf",
                (2, num_queries, physical_heads),
                dtype=torch.float32,
                device=output.device,
            )
        if num_heads < physical_heads and not direct_split_output:
            kernel_output = _ensure_workspace_tensor(
                metadata,
                "_fp4_mla_cutedsl_output_buf",
                (q_batch_capacity, physical_heads, kv_lora_rank),
                dtype=output.dtype,
                device=output.device,
            )[:num_queries]

        if splits > 1:
            run_fp4_mla_splitkv(
                cutedsl_kernel,
                metadata,
                kernel_q,
                kernel_q_sf,
                kv_cache,
                sf_cache,
                core_v_packed,
                core_v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode[: num_gen_seqs + 1],
                kv_lens,
                kernel_output,
                splits=splits,
                max_kv_len=max_pages * metadata.page_size,
                sm_scale=float(sm_scale),
                q_global_scale=q_global_scale,
                query_len_per_seq=query_len_per_seq,
                v_page_offset=v_page_offset,
                q_batch_capacity=q_batch_capacity,
            )
        else:
            run_trtllm_fp4_mla_decode_page_native_from_raw(
                kernel_q,
                kernel_q_sf,
                kv_cache,
                sf_cache,
                core_v_packed,
                core_v_sf,
                global_scale,
                src_page_ids,
                metadata.paged_kv_indptr_decode[: num_gen_seqs + 1],
                kv_lens,
                kernel_output,
                max_kv_len=max_pages * metadata.page_size,
                sm_scale=float(sm_scale),
                num_heads=physical_heads,
                q_global_scale=q_global_scale,
                page_size=metadata.page_size,
                query_len_per_seq=query_len_per_seq,
                v_page_offset=v_page_offset,
                q_batch_capacity=q_batch_capacity,
                partition_runtime_valid_k=bool(getattr(metadata, "is_cuda_graph", False)),
                softmax_row_max=(None if kernel_softmax_stats is None else kernel_softmax_stats[0]),
                softmax_row_sum=(None if kernel_softmax_stats is None else kernel_softmax_stats[1]),
                helix_kv_bounds=helix_kv_bounds,
            )
        if kernel_output is not output:
            output.copy_(kernel_output[:, :num_heads])
        if kernel_softmax_stats is not None:
            softmax_stats_tensor[..., 0].copy_(kernel_softmax_stats[0, :, :num_heads])
            softmax_stats_tensor[..., 1].copy_(kernel_softmax_stats[1, :, :num_heads])
        return

    total_p_rows = num_queries * max_pages * num_heads
    p_fp4 = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_p_buf",
        (max(total_p_rows, 1), metadata.page_size // 2),
        dtype=torch.uint8,
        device=q.device,
    )[:total_p_rows]
    p_sf = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_p_sf_buf",
        (max(_get_fp4_mla_swizzled_scale_size(total_p_rows, metadata.page_size), 1),),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    stats_shape = (num_queries, num_heads)
    max_scores = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_max_buf",
        stats_shape,
        dtype=torch.float32,
        device=q.device,
    )
    denom = _ensure_workspace_tensor(
        metadata,
        "_fp4_mla_attention_denom_buf",
        stats_shape,
        dtype=torch.float32,
        device=q.device,
    )

    if backend != "triton":
        raise ValueError(
            f"Unsupported FP4 MLA attention backend '{backend}'. "
            f"Set {FP4_MLA_ATTENTION_BACKEND_ENV} to 'triton' or "
            f"'{_FP4_MLA_CUTEDSL_BACKEND}'."
        )

    # Self-contained public-Triton path: TMA-loaded QK + fused page-stats pack,
    # reduce-stats, prob-scale, and PV with an optional prepacked V cache.
    _run_triton_attention_decode(
        metadata=metadata,
        layer_idx=layer_idx,
        local_layer=local_layer,
        q_fp4=q_fp4,
        q_sf=q_sf.contiguous().view(-1),
        kv_cache=kv_cache,
        sf_cache=sf_cache,
        v_sf=v_sf,
        global_scale=global_scale,
        src_page_ids=src_page_ids,
        kv_lens=kv_lens,
        p_fp4=p_fp4,
        p_sf=p_sf,
        max_scores=max_scores,
        denom=denom,
        output=output,
        num_queries=num_queries,
        num_heads=num_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        q_residual_dim=q_residual_dim,
        query_len_per_seq=query_len_per_seq,
        max_pages=max_pages,
        sm_scale=float(sm_scale),
        q_global_scale=q_global_scale,
    )
