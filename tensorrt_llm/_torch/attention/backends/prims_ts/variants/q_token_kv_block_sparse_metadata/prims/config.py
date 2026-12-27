# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compile-time configuration and eligibility checks for NVFP4 QToken-KvBlock-Sparse kernels.

Defines the static kernel specialization (``Nvfp4PrimsConfig``), the shared-memory,
tensor-memory, and mbarrier layout constants shared by the 16-warp ``tcgen05``
kernel, and the eligibility/constructor entry points called from
``variants/decode/launch.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Softmax and TMEM layout constants
# ---------------------------------------------------------------------------

# Lazy online-softmax rescaling margin in log2 units (2^16 = 65,536). Skipping
# O rescaling when the running row max rises by less than this margin keeps
# BF16/FP32 products well within dynamic range while avoiding extra TMEM passes.
LAZY_REBASE_MARGIN_LOG2 = 16.0

# Masked-out attention logit sentinel (-FLT_MAX) used instead of -inf so
# exp2(score - row_max) produces zero without NaN when an entire row is masked.
NEG_INF_SCORE = -3.4028234663852886e38

# 512-column Blackwell TMEM partitioning:
#   cols   0..255 : FP32 output accumulator O (head_dim = 256)
#   cols 256..383 : QK score / in-place BF16 probability buffer S0 / P0
#   cols 384..511 : QK score / in-place BF16 probability buffer S1 / P1
TMEM_O_COL = 0
TMEM_S0_COL = 256
TMEM_S1_COL = 384
TMEM_TOTAL_COLS = 512

# ---------------------------------------------------------------------------
# Metadata SMEM region offsets (relative to cfg.smem_meta_offset, 2 KiB total)
# ---------------------------------------------------------------------------

# 36 x 8-byte mbarrier objects (288 B, 8-byte aligned).
META_MBAR_OFF = 0
# Allocated TMEM base column written by warp 0 and broadcast to all warps.
META_TMEM_OFF = 304
# 16-byte hardware CLC try_cancel response buffer.
META_CLC_OFF = 320
# 2-slot work ring (2 x 8 int32 words = 64 B) for persistent CLC lookahead.
META_WORK_OFF = 336
# 8 int32 words (32 B) storing the initial resolved work item for all warps.
META_INIT_WORK_OFF = 400
# 4 int32 words (16 B) used as CTA-wide epilogue completion/blend flags.
META_EPI_FLAG_OFF = 432

# ---------------------------------------------------------------------------
# Mbarrier indices inside META_MBAR_OFF (36 mbarriers total)
# ---------------------------------------------------------------------------

# Q staging pipeline (2 slots; 1 used on Q128 and non-persistent Q64).
MB_Q_FULL = 0
MB_Q_EMPTY = 2
# 3-stage raw NVFP4 K/V staging ring (TMA payload + HND scale gather4).
MB_RAW_FULL = 4
MB_RAW_EMPTY = 7
# 4-slot unified 32-KiB D128 K/V transform ring (3 active on Q128/persistent Q64).
MB_XF_FULL = 10
MB_XF_EMPTY = 14
# Double-buffered TMEM S0/S1 and in-place P0/P1 handoffs between MMA and WG0.
MB_S_FULL = 18
MB_P_FULL = 20
# PV completion and TMEM O availability barriers.
MB_PV_DONE = 22
MB_O_EMPTY = 24
# 2-slot persistent work ring between CLC scheduler (warp 15) and consumer warps.
MB_WORK_FULL = 25
MB_WORK_EMPTY = 27
# Hardware CLC cancel response barrier and throttled lookahead gate (t = n_tiles - 3).
MB_CLC = 29
MB_CLC_GO = 30
# Second-half (keys 64..127) P-streaming barriers for Q128 2x64 P streaming (2 slots).
MB_P_HI = 31
# Dedicated 3-stage mbarrier for asynchronous cp.async.cg NHD separate-scale loads.
MB_SF_FULL = 33
NUM_MBARS = 36

# Int32 stride of one work-ring entry:
# (route_idx, h_k, seq_len_kv, q_tok_off, q_len, is_valid, q1_req/tail_slot, q1_vis/split_id).
WORK_STRIDE_I32 = 8


@dataclass(frozen=True)
class Nvfp4PrimsConfig:
    """Compile-time parameters for one NVFP4 QToken-KvBlock-Sparse prims kernel.

    All fields are frozen compile-time constants consumed through
    ``cutlass.const_expr`` so unused layout, paging, and reduction branches are
    dead-code-eliminated at CuTe-DSL compile time.
    """

    # ------------------------------------------------------------------
    # Tile and head geometry
    # ------------------------------------------------------------------

    # Q tile height in rows (64 or 128) for tcgen05 KeepsMmaAb.
    tile_q: int
    # Number of query heads mapped to each KV head (e.g. 8 or 16).
    heads_q_per_kv: int
    # Number of physical KV heads in the cache.
    num_kv_heads: int
    # Number of adjacent query tokens grouped into one sparse route (1..16).
    group_size: int

    # ------------------------------------------------------------------
    # KV storage format and sparse metadata representation
    # ------------------------------------------------------------------

    # True for interleaved NVFP4 rows (144 B/token); False for separate payload
    # (128 B/token) and E4M3 scale tensors (16 B/token).
    interleaved_kv: bool
    # True when group_size == 1 resolves block IDs and causal tails directly
    # from indexer inputs without launching the C++ metadata kernel.
    is_direct_q1: bool
    # True when direct-G1 query_positions uses int64 instead of int32.
    pos_is_i64: bool
    # True for G = 2..8 query-major uint32 membership bitmasks; False for
    # page-major multi-plane bitmasks (G = 16).
    query_major_memberships: bool
    # Number of 8-query membership planes emitted by the metadata kernel (1 for G <= 8, 2 for G = 16).
    membership_planes: int

    # ------------------------------------------------------------------
    # Scheduling, split-KV, and PDL policy
    # ------------------------------------------------------------------

    # True to run the hardware CLC persistent work scheduler across routes.
    use_persistent: bool
    # True when longest-first route ordering is stored after seq_lens_kv.
    use_route_order: bool
    # True to partition each route across runtime_splits CTAs and reduce internally.
    use_split_kv: bool
    # True to wait on programmatic dependent launch (PDL) from metadata.
    use_pdl: bool
    # Head span encoded into head-aware flat HND rows locators (1 or num_kv_heads).
    flat_locator_heads: int

    # ------------------------------------------------------------------
    # Optional layout, storage-page, and wave-balancing specializations
    # ------------------------------------------------------------------

    # Streaming multiprocessor count of the target GPU (used for wave-aware Tail-64
    # and 1-wave adaptive water-filling budgets).
    sm_count: int = 152
    # Physical KV storage page size in tokens; any positive multiple of kv_block_size = 4
    # (power-of-two pages 16/32/64/128 use bitshifts; hybrid pages such as 1088/3744 use
    # compile-time constant integer division lowered to reciprocal multiply).
    storage_page_size: int = 128
    # False for compact HND KV caches (2-D TMA gather4); True for transposed compact NHD
    # KV caches (3-D TMA payload + async cp.async.cg scale staging for sep).
    is_nhd_kv: bool = False
    # True for fixed-shape G = 1 launches (packed_query=False, fixed_query_len >= 1) where
    # token_to_request is None and query_positions holds per-request KV seq_lens.
    is_fixed_q1: bool = False
    # True for packed-query direct G = 1 launches (use_variable_seqlens_q=True) where
    # each route reads its query row and length from qo_indptr.
    is_packed_q1: bool = False
    # True when launch-time wave analysis enables Tail-64 2-Split on the final 64 routes
    # of a multi-wave persistent Q64/Q128 launch to eliminate wave-tail quantization.
    enable_tail_split: bool = False
    # True when launch-time policy enables 1-wave SM-wide on-GPU minimax water-filling
    # split-KV on interleaved-rows launches with num_routes * num_kv_heads == 64.
    enable_adaptive_wf: bool = False
    # True for the dynamic Cluster-DSMEM split-KV specialization (launched with
    # runtime cluster=(runtime_splits, 1, 1) for all S in {2..8, 16}).
    use_cluster_dsmem: bool = False

    @property
    def subpages_per_page(self) -> int:
        """Number of 4-token sparse fragments contained in one physical storage page."""
        return self.storage_page_size // 4

    @property
    def is_pow2_subpages(self) -> bool:
        """Whether ``subpages_per_page`` is a power of two and decodes via bitshifts."""
        sp = self.storage_page_size // 4
        return sp > 0 and (sp & (sp - 1)) == 0

    @property
    def subpage_shift(self) -> int:
        """Bit-shift count for power-of-two ``subpages_per_page`` locator division."""
        return (self.storage_page_size // 4).bit_length() - 1

    @property
    def subpage_mask(self) -> int:
        """Bitmask for power-of-two ``subpages_per_page`` subpage remainder."""
        return (self.storage_page_size // 4) - 1

    @property
    def use_adaptive_wf(self) -> bool:
        """Whether on-GPU 1-wave minimax water-filling split-KV is active."""
        return (
            self.enable_adaptive_wf
            and self.use_split_kv
            and (not self.use_persistent)
            and (not self.is_direct_q1)
        )

    @property
    def use_cluster_dsmem_reduce(self) -> bool:
        """Whether split-KV partials are reduced across the CTA cluster via DSMEM."""
        return (
            self.use_cluster_dsmem
            and self.use_split_kv
            and (not self.use_persistent)
            and (not self.use_adaptive_wf)
        )

    @property
    def use_fused_split_reduce(self) -> bool:
        """Whether split-KV reduction completes inside the attention kernel without reduction.py."""
        return (
            self.use_cluster_dsmem_reduce
            or self.use_adaptive_wf
            or (self.use_split_kv and (not self.use_persistent))
        )

    @property
    def use_3warp_sep_loader(self) -> bool:
        """Whether warp 15 offloads HND separate-scale gather4 TMAs from warps 13 and 14.

        Used on non-persistent HND separate-scale launches where warp 15 is not
        running CLC scheduling; NHD separate scales instead load asynchronously
        via warp-wide ``cp.async.cg`` inside warps 13 and 14.
        """
        return (
            (not self.interleaved_kv)
            and (not self.is_nhd_kv)
            and (not self.use_persistent)
            and (self.use_split_kv or not self.is_direct_q1)
        )

    @property
    def use_tail_split(self) -> bool:
        """Whether Tail-64 2-Split is active on the final 64 persistent routes."""
        return (
            self.enable_tail_split
            and self.use_persistent
            and (not self.use_split_kv)
            and (not self.is_direct_q1)
            and (self.tile_q in (64, 128))
        )

    @property
    def num_q_stages(self) -> int:
        """Number of Q SMEM pipeline stages (double-buffered on persistent Q64)."""
        return 2 if (self.tile_q == 64 and self.use_persistent) else 1

    @property
    def num_xf_stages(self) -> int:
        """Number of 32-KiB D128 transformed K/V SMEM stages (4 on static Q64, 3 otherwise)."""
        return 4 if (self.tile_q == 64 and not self.use_persistent) else 3

    @property
    def num_raw_stages(self) -> int:
        """Number of raw NVFP4 K/V staging buffers in the loader-to-transform ring."""
        return 3

    @property
    def q_tma_tokens(self) -> int:
        """Number of Q token rows staged per route (``tile_q // heads_q_per_kv``)."""
        return min(self.group_size, self.tile_q // self.heads_q_per_kv)

    @property
    def q_stage_bytes(self) -> int:
        """Byte size of one Q SMEM stage (4 slabs of ``tile_q x 64`` BF16)."""
        return self.tile_q * 256 * 2

    @property
    def q_tma_tx_bytes(self) -> int:
        """Exact TMA transaction bytes transferred for one Q stage."""
        return 4 * self.q_tma_tokens * self.heads_q_per_kv * 64 * 2

    @property
    def raw_tma_tx_bytes(self) -> int:
        """Exact TMA transaction bytes for one full 128-token raw NVFP4 KV tile."""
        return 128 * 144

    @property
    def raw_stage_bytes(self) -> int:
        """Byte stride of one raw NVFP4 SMEM stage.

        HND and NHD separate-scale tiles pack tightly into 18,432 B (128 x 144 B).
        NHD interleaved rows pad each 576-B 4-token fragment slot to 640 B
        (32 x 640 = 20,480 B) to satisfy SM103 3-D TMA 128-byte SMEM alignment.
        """
        return 20480 if (self.is_nhd_kv and self.interleaved_kv) else (128 * 144)

    @property
    def xf_stage_bytes(self) -> int:
        """Byte size of one D128 half-stage (2 SW128 slabs of 128 x 64 BF16 = 32 KiB)."""
        return 32768

    @property
    def smem_q_offset(self) -> int:
        """Byte offset of the Q SMEM buffer inside dynamic shared memory."""
        return 0

    @property
    def smem_xf_offset(self) -> int:
        """Byte offset of the transformed K/V SW128 ring inside dynamic shared memory."""
        return self.smem_q_offset + self.num_q_stages * self.q_stage_bytes

    @property
    def smem_raw_offset(self) -> int:
        """Byte offset of the raw NVFP4 K/V ring inside dynamic shared memory."""
        return self.smem_xf_offset + self.num_xf_stages * self.xf_stage_bytes

    @property
    def smem_meta_offset(self) -> int:
        """Byte offset of the 2-KiB mbarrier/CLC/work-ring metadata region."""
        return self.smem_raw_offset + self.num_raw_stages * self.raw_stage_bytes

    @property
    def total_smem_bytes(self) -> int:
        """Total CTA shared-memory footprint in bytes (fits within 227 KiB on SM100/SM103)."""
        return self.smem_meta_offset + 2048


def supports_nvfp4_prims(
    compile_spec: Any,
    cfg: Any,
) -> bool:
    """Return whether ``compile_spec`` and ``cfg`` are eligible for the direct NVFP4 prims backend.

    Checks static dtype, head-dim, sparse-block, storage-page, layout, target
    toolkit, and optional-feature constraints. Any unsupported configuration
    returns False so ``variants/decode/launch.py`` falls back to the
    task-scheduled decode kernel.
    """
    from ...decode.kernel.device.kv_transform import has_direct_bf16_fp4_fp8_cvt

    if not has_direct_bf16_fp4_fp8_cvt():
        return False
    heads_q_per_kv = compile_spec.num_qo_heads // compile_spec.num_kv_heads
    if not (
        cfg.use_q_token_kv_block_sparse_route
        and cfg.uses_keeps_transformed_kv
        and compile_spec.q_dtype_key == "bfloat16"
        and compile_spec.k_dtype_key == "float4_e2m1fn"
        and compile_spec.v_dtype_key == "float4_e2m1fn"
        and compile_spec.out_dtype_key == "bfloat16"
        and compile_spec.head_dim == 256
        and compile_spec.page_size == 4
        and compile_spec.q_token_sparse_block_size == 4
        and cfg.effective_storage_tokens_per_page >= 4
        and cfg.effective_storage_tokens_per_page % 4 == 0
        and cfg.tile_size_q in (64, 128)
        and 1 <= heads_q_per_kv <= cfg.tile_size_q
        and cfg.tile_size_kv == 128
        and cfg.shares_sparse_pattern
        and compile_spec.kv_cache_layout in ("HND", "NHD")
        and not cfg.use_attention_sinks
        and cfg.lse_mode == "none"
        and not cfg.use_sliding_window_causal
        and not compile_spec.scale_types[0]
        and not compile_spec.scale_types[1]
        and not cfg.use_cluster_smem_reduction
    ):
        return False
    if cfg.use_split_kv and (
        not cfg.use_separate_reduction_kernel
        or cfg.use_persistent_scheduler
        or cfg.splits_kv > 32
    ):
        return False
    dq1 = compile_spec.direct_q1_spec
    if dq1 is not None:
        if (
            dq1.kv_block_size != 4
            or not dq1.count_current_block_in_topk
            or cfg.tile_size_q != 64
        ):
            return False
    elif not cfg.use_variable_seqlens_q:
        return False
    if (
        compile_spec.kv_cache_layout == "HND"
        and not cfg.use_nvfp4_interleaved_kv
        and cfg.flat_nvfp4_scale_num_heads == 0
    ):
        return False
    return True


def make_nvfp4_prims_config(compile_spec: Any, cfg: Any) -> Nvfp4PrimsConfig:
    """Build an ``Nvfp4PrimsConfig`` from a validated ``DecodeCompileSpec`` and ``FmhaDecodeConfig``."""
    import torch

    from flashinfer.utils import get_device_sm_count

    dq1 = compile_spec.direct_q1_spec
    heads_q_per_kv = compile_spec.num_qo_heads // compile_spec.num_kv_heads
    sm_count = int(get_device_sm_count(torch.device("cuda", compile_spec.device_index)))
    return Nvfp4PrimsConfig(
        tile_q=int(cfg.tile_size_q),
        heads_q_per_kv=int(heads_q_per_kv),
        num_kv_heads=int(compile_spec.num_kv_heads),
        group_size=1
        if dq1 is not None
        else int(cfg.tile_size_q) // int(heads_q_per_kv),
        interleaved_kv=bool(cfg.use_nvfp4_interleaved_kv),
        is_direct_q1=dq1 is not None,
        pos_is_i64=dq1 is not None and dq1.position_dtype_key == "int64",
        query_major_memberships=bool(cfg.query_major_memberships),
        membership_planes=int(cfg.page_membership_planes),
        use_persistent=bool(cfg.use_persistent_scheduler),
        use_route_order=bool(cfg.balanced_scheduler),
        use_split_kv=bool(cfg.use_split_kv),
        use_pdl=bool(cfg.use_pdl),
        flat_locator_heads=(
            int(cfg.flat_native_kv_num_heads) if cfg.use_flat_native_kv_tma else 1
        ),
        sm_count=sm_count,
        storage_page_size=int(cfg.effective_storage_tokens_per_page),
        is_nhd_kv=(
            compile_spec.kv_cache_layout == "NHD" and int(compile_spec.num_kv_heads) > 1
        ),
        is_fixed_q1=(dq1 is not None and bool(dq1.fixed_query_layout)),
        is_packed_q1=(dq1 is not None and bool(cfg.use_variable_seqlens_q)),
    )
