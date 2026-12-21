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

"""FMHA TS context/prefill kernels.

This file is the unified context-kernel implementation for both query-paired
FMHA and head-paired GQA/sliding-window prefill. The query-paired path maps one
CTA work tile to two consecutive 128-token Q tiles for the same batch and Q
head. With a short left sliding window, those consecutive sequence ranges can
touch three K/V tile ranges. The head-paired path maps one CTA work tile to two
same-sequence-index Q tiles from different Q heads sharing one K/V head, which
keeps each tile to two K/V ranges and enables the left-window case.

Resources are programming-model constructs associated with physical buffers. Each
resource owns the pipeline state that guards concurrent producer and consumer
uses, and defines the programmer work for writing to or reading from that
resource. Tasks describe the schedule order of those work calls for each warp
role. The kernel builder connects the resulting resource graph so the TS
verifier can check producer and consumer ordering.

Schedule phase terms follow TS schedule-builder naming. HEAD is the one-time
schedule before the repeated K/V tile loop, LOOP is the repeated K/V tile body,
and TAIL is the one-time cleanup and drain after LOOP exits.

VC-Attention is the low-bit attention recipe of Li et al. 2026, arXiv
2609.15810, value smoothing with a softmax cast. Names with the ``vc`` prefix
belong to its recipes: QK16 keeps bf16 Q and K, QK8 adds centred, Hadamard
rotated E4M3 Q and K with block scales, and both store E4M3 V as residuals
around each 128-token tile mean, which the kernel restores inside the online
softmax.

Feature Support Matrix:

  | Feature          | Support                                                                                       |
  |------------------|-----------------------------------------------------------------------------------------------|
  | Workload         | Context (prefill)                                                                             |
  | Head-paired mode | Optional under GQA; auto-enabled for GQA with any positive left window                         |
  | Paged KV         | Page size 16/32/64/128; fp16/bf16/e4m3; scheduler mode is selected internally                   |
  | Variable seqlen  | Supported through flattened tensors + `cum_seqlen_*`                                          |
  | dtype            | fp16/bf16/e4m3 Q/K/V/O, fp32 QK and PV accumulation                                           |
  | Masking          | non-causal and causal; causal left sliding window uses head-paired mode                       |
  | head dimension   | QK/V=128/128, 192/128, and 256/256                                                                                |
  | `S_q` / `S_kv`   | Query-paired causal requires `S_q <= S_kv`; arbitrary positive tails are supported             |
  | GQA              | Must satisfy `h_q % h_kv == 0`; causal GQA can use head-paired scheduling                    |
  | Sliding window   | `mask_type="causal", window_left=N`; left window only                                        |
  | Scheduler modes  | Query-paired: static CTAs, persistent, CLC; head-paired: persistent, CLC                      |

ASCII Flow Chart:

  Legend
    +----------+  TS resource
    --Task-->    task-owned action
    0/1          two peer resource instances

                    +----------+
                    | GmemQKV  |
                    | Q/K/V    |
                    +-+--+-----+
                      |  |
         +------------+  |
         |               |  LoadTask: TMA Q and TMA K/V
         v               v
   +-----+----+      +--------+      +-----------------+
   | SmemQ    |      | SmemKV |      | TmemStatsDone0/1|
   +-----+----+      +---+----+      +-----+-----------+
         |               |                 |
         +---------------+-----------------+
                         |
                         +---------------- KV loop -----------------+
                         |                                          |
                         | MmaTask BMM1: SmemQ + SmemKV.K -> S,     |
                         | waiting TmemStatsDone0/1 before S overwrites   |
                         | aliased stats columns.                   |
                         v                                          |
                   +-----+------+                                   |
                   | TmemSP0/1  | ---Softmax0/1Task: S -> P, stats--+--+
                   | S then P   |                                      |
                   +-----+------+                                      v
                         |                                       +--------------+
                         | MmaTask BMM2: wait P from the         | TmemStats0/1 |
                         | same TmemSP0/1 + SmemKV.V -> O        +--------------+
                         v                                             |
                   +-----+------+ <--- CorrectionTask: stats + O ------+
                   | TmemO      |      rescale O in-place           ^
                   +-----+------+                                   |
                         |                                          |
                         | CorrectionTask release frees TmemO       |
                         | before next BMM1 writes S in TmemSP.     |
                         +------------------------------------------+
                         |
                         | CorrectionTask tail
                         v
                   +-----+----+
                   | SmemO0/1 |
                   +-----+----+
                         |
                         | EpilogueTask: TMA store
                         v
                   +-----+----+
                   | GmemO0/1 |
                   +----------+

In the illustrated D128 schedule, P readiness is the TmemSP0/1 pipeline state:
Softmax0/1Task stores P and releases the S/P slot, then MmaTask re-acquires the
same slot for BMM2. Staged D256 instead has a separate TmemPResource handoff so
next-tile QK can overlap previous-tile PV. CorrectionTask releases each TmemO
stage after rescaling it.

TmemStats0/1 in the diagram are TmemStatsResource instances. They store the
correction statistics old_row_max, row_max, row_sum, and pad.

The optional WorkQueue is scheduler state, not Q/K/V/O dataflow. Persistent
tasks consume it to select work tiles; static hardware scheduling omits it.

Default D128 tasks and warp ownership (D256 uses the staged 12-warp layout
described by ``FmhaConfig``):
  Softmax0Task   warps 0-3    softmax on S0 -> P0, produce stats0
  Softmax1Task   warps 4-7    softmax on S1 -> P1, produce stats1
  CorrectionTask warps 8-11   rescale O using correction stats
  MmaTask        warp 12      Q*K and P*V tcgen05 MMA
  LoadTask       warp 13      TMA loads Q/K/V
  EpilogueTask   warp 14      TMA stores O
  PaddingTask    warp 15      warp-group register participation

Entry points:
  - build_fmha_task_manager() -- constructs and validates the runtime task graph
  - fmha_ts_kernel()         -- @cute.kernel, the GPU kernel
  - FmhaTs                   -- class with @cute.jit __call__ and kernel
"""

import warnings
from typing import Tuple

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cuda.bindings import driver as cuda_drv
from cutlass import Float32, Int32
from ....device.tensor_map import create_tensor_map_ragged_from_tensor
from ....device.quant_output import quant_output_format

from cutlass.experimental.task_scheduling.memory import (
    SmemAllocation,
    SmemAllocator,
    TmemAllocator,
)
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    PipelineConfig,
    SignalingThreads,
    TileSchedulerConfig,
    WorkQueue,
)
from cutlass.experimental.task_scheduling.task import Task
from cutlass.experimental.task_scheduling.task_manager import TaskManager

from .device.common import SUPPORTED_CONTEXT_PAGE_SIZES, MX_SCALE_TILE_BYTES
from .config import FmhaConfig
from .resources.gmem_o import GmemOResource
from .resources.gmem_qkv import GmemQKVResource
from .resources.sync import (
    S0S1SequenceResource,
    TmemStatsDoneResource,
    TmemPPrefixReadyResource,
)
from .resources.smem_kv import SmemKVResource, SmemPageOffsetsKvResource
from .resources.smem_o import SmemOResource
from .resources.smem_sage_k_scales import SmemSageKScalesResource
from .resources.smem_q import SmemQResource
from .resources.tmem_o import TmemOResource
from .resources.tmem_p import TmemPResource
from .resources.smem_p import SmemPResource
from .resources.tmem_sp import TmemSPResource
from .resources.tmem_stats import TmemStatsResource
from ...vc_attention import vc_mean_operand_shape
from .resources.smem_mu import SmemMuResource
from .device.sage_scales import validate_context_sage_layout
from ...sage.layout import SageScaleLayout
from ...sage.modes import SageKTransport
from .tasks.common import PackedContextWorkQueue
from .tasks.correction import create_correction_task
from .tasks.epilogue import create_epilogue_task
from .tasks.load import create_kv_transform_task, create_load_task
from .tasks.mma import create_mma_task
from .tasks.scheduler import create_padding_task, create_scheduler_task
from .tasks.page_offsets import create_page_offsets_task
from .tasks.softmax import create_softmax_task


from cutlass.experimental import primitives as prims
from .domains import DomainKwargs, select_fmha_domain_policy, writes_empty_dense_lse


Q_ROW_SMEM_ALIGNMENT_BYTES = 128
PIPELINE_BARRIER_BYTES_PER_STAGE = 2 * cutlass.Int64.width // 8


# Dense work traverses the full K domain for every Q tile, so its persistent
# mainloop keeps more registers on the load/MMA/epilogue/scheduler warpgroup.
# Causal work has a triangular, request-local K domain and retains the
# softmax/correction-heavy allocation. Both policies consume the same complete
# CTA register budget across the 8/4/4 participating warps; neither depends on
# batch size, sequence length, head count, layout, or a measured crossover.
EARLY_TILE_SUM_DENSE_REGISTER_BUDGET = (176, 80, 80)
EARLY_TILE_SUM_CAUSAL_REGISTER_BUDGET = (184, 88, 56)

# Lazy-correction margin for BF16 V. cuDNN and FA4 use 8.
CORR_SKIP_THRESHOLD_LOG2 = 8.0


class FmhaTs:
    """Warp-specialised persistent FMHA kernel using the TS framework.

    Usage::

        fmha = FmhaTs(qk_acc_dtype=Float32, pv_acc_dtype=Float32,
                        mma_tiler_mn=(128, 128))
        fmha(q_cute, k_cute, v_cute, o_cute, stream)

    Parameters
    ----------
    qk_acc_dtype : type, optional
        Accumulator dtype for QK GEMM (default: Float32).
    pv_acc_dtype : type, optional
        Accumulator dtype for PV GEMM (default: Float32).
    in_qk_dtype : type, optional
        Input tensor dtype for Q and K (default: Float16). Float8E8M0FNU selects
        MXFP8 Q and K, E4M3 data with one E8M0 scale per 32 channels.
    in_k_dtype : type, optional
        Physical K input dtype. Defaults to the Q data dtype.
    in_pv_dtype : type, optional
        Input tensor dtype for V (default: Float16).
    out_dtype : type, optional
        Output tensor dtype for O (default: Float16).
    out_sf_dtype : type, optional
        Block-scale dtype of a quantized output (``device/quant_output.py``;
        Float8E8M0FNU with Float8E4M3FN O is MXFP8), written to the ``o_sf``
        launch operand. None (default) stores a plain O.
    mma_tiler_mn : Tuple[int, int], optional
        MMA tile shape (M, N) (default: (128, 128)).
    d : int, optional
        Q/K head dimension (default: 128).
    d_v : int, optional
        Value/output head dimension, defaulting to d. Asymmetric support is
        limited to separate contiguous QK=192, V=128.
    is_persistent : bool, optional
        Use persistent scheduling (default: True).
    is_causal : bool, optional
        Enable causal masking (default: False).
    balance_causal_workload : bool, optional
        Use TRT-style causal workload balancing: head_batch_seq logical tile
        order with reversed Q sequence tiles. Paired causal CLC schedules
        enable this automatically; setting the flag also requests it for other
        causal scheduler topologies.
    is_clc_dynamic : bool, optional
        Use CLC dynamic persistent scheduling (default: False).
        Requires ``is_persistent=True``.
    h_r : int, optional
        Number of GQA head repeats (default: 1). Head-paired mode requires
        grouped-query attention with an even repeat count.
    enable_skip_correction : bool, optional
        Enable skip-correction for softmax rescaling (default: True).
    uses_ldtm_stat : bool, optional
        Use ``tcgen05.ld.red.max`` (LDTM.STAT) to fuse the per-chunk row_max
        into the TMEM S load on the non-masked path (default: False). The
        context runner enables this by default on SM103 (B300) and SM107
        (Rubin).
    kv_ring_stages : int, optional
        K/V ring depth. Zero derives the depth from the shared-memory budget.
    umma_fp8_k64 : bool, optional
        Issue the fp8 PV UMMAs with K=64 per instruction.
    two_cta_umma : bool, optional
        Issue the QK and PV UMMAs in ``cta_group::2`` across a 2-CTA cluster, each
        CTA staging half of every K/V tile. Dense contiguous clusters pair Q-row
        tiles. Paged mixed causal clusters pair Q heads in the same KV group.
    use_paged_kv : bool, optional
        Read K/V from a physical page pool through a fixed block table.
    num_tokens_per_page : int, optional
        Number of K/V tokens stored in each physical page (default: 32).
    max_kv_len : int, optional
        Planned upper bound for each request's K/V length. Paged kernels derive
        their static page and tile capacity from this bound (default: 1).
    causal_single_kv_tile : bool, optional
        Use the fixed causal one-K/V-tile task domains. The context runner
        enables this only for query-paired, fixed-length inputs whose K/V
        extent fits one 128-token tile (default: False).
    use_blackwell_tma_oob_workaround : bool, optional
        Use conservative OOB address generation for ragged Q tensor maps.
        Enable only for a Blackwell execution device (default: False).
    enable_pdl : bool, optional
        Launch with programmatic dependent launch (PDL): every CTA waits for
        the preceding grid before it reads global memory and releases the
        dependent grid once its TMEM is deallocated (default: False).
    """

    def __init__(
        self,
        qk_acc_dtype: type | None = None,
        pv_acc_dtype: type | None = None,
        in_qk_dtype: type | None = None,
        in_pv_dtype: type | None = None,
        out_dtype: type | None = None,
        mma_tiler_mn: Tuple[int, int] = (128, 128),
        d: int = 128,
        is_persistent: bool = True,
        is_causal: bool = False,
        balance_causal_workload: bool = False,
        is_clc_dynamic: bool = False,
        head_paired: bool = False,
        window_size_left: int = 0,
        has_variable_window: bool = False,
        h_r: int = 1,
        enable_skip_correction: bool = True,
        uses_ldtm_stat: bool = False,
        in_k_dtype: type | None = None,
        fp8_psmem_early_token: bool = False,
        d192_p_in_smem: bool = False,
        kv_ring_stages: int = 0,
        umma_fp8_k64: bool = False,
        umma_fp8_k64_qk: bool = False,
        ldtm_stat_scalar_chunks: bool = False,
        p_smem_fp8_cadence: bool = False,
        two_cta_umma: bool = False,
        use_paged_kv: bool = False,
        num_tokens_per_page: int = 32,
        max_kv_len: int | None = 1,
        causal_single_kv_tile: bool = False,
        exhaustive_deadlock_race_check: bool | None = None,
        d_v: int | None = None,
        vc_attention: str | None = None,
        use_blackwell_tma_oob_workaround: bool = False,
        sage_scale_layout: SageScaleLayout | None = None,
        out_sf_dtype: type | None = None,
        enable_pdl: bool = False,
    ) -> None:
        """Initialize mode-specific tiling, dtype, and schedule configuration."""
        q_dtype = in_qk_dtype or cutlass.Float16
        # MXFP8 Q/K names the E8M0 scale dtype. The operands are E4M3.
        if in_qk_dtype == cutlass.Float8E8M0FNU:
            q_dtype = cutlass.Float8E4M3FN

        cfg = FmhaConfig(
            q_dtype=q_dtype,
            k_dtype=in_k_dtype or q_dtype,
            v_dtype=in_pv_dtype or cutlass.Float16,
        )
        if cfg.k_dtype != cfg.q_dtype and not cfg.is_mixed_precision_kv:
            raise ValueError(
                "Unsupported input dtype combination for native context K/V conversion"
            )
        two_cta_mixed = two_cta_umma and cfg.is_mixed_precision_kv
        head_paired = resolve_head_paired_mode(
            head_paired=head_paired,
            is_causal=is_causal,
            window_size_left=window_size_left,
            clusters_query_heads=two_cta_mixed,
        )
        if causal_single_kv_tile and (not is_causal or head_paired):
            raise ValueError(
                "causal_single_kv_tile requires query-paired causal attention"
            )
        if causal_single_kv_tile and use_paged_kv:
            raise ValueError(
                "causal_single_kv_tile requires fixed contiguous K/V storage"
            )
        if is_clc_dynamic and not is_persistent:
            raise ValueError("CLC dynamic scheduling requires persistent mode")
        if head_paired and not is_persistent:
            raise ValueError("Head-paired scheduling requires persistent mode")
        if has_variable_window and (is_causal or window_size_left > 0):
            raise ValueError(
                "VariableWindow bounds replace causal and sliding-window masks"
            )
        if has_variable_window and use_paged_kv:
            raise NotImplementedError(
                "variable-window masking is not supported for paged context"
            )
        validate_head_paired_head_ratio(head_paired=head_paired, h_r=h_r)
        if use_paged_kv:
            if num_tokens_per_page not in SUPPORTED_CONTEXT_PAGE_SIZES:
                raise ValueError(
                    "paged context requires num_tokens_per_page in "
                    f"{SUPPORTED_CONTEXT_PAGE_SIZES}; got "
                    f"{num_tokens_per_page}"
                )
            if max_kv_len is not None and max_kv_len < 1:
                raise ValueError(
                    f"max_kv_len must be >= 1 for paged context, got {max_kv_len}"
                )
        self.is_persistent = is_persistent
        self.is_causal = is_causal
        self.is_clc_dynamic = is_clc_dynamic
        self.exhaustive_deadlock_race_check = exhaustive_deadlock_race_check
        self.use_blackwell_tma_oob_workaround = use_blackwell_tma_oob_workaround

        o_dtype = out_dtype or cutlass.Float16
        # Reject unsupported (data, scale) pairs before choosing tiles.
        quant_output_format(o_dtype, out_sf_dtype)

        # Validate the logical Q/K and V head dimensions before choosing tiles.
        d_v = d if d_v is None else d_v
        if d_v != d and (d, d_v) != (192, 128):
            raise ValueError("asymmetric context requires QK=192 and V=128")
        if (d, d_v) == (192, 128) and (head_paired or use_paged_kv):
            raise NotImplementedError(
                "192/128 requires contiguous query-paired context"
            )
        # Round the MMA extent to the next power of two, with a 64-wide minimum.
        # Global Q/K rows stay compact; TMA zero-fills partial shared tiles.
        padded_d = 1 << (max(d, 64) - 1).bit_length()
        if cfg.is_fp8_q_nvfp4_kv and not (
            use_paged_kv
            and d == d_v
            and mma_tiler_mn == (128, 128)
            and (
                (
                    d == 128
                    and not two_cta_umma
                    and head_paired == (window_size_left > 0)
                )
                or (two_cta_mixed and not head_paired and d == 256)
            )
        ):
            raise ValueError(
                "NVFP4 context requires 128x128 tiles and a supported D128 or D256 conversion schedule"
            )
        v_dtype = cfg.v_mma_dtype
        cfg.logical_head_dim_qk = d
        cfg.out_sf_dtype = out_sf_dtype
        cfg.enable_pdl = enable_pdl
        if two_cta_umma and (use_paged_kv or cfg.is_mixed_precision_kv):
            if not (
                (cfg.is_bf16_q_fp8_kv or (cfg.is_fp8_q_nvfp4_kv and d == 256))
                and (is_causal or not use_paged_kv or cfg.is_fp8_q_nvfp4_kv)
                and (
                    not is_persistent
                    or (
                        cfg.is_bf16_q_fp8_kv
                        and use_paged_kv
                        and window_size_left > 0
                        and not is_clc_dynamic
                    )
                )
                and not head_paired
                and h_r % 2 == 0
                and d == d_v
                and d in (128, 256)
                and mma_tiler_mn == (128, 128)
                and (not use_paged_kv or 2 * num_tokens_per_page <= mma_tiler_mn[1])
                and not has_variable_window
            ):
                raise ValueError(
                    "Two-CTA mixed context requires 128x128 tiles and pairs of Q heads sharing one KV head; paged BF16 Q also requires causal masking"
                )
        elif two_cta_umma and (
            is_persistent
            or is_causal
            or has_variable_window
            or head_paired
            or d not in (128, 256)
            or d_v != d
            or q_dtype.width not in (8, 16)
            or q_dtype == cutlass.Int8
        ):
            raise ValueError(
                "two-CTA UMMA requires non-persistent dense contiguous query-paired context "
                "with 16-bit or E4M3 QK"
            )
        cfg.two_cta_umma = two_cta_umma
        if two_cta_umma:
            cfg.cluster_shape_mn = (2, 1)
        cfg.vc_attention = vc_attention
        self.cfg = cfg
        self.runtime_dense_tail = False
        # Compact Q and staged O fit two resident query tiles plus the K/V
        # ring. Pairing overlaps the two softmax groups with MMA work.
        paired_mla = (d, d_v) == (192, 128) and not has_variable_window
        # A sliding-window cluster gives both CTAs the same 128-row Q tile
        # origin for the first KV tile and the two-sided softmax mask.
        if (d > 128 and not paired_mla) or (two_cta_mixed and window_size_left > 0):
            cfg.num_qkv_instances = 1
        cfg.use_paged_kv = use_paged_kv
        # Keep correction statistics disjoint from the S/P TMEM columns for
        # every scheduler. Non-persistent single-instance schedules can also
        # overwrite aliased statistics before correction consumes them.
        cfg.stats_via_smem = True
        cfg.fuse_epilogue_into_correction = cfg.single_qkv_instance
        cfg.num_tokens_per_page = num_tokens_per_page
        cfg.max_num_pages_per_seq_kv = (
            0
            if max_kv_len is None
            else (max_kv_len + num_tokens_per_page - 1) // num_tokens_per_page
        )
        cfg.causal_single_kv_tile = causal_single_kv_tile
        # FP16/BF16 causal attention retains the default 192/96/32
        # softmax/correction/auxiliary split. Other topologies start from
        # 184/88/56; the paired D128 early-sum policy is rebalanced below.
        # Every selected split totals 2048 registers across the 16 warps.
        if not (is_causal and q_dtype.width == 16):
            cfg.num_regs_softmax = 184
            cfg.num_regs_correction = 88
            cfg.num_regs_other = 56
        cfg.enable_skip_correction = enable_skip_correction
        # VC-Attention skips no correction. The skip keeps a stale row max,
        # under which a larger score codes past VC_EXPCAST_CODE_BIAS and out of
        # the E4M3 range. The exact per-tile max keeps every code at or below it.
        # E4M3 V skips none either. A stale row max lets P reach 2^threshold, so
        # P can only be scaled by 1 before the E4M3 cast and every P below 2^-10
        # rounds to zero while the row sum still counts it. The exact max keeps
        # P at or below 1, scaled by 448, which holds P down to 2^-18.
        if enable_skip_correction and not cfg.vc_attention and v_dtype.width == 16:
            cfg.corr_skip_threshold_log2 = CORR_SKIP_THRESHOLD_LOG2
        cfg.uses_ldtm_stat = uses_ldtm_stat
        cfg.fp8_psmem_early_token = fp8_psmem_early_token or cfg.is_fp8_q_nvfp4_kv
        cfg.d192_p_in_smem = d192_p_in_smem
        cfg.kv_ring_stages = kv_ring_stages
        cfg.umma_fp8_k64 = umma_fp8_k64
        cfg.umma_fp8_k64_qk = umma_fp8_k64_qk
        cfg.ldtm_stat_scalar_chunks = ldtm_stat_scalar_chunks
        cfg.p_smem_fp8_cadence = p_smem_fp8_cadence
        cfg.qk_acc_dtype = qk_acc_dtype or cutlass.Float32
        cfg.pv_acc_dtype = pv_acc_dtype or cutlass.Float32

        # Store dtypes as compile-time constants
        cfg.o_dtype = o_dtype
        cfg.head_paired = head_paired
        cfg.is_causal = is_causal
        cfg.h_r = h_r
        cfg.has_variable_window = has_variable_window
        balance_causal_workload = (
            two_cta_mixed
            or balance_causal_workload
            or (is_causal and is_clc_dynamic and not cfg.single_qkv_instance)
        )

        if head_paired and cfg.vc_attention:
            raise ValueError(
                "VC-Attention requires the query-paired context kernel; a positive "
                "window_left selects the head-paired kernel"
            )
        if head_paired:
            configure_head_paired_tilers(cfg, mma_tiler_mn=mma_tiler_mn, d=padded_d)
            cfg.pv_mma_tiler = (cfg.pv_mma_tiler[0], d_v, cfg.pv_mma_tiler[2])
            cfg.epi_tile = cfg.pv_mma_tiler[:2]
            configure_head_dim_staging(cfg)
            configure_pipeline_stages(
                cfg, is_clc_dynamic=is_clc_dynamic, is_persistent=is_persistent
            )
            if cfg.single_qkv_instance:
                configure_single_instance_tmem_layout(cfg)
                configure_single_instance_warp_layout(cfg)
            if cfg.has_kv_transform_warpgroup:
                configure_kv_transform_warpgroup(cfg)
            configure_smem_shapes(cfg)
            validate_tmem_columns(cfg)
            configure_head_paired_tma_copy_metadata(
                cfg,
                q_dtype=q_dtype,
                k_dtype=q_dtype,
                v_dtype=v_dtype,
                o_dtype=o_dtype,
            )
            configure_common_launch_flags(
                cfg,
                d=d,
                h_r=h_r,
                is_causal=is_causal,
                balance_causal_workload=balance_causal_workload,
                window_size_left=window_size_left,
                has_variable_window=has_variable_window,
            )
            return

        # MMA tiler: (M, N, K) = (128, 128, 128)
        mma_tiler = (*mma_tiler_mn, padded_d)
        cfg.qk_mma_tiler = mma_tiler
        cfg.pv_mma_tiler = (mma_tiler[0], d_v, mma_tiler[1])
        cfg.epi_tile = cfg.pv_mma_tiler[:2]
        cfg.p_in_smem = uses_smem_p(cfg, has_variable_window=has_variable_window)
        cfg.validate_vc_profile()
        configure_head_dim_staging(cfg)
        # The Sage layout decides whether an sfK ring takes shared memory, so
        # it is bound before the K/V ring is sized; its schedule checks follow
        # the pipeline configuration below.
        cfg.sage_scale_layout = sage_scale_layout
        cfg.use_mxfp8_qk = in_qk_dtype == cutlass.Float8E8M0FNU
        configure_pipeline_stages(
            cfg, is_clc_dynamic=is_clc_dynamic, is_persistent=is_persistent
        )
        if cfg.single_qkv_instance:
            configure_single_instance_tmem_layout(cfg)
            configure_single_instance_warp_layout(cfg)

        if cfg.has_kv_transform_warpgroup:
            configure_kv_transform_warpgroup(cfg)

        # Pipeline stages and SMEM shapes (stages, elements_per_stage)
        configure_smem_shapes(cfg)
        validate_tmem_columns(cfg)

        # TMA copy granularity for Q
        qkv_tma_bits = cfg.smem_q_head_dim * q_dtype.width
        if qkv_tma_bits % (128 * 8) != 0:
            raise ValueError(
                "FMHA TS requires a 128-byte aligned Q/K/V inner dimension, "
                f"got {qkv_tma_bits // 8} bytes"
            )
        cfg.tma_copy_qkv_iters = qkv_tma_bits // (128 * 8)
        cfg.q_tile_m = cfg.qk_mma_tiler[0]
        cfg.tma_copy_q_granu_inner = cfg.smem_q_head_dim // cfg.tma_copy_qkv_iters
        cfg.tma_copy_q_elements = cfg.sQ_shape[1]
        cfg.tma_copy_q_granu_elems = cfg.tma_copy_q_elements // cfg.tma_copy_qkv_iters
        cfg.tma_copy_q_bytes = cfg.tma_copy_q_elements * q_dtype.width // 8

        # TMA copy granularity for KV
        cfg.kv_tile_n = cfg.qk_mma_tiler[1]
        kv_head_dim = (
            cfg.head_dim_per_stage_kv
            if cfg.stage_kv_by_head_dim
            else cfg.qk_mma_tiler[2]
        )
        cfg.tma_copy_kv_granu_inner = cfg.tma_copy_q_granu_inner
        cfg.tma_copy_kv_elements = cfg.sK_shape[1]
        cfg.tma_copy_kv_stage_iters = kv_head_dim // cfg.tma_copy_kv_granu_inner
        cfg.tma_copy_kv_granu_elems = (
            cfg.tma_copy_kv_elements // cfg.tma_copy_kv_stage_iters
        )
        cfg.tma_copy_kv_bytes = cfg.tma_copy_kv_elements * q_dtype.width // 8

        # TMA copy granularity for V
        v_inner_dim_size = cfg.smem_v_head_dim * v_dtype.width // 8
        cfg.tma_copy_v_iters = 1
        if v_inner_dim_size % 128 == 0:
            cfg.tma_copy_v_iters = v_inner_dim_size // 128
        elif v_inner_dim_size != 64 and v_inner_dim_size != 32:
            raise RuntimeError(f"Unsupported inner dimension size: {v_inner_dim_size}")
        cfg.tma_copy_v_granu_inner = cfg.smem_v_head_dim // cfg.tma_copy_v_iters
        cfg.tma_copy_v_stage_iters = kv_head_dim // cfg.tma_copy_v_granu_inner
        if cfg.two_cta_umma:
            cfg.tma_copy_v_iters = 1
            cfg.tma_copy_v_granu_inner = cfg.pv_n_per_cta
            cfg.tma_copy_v_stage_iters = 1
            if cfg.splits_v_by_tokens:
                # Two 128-byte BF16 swizzle bands per CTA, over half the tokens.
                cfg.tma_copy_v_granu_inner = 64
                cfg.tma_copy_v_stage_iters = 2
        cfg.tma_copy_v_granu_elems = (
            cfg.tma_copy_kv_elements // cfg.tma_copy_v_stage_iters
        )
        cfg.tma_copy_v_bytes = cfg.tma_copy_kv_elements * v_dtype.width // 8

        # TMA copy granularity for O
        cfg.tma_copy_o_iters = (cfg.smem_o_head_dim * o_dtype.width) // 1024
        cfg.tma_copy_o_granu_inner = cfg.smem_o_head_dim // cfg.tma_copy_o_iters
        o_head_dim = (
            cfg.head_dim_per_stage_o if cfg.stage_o_by_head_dim else cfg.epi_tile[1]
        )
        cfg.tma_copy_o_stage_iters = o_head_dim // cfg.tma_copy_o_granu_inner
        cfg.tma_copy_o_elements = cfg.epi_tile[0] * o_head_dim
        cfg.tma_copy_o_granu_elems = (
            cfg.tma_copy_o_elements // cfg.tma_copy_o_stage_iters
        )

        configure_common_launch_flags(
            cfg,
            d=d,
            h_r=h_r,
            is_causal=is_causal,
            balance_causal_workload=balance_causal_workload,
            window_size_left=window_size_left,
            has_variable_window=has_variable_window,
        )
        if cfg.sage_scale_layout is not None:
            validate_sage_attention(cfg)
        if cfg.use_mxfp8_qk:
            validate_mxfp8_qk(cfg)

    @cute.jit
    def __call__(
        self,
        q_cute: cute.Tensor,
        k_cute: cute.Tensor,
        v_cute: cute.Tensor,
        o_cute: cute.Tensor,
        scale_softmax: Float32 | cute.Tensor,
        output_scale: Float32 | cute.Tensor,
        max_active_clusters: int,
        stream: cuda_drv.CUstream,
        q_scales: cute.Tensor | None = None,
        k_scales: cute.Tensor | None = None,
        v_scales: cute.Tensor | None = None,
        cum_seqlen_q: cute.Tensor | None = None,
        cum_seqlen_k: cute.Tensor | None = None,
        max_seqlen_q: Int32 | None = None,
        max_seqlen_k: Int32 | None = None,
        block_tables: cute.Tensor | None = None,
        seq_lens_kv: cute.Tensor | None = None,
        variable_window_token_starts: cute.Tensor | None = None,
        variable_window_token_ends: cute.Tensor | None = None,
        variable_window_cta_starts: cute.Tensor | None = None,
        vc_mu: cute.Tensor | None = None,
        vc_q_scale: cute.Tensor | None = None,
        vc_k_scale: cute.Tensor | None = None,
        vc_repair_tiles: int = 0,
        sage_scales: cute.Tensor | None = None,
        lse_output: cute.Tensor | None = None,
        attention_sinks: cute.Tensor | None = None,
        o_sf: cute.Tensor | None = None,
    ) -> None:
        """Set up TMA descriptors, compute grid, and launch the kernel.

        ``o_sf`` is the flat uint8 block-scale buffer of a quantized-output
        kernel, laid out as ``device/quant_output.py`` describes over the
        ``[tokens, Hq * Dv]`` view of ``o_cute``; other kernels reject it.

        VC-Attention adds the tile means, the bf16 UMMA operands packed by the
        host with sixteen tiles per group, and the repair tile count, a
        compile-time constant giving how many outlier tiles end the K/V loop of
        an outlier plan. VC-Attention-QK8 also takes the Q and K dequant scales
        as ``[H, B, blocks]`` tables with one scale per 128-token block.

        ``q_scales`` and ``k_scales`` are the MXFP8 scale atoms, one 512-byte
        128x4 atom per 128-token tile and head, as ``[B, H, tiles, 512]`` byte
        tensors.

        Each global scale independently accepts a float32 scalar or a (1,)
        float32 device tensor. Softmax operands use natural-exponential units;
        host scalars convert in this launcher and device tensors convert on device.
        FP8 callers fold Q/K/V descales and output quantization into them.

        VC-Attention additionally binds tile means and a static repair-tile count.
        Its output_scale is a per-channel V scale table.
        """
        if cutlass.const_expr(self.cfg.use_sage_attention != (sage_scales is not None)):
            raise ValueError("sage_scales is required by, and only by, a Sage kernel")
        cfg = self.cfg
        softmax_scale_operand = scale_softmax
        if cutlass.const_expr(not isinstance(scale_softmax, cute.Tensor)):
            softmax_scale_operand = scale_softmax * Float32(1.4426950408889634)
        if cutlass.const_expr(
            cfg.use_paged_kv
            and (
                cum_seqlen_q is None
                or block_tables is None
                or seq_lens_kv is None
                or max_seqlen_q is None
                or max_seqlen_k is None
            )
        ):
            raise ValueError(
                "paged context requires qo_indptr, block_tables, seq_lens_kv, "
                "max_seqlen_q, and max_seqlen_k"
            )
        if cutlass.const_expr(cfg.has_variable_window):
            if cutlass.const_expr(
                variable_window_token_starts is None
                or variable_window_token_ends is None
                or variable_window_cta_starts is None
            ):
                raise ValueError("VariableWindow requires start and end tensors")

        # Create TMA descriptors. Both query-paired and head-paired modes use
        # the same logical Q/K/V/O tensor-map boxes after FmhaConfig lowers the
        # mode-specific CTA shape. Fixed-shape launches include the batch rank;
        # varlen launches drop it because the flattened tensors are indexed via
        # cum_seqlen metadata.
        tma_qkv_swizzle = cuda.TensorMapSwizzle.s128b
        # Paged K/V issues one 128-byte tensor-map fragment per physical page.
        # Promote that exact fragment width so the Q-head tiles sharing each
        # logical K/V tile reuse the same cache line, matching the reference
        # tensor-map descriptor policy.
        tma_kv_l2_promotion = (
            cuda.TensorMapL2Promotion.l2_128b
            if cutlass.const_expr(cfg.use_paged_kv)
            else cuda.TensorMapL2Promotion.none
        )
        if cutlass.const_expr(cfg.head_paired):
            inner_dim_size = cfg.qk_mma_tiler[2] * cfg.q_dtype.width // 8
            tma_qkv_swizzle = cuda.TensorMapSwizzle.none
            if cutlass.const_expr(inner_dim_size % 128 == 0):
                tma_qkv_swizzle = cuda.TensorMapSwizzle.s128b
                tma_kv_l2_promotion = cuda.TensorMapL2Promotion.l2_128b
            elif cutlass.const_expr(inner_dim_size == 64):
                tma_qkv_swizzle = cuda.TensorMapSwizzle.s64b
                tma_kv_l2_promotion = cuda.TensorMapL2Promotion.l2_64b
            elif cutlass.const_expr(inner_dim_size == 32):
                tma_qkv_swizzle = cuda.TensorMapSwizzle.s32b

        output_inner_dim_size = cfg.tma_copy_o_granu_inner * cfg.o_dtype.width // 8
        tma_o_swizzle = cuda.TensorMapSwizzle.none
        if cutlass.const_expr(output_inner_dim_size % 128 == 0):
            tma_o_swizzle = cuda.TensorMapSwizzle.s128b
        elif cutlass.const_expr(output_inner_dim_size == 64):
            tma_o_swizzle = cuda.TensorMapSwizzle.s64b
        elif cutlass.const_expr(output_inner_dim_size == 32):
            tma_o_swizzle = cuda.TensorMapSwizzle.s32b

        v_inner_dim_size = cfg.tma_copy_v_granu_inner * cfg.v_dtype.width // 8
        tma_v_swizzle = cuda.TensorMapSwizzle.none
        if cutlass.const_expr(v_inner_dim_size % 128 == 0):
            tma_v_swizzle = cuda.TensorMapSwizzle.s128b
        elif cutlass.const_expr(v_inner_dim_size == 64):
            tma_v_swizzle = cuda.TensorMapSwizzle.s64b
        elif cutlass.const_expr(v_inner_dim_size == 32):
            tma_v_swizzle = cuda.TensorMapSwizzle.s32b

        q_box_dims = (1, cfg.qk_mma_tiler[0], 1, cfg.tma_copy_q_granu_inner)
        kv_pack = 2 if cfg.is_fp8_q_nvfp4_kv else 1
        kv_box_dims = (
            1,
            cfg.kv_tile_rows_per_cta,
            1,
            cfg.tma_copy_kv_granu_inner // kv_pack,
        )
        v_box_dims = (
            1,
            cfg.pv_mma_tiler[2],
            1,
            cfg.tma_copy_v_granu_inner // kv_pack,
        )
        o_box_dims = (1, cfg.epi_tile[0], 1, cfg.tma_copy_o_granu_inner)
        stride_order = (3, 2, 1, 0)
        # K/V descriptors track the K/V tensor rank, which paged-KV pins to 4
        # (page pool) regardless of var-len. Q/O follow the var-len decision.
        kv_stride_order = stride_order
        if cutlass.const_expr(cum_seqlen_q is not None):
            q_box_dims = (cfg.qk_mma_tiler[0], 1, cfg.tma_copy_q_granu_inner)
            o_box_dims = (cfg.epi_tile[0], 1, cfg.tma_copy_o_granu_inner)
            stride_order = (2, 1, 0)
            if cutlass.const_expr(not cfg.use_paged_kv):
                kv_box_dims = (
                    cfg.qk_mma_tiler[1],
                    1,
                    cfg.tma_copy_kv_granu_inner,
                )
                v_box_dims = (
                    cfg.pv_mma_tiler[2],
                    1,
                    cfg.tma_copy_v_granu_inner,
                )
                kv_stride_order = stride_order
        if cutlass.const_expr(cum_seqlen_q is not None):
            # Q/O use the packed sequence axis as a ragged TMA dimension.
            # Dense TMA bounds only see the full sum_seqlen tensor and cannot
            # prevent a partial final tile from crossing into the next packed
            # sequence. Paged K/V keep native page-pool descriptors. Invalid K
            # scores are masked before softmax; invalid V rows are overwritten
            # in SMEM after their TMA stage completes and before PV MMA.
            tma_q_desc = create_tensor_map_ragged_from_tensor(
                q_cute,
                box_dims=q_box_dims,
                ragged_dim=0,
                stride_order=stride_order,
                swizzle=tma_qkv_swizzle,
                l2_promotion=cuda.TensorMapL2Promotion.none,
                # Zero-fill partial Q rows and head-dimension fragments.
                oob_fill=cuda.TensorMapFloatOOBFill.none,
            )
            if cutlass.const_expr(self.use_blackwell_tma_oob_workaround):
                # Only the real Q layout can establish a mapped prefix;
                # synthetic ragged dimensions and padded head sizes cannot.
                minimum_rows = compact_q_prefix_min_rows(q_cute)
                correct_oob_addressing = True
                if cutlass.const_expr(minimum_rows is not None):
                    correct_oob_addressing = q_cute.shape[0] < minimum_rows
                if correct_oob_addressing:
                    # Work around the Blackwell driver TMA descriptor issue documented at
                    # https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-615-71-09/index.html#known-issues
                    # Clear Blackwell descriptor bit 85 on the host when a
                    # contiguous 128 KiB prefix has not been established.
                    descriptor_word1 = (
                        cutlass.Pointer(tma_q_desc.get_ptr(), dtype=cutlass.Uint64) + 1
                    )
                    descriptor_word1.store(
                        descriptor_word1.load() & ~cutlass.Uint64(1 << 21)
                    )
        else:
            tma_q_desc = cuda.create_tensor_map_tiled_from_view(
                q_cute,
                box_dims=q_box_dims,
                stride_order=stride_order,
                swizzle=tma_qkv_swizzle,
                l2_promotion=cuda.TensorMapL2Promotion.none,
            )

        if cutlass.const_expr(cfg.is_mixed_precision_kv):
            # The converter reads linear input packets and swizzles the MMA operands.
            tma_qkv_swizzle = cuda.TensorMapSwizzle.none
            tma_v_swizzle = cuda.TensorMapSwizzle.none
        if cutlass.const_expr(cfg.use_paged_kv):
            # Paged-KV path: K/V are compact pool tensors with shape
            # (total_pages, h_kv, num_tokens_per_page, d). The TMA box covers
            # one page × one d-fragment; the loader stitches pages and d-halves
            # together via per-fragment coords. Keep both descriptors on the
            # native rank-4 view. Synthetic ragged V maps with numeric-zero
            # OOB fill have triggered mixed-specialization SM100 aborts; their
            # special-NaN alternative is also invalid because tcgen05.mma
            # propagates the NaN instead of treating it as a zero operand.
            # When K and V share a dtype, one box shape and swizzle covers
            # both. Mixed dtypes (e.g. QK-BF16/PV-FP8) require separate
            # descriptors with V's inner granularity and swizzle derived from
            # v_dtype.
            paged_k_box_dims = (
                1,
                1,
                cfg.num_tokens_per_page,
                cfg.tma_copy_kv_granu_inner // (2 if cfg.is_fp8_q_nvfp4_kv else 1),
            )
            paged_v_box_dims = (
                1,
                1,
                cfg.num_tokens_per_page,
                (
                    cfg.pv_n_per_cta
                    if cfg.splits_v_by_tokens
                    else cfg.tma_copy_v_granu_inner
                )
                // (2 if cfg.is_fp8_q_nvfp4_kv else 1),
            )
            tma_k_desc = cuda.create_tensor_map_tiled_from_view(
                k_cute,
                box_dims=paged_k_box_dims,
                stride_order=kv_stride_order,
                swizzle=tma_qkv_swizzle,
                l2_promotion=tma_kv_l2_promotion,
            )
            tma_v_desc = cuda.create_tensor_map_tiled_from_view(
                v_cute,
                box_dims=paged_v_box_dims,
                stride_order=kv_stride_order,
                swizzle=tma_v_swizzle,
                l2_promotion=tma_kv_l2_promotion,
            )
        else:
            tma_k_desc = cuda.create_tensor_map_tiled_from_view(
                k_cute,
                box_dims=kv_box_dims,
                stride_order=kv_stride_order,
                swizzle=tma_qkv_swizzle,
                l2_promotion=tma_kv_l2_promotion,
            )
            tma_v_desc = cuda.create_tensor_map_tiled_from_view(
                v_cute,
                box_dims=v_box_dims,
                stride_order=kv_stride_order,
                swizzle=tma_v_swizzle,
                l2_promotion=tma_kv_l2_promotion,
            )

        if cutlass.const_expr(cum_seqlen_q is not None):
            tma_o_desc = create_tensor_map_ragged_from_tensor(
                o_cute,
                box_dims=o_box_dims,
                ragged_dim=0,
                stride_order=stride_order,
                swizzle=tma_o_swizzle,
                l2_promotion=cuda.TensorMapL2Promotion.none,
            )
        else:
            tma_o_desc = cuda.create_tensor_map_tiled_from_view(
                o_cute,
                box_dims=o_box_dims,
                stride_order=stride_order,
                swizzle=tma_o_swizzle,
                l2_promotion=cuda.TensorMapL2Promotion.none,
            )

        # VC-Attention tile-mean operands, one packed tile per K/V tile.
        tma_mu_desc = tma_v_desc
        if cutlass.const_expr(
            cfg.vc_qk8 and (vc_q_scale is None or vc_k_scale is None)
        ):
            raise ValueError("VC-Attention-QK8 requires vc_q_scale and vc_k_scale")
        if cutlass.const_expr(cfg.vc_restores_means):
            if cutlass.const_expr(vc_mu is None):
                raise ValueError("VC-Attention requires vc_mu")
            mu_rows, mu_cols = vc_mean_operand_shape(cfg.pv_mma_tiler[1])
            tma_mu_desc = cuda.create_tensor_map_tiled_from_view(
                vc_mu,
                # Two-CTA loads the half of the rows its channels need.
                box_dims=(1, 1, 1, mu_rows // cfg.cta_group_size, mu_cols),
                stride_order=(4, 3, 2, 1, 0),
                swizzle=cuda.TensorMapSwizzle.none,
                l2_promotion=cuda.TensorMapL2Promotion.none,
            )

        if cutlass.const_expr(
            (cfg.use_mxfp8_qk) != (q_scales is not None and k_scales is not None)
        ):
            raise ValueError(
                "q_scales and k_scales are required only by an MXFP8 Q/K kernel"
            )
        if cutlass.const_expr((cfg.quant_output is not None) != (o_sf is not None)):
            raise ValueError("o_sf is required only by a quantized-output kernel")

        if cutlass.const_expr(
            cfg.is_fp8_q_nvfp4_kv and (k_scales is None or v_scales is None)
        ):
            raise ValueError("NVFP4 context needs E4M3 block scales for K and V")

        # Compute tile scheduler and grid
        if cutlass.const_expr(cum_seqlen_q is None):
            b = o_cute.shape[0]
            s_q = o_cute.shape[1]
            h_q = o_cute.shape[2]
            if cutlass.const_expr(cfg.use_paged_kv):
                # k_cute is the page pool — its sequence axis is per-page,
                # not the logical max_seq_len_kv. Caller must pass it in.
                s_k = max_seqlen_k
                h_kv = k_cute.shape[1]
            else:
                s_k = k_cute.shape[1]
                h_kv = k_cute.shape[2]
        else:
            b = cute.size(cum_seqlen_q) - 1
            s_q = max_seqlen_q
            h_q = o_cute.shape[1]
            s_k = max_seqlen_k
            h_kv = k_cute.shape[1]

        num_seq_tiles = cute.ceil_div(s_q, cfg.cta_tiler[0])
        num_kv_tiles = cute.ceil_div(s_k, cfg.kv_tile_n)
        num_head_tiles = h_q // cfg.work_tile_q_heads
        # Output scale columns of one token row, in 4-column swizzle blocks.
        o_sf_col_blocks = 0
        if cutlass.const_expr(cfg.quant_output is not None):
            o_sf_col_blocks = cute.ceil_div(
                h_q * (cfg.epi_tile[1] // cfg.quant_output.sf_vec_size), 4
            )
        q_offset = Int32(0) if cutlass.const_expr(cfg.head_paired) else 0
        if cutlass.const_expr(self.is_causal):
            q_offset = s_k - s_q

        # Tile scheduling order:
        #
        # Causal defaults to seq_head_batch to keep adjacent Q sequence tiles
        # close for K/V locality. Paired FP8 uses head_batch_seq, and paired
        # causal CLC additionally reverses its sequence axis so the dynamic
        # queue retires the heaviest causal tiles first. An explicit
        # balance_causal_workload request uses that same reversed order.
        #
        # Dense GQA uses head_batch_seq so Q-head groups that share one K/V
        # head stay adjacent. Dense MHA retains seq_head_batch because it has
        # no cross-head K/V reuse.
        if cutlass.const_expr(cfg.uses_head_batch_seq_tile_order):
            problem_shape = (num_head_tiles, b, num_seq_tiles)
        else:
            grid_seq_tiles = num_seq_tiles
            if cutlass.const_expr(cfg.two_cta_umma):
                # Clusters pair Q tiles; an odd count gets one padding tile.
                grid_seq_tiles = cute.ceil_div(num_seq_tiles, 2) * 2
            problem_shape = (grid_seq_tiles, num_head_tiles, b)

        if cutlass.const_expr(self.is_clc_dynamic):
            tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
                problem_shape,
                cfg.cluster_shape_mn + (1,),
            )
            grid = tile_sched_params.get_grid_shape()
        elif cutlass.const_expr(self.is_persistent):
            tile_sched_params = utils.PersistentTileSchedulerParams(
                problem_shape,
                cfg.cluster_shape_mn + (1,),
            )
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(
                tile_sched_params,
                max_active_clusters,
            )
        else:
            # Non-persistent launch: one CTA per tile. No tile scheduler params
            # are passed into the task manager, so tasks use the hardware tile
            # coordinate directly instead of a WorkQueue.
            tile_sched_params = None
            grid = problem_shape

        block_size = cfg.block_warps * 32

        # Paged-KV side-channel data: one fixed row-strided page table plus
        # per-batch K/V lengths. None in the contiguous path; the kernel
        # branches on ``cfg.use_paged_kv`` so passing None is safe.
        block_tables_iter = (
            block_tables.iterator
            if cutlass.const_expr(block_tables is not None)
            else None
        )
        block_table_row_stride = (
            Int32(block_tables.stride[0])
            if cutlass.const_expr(block_tables is not None)
            else Int32(0)
        )
        seq_lens_kv_iter = (
            seq_lens_kv.iterator
            if cutlass.const_expr(seq_lens_kv is not None)
            else None
        )
        sage_scales_iter = (
            sage_scales.iterator
            if cutlass.const_expr(sage_scales is not None)
            else None
        )

        def launch_kernel(capacity: cutlass.Constexpr[int]):
            self.kernel(
                tma_q_desc,
                tma_k_desc,
                tma_v_desc,
                tma_o_desc,
                tma_mu_desc,
                vc_q_scale,
                vc_k_scale,
                q_scales,
                k_scales,
                v_scales,
                tile_sched_params,
                softmax_scale_operand,
                output_scale,
                num_kv_tiles,
                num_seq_tiles,
                q_offset,
                cum_seqlen_q,
                cum_seqlen_k,
                block_tables_iter,
                block_table_row_stride,
                seq_lens_kv_iter,
                Int32(s_k),
                variable_window_token_starts,
                variable_window_token_ends,
                variable_window_cta_starts,
                Int32(s_q),
                sage_scales_iter,
                Int32(h_kv),
                vc_repair_tiles,
                self.is_persistent,
                self.is_clc_dynamic,
                lse_output,
                attention_sinks,
                o_sf,
                Int32(o_sf_col_blocks),
                Int32(h_q),
                dense_tail_capacity=capacity,
            ).launch(
                grid=grid,
                block=[block_size, 1, 1],
                cluster=cfg.cluster_shape_mn + (1,),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=cfg.enable_pdl,
            )

        if cutlass.const_expr(self.runtime_dense_tail):
            tail_rows = (Int32(s_k) - Int32(1)) % Int32(cfg.kv_tile_n) + Int32(1)
            if tail_rows <= Int32(4):
                launch_kernel(4)
            else:
                launch_kernel(0)
        else:
            launch_kernel(0)

    # ---------------------------------------------------------------------------
    # Device kernel
    # ---------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tma_q_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_o_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_mu_desc: cutlass.GridConstant[cuda.TensorMap],
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        q_scales: cute.Tensor | None,
        k_scales: cute.Tensor | None,
        v_scales: cute.Tensor | None,
        tile_sched_params: (
            utils.PersistentTileSchedulerParams
            | utils.ClcDynamicPersistentTileSchedulerParams
            | None
        ),
        softmax_scale_operand: Float32 | cute.Tensor,
        output_scale: Float32 | cute.Tensor,
        num_kv_tiles: Int32,
        num_seq_tiles: Int32,
        q_offset: Int32,
        cum_seqlen_q: cute.Tensor | None,
        cum_seqlen_k: cute.Tensor | None,
        block_tables: cute.Pointer | None,
        block_table_row_stride: Int32,
        seq_lens_kv: cute.Pointer | None,
        max_seq_len_kv: Int32 | None,
        variable_window_token_starts: cute.Tensor | None,
        variable_window_token_ends: cute.Tensor | None,
        variable_window_cta_starts: cute.Tensor | None,
        variable_window_q_stride: Int32,
        sage_scales: cute.Pointer | None,
        num_kv_heads: Int32,
        vc_repair_tiles: cutlass.Constexpr[int] = 0,
        is_persistent: cutlass.Constexpr[bool] = True,
        is_clc_dynamic: cutlass.Constexpr[bool] = False,
        lse_output: cute.Tensor | None = None,
        attention_sinks: cute.Tensor | None = None,
        o_sf: cute.Tensor | None = None,
        o_sf_col_blocks: Int32 = 0,
        num_qo_heads: Int32 = 0,
        dense_tail_capacity: cutlass.Constexpr[int] = 0,
    ) -> None:
        """Warp-specialised persistent FMHA TS kernel.

        Global scale operands specialize independently as floats or device
        tensors. Device softmax scales use natural-exponential units. After
        loading/conversion, resources carry scalar values through task dataflow.
        VC output scales remain a per-channel table.
        ``sage_scales`` is the prepared per-block/channel scale buffer.

        Structure:
        1. Prefetch TMA descriptors
        2. Build TaskManager (resources + tasks + dependency graph)
        3. setup_resources_and_tasks() — unified SMEM alloc + pipeline barriers
        4. Derive infrastructure ptrs (tmem_ptr, dealloc mbar) from SMEM block
        5. Init tmem dealloc barrier + fence + cluster sync
        6. TMEM allocation + immediate permit relinquish (MMA warp) + named barrier sync
           (with ``cfg.enable_pdl``, then the PDL wait for the preceding grid),
           then the device global scale loads
        7. task_manager.run() — persistent execution
        8. TMEM deallocation (with ``cfg.enable_pdl``, then the dependent release)
        """
        cfg = self.cfg
        if cutlass.const_expr(dense_tail_capacity > 0):
            from copy import copy

            cfg = copy(cfg)
            cfg.fixed_dense_k_tail = dense_tail_capacity
        cfg.num_seq_tiles = num_seq_tiles
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # 1. Prefetch TMA descriptors on load warp
        if warp_idx == cfg.load_warp_id:
            prims.prefetch_tensormap(tma_q_desc.get_ptr())
            prims.prefetch_tensormap(tma_k_desc.get_ptr())
            prims.prefetch_tensormap(tma_v_desc.get_ptr())
            prims.prefetch_tensormap(tma_o_desc.get_ptr())
            if cutlass.const_expr(cfg.vc_restores_means):
                prims.prefetch_tensormap(tma_mu_desc.get_ptr())

        # 2. CLC dynamic: the response buffer is declared by the builder and
        # bound from the unified task-manager SMEM allocation below.
        clc_response_ptr = None

        # 3. Build TaskManager (infrastructure slots via SmemAllocator)
        (
            task_manager,
            tmem_resources,
            tmem_ptr_alloc,
            dealloc_mbar_alloc,
            peer_dealloc_mbar_alloc,
            work_queue,
            clc_response_alloc,
        ) = build_fmha_task_manager(
            cfg=cfg,
            tile_sched_params=tile_sched_params,
            tma_q_desc=tma_q_desc.get_ptr(),
            tma_k_desc=tma_k_desc.get_ptr(),
            tma_v_desc=tma_v_desc.get_ptr(),
            tma_o_desc=tma_o_desc.get_ptr(),
            q_scales=q_scales,
            k_scales=k_scales,
            v_scales=v_scales,
            cum_seqlen_q=cum_seqlen_q,
            cum_seqlen_k=cum_seqlen_k,
            g_block_tables=block_tables,
            block_table_row_stride=block_table_row_stride,
            g_seq_lens_kv=seq_lens_kv,
            max_seq_len_kv=max_seq_len_kv,
            num_kv_tiles=num_kv_tiles,
            variable_window_token_starts=variable_window_token_starts,
            variable_window_token_ends=variable_window_token_ends,
            variable_window_cta_starts=variable_window_cta_starts,
            variable_window_q_stride=variable_window_q_stride,
            # Host scalars arrive in log2 units. Device scales are loaded after
            # the PDL wait below; until then the resources hold unit
            # placeholders.
            scale_softmax_log2=(
                Float32(1.0)
                if isinstance(softmax_scale_operand, cute.Tensor)
                else softmax_scale_operand
            ),
            output_scale=(
                Float32(1.0)
                if isinstance(output_scale, cute.Tensor) and not cfg.vc_attention
                else output_scale
            ),
            sage_scales=sage_scales,
            num_kv_heads=num_kv_heads,
            lse_output=lse_output,
            attention_sinks=attention_sinks,
            o_sf=o_sf,
            o_sf_col_blocks=o_sf_col_blocks,
            num_qo_heads=num_qo_heads,
            q_offset=q_offset,
            tma_mu_desc=tma_mu_desc.get_ptr() if cfg.vc_restores_means else None,
            vc_q_scale=vc_q_scale if cfg.vc_qk8 else None,
            vc_k_scale=vc_k_scale if cfg.vc_qk8 else None,
            vc_repair_tiles=vc_repair_tiles,
            is_persistent=is_persistent,
            is_clc_dynamic=is_clc_dynamic,
            clc_response_ptr=clc_response_ptr,
            exhaustive_deadlock_race_check=self.exhaustive_deadlock_race_check,
        )

        # Bind the CLC scheduler to its exact suballocation before WorkQueue
        # create() materializes the concrete scheduler during normal setup.
        if cutlass.const_expr(is_clc_dynamic):
            assert work_queue is not None
            assert clc_response_alloc is not None
            smem_allocator = task_manager.smem_allocator
            assert smem_allocator is not None
            smem_allocator.allocate()
            clc_response = smem_allocator.get(clc_response_alloc)
            clc_response_ptr = cute.make_ptr(
                cutlass.Int128,
                clc_response.data_ptr(),
                mem_space=cutlass.AddressSpace.smem,
                assumed_align=16,
            )
            work_queue.tile_scheduler_config = (
                TileSchedulerConfig.create_clc_dynamic_persistent_tile_scheduler_params(
                    tile_scheduler_params=tile_sched_params,
                    response_ptr=clc_response_ptr,
                )
            )

        # 4. Initialize all pipeline barriers + allocate unified SMEM
        task_manager.setup_resources_and_tasks()

        # Derive infrastructure pointers from the unified SMEM block.
        # tmem_ptr_i32 for ResourceContext is auto-populated by TaskManager
        # in setup_resources_and_tasks() via SmemAllocator.tmem_ptr_alloc.
        smem_allocator = task_manager.smem_allocator
        tmem_ptr_i32 = smem_allocator.get(tmem_ptr_alloc)
        tmem_dealloc_mbar = smem_allocator.get(dealloc_mbar_alloc)
        tmem_peer_dealloc_mbar = smem_allocator.get(peer_dealloc_mbar_alloc)

        # 5. Initialize tmem dealloc barriers. The local barrier counts this
        # CTA's consumers. The peer MMA warp arrives on the second barrier.
        num_tmem_consumer_threads = cute.arch.WARP_SIZE * (
            len(cfg.softmax0_warp_ids)
            + len(cfg.softmax1_warp_ids)
            + len(cfg.correction_warp_ids)
        )
        if warp_idx == cfg.empty_warp_id:
            if prims.elect_sync():
                prims.mbarrier_init(tmem_dealloc_mbar, num_tmem_consumer_threads)
                if cutlass.const_expr(cfg.two_cta_umma):
                    prims.mbarrier_init(tmem_peer_dealloc_mbar, 1)

        # Fence barrier inits from setup_resources_and_tasks() — pipeline
        # barriers need fencing before first use.
        prims.fence_mbarrier_init()

        # Cluster sync before TMEM allocation / task execution
        prims.barrier_cluster_arrive_relaxed()
        prims.barrier_cluster_wait()

        # 6. TMEM allocation (MMA warp)
        tmem_cta_group = (
            prims.CTAGroup.CTA_2
            if cutlass.const_expr(cfg.two_cta_umma)
            else prims.CTAGroup.CTA_1
        )
        if warp_idx == cfg.mma_warp_id:
            tmem_alloc_cols = Int32(cfg.tmem_alloc_cols)
            prims.tcgen05_alloc(tmem_ptr_i32, tmem_alloc_cols, group=tmem_cta_group)
            prims.tcgen05_relinquish_alloc_permit(group=tmem_cta_group)

        # All-warp barrier to ensure TMEM allocation is visible.
        # Previously only correction+MMA warps synced; expanded to all
        # warps so we can cache tmem_ptr_i32 once and avoid repeated
        # ld.shared in resource work methods (SMEM is volatile to LLVM).
        prims.barrier_cta_sync(
            cfg.tmem_bar_id,
            thread_count=cfg.block_warps * cute.arch.WARP_SIZE,
        )

        # Cache TMEM address: one ld.shared per warp.  This replaces
        # ~6 ld.shared calls spread across resource work methods (each
        # cascading into shr/and/shl address arithmetic that the compiler
        # cannot hoist because SMEM is volatile).
        tmem_addr_cached = tmem_ptr_i32.load()
        for r in tmem_resources:
            r.tmem_addr_cached = tmem_addr_cached

        if cutlass.const_expr(cfg.enable_pdl):
            # Everything above touches only SMEM, TMEM and the grid-constant
            # TMA descriptors. Acquire the preceding grid here, before the
            # request-activity test below and every task read the kernel
            # inputs (Q/K/V, lengths, indptrs, page tables, scales).
            prims.griddepcontrol(kind=prims.GridDepAction.WAIT)

        # Load device global scales after the wait and bind them to the
        # resources that consume them. Device softmax scales keep the public
        # natural-exponential units until this load.
        if cutlass.const_expr(isinstance(softmax_scale_operand, cute.Tensor)):
            scale_softmax_log2 = softmax_scale_operand[0] * Float32(1.4426950408889634)
            for r in tmem_resources:
                if cutlass.const_expr(
                    isinstance(r, (TmemSPResource, TmemStatsResource))
                ):
                    r.scale_softmax_log2 = scale_softmax_log2
        if cutlass.const_expr(
            isinstance(output_scale, cute.Tensor) and not cfg.vc_attention
        ):
            resolved_output_scale = output_scale[0]
            for r in tmem_resources:
                if cutlass.const_expr(isinstance(r, TmemStatsResource)):
                    r.output_scale = resolved_output_scale

        # 7. Execute all tasks via the TS scheduler
        active_request = cutlass.Boolean(True)
        if cutlass.const_expr(not is_persistent and not writes_empty_dense_lse(cfg)):
            batch_coord = cute.arch.block_idx()[cfg.work_tile_coord_indices[2]]
            if cutlass.const_expr(seq_lens_kv is not None):
                active_request = Int32(seq_lens_kv[batch_coord]) > Int32(0)
            elif cutlass.const_expr(cfg.has_varlen and not cfg.has_uniform_varlen):
                active_request = (
                    cum_seqlen_k[batch_coord + Int32(1)] > cum_seqlen_k[batch_coord]
                )
        if active_request:
            task_manager.run()

        # 8. TMEM deallocation
        is_softmax_warp = (
            warp_idx >= cfg.softmax0_warp_ids[0]
            and warp_idx <= cfg.softmax0_warp_ids[-1]
        )
        if cutlass.const_expr(len(cfg.softmax1_warp_ids) > 0):
            is_softmax_warp = is_softmax_warp or (
                warp_idx >= cfg.softmax1_warp_ids[0]
                and warp_idx <= cfg.softmax1_warp_ids[-1]
            )
        is_correction_warp = (
            warp_idx >= cfg.correction_warp_ids[0]
            and warp_idx <= cfg.correction_warp_ids[-1]
        )
        if is_softmax_warp or is_correction_warp:
            prims.mbarrier_arrive(tmem_dealloc_mbar)

        if warp_idx == cfg.mma_warp_id:
            while not prims.mbarrier_try_wait_parity(tmem_dealloc_mbar, 0):
                pass
            if cutlass.const_expr(cfg.two_cta_umma):
                # Wait for the peer after the local consumers are done so the
                # paired TMEM and the leader-side barriers stay live until both
                # CTAs have finished reading O and arriving on them.
                cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                if prims.elect_sync():
                    prims.mbarrier_arrive(
                        prims.mapa(tmem_peer_dealloc_mbar, cta_rank ^ 1)
                    )
                while not prims.mbarrier_try_wait_parity(tmem_peer_dealloc_mbar, 0):
                    pass
            tmem_alloc_cols = Int32(cfg.tmem_alloc_cols)
            tmem_ptr = prims.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)
            prims.tcgen05_dealloc(tmem_ptr, tmem_alloc_cols, group=tmem_cta_group)
            if cutlass.const_expr(cfg.enable_pdl):
                # Every CTA, including one whose request is empty, deallocates
                # here; one thread then releases the dependent grid. No
                # CTA-wide sync: a dependent's griddepcontrol.wait returns only
                # after this whole grid has completed and its stores are
                # visible.
                if prims.elect_sync():
                    prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


def build_context_task_manager(
    *,
    cfg: FmhaConfig,
    tile_sched_params: (
        utils.PersistentTileSchedulerParams
        | utils.ClcDynamicPersistentTileSchedulerParams
        | None
    ),
    tma_q_desc: cutlass.Pointer | None,
    tma_k_desc: cutlass.Pointer | None,
    tma_v_desc: cutlass.Pointer | None,
    tma_o_desc: cutlass.Pointer | None,
    tma_mu_desc: cutlass.Pointer | None = None,
    vc_q_scale: cute.Tensor | None = None,
    vc_k_scale: cute.Tensor | None = None,
    q_scales: cute.Tensor | None = None,
    k_scales: cute.Tensor | None = None,
    v_scales: cute.Tensor | None = None,
    vc_repair_tiles: int = 0,
    cum_seqlen_q: cute.Tensor | None,
    cum_seqlen_k: cute.Tensor | None,
    variable_window_token_starts: cute.Tensor | None = None,
    variable_window_token_ends: cute.Tensor | None = None,
    variable_window_cta_starts: cute.Tensor | None = None,
    variable_window_q_stride: int | Int32 = 0,
    scale_softmax_log2: Float32 | None = None,
    output_scale: Float32 | cute.Tensor | None = None,
    lse_output: cute.Tensor | None = None,
    attention_sinks: cute.Tensor | None = None,
    o_sf: cute.Tensor | None = None,
    o_sf_col_blocks: int | Int32 = 0,
    num_qo_heads: int | Int32 = 0,
    g_block_tables: cute.Pointer | None = None,
    block_table_row_stride: int | Int32 = 0,
    g_seq_lens_kv: cute.Pointer | None = None,
    max_seq_len_kv: int | Int32 | None = None,
    sage_scales: cute.Pointer | None = None,
    num_kv_heads: int | Int32 = 0,
    num_kv_tiles: int | Int32,
    q_offset: int | Int32,
    domain_n_kwargs: DomainKwargs,
    domain_n_minus_1_kwargs: DomainKwargs,
    softmax0_domain_kwargs: DomainKwargs,
    softmax1_domain_kwargs: DomainKwargs,
    tmem_o_extra_kwargs: DomainKwargs | None = None,
    is_persistent: bool = True,
    is_clc_dynamic: bool = False,
    clc_response_ptr: cute.Pointer | None = None,
    exhaustive_deadlock_race_check: bool | None = None,
) -> Tuple[
    TaskManager,
    list[MemoryResource],
    SmemAllocation,
    SmemAllocation,
    SmemAllocation,
    WorkQueue | None,
    SmemAllocation | None,
]:
    """Build the FMHA TaskManager with all resources, tasks, and dependency graph.

    ``sage_scales`` is a Sage plan's prepared FP32 scale buffer
    (``cfg.sage_scale_layout``), whose sequences are strided by
    ``num_kv_heads``; the softmax groups and the correction warps read it in
    place.

    ``scale_softmax_log2`` and ``output_scale`` are runtime float32 scalars.
    Resources carry these operands through task-local dataflow. ``scale_softmax_log2``
    is the base-2 softmax multiplier, normally
    ``softmax_scale * log2(e)``; FP8 callers can fold Q/K dequant scales into
    it. ``output_scale`` multiplies the final O store; FP8 output can fold the
    V dequant scale and output quant scale into it.

    SMEM buffers are declared via ``SmemAllocation`` and bound from
    ``ResourceContext`` by auxiliary resource init work. The ``SmemAllocator``
    is passed to ``TaskManager`` for unified allocation. Infrastructure slots
    (``tmem_ptr_i32``, ``tmem_dealloc_mbar``) are included in the unified SMEM
    block and returned as allocation descriptors.

    Parameters
    ----------
    cfg : FmhaConfig
        Kernel-wide configuration.
    tile_sched_params : PersistentTileSchedulerParams or ClcDynamicPersistentTileSchedulerParams, optional
        Persistent tile scheduler params. ``None`` for static or validation-only builds.
    tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc : cutlass.Pointer, optional
        TMA descriptor pointers for Q, K, V, O.
    cum_seqlen_q, cum_seqlen_k : cute.Tensor, optional
        Cumulative sequence-length metadata for varlen launches.
    tma_mu_desc : cutlass.Pointer, optional
        TMA descriptor of the VC-Attention tile-mean operands, the B operand of
        the mean UMMA step. None unless the kernel restores means.
    vc_q_scale, vc_k_scale : cute.Tensor, optional
        VC-Attention-QK8 dequantization scales, one per 128-token Q block and
        per K/V tile, in the flat per-sequence slot order of ``vc_scales``.
        None under QK16.
    vc_repair_tiles : int
        VC-Attention repair tiles appended to the K/V sequence, kept out of
        the softmax denominator. Zero without V repair.
    num_kv_tiles : int or Int32
        Number of KV tiles in the loop domain.
    q_offset : int or Int32
        Default right shift of Q rows for causal S_q < S_kv masking. Mixed
        packed launches derive the request-local shift from live metadata.
    domain_n_kwargs : dict
        Domain policy for tasks that process the full KV loop.
    domain_n_minus_1_kwargs : dict
        Domain policy for tasks whose HEAD handles the first KV tile and whose
        LOOP handles the remaining tiles.
    softmax0_domain_kwargs, softmax1_domain_kwargs : dict
        Domain policies for the two softmax peers.
    tmem_o_extra_kwargs : dict, optional
        Extra domain/resource policy knobs for TMEM O.
    is_persistent : bool
        Whether tasks use WorkQueue-backed persistent scheduling.
    is_clc_dynamic : bool
        Whether to use CLC dynamic persistent scheduling.
    clc_response_ptr : cute.Pointer, optional
        SMEM pointer for the CLC response buffer, required when
        ``is_clc_dynamic`` is true.
    exhaustive_deadlock_race_check : bool, optional
        Whether TaskManager runs the exhaustive schedule checker. By default,
        concrete offline domains enable it; symbolic JIT domains retain the
        structural checks. An explicit Boolean overrides that default.
    Returns
    -------
    tuple
        ``(TaskManager, tmem_resources, tmem_ptr_alloc, dealloc_mbar_alloc,
        peer_dealloc_mbar_alloc, work_queue, clc_response_alloc)``.
    """
    if cfg.use_paged_kv:
        if cfg.num_tokens_per_page not in SUPPORTED_CONTEXT_PAGE_SIZES:
            raise ValueError(
                "paged context requires num_tokens_per_page in "
                f"{SUPPORTED_CONTEXT_PAGE_SIZES}; got "
                f"{cfg.num_tokens_per_page}"
            )
    if cfg.causal_single_kv_tile and (cfg.use_paged_kv or cfg.has_varlen):
        raise ValueError("causal_single_kv_tile requires fixed contiguous K/V storage")
    # ---------------------------------------------------------------------------
    # Cluster / CTA layout
    # ---------------------------------------------------------------------------
    # CTA layout in CuTe VMNK order. V is the CTA-group dimension used for
    # 2-CTA cooperative MMA; MNK are the logical cluster axes. V is 2 in the
    # two-CTA UMMA form and 1 otherwise.
    cluster_shape_vmnk = (cfg.cta_group_size, 1, 1, 1)
    two_cta = cfg.two_cta_umma
    # With two CTAs, only the leader's UMMA consumes K/V, so both CTAs' TMA
    # loads signal the leader's barrier.
    tma_umma_leader_kwargs = (
        {"consumer_signaling_threads": SignalingThreads.CtaLeader} if two_cta else {}
    )

    # ---------------------------------------------------------------------------
    # Warp counts
    # ---------------------------------------------------------------------------
    # Warp ownership: 4 softmax, 4 correction, 1 MMA, 1 load, 1 epilogue, and
    # one padding/scheduler warp-group participant.
    num_mma_warps = 1
    num_softmax_warps = 4
    num_correction_warps = 4
    num_epilogue_warps = 1

    # ---------------------------------------------------------------------------
    # Cooperative groups
    # ---------------------------------------------------------------------------
    warp_size = cute.arch.WARP_SIZE
    Agent = pipeline.Agent

    # For TMA pipelines: elect_one arrival, producer_group = 1 thread.
    tma_producer_group = pipeline.CooperativeGroup(Agent.Thread)

    # ---------------------------------------------------------------------------
    # Pipeline configs
    # ---------------------------------------------------------------------------

    # SmemQ: TmaUmma, topology-derived stages, Load -> MMA. The paired D128
    # schedule uses two Q instances; staged D256 uses one.
    # advance_on_wait=True advances consumer_state on ConsumerWait.
    # MXFP8 Q/K adds one scale atom to every Q and K load.
    scale_bytes = MX_SCALE_TILE_BYTES if cfg.use_mxfp8_qk else 0
    smem_q_pipeline_cfg = PipelineConfig.create_tma_umma_pipeline_cfg(
        num_stages=cfg.q_stage,
        num_bytes=(cfg.tma_copy_q_bytes + scale_bytes) * cfg.cta_group_size,
        producer_group=tma_producer_group,
        consumer_group=pipeline.CooperativeGroup(Agent.Thread),
        cta_layout_vmnk=cluster_shape_vmnk,
        advance_on_wait=True,
        num_bytes_per_warp_per_cta=cfg.tma_copy_q_bytes if two_cta else None,
        **tma_umma_leader_kwargs,
    )
    # SmemKV: capacity-derived stages, Load -> MMA.
    # advance_on_wait=True advances consumer_state at ConsumerWait rather than
    # ConsumerRelease. This keeps the previous V tile live while MMA starts the
    # next QK tile, giving QK0 -> PV1(previous V) -> QK1 ordering without
    # releasing the previous V tile first.
    # K and V share this pipeline unless their dtypes differ in width.
    smem_kv_pipeline_cfg = PipelineConfig.create_tma_umma_pipeline_cfg(
        num_stages=cfg.kv_stage_k,
        num_bytes=(cfg.tma_copy_kv_bytes + scale_bytes) * cfg.cta_group_size,
        producer_group=tma_producer_group,
        consumer_group=pipeline.CooperativeGroup(Agent.Thread),
        cta_layout_vmnk=cluster_shape_vmnk,
        advance_on_wait=True,
        num_bytes_per_warp_per_cta=cfg.tma_copy_kv_bytes if two_cta else None,
        **tma_umma_leader_kwargs,
    )
    smem_v_pipeline_cfg = None
    if cfg.split_kv_pipelines:
        smem_v_pipeline_cfg = PipelineConfig.create_tma_umma_pipeline_cfg(
            num_stages=cfg.kv_stage_v,
            num_bytes=cfg.tma_copy_v_bytes * cfg.cta_group_size,
            producer_group=tma_producer_group,
            consumer_group=pipeline.CooperativeGroup(Agent.Thread),
            cta_layout_vmnk=cluster_shape_vmnk,
            advance_on_wait=True,
            num_bytes_per_warp_per_cta=cfg.tma_copy_v_bytes if two_cta else None,
            **tma_umma_leader_kwargs,
        )
    # Page-offsets prefetch (paged-KV only): the auxiliary warp produces and
    # the load warp consumes.
    # Async-async because both are CUDA-thread groups (no TMA arrival barrier).
    smem_page_offsets_pipeline_cfg = None
    smem_page_offsets_v_pipeline_cfg = None
    split_page_offset_pipelines = False
    if cfg.stages_page_offsets_in_smem:
        # A staged single-instance schedule keeps independent K and V page-ID
        # rings because its K-ahead/V-delayed lifetimes overlap.  Split the
        # ordinary page-offset stage budget across those two rings, just as
        # FMHA decode does for its split-head-dimension page-offset flow.  V
        # needs one fewer credit because the boundary tile's IDs are retained
        # in registers before its SMEM window is released.  The shared K/V
        # ring used by every other topology retains the full depth.
        page_offset_stage_counts = cfg.page_offset_pipeline_stage_counts
        page_offsets_k_stages = page_offset_stage_counts[0]
        page_offsets_v_stages = None
        if len(page_offset_stage_counts) == 2:
            split_page_offset_pipelines = True
            page_offsets_v_stages = page_offset_stage_counts[1]

        # The load warp (1 warp = 32 threads) is the only consumer; signal-All
        # requires the consumer group to size match num_warps × warp_size.
        # Connect the auxiliary page-ID producer to the load warp for num_stages slots.
        def make_page_offsets_pipeline_cfg(num_stages: int) -> PipelineConfig:
            return PipelineConfig.create_async_async_pipeline_cfg(
                num_stages=num_stages,
                producer_group=pipeline.CooperativeGroup(
                    Agent.Thread,
                    cfg.page_offsets_num_warps * warp_size,
                ),
                consumer_group=pipeline.CooperativeGroup(
                    Agent.Thread,
                    warp_size,
                ),
                cta_layout_vmnk=cluster_shape_vmnk,
                producer_op=pipeline.PipelineOp.AsyncLoad,
            )

        smem_page_offsets_pipeline_cfg = make_page_offsets_pipeline_cfg(
            page_offsets_k_stages
        )
        if page_offsets_v_stages is not None:
            smem_page_offsets_v_pipeline_cfg = make_page_offsets_pipeline_cfg(
                page_offsets_v_stages
            )

    softmax_group = pipeline.CooperativeGroup(
        Agent.Thread,
        num_softmax_warps * warp_size,
    )
    correction_group = pipeline.CooperativeGroup(
        Agent.Thread,
        num_correction_warps * warp_size,
    )
    epilogue_group = pipeline.CooperativeGroup(
        Agent.Thread,
        num_epilogue_warps * warp_size,
    )
    umma_hw_group = pipeline.CooperativeGroup(Agent.Thread)
    mma_group = pipeline.CooperativeGroup(Agent.Thread, num_mma_warps * warp_size)
    # S/P and O barriers live on the leader CTA. Their arrival counts must cover
    # the consumer threads of both CTAs, and only the leader's UMMA commits them.
    softmax_group_umma = pipeline.CooperativeGroup(
        Agent.Thread,
        num_softmax_warps * warp_size * cfg.cta_group_size,
    )
    correction_group_umma = pipeline.CooperativeGroup(
        Agent.Thread, num_correction_warps * warp_size * cfg.cta_group_size
    )
    umma_leader_kwargs = (
        {"producer_signaling_threads": SignalingThreads.CtaLeader} if two_cta else {}
    )

    tmem_sp0_pipeline_cfg = PipelineConfig.create_umma_async_pipeline_cfg(
        num_stages=cfg.mma_softmax_stage,
        producer_group=umma_hw_group,
        consumer_group=softmax_group_umma,
        cta_layout_vmnk=cluster_shape_vmnk,
        **umma_leader_kwargs,
    )
    tmem_sp1_pipeline_cfg = PipelineConfig.create_umma_async_pipeline_cfg(
        num_stages=cfg.mma_softmax_stage,
        producer_group=umma_hw_group,
        consumer_group=softmax_group_umma,
        cta_layout_vmnk=cluster_shape_vmnk,
        **umma_leader_kwargs,
    )
    tmem_p0_pipeline_cfg = PipelineConfig.create_async_umma_pipeline_cfg(
        num_stages=cfg.mma_softmax_stage,
        producer_group=softmax_group_umma,
        consumer_group=umma_hw_group,
        cta_layout_vmnk=cluster_shape_vmnk,
        **tma_umma_leader_kwargs,
    )
    tmem_o_pipeline_cfg = PipelineConfig.create_umma_async_pipeline_cfg(
        num_stages=cfg.mma_corr_stage,
        producer_group=umma_hw_group,
        consumer_group=correction_group_umma,
        cta_layout_vmnk=cluster_shape_vmnk,
        **umma_leader_kwargs,
    )

    tmem_vec0_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=cfg.softmax_corr_stage,
        producer_group=softmax_group,
        consumer_group=correction_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    tmem_vec1_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=cfg.softmax_corr_stage,
        producer_group=softmax_group,
        consumer_group=correction_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    smem_o_0_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=1,
        producer_group=correction_group,
        consumer_group=(
            correction_group if cfg.fuse_epilogue_into_correction else epilogue_group
        ),
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    smem_o_1_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=1,
        producer_group=correction_group,
        consumer_group=epilogue_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    # S0-S1 sequence barrier: PipelineAsync, 1 stage.
    # Ensures Softmax0 finishes P store before Softmax1 starts P compute.
    # Both groups have 4 warps (128 threads), but they are different warps.
    s0s1_seq_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=1,
        producer_group=softmax_group,
        consumer_group=softmax_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    # TmemStatsDone barriers: MMA acquires before QK->S that aliases stats TMEM
    # columns, and Correction releases after reading stats from TMEM. The
    # pipeline starts empty, so MMA's first ProducerAcquire succeeds without
    # priming. Separate barriers let MMA start QK->S0 as soon as TmemStats0 is
    # read, without waiting for TmemStats1.
    tmem_stats_done_0_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=1,
        producer_group=mma_group,
        consumer_group=correction_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )
    tmem_stats_done_1_pipeline_cfg = PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=1,
        producer_group=mma_group,
        consumer_group=correction_group,
        cta_layout_vmnk=cluster_shape_vmnk,
    )

    # ---------------------------------------------------------------------------
    # Create resource instances
    # ---------------------------------------------------------------------------
    gmem_qkv = GmemQKVResource(
        tma_q_desc=tma_q_desc,
        tma_k_desc=tma_k_desc,
        tma_v_desc=tma_v_desc,
        cum_seqlen_q=cum_seqlen_q,
        cum_seqlen_k=cum_seqlen_k,
        q_offset=q_offset,
        cfg=cfg,
        seqlens_kv=g_seq_lens_kv,
        block_table_row_stride=block_table_row_stride,
        max_seq_len_kv=max_seq_len_kv,
        variable_window_token_starts=variable_window_token_starts,
        variable_window_cta_starts=variable_window_cta_starts,
        variable_window_q_stride=variable_window_q_stride,
        name="gmem_qkv",
    )
    smem_q = SmemQResource(
        tma_q_desc=tma_q_desc,
        pipeline_config=smem_q_pipeline_cfg,
        cfg=cfg,
        q_scales=q_scales,
        name="smem_q",
    )
    smem_page_offsets_kv: SmemPageOffsetsKvResource | None = None
    smem_page_offsets_v: SmemPageOffsetsKvResource | None = None
    if cfg.stages_page_offsets_in_smem:
        smem_page_offsets_kv = SmemPageOffsetsKvResource(
            block_tables=g_block_tables,
            pipeline_config=smem_page_offsets_pipeline_cfg,
            cfg=cfg,
            name="smem_page_offsets_kv",
        )
        if split_page_offset_pipelines:
            # The D256 schedule keeps independent K/V page-window
            # stages because its K-ahead/V-delayed pipeline crosses window
            # boundaries.  D128 consumes K and V together and FlashInfer's
            # public paged API supplies one shared page-ID row, so it retains
            # one stage for both sides.
            smem_page_offsets_v = SmemPageOffsetsKvResource(
                block_tables=g_block_tables,
                pipeline_config=smem_page_offsets_v_pipeline_cfg,
                cfg=cfg,
                page_table_is_v=True,
                name="smem_page_offsets_v",
            )
    # smem_kv only stages K when we have mixed QK/PV dtypes,
    # and K and V in alternating stages when QK/PV are the same dtype.
    split_kv = cfg.split_kv_pipelines
    kv_resource_kwargs = dict(
        cfg=cfg,
        page_offsets_kv=smem_page_offsets_kv,
        page_offsets_v=smem_page_offsets_v,
        block_tables=g_block_tables,
    )
    raw_kv = None
    if cfg.is_mixed_precision_kv:
        transform_group = pipeline.CooperativeGroup(Agent.Thread, 128)
        # Raw TMA completion is CTA-local. Both converters must publish their
        # halves to the leader before the cluster MMA can consume the operand.
        raw_kv = SmemKVResource(
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            pipeline_config=PipelineConfig.create_tma_async_pipeline_cfg(
                num_stages=cfg.raw_kv_stages,
                num_bytes=cfg.raw_kv_stage_bytes,
                producer_group=tma_producer_group,
                consumer_group=transform_group,
                cta_layout_vmnk=(1, 1, 1, 1),
            ),
            role="raw",
            name="smem_raw_kv",
            k_scales=k_scales,
            v_scales=v_scales,
            **kv_resource_kwargs,
        )
        smem_kv_pipeline_cfg = PipelineConfig.create_async_umma_pipeline_cfg(
            num_stages=cfg.kv_stage_k,
            producer_group=pipeline.CooperativeGroup(
                Agent.Thread, 128 * cfg.cta_group_size
            ),
            consumer_group=umma_hw_group,
            cta_layout_vmnk=cluster_shape_vmnk,
            advance_on_wait=True,
            **tma_umma_leader_kwargs,
        )
    smem_kv = SmemKVResource(
        tma_k_desc=tma_k_desc,
        tma_v_desc=None if split_kv else tma_v_desc,
        pipeline_config=smem_kv_pipeline_cfg,
        k_scales=k_scales,
        v_scales=v_scales,
        role="k" if split_kv else "kv",
        name="smem_k" if split_kv else "smem_kv",
        **kv_resource_kwargs,
    )
    smem_v = None
    if split_kv:
        smem_v = SmemKVResource(
            tma_k_desc=None,
            tma_v_desc=tma_v_desc,
            pipeline_config=smem_v_pipeline_cfg,
            role="v",
            name="smem_v",
            **kv_resource_kwargs,
        )
    # Mu is the per-tile mean of V. V tile t is stored as E4M3 residuals
    # V8_t = V_t - mu_t, so the PV product splits into
    #   O = sum_t P_t V8_t + sum_t rowsum(P_t) mu_t
    # and the second term is a bf16 K=16 UMMA per group of sixteen tiles with
    # the row sums as A and the means as B. Mu is therefore a UMMA operand
    # like K and V and must sit in shared memory. The load warp stages it
    # beside each V tile and the UMMA warp consumes it.
    smem_mu: SmemMuResource | None = None
    if cfg.vc_restores_means:
        smem_mu_pipeline_cfg = PipelineConfig.create_tma_umma_pipeline_cfg(
            num_stages=cfg.vc_mean_stages,
            # Under two-CTA UMMA each CTA stages the N/2 channels of the mean
            # operand its half of the M=256 step reads (like V columns).
            num_bytes=cfg.vc_mean_tile_bytes,
            producer_group=tma_producer_group,
            consumer_group=pipeline.CooperativeGroup(Agent.Thread),
            cta_layout_vmnk=cluster_shape_vmnk,
            advance_on_wait=True,
            num_bytes_per_warp_per_cta=cfg.vc_mean_tile_bytes // cfg.cta_group_size
            if two_cta
            else None,
            **tma_umma_leader_kwargs,
        )
        smem_mu = SmemMuResource(
            tma_mu_desc=tma_mu_desc,
            pipeline_config=smem_mu_pipeline_cfg,
            cfg=cfg,
            name="smem_mu",
        )

    # WorkQueue: persistent tile scheduler state (static or CLC dynamic), not
    # Q/K/V/O dataflow. Non-persistent launches omit it so each CTA executes
    # one tile directly from its hardware tile coordinate.
    work_queue: WorkQueue | None = None
    if not is_persistent and tile_sched_params is not None:
        raise ValueError(
            "non-persistent FMHA task managers must not receive tile_sched_params"
        )
    if is_clc_dynamic:
        if not is_persistent:
            raise ValueError("CLC dynamic scheduling requires persistent mode")
        # CLC dynamic: pipeline + CLC tile scheduler config. FMHA uses
        # single-CTA clusters.
        cluster_size = 1
        num_consumer_threads = cfg.block_warps * warp_size * cluster_size
        work_queue_pipeline_cfg = PipelineConfig.create_clc_fetch_async_pipeline_cfg(
            num_stages=1,
            num_bytes=16,
            producer_group=pipeline.CooperativeGroup(Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                Agent.Thread,
                num_consumer_threads,
            ),
            cta_layout_vmnk=cluster_shape_vmnk,
        )
        tile_scheduler_config = (
            TileSchedulerConfig.create_clc_dynamic_persistent_tile_scheduler_params(
                tile_scheduler_params=tile_sched_params,
                response_ptr=clc_response_ptr,
            )
        )
        work_queue_kwargs = {
            "tile_scheduler_config": tile_scheduler_config,
            "pipeline_config": work_queue_pipeline_cfg,
            "name": "work_queue",
        }
        if (cfg.has_varlen and not cfg.has_uniform_varlen) or g_seq_lens_kv is not None:
            work_queue = PackedContextWorkQueue(
                cfg=cfg,
                cum_seqlen_q=cum_seqlen_q,
                cum_seqlen_k=cum_seqlen_k,
                seq_lens_kv=g_seq_lens_kv,
                keep_empty_kv=writes_empty_dense_lse(cfg),
                **work_queue_kwargs,
            )
        else:
            work_queue = WorkQueue(**work_queue_kwargs)
    elif is_persistent:
        tile_scheduler_config = (
            TileSchedulerConfig.create_static_persistent_tile_scheduler_params(
                tile_scheduler_params=tile_sched_params,
            )
        )
        work_queue_kwargs = {
            "tile_scheduler_config": tile_scheduler_config,
            "name": "work_queue",
        }
        if (cfg.has_varlen and not cfg.has_uniform_varlen) or g_seq_lens_kv is not None:
            work_queue = PackedContextWorkQueue(
                cfg=cfg,
                cum_seqlen_q=cum_seqlen_q,
                cum_seqlen_k=cum_seqlen_k,
                seq_lens_kv=g_seq_lens_kv,
                keep_empty_kv=writes_empty_dense_lse(cfg),
                **work_queue_kwargs,
            )
        else:
            work_queue = WorkQueue(**work_queue_kwargs)

    # p_in_smem: one SMEM P tile per query group; softmax produces, UMMA consumes.
    smem_p_resources: list[SmemPResource | None] = [None, None]
    if cfg.p_in_smem:
        smem_p_resources = [
            SmemPResource(
                # Under two-CTA UMMA the leader's M=256 PV reads both CTAs' P
                # tiles, so both softmax groups signal the leader's barrier and
                # the UMMA commit releases both.
                pipeline_config=PipelineConfig.create_async_umma_pipeline_cfg(
                    num_stages=1,
                    producer_group=softmax_group_umma if two_cta else softmax_group,
                    consumer_group=umma_hw_group,
                    cta_layout_vmnk=cluster_shape_vmnk,
                    **tma_umma_leader_kwargs,
                ),
                cfg=cfg,
                group_idx=index,
                name=f"smem_p{index}",
            )
            for index in range(cfg.num_qkv_instances)
        ]
    smem_p0, smem_p1 = smem_p_resources
    # Sage ring transport (``SageKTransport.SMEM``): the load warp stages each
    # K tile's sfK words in a ring both softmax groups read.
    smem_sage_k: SmemSageKScalesResource | None = None
    if cfg.sage_k_transport is SageKTransport.SMEM:
        smem_sage_k = SmemSageKScalesResource(
            pipeline_config=PipelineConfig.create_async_async_pipeline_cfg(
                num_stages=cfg.sage_k_scale_stages,
                producer_group=pipeline.CooperativeGroup(Agent.Thread, warp_size),
                consumer_group=pipeline.CooperativeGroup(
                    Agent.Thread,
                    cfg.num_qkv_instances * num_softmax_warps * warp_size,
                ),
                cta_layout_vmnk=cluster_shape_vmnk,
                producer_op=pipeline.PipelineOp.AsyncLoad,
            ),
            cfg=cfg,
            sage_scales=sage_scales,
            num_kv_heads=num_kv_heads,
            name="smem_sage_k",
        )
    tmem_sp0 = TmemSPResource(
        pipeline_config=tmem_sp0_pipeline_cfg,
        cfg=cfg,
        tmem_s_offset=cfg.tmem_s0_offset,
        tmem_p_offset=cfg.tmem_p0_offset,
        q_half=0,
        q_offset=q_offset,
        cum_seqlen_q=cum_seqlen_q,
        cum_seqlen_k=cum_seqlen_k,
        seq_lens_kv=g_seq_lens_kv,
        max_seq_len_kv=max_seq_len_kv,
        variable_window_token_starts=variable_window_token_starts,
        variable_window_token_ends=variable_window_token_ends,
        variable_window_cta_starts=variable_window_cta_starts,
        variable_window_q_stride=variable_window_q_stride,
        scale_softmax_log2=scale_softmax_log2,
        smem_p=smem_p0,
        vc_q_scale=vc_q_scale,
        vc_k_scale=vc_k_scale,
        vc_repair_tiles=vc_repair_tiles,
        sage_scales=sage_scales,
        num_kv_heads=num_kv_heads,
        smem_k=smem_kv,
        name="tmem_sp0",
    )
    tmem_p0: TmemPResource | None = None
    if cfg.has_tmem_p_pipeline:
        tmem_p0 = TmemPResource(
            pipeline_config=tmem_p0_pipeline_cfg,
            cfg=cfg,
            tmem_p_offset=cfg.tmem_p0_offset,
            name="tmem_p0",
        )
    tmem_vec0 = TmemStatsResource(
        pipeline_config=tmem_vec0_pipeline_cfg,
        cfg=cfg,
        tmem_vec_offset=cfg.tmem_vec0_offset,
        scale_softmax_log2=scale_softmax_log2,
        output_scale=output_scale,
        lse_output=lse_output,
        attention_sinks=attention_sinks,
        cum_seqlen_q=cum_seqlen_q,
        query_seq_len=variable_window_q_stride,
        peer_idx=0,
        name="tmem_vec0",
    )
    smem_o_0 = SmemOResource(
        pipeline_config=smem_o_0_pipeline_cfg,
        cfg=cfg,
        stage_idx=0,
        tmem_vec_resource=tmem_vec0,
        sage_scales=sage_scales,
        num_kv_heads=num_kv_heads,
        o_sf=o_sf,
        o_sf_col_blocks=o_sf_col_blocks,
        num_qo_heads=num_qo_heads,
        name="smem_o_0",
    )
    gmem_o_0 = GmemOResource(
        tma_o_desc=tma_o_desc,
        cum_seqlen_q=cum_seqlen_q,
        cfg=cfg,
        stage_idx=0,
        name="gmem_o_0",
    )
    # TmemStatsDone barrier shared between MMA
    # (producer) and Correction (consumer). Prevents cross-tile aliasing races.
    tmem_stats_done_0 = TmemStatsDoneResource(
        pipeline_config=tmem_stats_done_0_pipeline_cfg,
        name="tmem_stats_done_0",
    )
    # P-prefix barriers: Softmax (producer) arrives after storing the first 64
    # keys of P, MMA (consumer) starts PV on them. One per query group.
    tmem_p_prefix_ready: list[TmemPPrefixReadyResource | None] = [None, None]
    if cfg.pv_half_overlap:
        tmem_p_prefix_ready = [
            TmemPPrefixReadyResource(
                # With two CTAs the P-half barrier is consumed by the leader's UMMA,
                # so it needs the AsyncUmma form.
                pipeline_config=(
                    PipelineConfig.create_async_umma_pipeline_cfg(
                        num_stages=1,
                        producer_group=softmax_group_umma,
                        consumer_group=umma_hw_group,
                        cta_layout_vmnk=cluster_shape_vmnk,
                        **tma_umma_leader_kwargs,
                    )
                    if two_cta
                    else PipelineConfig.create_async_async_pipeline_cfg(
                        num_stages=1,
                        producer_group=softmax_group,
                        consumer_group=mma_group,
                        cta_layout_vmnk=cluster_shape_vmnk,
                    )
                ),
                name=f"tmem_p_prefix_ready_{index}",
            )
            for index in range(2)
        ]
    tmem_p_prefix_ready_0, tmem_p_prefix_ready_1 = tmem_p_prefix_ready

    single_qkv_instance = cfg.single_qkv_instance
    tmem_sp1: TmemSPResource | None = None
    tmem_vec1: TmemStatsResource | None = None
    smem_o_1: SmemOResource | None = None
    gmem_o_1: GmemOResource | None = None
    s0s1_seq: S0S1SequenceResource | None = None
    tmem_stats_done_1: TmemStatsDoneResource | None = None

    if not single_qkv_instance:
        tmem_sp1 = TmemSPResource(
            pipeline_config=tmem_sp1_pipeline_cfg,
            cfg=cfg,
            tmem_s_offset=cfg.tmem_s1_offset,
            tmem_p_offset=cfg.tmem_p1_offset,
            q_half=1,
            q_offset=q_offset,
            cum_seqlen_q=cum_seqlen_q,
            cum_seqlen_k=cum_seqlen_k,
            seq_lens_kv=g_seq_lens_kv,
            max_seq_len_kv=max_seq_len_kv,
            variable_window_token_starts=variable_window_token_starts,
            variable_window_token_ends=variable_window_token_ends,
            variable_window_cta_starts=variable_window_cta_starts,
            variable_window_q_stride=variable_window_q_stride,
            scale_softmax_log2=scale_softmax_log2,
            smem_p=smem_p1,
            vc_q_scale=vc_q_scale,
            vc_k_scale=vc_k_scale,
            vc_repair_tiles=vc_repair_tiles,
            sage_scales=sage_scales,
            num_kv_heads=num_kv_heads,
            score_seed_owner=tmem_sp0,
            smem_k=smem_kv,
            name="tmem_sp1",
        )
        tmem_vec1 = TmemStatsResource(
            pipeline_config=tmem_vec1_pipeline_cfg,
            cfg=cfg,
            tmem_vec_offset=cfg.tmem_vec1_offset,
            scale_softmax_log2=scale_softmax_log2,
            output_scale=output_scale,
            lse_output=lse_output,
            attention_sinks=attention_sinks,
            cum_seqlen_q=cum_seqlen_q,
            query_seq_len=variable_window_q_stride,
            peer_idx=1,
            name="tmem_vec1",
        )
        smem_o_1 = SmemOResource(
            pipeline_config=smem_o_1_pipeline_cfg,
            cfg=cfg,
            stage_idx=1,
            tmem_vec_resource=tmem_vec1,
            sage_scales=sage_scales,
            num_kv_heads=num_kv_heads,
            o_sf=o_sf,
            o_sf_col_blocks=o_sf_col_blocks,
            num_qo_heads=num_qo_heads,
            name="smem_o_1",
        )
        gmem_o_1 = GmemOResource(
            tma_o_desc=tma_o_desc,
            cum_seqlen_q=cum_seqlen_q,
            cfg=cfg,
            stage_idx=1,
            name="gmem_o_1",
        )
        # S0-S1 sequence barrier: one sequencing resource shared between Softmax0
        # (producer) and Softmax1 (consumer), like other shared resources.
        s0s1_seq = S0S1SequenceResource(
            pipeline_config=s0s1_seq_pipeline_cfg,
            name="s0s1_seq",
        )
        tmem_stats_done_1 = TmemStatsDoneResource(
            pipeline_config=tmem_stats_done_1_pipeline_cfg,
            name="tmem_stats_done_1",
        )

    tmem_o_kwargs = tmem_o_extra_kwargs or {}
    tmem_o = TmemOResource(
        pipeline_config=tmem_o_pipeline_cfg,
        cfg=cfg,
        tmem_o0_offset=cfg.tmem_o0_offset,
        tmem_o1_offset=cfg.tmem_o1_offset,
        tmem_vec0_resource=tmem_vec0,
        tmem_vec1_resource=tmem_vec1,
        smem_p0_resource=smem_p0,
        smem_p1_resource=smem_p1,
        name="tmem_o",
        **tmem_o_kwargs,
    )

    # ---------------------------------------------------------------------------
    # Create tasks & dependency graph
    # ---------------------------------------------------------------------------
    # Per-task domains match the handwritten FMHA schedule's iteration counts:
    # - Softmax0/1: N iterations (one per KV tile)
    # - MMA/Load/Correction: N-1 iterations
    #   (HEAD handles first tile, LOOP handles remaining N-1)
    # - Epilogue/Padding: TAIL-only (domain does not matter, use N)
    #
    # With causal masking, the domain depends on the Q tile position: only
    # process K tiles where at least one Q row can attend (k <= q). The
    # CausalDomainTask subclass overrides get_domain(); seq_idx follows the
    # tile-coordinate order selected by the host launch.
    def scheduler_deps(*resources: MemoryResource) -> list[MemoryResource]:
        """Append the scheduler resource only for WorkQueue-backed launches."""
        deps = list(resources)
        if work_queue is not None:
            deps.append(work_queue)
        return deps

    mma_domain_kwargs = domain_n_minus_1_kwargs
    if single_qkv_instance and not cfg.has_tmem_p_pipeline:
        # The non-split single-instance schedule performs every QK/PV pair
        # inside its loop; it has no separate HEAD QK or TAIL PV iteration.
        mma_domain_kwargs = domain_n_kwargs
    load_task = create_load_task(
        gmem_qkv,
        smem_q,
        smem_kv if raw_kv is None else raw_kv,
        smem_v,
        work_queue,
        smem_page_offsets_kv=smem_page_offsets_kv,
        smem_page_offsets_v=smem_page_offsets_v,
        smem_mu=smem_mu,
        smem_sage_k=smem_sage_k,
        **domain_n_kwargs,
    )
    mma_task = create_mma_task(
        gmem_qkv,
        smem_q,
        smem_kv,
        smem_v,
        tmem_sp0,
        tmem_sp1,
        tmem_p0,
        tmem_o,
        tmem_stats_done_0,
        tmem_stats_done_1,
        work_queue,
        tmem_p_prefix_ready_0=tmem_p_prefix_ready_0,
        tmem_p_prefix_ready_1=tmem_p_prefix_ready_1,
        smem_p0=smem_p0,
        smem_p1=smem_p1,
        smem_mu=smem_mu,
        **mma_domain_kwargs,
    )

    # Causal query-paired moves masked/invalid K iterations from LOOP to TAIL
    # with no runtime branch. SP resources derive mask selection from cfg.
    softmax0_task = create_softmax_task(
        0,
        tmem_sp0,
        tmem_vec0,
        tmem_p0,
        s0s1_seq,
        work_queue,
        tmem_p_prefix_ready=tmem_p_prefix_ready_0,
        smem_p=smem_p0,
        smem_sage_k=smem_sage_k,
        **softmax0_domain_kwargs,
    )
    softmax1_task: Task | None = None
    if not single_qkv_instance:
        if tmem_sp1 is None or tmem_vec1 is None:
            raise ValueError("paired softmax scheduling requires peer-1 resources")
        softmax1_task = create_softmax_task(
            1,
            tmem_sp1,
            tmem_vec1,
            None,
            s0s1_seq,
            work_queue,
            tmem_p_prefix_ready=tmem_p_prefix_ready_1,
            smem_p=smem_p1,
            smem_sage_k=smem_sage_k,
            **softmax1_domain_kwargs,
        )
    correction_task = create_correction_task(
        tmem_vec0,
        tmem_vec1,
        tmem_o,
        smem_o_0,
        smem_o_1,
        gmem_o_0,
        gmem_o_1,
        tmem_stats_done_0,
        tmem_stats_done_1,
        work_queue,
        nvfp4_operands=(gmem_qkv, raw_kv, smem_kv)
        if cfg.is_fp8_q_nvfp4_kv and not cfg.has_kv_transform_warpgroup
        else None,
        **domain_n_minus_1_kwargs,
    )
    epilogue_task: Task | None = None
    freed_epilogue_task: Task | None = None
    if cfg.fuse_epilogue_into_correction:
        if not is_clc_dynamic:
            # Warp 10 remains part of the producer/correction warpgroup and
            # must participate in setmaxnreg before it becomes a scheduler.
            freed_epilogue_task = create_padding_task(
                work_queue,
                warp_idx=cfg.epilogue_warp_id,
                num_registers=cfg.num_regs_other,
                name="EpiloguePaddingTask",
                **domain_n_kwargs,
            )
    else:
        epilogue_task = create_epilogue_task(
            smem_o_0,
            smem_o_1,
            gmem_o_0,
            gmem_o_1,
            work_queue,
            **domain_n_kwargs,
        )
    scheduler_task: Task | None = None
    if is_clc_dynamic:
        scheduler_task = create_scheduler_task(
            work_queue,
            warp_idx=(
                cfg.epilogue_warp_id
                if cfg.fuse_epilogue_into_correction
                else cfg.empty_warp_id
            ),
            num_registers=cfg.num_regs_other,
            domain=0,
        )
    if smem_page_offsets_kv is not None:
        # Paged-KV: the auxiliary warp prefetches page-table entries instead
        # of padding and still participates in setmaxnreg.sync.
        auxiliary_task = create_page_offsets_task(
            gmem_qkv,
            smem_page_offsets_kv,
            work_queue,
            num_registers=cfg.num_regs_other,
            smem_page_offsets_v=smem_page_offsets_v,
            **domain_n_kwargs,
        )
    elif scheduler_task is not None and not cfg.fuse_epilogue_into_correction:
        # D128 retains the original topology where the scheduler itself is the
        # final warp-group participant.
        auxiliary_task = scheduler_task
        scheduler_task = None
    else:
        # setmaxnreg.sync requires every warp in the final warp group to
        # participate, so the empty warp needs a padding/scheduler task.
        auxiliary_task = create_padding_task(
            work_queue,
            warp_idx=cfg.empty_warp_id,
            num_registers=cfg.num_regs_other,
            **domain_n_kwargs,
        )

    task_list = [softmax0_task]
    if softmax1_task is not None:
        task_list.append(softmax1_task)
    task_list.extend([correction_task, mma_task, load_task])
    if cfg.has_kv_transform_warpgroup:
        task_list.append(
            create_kv_transform_task(
                gmem_qkv, raw_kv, smem_kv, work_queue, **domain_n_kwargs
            )
        )
    if epilogue_task is not None:
        task_list.append(epilogue_task)
    if freed_epilogue_task is not None:
        task_list.append(freed_epilogue_task)
    if scheduler_task is not None:
        task_list.append(scheduler_task)
    task_list.append(auxiliary_task)

    if single_qkv_instance:
        tmem_o_source = tmem_p0 if tmem_p0 is not None else tmem_sp0
        tmem_o_dependencies = scheduler_deps(tmem_o_source)
    else:
        if (
            tmem_sp1 is None
            or tmem_vec1 is None
            or smem_o_1 is None
            or gmem_o_1 is None
            or s0s1_seq is None
            or tmem_stats_done_1 is None
        ):
            raise ValueError("paired resource graph requires peer-1 resources")
        tmem_o_dependencies = scheduler_deps(
            tmem_sp0,
            tmem_sp1,
            *([smem_p0, smem_p1] if cfg.p_in_smem else []),
        )

    smem_kv_deps: list[MemoryResource] = [gmem_qkv]
    if smem_page_offsets_kv is not None:
        smem_kv_deps.append(smem_page_offsets_kv)
    if smem_page_offsets_v is not None and not cfg.split_kv_pipelines:
        smem_kv_deps.append(smem_page_offsets_v)
    stats_done_0_deps = [] if cfg.stats_via_smem else [tmem_stats_done_0]
    # One entry when K and V share the buffer, and
    # two otherwise (e.g. when K/V are different dtypes)
    smem_kv_resources = (smem_kv, smem_v) if cfg.split_kv_pipelines else (smem_kv,)
    resource_dependency_graph: dict[MemoryResource, list[MemoryResource]] = {
        smem_q: scheduler_deps(gmem_qkv),
        smem_kv: scheduler_deps(*smem_kv_deps),
    }
    if raw_kv is not None:
        resource_dependency_graph[raw_kv] = scheduler_deps(*smem_kv_deps)
        resource_dependency_graph[smem_kv] = scheduler_deps(raw_kv, gmem_qkv)
    if cfg.split_kv_pipelines:
        smem_v_deps: list[MemoryResource] = [gmem_qkv]
        if smem_page_offsets_v is not None:
            smem_v_deps.append(smem_page_offsets_v)
        resource_dependency_graph[smem_v] = scheduler_deps(*smem_v_deps)
    if smem_mu is not None:
        resource_dependency_graph[smem_mu] = scheduler_deps(gmem_qkv)
    resource_dependency_graph.update(
        {
            tmem_sp0: scheduler_deps(
                tmem_sp0, smem_q, *smem_kv_resources, *stats_done_0_deps
            ),
            tmem_vec0: scheduler_deps(tmem_sp0),
            tmem_o: tmem_o_dependencies,
            smem_o_0: scheduler_deps(tmem_vec0, tmem_o),
            gmem_o_0: scheduler_deps(smem_o_0),
        }
    )
    if not cfg.stats_via_smem:
        resource_dependency_graph[tmem_stats_done_0] = [tmem_vec0]
    if tmem_p0 is not None:
        resource_dependency_graph[tmem_p0] = scheduler_deps(tmem_sp0)
    if smem_p0 is not None:
        resource_dependency_graph[smem_p0] = scheduler_deps(tmem_sp0)
    if smem_p1 is not None and tmem_sp1 is not None:
        resource_dependency_graph[smem_p1] = scheduler_deps(tmem_sp1)
    if not single_qkv_instance:
        resource_dependency_graph.update(
            {
                tmem_sp1: scheduler_deps(
                    tmem_sp1,
                    smem_q,
                    *smem_kv_resources,
                    s0s1_seq,
                    *([] if cfg.stats_via_smem else [tmem_stats_done_1]),
                ),
                tmem_vec1: scheduler_deps(tmem_sp1),
                smem_o_1: scheduler_deps(tmem_vec1, tmem_o),
                gmem_o_1: scheduler_deps(smem_o_1),
                s0s1_seq: [tmem_sp0],
            }
        )
        if not cfg.stats_via_smem:
            resource_dependency_graph[tmem_stats_done_1] = [tmem_vec1]
        if cfg.pv_half_overlap:
            resource_dependency_graph[tmem_p_prefix_ready_0] = scheduler_deps(tmem_sp0)
            resource_dependency_graph[tmem_p_prefix_ready_1] = scheduler_deps(tmem_sp1)
    if work_queue is not None:
        resource_dependency_graph[work_queue] = [work_queue] if is_clc_dynamic else []
    if smem_page_offsets_kv is not None:
        resource_dependency_graph[smem_page_offsets_kv] = scheduler_deps(gmem_qkv)
    if smem_sage_k is not None:
        resource_dependency_graph[smem_sage_k] = scheduler_deps(gmem_qkv)
    if smem_page_offsets_v is not None:
        resource_dependency_graph[smem_page_offsets_v] = scheduler_deps(gmem_qkv)

    smem_allocator = SmemAllocator()
    registered_smem_resource_ids: set[int] = set()

    def add_smem_resource(resource: MemoryResource | None) -> None:
        """Register one resource's data and barriers exactly once."""
        if resource is None or id(resource) in registered_smem_resource_ids:
            return
        smem_allocator.add_resource(resource)
        registered_smem_resource_ids.add(id(resource))

    add_smem_resource(smem_q)
    add_smem_resource(smem_kv)
    add_smem_resource(raw_kv)
    if cfg.split_kv_pipelines:
        add_smem_resource(smem_v)
    if smem_mu is not None:
        add_smem_resource(smem_mu)
    if smem_page_offsets_kv is not None:
        add_smem_resource(smem_page_offsets_kv)
    if smem_page_offsets_v is not None:
        add_smem_resource(smem_page_offsets_v)
    add_smem_resource(smem_sage_k)
    # Register every pipeline resource, including pipeline-only TMEM handoffs,
    # with the unified allocator.  Otherwise CUTLASS materializes those
    # barriers as separate dynamic-SMEM arrays that the capacity selector
    # cannot see.
    add_smem_resource(tmem_sp0)
    if tmem_p0 is not None:
        add_smem_resource(tmem_p0)
    if smem_p0 is not None:
        add_smem_resource(smem_p0)
    if smem_p1 is not None:
        add_smem_resource(smem_p1)
    add_smem_resource(tmem_vec0)
    add_smem_resource(tmem_o)
    if not cfg.stats_via_smem:
        add_smem_resource(tmem_stats_done_0)
    if tmem_sp1 is not None:
        add_smem_resource(tmem_sp1)
    if tmem_vec1 is not None:
        add_smem_resource(tmem_vec1)
    if s0s1_seq is not None:
        add_smem_resource(s0s1_seq)
    add_smem_resource(tmem_p_prefix_ready_0)
    add_smem_resource(tmem_p_prefix_ready_1)
    if tmem_stats_done_1 is not None and not cfg.stats_via_smem:
        add_smem_resource(tmem_stats_done_1)
    if work_queue is not None and work_queue.pipeline_config is not None:
        add_smem_resource(work_queue)
    if single_qkv_instance:
        add_smem_resource(smem_o_0)
        add_smem_resource(gmem_o_0)
        smem_allocator.add_alias_group(
            [
                [smem_o_0.alloc],
                [gmem_o_0.alloc],
            ]
        )
    else:
        add_smem_resource(smem_o_0)
        add_smem_resource(smem_o_1)
        add_smem_resource(gmem_o_0)
        add_smem_resource(gmem_o_1)
        smem_allocator.add_alias_group(
            [
                [smem_o_0.alloc],
                [gmem_o_0.alloc],
            ]
        )
        smem_allocator.add_alias_group(
            [
                [smem_o_1.alloc],
                [gmem_o_1.alloc],
            ]
        )
    tmem_ptr_alloc = smem_allocator.add_tmem_ptr(
        SmemAllocation("tmem_ptr_i32", dtype=cutlass.Int32, count=2, alignment=4)
    )
    dealloc_mbar_alloc = smem_allocator.add(
        SmemAllocation("tmem_dealloc_mbar", dtype=cutlass.Int64, alignment=8)
    )
    peer_dealloc_mbar_alloc = smem_allocator.add(
        SmemAllocation("tmem_peer_dealloc_mbar", dtype=cutlass.Int64, alignment=8)
    )
    clc_response_alloc: SmemAllocation | None = None
    if is_clc_dynamic and clc_response_ptr is None:
        # Keep the CLC response inside the unified TS allocation. The kernel
        # derives its pointer from this descriptor after allocate(), so no
        # assumption about its physical offset is required.
        assert work_queue is not None
        assert work_queue.pipeline_config is not None
        clc_response_alloc = smem_allocator.add(
            SmemAllocation(
                "clc_response",
                dtype=cutlass.Int128,
                count=work_queue.pipeline_config.num_stages,
                alignment=16,
            )
        )
    smem_allocator.compute_layout()
    kv_stages = cfg.kv_stage_k + (cfg.kv_stage_v if cfg.split_kv_pipelines else 0)
    expected_barrier_bytes = (
        sum(
            context_pipeline_stage_counts(
                cfg,
                kv_stages=kv_stages,
                is_clc_dynamic=is_clc_dynamic,
            ).values()
        )
        * PIPELINE_BARRIER_BYTES_PER_STAGE
    )
    if smem_allocator.barrier_smem_bytes != expected_barrier_bytes:
        raise AssertionError(
            "context pipeline barrier accounting drifted: allocator has "
            f"{smem_allocator.barrier_smem_bytes} bytes, topology requires "
            f"{expected_barrier_bytes} bytes"
        )

    tmem_allocator = TmemAllocator()
    if single_qkv_instance:
        tmem_allocator.add_resource(tmem_o)
        tmem_allocator.add_resource(tmem_sp0)
        tmem_allocator.add_resource(tmem_vec0)
        if cfg.stage_scoped_tmem_stats and not cfg.stats_via_smem:
            tmem_allocator.add_alias_group(
                [
                    [tmem_sp0.alloc],
                    [tmem_vec0.alloc],
                ]
            )
    else:
        tmem_allocator.add_resource(tmem_sp0)
        tmem_allocator.add_resource(tmem_sp1)
        tmem_allocator.add_resource(tmem_vec0)
        tmem_allocator.add_resource(tmem_vec1)
        tmem_allocator.add_resource(tmem_o)
        tmem_allocator.add_alias_group(
            [
                [tmem_sp0.alloc],
                [tmem_vec0.alloc],
            ]
        )
        tmem_allocator.add_alias_group(
            [
                [tmem_sp1.alloc],
                [tmem_vec1.alloc],
            ]
        )
    tmem_allocator.compute_layout()

    skip = not isinstance(num_kv_tiles, int)
    # skip_validation only downgrades errors to warnings. Exhaustive searches
    # over a symbolic JIT domain add cold-start cost without an offline proof.
    if exhaustive_deadlock_race_check is None:
        exhaustive_deadlock_race_check = not skip
    task_manager = TaskManager(
        tasks=task_list,
        resource_dependency_graph=resource_dependency_graph,
        skip_validation=skip,
        verbose=not skip,
        smem_allocator=smem_allocator,
        tmem_allocator=tmem_allocator,
        exhaustive_deadlock_race_check=exhaustive_deadlock_race_check,
        assume_pdl_wait_completed=cfg.enable_pdl,
    )

    if single_qkv_instance:
        tmem_resources = [tmem_sp0, tmem_vec0, tmem_o, smem_o_0]
    else:
        tmem_resources = [
            tmem_sp0,
            tmem_sp1,
            tmem_vec0,
            tmem_vec1,
            tmem_o,
            smem_o_0,
            smem_o_1,
        ]
    return (
        task_manager,
        tmem_resources,
        tmem_ptr_alloc,
        dealloc_mbar_alloc,
        peer_dealloc_mbar_alloc,
        work_queue,
        clc_response_alloc,
    )


def build_fmha_task_manager(
    cfg: FmhaConfig,
    tile_sched_params: (
        utils.PersistentTileSchedulerParams
        | utils.ClcDynamicPersistentTileSchedulerParams
        | None
    ),
    tma_q_desc: cutlass.Pointer | None,
    tma_k_desc: cutlass.Pointer | None,
    tma_v_desc: cutlass.Pointer | None,
    tma_o_desc: cutlass.Pointer | None,
    cum_seqlen_q: cute.Tensor | None,
    cum_seqlen_k: cute.Tensor | None,
    num_kv_tiles: int | Int32,
    q_scales: cute.Tensor | None = None,
    k_scales: cute.Tensor | None = None,
    v_scales: cute.Tensor | None = None,
    variable_window_token_starts: cute.Tensor | None = None,
    variable_window_token_ends: cute.Tensor | None = None,
    variable_window_cta_starts: cute.Tensor | None = None,
    variable_window_q_stride: int | Int32 = 0,
    scale_softmax_log2: Float32 | None = None,
    output_scale: Float32 | cute.Tensor | None = None,
    lse_output: cute.Tensor | None = None,
    attention_sinks: cute.Tensor | None = None,
    o_sf: cute.Tensor | None = None,
    o_sf_col_blocks: int | Int32 = 0,
    num_qo_heads: int | Int32 = 0,
    q_offset: int | Int32 = 0,
    g_block_tables: cute.Pointer | None = None,
    block_table_row_stride: int | Int32 = 0,
    g_seq_lens_kv: cute.Pointer | None = None,
    max_seq_len_kv: int | Int32 | None = None,
    tma_mu_desc: cutlass.Pointer | None = None,
    vc_q_scale: cute.Tensor | None = None,
    vc_k_scale: cute.Tensor | None = None,
    vc_repair_tiles: int = 0,
    sage_scales: cute.Pointer | None = None,
    num_kv_heads: int | Int32 = 0,
    is_persistent: bool = True,
    is_clc_dynamic: bool = False,
    clc_response_ptr: cute.Pointer | None = None,
    exhaustive_deadlock_race_check: bool | None = None,
) -> Tuple[
    TaskManager,
    list[MemoryResource],
    SmemAllocation,
    SmemAllocation,
    SmemAllocation,
    WorkQueue | None,
    SmemAllocation | None,
]:
    """Build the FMHA TaskManager using the shared context TS graph.

    Runtime scale arguments follow the same contract as
    :func:`build_context_task_manager`: runtime float32 scalar operands
    carried through task-local auxiliary dataflow.
    """
    if (
        cfg.causal_single_kv_tile
        and isinstance(num_kv_tiles, int)
        and num_kv_tiles != 1
    ):
        raise ValueError(
            "causal_single_kv_tile requires exactly one compile-time K/V tile"
        )
    if cfg.causal_single_kv_tile and (cfg.use_paged_kv or cfg.has_varlen):
        raise ValueError("causal_single_kv_tile requires fixed contiguous K/V storage")
    domain_num_kv_tiles = num_kv_tiles
    if cfg.skip_causal_invalid_peer0:
        # Query-paired causal skips peer0 work with a constexpr last-loop test.
        # Partial final CTAs need the task domain padded so the extra peer0 slot
        # remains statically invalid; aligned static domains need no padding.
        paired_kv_tiles = (cfg.cta_tiler[0] + cfg.kv_tile_n - 1) // cfg.kv_tile_n
        if not isinstance(num_kv_tiles, int) or num_kv_tiles % paired_kv_tiles != 0:
            domain_num_kv_tiles = (
                cute.ceil_div(num_kv_tiles, paired_kv_tiles) * paired_kv_tiles
            )
    if cfg.reuses_page_table_windows:
        # The paged plan's maximum page count is compile-time semantic geometry.
        # Its tile count equals ceil(max_seq_len_kv / kv_tile_n), so exposing it
        # here gives stock TaskManager a structural stride-window loop without a
        # shape-tuned threshold or a custom control-flow feature.
        pages_per_kv_tile = cfg.kv_tile_n // cfg.num_tokens_per_page
        static_paged_num_kv_tiles = (
            cfg.max_num_pages_per_seq_kv + pages_per_kv_tile - 1
        ) // pages_per_kv_tile
        domain_num_kv_tiles = static_paged_num_kv_tiles
    # Keep equal-length fixed launches constexpr-zero while preserving the
    # runtime per-request offset path for packed/bottom-right attention.
    effective_q_offset = q_offset if cfg.has_q_offset else 0
    domain_policy = select_fmha_domain_policy(
        cfg,
        num_kv_tiles=domain_num_kv_tiles,
        q_offset=effective_q_offset,
        # A uniform packed plan remains uniform under its replay contract, so
        # keep that specialization free of redundant GMEM indptr loads. Mixed
        # packed and paged plans derive their causal domain from per-run Q
        # offsets and the corresponding contiguous or paged K/V lengths.
        cum_seqlen_q=(
            cum_seqlen_q if cfg.has_varlen and not cfg.has_uniform_varlen else None
        ),
        cum_seqlen_k=(
            cum_seqlen_k if cfg.has_varlen and not cfg.has_uniform_varlen else None
        ),
        seq_lens_kv=(g_seq_lens_kv if cfg.use_paged_kv else None),
        variable_window_token_starts=variable_window_token_starts,
        variable_window_token_ends=variable_window_token_ends,
        variable_window_cta_starts=variable_window_cta_starts,
        variable_window_q_stride=variable_window_q_stride,
    )

    return build_context_task_manager(
        cfg=cfg,
        tile_sched_params=tile_sched_params,
        tma_q_desc=tma_q_desc,
        tma_k_desc=tma_k_desc,
        tma_v_desc=tma_v_desc,
        tma_o_desc=tma_o_desc,
        tma_mu_desc=tma_mu_desc,
        vc_q_scale=vc_q_scale,
        vc_k_scale=vc_k_scale,
        q_scales=q_scales,
        k_scales=k_scales,
        v_scales=v_scales,
        vc_repair_tiles=vc_repair_tiles,
        cum_seqlen_q=cum_seqlen_q,
        cum_seqlen_k=cum_seqlen_k,
        variable_window_token_starts=variable_window_token_starts,
        variable_window_token_ends=variable_window_token_ends,
        variable_window_cta_starts=variable_window_cta_starts,
        variable_window_q_stride=variable_window_q_stride,
        scale_softmax_log2=scale_softmax_log2,
        output_scale=output_scale,
        sage_scales=sage_scales,
        num_kv_heads=num_kv_heads,
        lse_output=lse_output,
        attention_sinks=attention_sinks,
        o_sf=o_sf,
        o_sf_col_blocks=o_sf_col_blocks,
        num_qo_heads=num_qo_heads,
        g_block_tables=g_block_tables,
        block_table_row_stride=block_table_row_stride,
        g_seq_lens_kv=g_seq_lens_kv,
        max_seq_len_kv=max_seq_len_kv,
        num_kv_tiles=domain_num_kv_tiles,
        q_offset=effective_q_offset,
        domain_n_kwargs=domain_policy.domain_n_kwargs,
        domain_n_minus_1_kwargs=domain_policy.domain_n_minus_1_kwargs,
        softmax0_domain_kwargs=domain_policy.softmax0_domain_kwargs,
        softmax1_domain_kwargs=domain_policy.softmax1_domain_kwargs,
        is_persistent=is_persistent,
        is_clc_dynamic=is_clc_dynamic,
        clc_response_ptr=clc_response_ptr,
        exhaustive_deadlock_race_check=exhaustive_deadlock_race_check,
    )


def compact_q_prefix_min_rows(q: cute.Tensor) -> int | None:
    """Rows needed for a proven 128 KiB contiguous prefix, or None if unproven."""
    if len(q.shape) != 3:
        return None
    h, d = q.shape[1:]
    element_bits = q.element_type.width
    if not all(isinstance(x, int) for x in (h, d, element_bits, *q.stride)):
        return None
    if h <= 0 or d <= 0 or element_bits not in (8, 16):
        return None
    if tuple(q.stride) != (h * d, d, 1):
        return None
    row_bytes = h * d * (element_bits // 8)
    return (128 * 1024 + row_bytes - 1) // row_bytes


def configure_common_launch_flags(
    cfg: FmhaConfig,
    *,
    d: int,
    h_r: int,
    is_causal: bool,
    balance_causal_workload: bool,
    window_size_left: int,
    has_variable_window: bool,
) -> None:
    """Fill launch flags shared by query-paired and head-paired modes."""
    cfg.h_r = h_r
    cfg.is_causal = is_causal
    cfg.balance_causal_workload = balance_causal_workload
    cfg.window_size_left = window_size_left
    cfg.has_variable_window = has_variable_window


def configure_early_tile_sum_policy(
    cfg: FmhaConfig,
    *,
    is_persistent: bool,
) -> None:
    """Couple the concrete early-sum algorithm to its register budget."""
    # The current implementation has the Q2/KV1 paired topology and the D256
    # single-instance topology.  Q2/KV1 benefits across scheduler and head
    # mappings; keep the persistence condition explicit for parity with the
    # upstream policy if another paired geometry is added later.
    # D256 staged FP8 retires each probability through conversion and row-sum
    # reduction eight values after EXP2. It therefore returns a scalar tile
    # sum through the same task-local path as the paired early-sum policy while
    # retaining the D256 200/192/112 register split below.
    # D128 uses the same early-sum dataflow for every scheduler and storage
    # layout; scheduler selection must not silently change its math pipeline.
    cfg.enable_early_tile_sum = cfg.uses_d256_fp8_softmax_cadence or (
        cfg.uses_early_tile_sum and (not cfg.single_qkv_instance or is_persistent)
    )
    if cfg.single_qkv_instance:
        return
    if not cfg.enable_early_tile_sum:
        # Preserve the established register split for unsupported paired paths.
        # The legacy 192/96/32 fallback serves Q1/KV2, which is not implemented.
        return
    (
        cfg.num_regs_softmax,
        cfg.num_regs_correction,
        cfg.num_regs_other,
    ) = (
        EARLY_TILE_SUM_CAUSAL_REGISTER_BUDGET
        if cfg.is_causal
        else EARLY_TILE_SUM_DENSE_REGISTER_BUDGET
    )

    # MLA's additional live K descriptor benefits from the reference's
    # softmax/correction split while staying within the same register budget.
    if cfg.logical_head_dim_qk == 192 and cfg.is_causal and cfg.q_dtype.width == 8:
        cfg.num_regs_softmax = 184
        cfg.num_regs_correction = 96
        cfg.num_regs_other = 48


def configure_head_dim_staging(
    cfg: FmhaConfig, *, head_dim_per_stage: int = 128
) -> None:
    """Stage K/V by head slices and keep O staging within the SMEM budget."""
    cfg.head_dim_per_stage_kv = 0
    cfg.num_head_dim_stages_k = 1
    cfg.num_head_dim_stages_v = 1
    cfg.num_o_head_dim_stages = 1
    cfg.stage_kv_by_head_dim = False
    cfg.stage_o_by_head_dim = False
    if cfg.p_in_smem and cfg.logical_head_dim_qk != 192:
        # Stage O in 64-wide halves to free 32 KB of SMEM for the two P tiles.
        # The 192/128 path keeps its K/V slices and 128-wide O below.
        cfg.head_dim_per_stage_o = 64
        cfg.num_o_head_dim_stages = cfg.epi_tile[1] // cfg.head_dim_per_stage_o
        cfg.stage_o_by_head_dim = True
        return
    if cfg.num_qkv_instances != 1 and cfg.logical_head_dim_qk != 192:
        return
    if head_dim_per_stage not in (128, 192):
        raise ValueError("head staging must use 128 or 192 channels")
    if head_dim_per_stage == 192:
        if not (
            cfg.logical_head_dim_qk == 192
            and cfg.single_qkv_instance
            and cfg.q_dtype.width == cfg.v_mma_dtype.width == 16
        ):
            raise ValueError(
                "Full D192 staging requires single-instance D192 with 16-bit Q/K/V"
            )
        cfg.qk_mma_tiler = (*cfg.qk_mma_tiler[:2], 192)
        cfg.pv_mma_tiler = (cfg.pv_mma_tiler[0], 192, cfg.pv_mma_tiler[2])
        cfg.epi_tile = cfg.pv_mma_tiler[:2]
    cfg.head_dim_per_stage_kv = head_dim_per_stage
    cfg.num_head_dim_stages_k = cfg.qk_mma_tiler[2] // cfg.head_dim_per_stage_kv
    cfg.num_head_dim_stages_v = (
        cfg.pv_mma_tiler[1] + cfg.head_dim_per_stage_kv - 1
    ) // cfg.head_dim_per_stage_kv
    # Output staging can use narrower head bands. Unlike the single-query schedule, paired
    # 16-bit Q/O needs two 64-wide O buffers to leave room for both Q tiles
    # and a complete K/K/V cadence. FP8 can retain 128-wide O stores.
    cfg.head_dim_per_stage_o = (
        64
        if (
            (not cfg.single_qkv_instance or head_dim_per_stage == 192)
            and cfg.q_dtype.width == 16
            and cfg.o_dtype.width == 16
        )
        else 128
    )
    cfg.num_o_head_dim_stages = (
        cfg.epi_tile[1] + cfg.head_dim_per_stage_o - 1
    ) // cfg.head_dim_per_stage_o
    cfg.stage_kv_by_head_dim = True
    cfg.stage_o_by_head_dim = cfg.single_qkv_instance or cfg.num_o_head_dim_stages > 1
    # Default K/V staging stays 128-wide. Smaller O stages let paired geometry
    # retain its K/V ring without exceeding Blackwell's SMEM budget.


def configure_head_paired_tilers(
    cfg: FmhaConfig,
    *,
    mma_tiler_mn: tuple[int, int],
    d: int,
) -> None:
    """Set CTA/MMA/epilogue tile shapes for head-paired FMHA."""
    # Head-paired maps the two peer tiles onto Q heads instead of sequence
    # rows, so it keeps a one-tile CTA shape while reusing the same FmhaConfig
    # and task-manager entry point as query-paired FMHA.
    mma_tiler = (*mma_tiler_mn, d)
    cfg.qk_mma_tiler = mma_tiler
    cfg.pv_mma_tiler = (mma_tiler[0], mma_tiler[2], mma_tiler[1])
    cfg.epi_tile = cfg.pv_mma_tiler[:2]


def configure_head_paired_tma_copy_metadata(
    cfg: FmhaConfig,
    *,
    q_dtype: type,
    k_dtype: type,
    v_dtype: type,
    o_dtype: type,
) -> None:
    """Derive TMA copy granularities for head-paired Q/K/V/O tensors."""
    inner_dim_size = cfg.smem_q_head_dim * q_dtype.width // 8
    cfg.tma_copy_qkv_iters = 1
    if inner_dim_size % 128 == 0:
        cfg.tma_copy_qkv_iters = inner_dim_size // 128
    elif inner_dim_size != 64 and inner_dim_size != 32:
        raise RuntimeError(f"Unsupported inner dimension size: {inner_dim_size}")
    tma_copy_qkv_granu_inner = cfg.smem_q_head_dim // cfg.tma_copy_qkv_iters

    cfg.q_tile_m = cfg.qk_mma_tiler[0]
    cfg.tma_copy_q_elements = cfg.sQ_shape[1]
    cfg.tma_copy_q_granu_inner = tma_copy_qkv_granu_inner
    cfg.tma_copy_q_granu_elems = cfg.tma_copy_q_elements // cfg.tma_copy_qkv_iters
    cfg.tma_copy_q_bytes = cfg.tma_copy_q_elements * q_dtype.width // 8

    cfg.seq_tile_n = cfg.qk_mma_tiler[1]
    cfg.kv_tile_n = cfg.qk_mma_tiler[1]
    kv_head_dim = (
        cfg.head_dim_per_stage_kv if cfg.stage_kv_by_head_dim else cfg.qk_mma_tiler[2]
    )
    cfg.tma_copy_kv_elements = cfg.sK_shape[1]
    cfg.tma_copy_kv_granu_inner = tma_copy_qkv_granu_inner
    cfg.tma_copy_kv_stage_iters = kv_head_dim // tma_copy_qkv_granu_inner
    cfg.tma_copy_kv_granu_elems = (
        cfg.tma_copy_kv_elements // cfg.tma_copy_kv_stage_iters
    )
    cfg.tma_copy_kv_bytes = cfg.tma_copy_kv_elements * k_dtype.width // 8

    v_inner_dim_size = cfg.smem_v_head_dim * v_dtype.width // 8
    cfg.tma_copy_v_iters = 1
    if v_inner_dim_size % 128 == 0:
        cfg.tma_copy_v_iters = v_inner_dim_size // 128
    elif v_inner_dim_size != 64 and v_inner_dim_size != 32:
        raise RuntimeError(f"Unsupported inner dimension size: {v_inner_dim_size}")
    cfg.tma_copy_v_granu_inner = cfg.smem_v_head_dim // cfg.tma_copy_v_iters
    cfg.tma_copy_v_stage_iters = kv_head_dim // cfg.tma_copy_v_granu_inner
    cfg.tma_copy_v_granu_elems = cfg.tma_copy_kv_elements // cfg.tma_copy_v_stage_iters
    cfg.tma_copy_v_bytes = cfg.tma_copy_kv_elements * v_dtype.width // 8

    output_inner_dim_size = cfg.smem_o_head_dim * o_dtype.width // 8
    cfg.tma_copy_o_iters = 1
    if output_inner_dim_size % 128 == 0:
        cfg.tma_copy_o_iters = output_inner_dim_size // 128
    elif output_inner_dim_size != 64 and output_inner_dim_size != 32:
        raise RuntimeError(
            f"Unsupported output inner dimension size: {output_inner_dim_size}"
        )
    cfg.tma_copy_o_granu_inner = cfg.smem_o_head_dim // cfg.tma_copy_o_iters
    o_head_dim = (
        cfg.head_dim_per_stage_o if cfg.stage_o_by_head_dim else cfg.epi_tile[1]
    )
    cfg.tma_copy_o_stage_iters = o_head_dim // cfg.tma_copy_o_granu_inner
    cfg.tma_copy_o_elements = cfg.epi_tile[0] * o_head_dim
    cfg.tma_copy_o_granu_elems = cfg.tma_copy_o_elements // cfg.tma_copy_o_stage_iters


def configure_kv_ring_depths(cfg: FmhaConfig, *, is_clc_dynamic: bool) -> None:
    """Select one shared K/V ring or, for mixed dtypes, size K and V independently.

    MXFP8 Q/K also splits the rings, since only the K stages carry a scale atom
    and one ring has one transaction byte count."""
    cfg.split_kv_pipelines = (
        cfg.q_dtype.width != cfg.v_mma_dtype.width or cfg.use_mxfp8_qk
    )
    cfg.kv_stage_k = cfg.kv_stage
    cfg.kv_stage_v = cfg.kv_stage
    if not cfg.split_kv_pipelines:
        # Same-width K and V share one ring: deepen it to what the SMEM budget
        # allows after every other buffer, as FA4 does.
        n_stages = max(
            cfg.kv_stage,
            infer_single_instance_kv_stages(
                cfg, is_clc_dynamic=is_clc_dynamic, require_cadence=False
            ),
        )
        if cfg.kv_ring_stages:
            n_stages = max(
                cfg.num_head_dim_stages_k + cfg.num_head_dim_stages_v,
                cfg.kv_ring_stages,
            )
        if cfg.vc_restores_means and n_stages < 2:
            # The tail holds the last two tile-mean operands at once.
            raise ValueError(
                f"VC-Attention needs at least 2 K/V stages, kv_ring_stages gives {n_stages}"
            )
        cfg.kv_stage = n_stages
        cfg.kv_stage_k = n_stages
        cfg.kv_stage_v = n_stages
        return
    # Mixed dtypes require separate K and V rings. Size each ring from one
    # cadence up to cfg.kv_stage against the shared SMEM budget.
    budget_bytes = kv_ring_smem_budget_bytes(cfg, is_clc_dynamic=is_clc_dynamic)
    kv_head_dim = (
        cfg.head_dim_per_stage_kv if cfg.stage_kv_by_head_dim else cfg.qk_mma_tiler[2]
    )
    kv_rows_per_cta = cfg.qk_mma_tiler[1] // cfg.cta_group_size
    k_stage_footprint = (
        kv_rows_per_cta * kv_head_dim * cfg.q_dtype.width // 8
        + (MX_SCALE_TILE_BYTES if cfg.use_mxfp8_qk else 0)
        + PIPELINE_BARRIER_BYTES_PER_STAGE
    )
    v_stage_footprint = (
        kv_rows_per_cta * kv_head_dim * cfg.v_mma_dtype.width // 8
        + PIPELINE_BARRIER_BYTES_PER_STAGE
    )
    if cfg.vc_restores_means:
        v_stage_footprint += cfg.vc_mean_tile_bytes + PIPELINE_BARRIER_BYTES_PER_STAGE
    # K and V share the same head_dim and head_dim_per_stage_kv, so their
    # minimum ring depths (num_head_dim_stages) are equal and both rings are sized identically.
    cadence = cfg.num_head_dim_stages_k
    n_stages = budget_bytes // (k_stage_footprint + v_stage_footprint)
    if n_stages < cadence:
        raise ValueError(
            f"split K/V staging requires at least {cadence} stages per ring "
            f"({cadence * (k_stage_footprint + v_stage_footprint)} bytes), but the "
            f"shared-memory budget fits only {budget_bytes} bytes"
        )
    if cfg.vc_restores_means and n_stages < 2:
        # The tail holds the last two tile-mean operands at once.
        raise ValueError(
            f"VC-Attention needs at least 2 stages per K/V ring, but the "
            f"shared-memory budget of {budget_bytes} bytes fits only {n_stages}"
        )
    if cfg.kv_ring_stages:
        n_stages = max(cadence, cfg.kv_ring_stages)
    cfg.kv_stage_k = n_stages
    cfg.kv_stage_v = n_stages


def configure_pipeline_stages(
    cfg: FmhaConfig, *, is_clc_dynamic: bool, is_persistent: bool
) -> None:
    """Set topology- and capacity-derived context pipeline stage counts."""
    cfg.q_stage = cfg.num_qkv_instances
    # Stages using Two-CTA method are half-tiles, where the peer CTA holds the
    # other half. Double them to keep the same SMEM and tiles in flight.
    cfg.kv_stage = 6 if cfg.two_cta_umma else 3
    cfg.has_tmem_p_pipeline = should_use_tmem_p_pipeline(cfg)
    cfg.stage_scoped_tmem_stats = cfg.has_tmem_p_pipeline
    cfg.mma_softmax_stage = 2 if cfg.has_tmem_p_pipeline else 1
    cfg.softmax_corr_stage = 2 if cfg.stage_scoped_tmem_stats else 1
    # The early-sum policy decides the P-prefix barriers, so settle it before
    # the K/V ring is sized against the remaining SMEM.
    configure_early_tile_sum_policy(cfg, is_persistent=is_persistent)
    # A single Q instance always reuses one physical O accumulator. Allow only
    # one outstanding PV result so correction finishes before the next PV.
    # StatsDone protects statistics, and is released before O correction;
    # it cannot protect O from a second in-flight MMA.
    cfg.mma_corr_stage = 1 if cfg.single_qkv_instance else 2
    if cfg.single_qkv_instance or cfg.logical_head_dim_qk == 192:
        natural_page_window_entries = cute.arch.WARP_SIZE
        cfg.page_table_window_entries = natural_page_window_entries
        candidate_page_window_entries = cfg.page_table_window_candidate_entries
        if candidate_page_window_entries > natural_page_window_entries:
            candidate_kv_stages = infer_single_instance_kv_stages(
                cfg,
                is_clc_dynamic=is_clc_dynamic,
                page_table_window_entries=candidate_page_window_entries,
                require_cadence=False,
            )
            cadence_stages = cfg.num_head_dim_stages_k + cfg.num_head_dim_stages_v
            if candidate_kv_stages >= cadence_stages:
                cfg.page_table_window_entries = candidate_page_window_entries
        cfg.kv_stage = infer_single_instance_kv_stages(
            cfg,
            is_clc_dynamic=is_clc_dynamic,
        )
    configure_kv_ring_depths(cfg, is_clc_dynamic=is_clc_dynamic)
    if cfg.is_mixed_precision_kv:
        if cfg.clusters_query_heads:
            # A fourth FP8 MMA operand fits in the space of the smaller NVFP4 raw ring.
            cfg.kv_stage = 4 if cfg.is_fp8_q_nvfp4_kv else 3
        elif cfg.is_fp8_q_nvfp4_kv:
            cfg.kv_stage = 4  # Two K/V pairs shared across two Q tiles.
        else:
            cfg.kv_stage -= 1  # Reserve space for two half-width input stages.
        cfg.kv_stage_k = cfg.kv_stage_v = cfg.kv_stage


def configure_single_instance_tmem_layout(cfg: FmhaConfig) -> None:
    """Select the one-S/P, one-O TMEM layout used for d>128 context FMHA."""
    cfg.tmem_o0_offset = 0
    cfg.tmem_s0_offset = cfg.epi_tile[1]
    cfg.tmem_p0_offset = cfg.tmem_s0_offset + cfg.tmem_x_load_s
    if cfg.stage_scoped_tmem_stats:
        cfg.tmem_vec0_offset = cfg.tmem_s0_offset
    else:
        cfg.tmem_vec0_offset = cfg.tmem_s0_offset + cfg.qk_mma_tiler[1]


def configure_single_instance_warp_layout(cfg: FmhaConfig) -> None:
    """Use one softmax warpgroup and a compact producer/consumer warpgroup."""
    cfg.softmax0_warp_ids = (0, 1, 2, 3)
    cfg.softmax1_warp_ids = ()
    cfg.correction_warp_ids = (4, 5, 6, 7)
    cfg.mma_warp_id = 8
    cfg.load_warp_id = 9
    cfg.epilogue_warp_id = 10
    cfg.empty_warp_id = 11
    cfg.block_warps = 12
    # Use the validated D256 register split: four softmax warps, four
    # correction warps, and four producer/scheduler warps.
    cfg.num_regs_softmax = 200
    cfg.num_regs_correction = 192
    cfg.num_regs_other = 112


def configure_kv_transform_warpgroup(cfg: FmhaConfig) -> None:
    """Append the converter after the MMA, load and scheduler warpgroup."""
    cfg.block_warps += 4
    # Leave register capacity for the additional converter warpgroup.
    cfg.num_regs_softmax = 176 if cfg.single_qkv_instance else 144
    cfg.num_regs_correction = 160 if cfg.single_qkv_instance else 96
    cfg.num_regs_other = 64 if cfg.single_qkv_instance else 48


def configure_smem_shapes(cfg: FmhaConfig) -> None:
    """Derive per-stage SMEM element counts from the configured tile shapes."""
    kv_head_dim = (
        cfg.head_dim_per_stage_kv if cfg.stage_kv_by_head_dim else cfg.qk_mma_tiler[2]
    )
    o_head_dim = (
        cfg.head_dim_per_stage_o if cfg.stage_o_by_head_dim else cfg.epi_tile[1]
    )
    cfg.sQ_shape = (
        cfg.q_stage,
        cfg.qk_mma_tiler[0] * cfg.smem_q_head_dim,
    )
    # In two-CTA, each CTA stages half the K rows and half the V columns of a tile.
    cfg.sK_shape = (
        cfg.kv_stage,
        cfg.qk_mma_tiler[1] * kv_head_dim // cfg.cta_group_size,
    )
    cfg.sO_stage_elements = cfg.epi_tile[0] * o_head_dim


def context_pipeline_stage_counts(
    cfg: FmhaConfig,
    *,
    kv_stages: int,
    is_clc_dynamic: bool,
) -> dict[str, int]:
    """Return every physical pipeline's mbarrier stage count.

    ``kv_stages`` totals the K/V pipelines: one ring, or both when split.
    """
    counts = {
        "smem_q": cfg.q_stage,
        "smem_kv": kv_stages,
        "smem_raw_kv": cfg.raw_kv_stages,
        "smem_page_offsets": (
            sum(cfg.page_offset_pipeline_stage_counts)
            if cfg.stages_page_offsets_in_smem
            else 0
        ),
        "tmem_sp": cfg.mma_softmax_stage * cfg.num_qkv_instances,
        "tmem_p": cfg.mma_softmax_stage if cfg.has_tmem_p_pipeline else 0,
        "smem_sage_k": cfg.sage_k_scale_stages
        if cfg.sage_k_transport is SageKTransport.SMEM
        else 0,
        "tmem_vec": cfg.softmax_corr_stage * cfg.num_qkv_instances,
        "tmem_o": cfg.mma_corr_stage,
        "smem_o": cfg.num_qkv_instances,
        "s0s1_seq": 0 if cfg.single_qkv_instance else 1,
        "tmem_p_prefix_ready": 2 if cfg.pv_half_overlap else 0,
        "smem_p": cfg.num_qkv_instances if cfg.p_in_smem else 0,
        "smem_mu": cfg.vc_mean_stages if cfg.vc_restores_means else 0,
        "tmem_stats_done": 0 if cfg.stats_via_smem else cfg.num_qkv_instances,
        "work_queue": 1 if is_clc_dynamic else 0,
    }
    return {name: stages for name, stages in counts.items() if stages}


def infer_single_instance_kv_stages(
    cfg: FmhaConfig,
    *,
    is_clc_dynamic: bool,
    page_table_window_entries: int | None = None,
    require_cadence: bool = True,
) -> int:
    """Return the deepest K/V ring that fits the exact TS SMEM footprint.

    All terms come from resource topology or public CUTLASS hardware metadata:
    Q, O, correction statistics, page-ID rings, fixed control records, and one
    16-byte pipeline barrier per physical stage. The task manager remains the
    authoritative check and uses the same stage-count policy below.
    """
    kv_budget_bytes = kv_ring_smem_budget_bytes(
        cfg,
        is_clc_dynamic=is_clc_dynamic,
        page_table_window_entries=page_table_window_entries,
    )
    kv_dtype_width = max(cfg.q_dtype.width, cfg.v_mma_dtype.width)
    kv_head_dim = (
        cfg.head_dim_per_stage_kv if cfg.stage_kv_by_head_dim else cfg.qk_mma_tiler[2]
    )
    kv_stage_bytes = (
        cfg.qk_mma_tiler[1] // cfg.cta_group_size * kv_head_dim * kv_dtype_width // 8
    )
    kv_stage_footprint_bytes = kv_stage_bytes + PIPELINE_BARRIER_BYTES_PER_STAGE
    if cfg.vc_restores_means:
        kv_stage_footprint_bytes += (
            cfg.vc_mean_tile_bytes + PIPELINE_BARRIER_BYTES_PER_STAGE
        )
    memory_fit_stages = kv_budget_bytes // kv_stage_footprint_bytes
    cadence_stages = cfg.num_head_dim_stages_k + cfg.num_head_dim_stages_v
    if require_cadence and memory_fit_stages < cadence_stages:
        raise ValueError(
            "context staging requires at least "
            f"{cadence_stages} K/V stages, but the shared-memory budget fits "
            f"only {memory_fit_stages}"
        )
    return memory_fit_stages


def kv_ring_smem_budget_bytes(
    cfg: FmhaConfig,
    *,
    is_clc_dynamic: bool,
    page_table_window_entries: int | None = None,
) -> int:
    """Return the SMEM left for the K/V ring(s) after every fixed allocation.

    Fixed terms are Q, O, correction statistics, page-ID rings, the Sage sfK
    ring, control records, and one 16-byte barrier per stage. The task
    manager still checks.
    """
    q_row_bytes = (cfg.q_dtype.width * cfg.smem_q_head_dim + 7) // 8
    q_row_bytes = (
        (q_row_bytes + Q_ROW_SMEM_ALIGNMENT_BYTES - 1)
        // Q_ROW_SMEM_ALIGNMENT_BYTES
        * Q_ROW_SMEM_ALIGNMENT_BYTES
    )
    q_tile_bytes = q_row_bytes * cfg.qk_mma_tiler[0]

    o_head_dim = (
        cfg.head_dim_per_stage_o if cfg.stage_o_by_head_dim else cfg.epi_tile[1]
    )
    o_stage_bytes = (cfg.epi_tile[0] * o_head_dim * cfg.o_dtype.width + 7) // 8

    stats_bytes = 0
    if cfg.stats_via_smem:
        stats_rows = (
            cfg.num_qkv_instances * len(cfg.softmax0_warp_ids) * cute.arch.WARP_SIZE
        )
        stats_values_per_row = 2
        stats_bytes = (
            cfg.softmax_corr_stage
            * stats_rows
            * stats_values_per_row
            * cutlass.Float32.width
            // 8
        )

    page_offset_stage_counts = cfg.page_offset_pipeline_stage_counts
    page_offset_stages = (
        sum(page_offset_stage_counts) if cfg.stages_page_offsets_in_smem else 0
    )
    if page_table_window_entries is None:
        page_table_window_entries = cfg.page_table_window_entries
    page_offsets_bytes = (
        page_offset_stages * page_table_window_entries * cutlass.Int32.width // 8
    )

    # The TS allocator bump-allocates each data block at its own alignment
    # (largest first), so a buffer-aligned block costs its size rounded up to
    # cfg.buffer_align_bytes. The 4-32 byte records follow, then barriers.
    align = cfg.buffer_align_bytes
    smem_p_bytes = 0
    if cfg.p_in_smem:
        p_block_bytes = cfg.smem_p_bytes
        if cfg.vc_restores_means:
            # The row-sum operand lives behind each P tile.
            p_block_bytes += cfg.vc_rowsum_tile_bytes
        if cfg.vc_qk8:
            # VC-Attention-QK8 keeps its K-scale table behind the P tile.
            p_block_bytes += cfg.vc_kscale_table_bytes
        smem_p_bytes = (
            (p_block_bytes + align - 1) // align * align * cfg.num_qkv_instances
        )
    sage_k_bytes = 0
    if cfg.sage_k_transport is SageKTransport.SMEM:
        sage_k_bytes = cfg.sage_k_scale_stages * cfg.sage_k_tile_bytes
    score_seed_bytes = cfg.sage_score_seed_tile_bytes if cfg.uses_int32_scores else 0
    control_bytes = (2 * cutlass.Int32.width + cutlass.Int64.width) // 8
    if is_clc_dynamic:
        control_bytes = (control_bytes + 15) // 16 * 16 + cutlass.Int128.width // 8
    fixed_barrier_stages = sum(
        context_pipeline_stage_counts(
            cfg,
            kv_stages=0,
            is_clc_dynamic=is_clc_dynamic,
        ).values()
    )
    if cfg.vc_restores_means:
        # The callers charge the tile-mean ring per K/V stage.
        fixed_barrier_stages -= cfg.vc_mean_stages
    if cfg.use_mxfp8_qk:
        q_tile_bytes += MX_SCALE_TILE_BYTES
    fixed_smem_bytes = (
        (q_tile_bytes * cfg.q_stage + align - 1) // align * align
        + (o_stage_bytes + align - 1) // align * align * cfg.num_qkv_instances
        + smem_p_bytes
        + (stats_bytes + 15) // 16 * 16
        + (page_offsets_bytes + 15) // 16 * 16
        + (sage_k_bytes + 15) // 16 * 16
        + (score_seed_bytes + 127) // 128 * 128
        + (control_bytes + 7) // 8 * 8
        + fixed_barrier_stages * PIPELINE_BARRIER_BYTES_PER_STAGE
    )
    return utils.get_smem_capacity_in_bytes("sm_100") - fixed_smem_bytes


def resolve_head_paired_mode(
    *,
    head_paired: bool,
    is_causal: bool,
    window_size_left: int,
    clusters_query_heads: bool = False,
) -> bool:
    """Return the effective head-paired mode for a mask/window configuration."""
    if window_size_left < 0:
        raise ValueError("window_size_left must be non-negative")
    if window_size_left > 0 and not is_causal:
        raise ValueError("window_size_left requires is_causal=True")
    if clusters_query_heads:
        # The two CTAs already pair Q heads on the same sequence tile.
        return head_paired
    if window_size_left > 0 and not head_paired:
        warnings.warn(
            f"window_size_left={window_size_left} requires head_paired=True; "
            "got head_paired=False, enabling head_paired",
            UserWarning,
            stacklevel=2,
        )
    return head_paired or window_size_left > 0


def should_use_tmem_p_pipeline(cfg: FmhaConfig) -> bool:
    """Return whether P readiness needs its own TMEM pipeline resource.

    The TMEM P pipeline belongs to the staged, single-QKV-instance topology.
    That path stages K/V by 128-wide head-dimension slices and uses a separate
    P-ready handoff so the MMA task can overlap next-tile QK with previous-tile
    PV. The paired D128 path keeps P on TmemSPResource.
    """
    return cfg.single_qkv_instance and cfg.stage_kv_by_head_dim


def uses_smem_p(cfg: FmhaConfig, *, has_variable_window: bool) -> bool:
    """Stage fp8 P in SMEM for the dense query-paired D128 schedule with a 16-bit
    output. It needs a 128-byte P row, one SW128 atom, and an O tile stored in
    64-wide halves. The 192/128 path joins only with ``d192_p_in_smem``, keeping
    its 128-wide K/V staging and a 128-wide O tile beside the two P tiles. An
    8-bit output has no 64-wide TMA store granule. Under two-CTA UMMA the
    P-ready barrier is cluster-level like the P-prefix one."""
    return (
        not cfg.single_qkv_instance
        and (
            cfg.logical_head_dim_qk == 128
            or (cfg.logical_head_dim_qk == 192 and cfg.d192_p_in_smem)
        )
        and cfg.v_mma_dtype.width == 8
        and cfg.o_dtype.width == 16
        and cfg.qk_mma_tiler[1] * cfg.v_mma_dtype.width // 8 == 128
        and cfg.epi_tile[1] % 64 == 0
        and not has_variable_window
        and not cfg.causal_single_kv_tile
    )


def validate_head_paired_head_ratio(*, head_paired: bool, h_r: int) -> None:
    """Validate the Q/KV head ratio required by head-paired scheduling."""
    if not head_paired:
        return
    if h_r <= 1:
        raise ValueError(
            f"head_paired requires grouped-query attention with h_q > h_kv, got {h_r=}"
        )
    if h_r % 2 != 0:
        raise ValueError(
            f"head_paired requires an even Q/KV head ratio, got h_q / h_kv = {h_r}"
        )


def validate_mxfp8_qk(cfg: FmhaConfig) -> None:
    """MXFP8 Q/K runs the contiguous query-paired D128 schedule with P in SMEM
    on one CTA, whose peer S tails hold the scales."""
    if (
        # S0, S1, O0 and O1 fill tensor memory, so the scales borrow the peer
        # S tail. With P in TMEM that tail holds the peer's P until its PV step.
        not cfg.p_in_smem
        # One 512-byte scale atom per 128-token tile carries one E8M0 scale per
        # 32 channels for 128 channels, so the QK head dimension must be 128.
        or cfg.logical_head_dim_qk != 128
        # The pair-wide scale copy ties each QK step to the slower CTA's
        # softmax load. Measured slower than one CTA.
        or cfg.two_cta_umma
        or cfg.use_paged_kv
        or cfg.use_sage_attention
    ):
        raise ValueError(
            "MXFP8 Q/K requires the contiguous query-paired D128 schedule with "
            "E4M3 V, a 16-bit output and one CTA"
        )


def validate_sage_attention(cfg: FmhaConfig) -> None:
    """Check a Sage plan's scale layout against the dense query-paired FP8 schedule.

    Sage attention runs on the dense query-paired D128 schedule with FP8 P
    staged in SMEM, in its single-CTA or two-CTA UMMA form. Its row max
    reduces 16-column score blocks, with LDTM.STAT where the hardware has it.
    """
    layout = cfg.sage_scale_layout
    validate_context_sage_layout(layout, cfg.kv_tile_n)
    if (
        cfg.single_qkv_instance
        or cfg.head_paired
        or cfg.is_causal
        or cfg.has_variable_window
        or cfg.use_paged_kv
        or cfg.split_kv_pipelines
        or cfg.kv_tile_start_window_size_left > 0
    ):
        raise ValueError("Sage attention requires the dense query-paired D128 schedule")
    if not cfg.p_in_smem:
        raise ValueError(
            "Sage attention requires E4M3 V with a 16-bit output (P in SMEM)"
        )
    if (
        layout.v_rows.headdim != cfg.pv_mma_tiler[1]
        or layout.q_rows.rows_per_tile != cfg.q_tile_m
    ):
        raise ValueError("the Sage scale layout does not match the kernel's tiles")


def validate_tmem_columns(cfg: FmhaConfig) -> None:
    """Reject tile shapes that exceed the selected context TMEM layout."""
    sp_tmem_cols = cfg.num_qkv_instances * cfg.qk_mma_tiler[1] * cfg.mma_softmax_stage
    o_tmem_cols = cfg.epi_tile[1]
    stats_tmem_cols = 0
    if cfg.single_qkv_instance and not cfg.stage_scoped_tmem_stats:
        stats_tmem_cols = cfg.tmem_stats_cols
    required_tmem_cols = (
        sp_tmem_cols + cfg.num_qkv_instances * o_tmem_cols + stats_tmem_cols
    )
    if required_tmem_cols > cfg.tmem_alloc_cols:
        raise ValueError(
            f"head dimension {o_tmem_cols} requires {required_tmem_cols} "
            f"TMEM columns for the current FMHA context schedule, "
            f"but only {cfg.tmem_alloc_cols} are available"
        )
