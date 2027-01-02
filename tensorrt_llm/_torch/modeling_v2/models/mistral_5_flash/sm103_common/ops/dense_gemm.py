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
"""Drop-in dense BF16 GEMM, packed ``router+fc1_latent``, and TP-sharded ``mtp_eh_proj`` ops (SM103).

Provides self-contained, zero-conflict helpers ready for surgical wiring into
``sm103_common/layer_views.py``, ``sm103_common/mtp.py``, and target ``weights.py``
during the SM103 merge:

1. :func:`ml5_bf16_linear`:
   Drop-in replacement for ``linear_bf16_or_ref`` that routes eligible SM103 low-M
   BF16 projections (``1 <= M <= max_m``, default 64) to
   :func:`~..kernels.gemm.low_m_bf16.low_m_bf16_gemm` and cleanly falls back to
   ``torch.ops.trtllm.cublas_mm`` (CUDA) / ``F.linear`` (CPU) when ``M > max_m``,
   ``K % 128 != 0``, non-contiguous, or ``disabled``.
2. :func:`pack_router_fc1_latent_weight` & :func:`run_packed_router_fc1_latent`:
   Packs ``router [E, H]`` (``512 x 5632``) and ``fc1_latent [L, H]`` (``1536 x 5632``)
   once at weight-load time into one contiguous ``[E + L, H]`` (``2048 x 5632``) BF16
   tensor, eliminating 39 GEMM launches/step and halving ``shortcut_input`` HBM reads.
   Defaults to zero-copy strided ``router_logits`` (``contiguous_router=False``, consumed
   directly by stride-aware ``fused_sigmoid_logit_bias_router``) and contiguous ``latent_in``
   (``contiguous_latent=True``, consumed by MXFP8 quantize / A2A push), avoiding unnecessary
   strided copy launches when ``T > 1`` while preserving ``return_contiguous_slices`` for
   explicit override of both slices.
3. :func:`shard_mtp_eh_proj_weight` & :func:`run_sharded_mtp_eh_proj`:
   TP-shards ``mtp_eh [H, 2*H]`` (``5632 x 11264``, ``126.9 MB x 3 draft steps = 380.6 MB/step``)
   on TEP2/TEP4/TEP8:
   - **``mode="k"`` (default, row-parallel K-sharding)**: shards along ``K = 2 * H`` into
     ``[H, (2 * H) // tp_size]`` (``5632 x 5632`` TP2, ``5632 x 2816`` TP4, ``5632 x 1408`` TP8),
     slices each rank's ``eh_in`` to ``eh_in[:, k_start:k_end]`` (or directly computes
     the rank-local slice of ``[enorm(embed), hnorm(hidden)]`` without ever materializing
     the full ``[T, 2*H]`` concat!), runs one local BF16 GEMM, and sums via ``tp_reduce_fn``
     (AllReduce of ``[T, H]``). Saves ``285 MB`` (TP4) / ``333 MB`` (TP8) of weight reads
     across the 3 draft steps and frees ``(tp - 1)/tp`` of ``mtp_eh`` HBM!
   - **``mode="n"`` (column-parallel N-sharding)**: shards along ``N = H`` into
     ``[H // tp_size, 2 * H]`` (``2816 x 11264`` TP2, ``1408 x 11264`` TP4, ``704 x 11264`` TP8)
     and gathers ``[T, H // tp_size] -> [T, H]`` via ``allgather_fn`` (exact bit-for-bit
     concatenation with zero cross-rank summation order drift!).
   - Cleanly preserves replicated no-op behavior when ``tp_size == 1`` (DEP / single-GPU)
     or when ``disabled``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from ..kernels.gemm.low_m_bf16 import (
    LowMBf16Tactic,
    expand_shapes_with_transposed,
    low_m_bf16_gemm,
    select_ml5_low_m_tactic,
    sm103_highbw_bf16_v2_enabled,
    sm103_low_m_bf16_cublas_prune_enabled,
    sm103_low_m_bf16_extended_enabled,
    sm103_low_m_bf16_gemm_enabled,
)


def sm103_pack_router_fc1_enabled() -> bool:
    """Return True (packed router + fc1_latent GEMM is enabled on SM103)."""
    return True


def sm103_pack_bf16_projs_enabled() -> bool:
    """Return True (co-input BF16 projection packing is enabled on SM103)."""
    return True


def sm103_shard_mtp_eh_enabled() -> bool:
    """Return True (TP-sharded mtp_eh_proj is enabled on SM103)."""
    return True


# ===========================================================================
# 1. Drop-in SM103 BF16 linear dispatcher
# ===========================================================================


def ml5_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pdl: bool | None = None,
    max_m: int | None = None,
    allow_heuristic: bool = True,
    plan_table: Mapping[tuple[int, int], tuple[tuple[int, LowMBf16Tactic], ...]] | None = None,
) -> torch.Tensor:
    """Drop-in replacement for ``sm103_common.layer_views.linear_bf16_or_ref``.

    Dispatches eligible SM103 low-M BF16 projections (``1 <= M <= max_m``) to
    :func:`~..kernels.gemm.low_m_bf16.low_m_bf16_gemm` (CuTe-DSL ``direct`` /
    ``splitk`` / pair-safe ``tgv``), and falls back transparently to
    ``torch.ops.trtllm.cublas_mm`` (CUDA) or ``F.linear`` (CPU) when
    ``disabled``, ``M > max_m``, ``K % 128 != 0``,
    or operands are non-BF16 / non-contiguous / unaligned.
    """
    return low_m_bf16_gemm(
        x,
        weight,
        weight_t=weight_t,
        out=out,
        pdl=pdl,
        max_m=max_m,
        allow_heuristic=allow_heuristic,
        plan_table=plan_table,
    )


# ===========================================================================
# 2. Packed router [E, H] + fc1_latent [L, H] -> [E + L, H]
# ===========================================================================


@dataclass(frozen=True)
class PackedRouterFc1Weight:
    """Load-time packed ``[router; fc1_latent]`` weight view for one MoE layer.

    Attributes:
        weight: Contiguous ``[num_experts + latent_size, hidden_size]`` BF16 tensor
            (``[2048, 5632]`` on full Mistral 5 Flash).
        weight_t: Zero-copy column-major transposed view ``[hidden_size, num_experts + latent_size]``.
        num_experts: Leading output rows belonging to ``router`` (``512`` on full ML5).
        latent_size: Trailing output rows belonging to ``fc1_latent`` (``1536`` on full ML5).
        hidden_size: Shared input dimension ``K`` (``5632`` on full ML5).
    """

    weight: torch.Tensor
    weight_t: torch.Tensor
    num_experts: int
    latent_size: int
    hidden_size: int

    @property
    def router_view(self) -> torch.Tensor:
        """Zero-copy contiguous ``[num_experts, hidden_size]`` slice of the packed weight."""
        return self.weight[: self.num_experts]

    @property
    def fc1_latent_view(self) -> torch.Tensor:
        """Zero-copy contiguous ``[latent_size, hidden_size]`` slice of the packed weight."""
        return self.weight[self.num_experts :]


def pack_router_fc1_latent_weight(
    router: torch.Tensor,
    fc1_latent: torch.Tensor,
) -> PackedRouterFc1Weight:
    """Pack ``router [E, H]`` and ``fc1_latent [L, H]`` into one contiguous ``[E + L, H]`` tensor.

    Zero-copy fast path: if ``router`` and ``fc1_latent`` already alias consecutive contiguous
    row slices of the same backing storage (e.g. idempotent ``post_load_weights()`` after
    load-time packing), reuses the existing storage without duplicating HBM.
    """
    if router.ndim != 2 or fc1_latent.ndim != 2:
        raise ValueError(
            f"Expected 2D router and fc1_latent weights; got "
            f"router={tuple(router.shape)}, fc1_latent={tuple(fc1_latent.shape)}"
        )
    if router.shape[1] != fc1_latent.shape[1]:
        raise ValueError(
            f"Hidden size mismatch between router ({router.shape[1]}) and "
            f"fc1_latent ({fc1_latent.shape[1]})"
        )
    if router.device != fc1_latent.device:
        fc1_latent = fc1_latent.to(device=router.device)
    if router.dtype != fc1_latent.dtype:
        fc1_latent = fc1_latent.to(dtype=router.dtype)

    num_experts = int(router.shape[0])
    latent_size = int(fc1_latent.shape[0])
    hidden_size = int(router.shape[1])
    total_rows = num_experts + latent_size

    # Zero-copy idempotency check when router/fc1_latent already slice one packed storage.
    if (
        router.is_contiguous()
        and fc1_latent.is_contiguous()
        and router.untyped_storage().data_ptr() == fc1_latent.untyped_storage().data_ptr()
        and router.storage_offset() == 0
        and fc1_latent.storage_offset() == num_experts * hidden_size
        and router.untyped_storage().nbytes() >= total_rows * hidden_size * router.element_size()
    ):
        packed = torch.empty(0, dtype=router.dtype, device=router.device)
        packed.set_(
            router.untyped_storage(),
            0,
            (total_rows, hidden_size),
            (hidden_size, 1),
        )
    else:
        packed = torch.cat((router, fc1_latent), dim=0).contiguous()

    return PackedRouterFc1Weight(
        weight=packed,
        weight_t=packed.t(),
        num_experts=num_experts,
        latent_size=latent_size,
        hidden_size=hidden_size,
    )


def run_packed_router_fc1_latent(
    routed_input: torch.Tensor,
    packed_weight: PackedRouterFc1Weight | torch.Tensor,
    *,
    num_experts: int | None = None,
    packed_weight_t: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    return_contiguous_slices: bool | None = None,
    contiguous_router: bool = False,
    contiguous_latent: bool = True,
    pdl: bool | None = None,
    max_m: int | None = None,
    linear_fn: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(router_logits [T, E], latent_in [T, L])`` in ONE BF16 GEMM launch.

    Args:
        routed_input: ``[T, H]`` BF16 activation (``shortcut_input`` in main MoE blocks or
            ``moe_in`` in MTP layer 56).
        packed_weight: :class:`PackedRouterFc1Weight` from :func:`pack_router_fc1_latent_weight`,
            or a raw contiguous ``[E + L, H]`` weight tensor (when raw, ``num_experts`` must be
            supplied).
        num_experts: Required only when ``packed_weight`` is a raw ``torch.Tensor``.
        packed_weight_t: Optional pre-transposed ``[H, E + L]`` view when passing a raw tensor.
        out_buf: Optional preallocated contiguous ``[T, E + L]`` scratch buffer (CUDA-graph safe).
        return_contiguous_slices: Optional convenience override applied to BOTH slices when not
            ``None`` (``True`` forces both slices contiguous; ``False`` returns zero-copy strided
            views for both). When ``None`` (default), per-slice flags ``contiguous_router`` and
            ``contiguous_latent`` control contiguity independently.
        contiguous_router: Whether to copy ``router_logits`` into a contiguous buffer when
            ``return_contiguous_slices is None`` (default ``False``: ``fused_sigmoid_logit_bias_router``
            accepts stride-1-innermost strided views directly, avoiding 39 copy launches/step when ``T > 1``).
        contiguous_latent: Whether to copy ``latent_in`` into a contiguous buffer when
            ``return_contiguous_slices is None`` (default ``True``: required by MXFP8 quantize /
            A2A push kernels expecting contiguous row-major inputs).
        pdl: Optional PDL override passed through to :func:`ml5_bf16_linear`.
        max_m: Optional ``max_m`` override passed through to :func:`ml5_bf16_linear`.
        linear_fn: Optional custom GEMM callable (defaults to :func:`ml5_bf16_linear`).

    Returns:
        ``(router_logits, latent_in)`` with shapes ``([T, E], [T, L])``.
    """
    if isinstance(packed_weight, PackedRouterFc1Weight):
        w = packed_weight.weight
        w_t = packed_weight.weight_t if packed_weight_t is None else packed_weight_t
        e_dim = packed_weight.num_experts
        l_dim = packed_weight.latent_size
    else:
        if num_experts is None:
            raise ValueError(
                "num_experts must be provided when packed_weight is a raw torch.Tensor"
            )
        w = packed_weight
        w_t = w.t() if packed_weight_t is None else packed_weight_t
        e_dim = int(num_experts)
        l_dim = int(w.shape[0]) - e_dim
        if e_dim <= 0 or l_dim <= 0:
            raise ValueError(f"Invalid split: packed weight rows={w.shape[0]}, num_experts={e_dim}")

    if routed_input.shape[0] == 0:
        return (
            routed_input.new_empty((0, e_dim), dtype=routed_input.dtype),
            routed_input.new_empty((0, l_dim), dtype=routed_input.dtype),
        )

    fn = ml5_bf16_linear if linear_fn is None else linear_fn
    if not sm103_pack_router_fc1_enabled():
        # Clean rollback path via two separate linear calls using zero-copy row slices.
        w_router = w[:e_dim]
        w_fc1 = w[e_dim:]
        router_logits = fn(routed_input, w_router, weight_t=w_router.t(), pdl=pdl, max_m=max_m)
        latent_in = fn(routed_input, w_fc1, weight_t=w_fc1.t(), pdl=pdl, max_m=max_m)
        return router_logits, latent_in

    combined = fn(
        routed_input,
        w,
        weight_t=w_t,
        out=out_buf,
        pdl=pdl,
        max_m=max_m,
    )
    router_slice = combined[:, :e_dim]
    latent_slice = combined[:, e_dim:]
    make_router_contig = (
        contiguous_router if return_contiguous_slices is None else bool(return_contiguous_slices)
    )
    make_latent_contig = (
        contiguous_latent if return_contiguous_slices is None else bool(return_contiguous_slices)
    )
    if make_router_contig:
        router_slice = router_slice.contiguous()
    if make_latent_contig:
        latent_slice = latent_slice.contiguous()
    return router_slice, latent_slice


# ===========================================================================
# 2b. SM103 Part B: Lossless Co-Input BF16 Projection Packing
#     (i)  3-way [router; fc1_latent; shared_up] when routed_input is shared_input
#     (ii) packed [qkv; idx_wq_b; idx_wk_w] (for verified co-input callers)
# ===========================================================================


@dataclass(frozen=True)
class PackedRouterFc1SharedUpWeight:
    """Load-time packed ``[router; fc1_latent; shared_up]`` weight view for co-input MoE layers.

    Used strictly when ``routed_input`` and ``shared_input`` are the EXACT SAME activation tensor
    (such as MTP layer 56 across all 3 draft steps, where shortcut MoE is disabled so ``moe_in``
    feeds ``router``, ``fc1_latent``, and ``shared_up`` identically!). On Position-1 shortcut-MoE
    blocks (layers 0..55), ``routed_input`` is ``shortcut_input`` (pre-mixer) while ``shared_input``
    is ``pre_moe_norm(post-mixer)`` — distinct tensors — so those layers MUST stay on 2-way
    :class:`PackedRouterFc1Weight` + separate ``shared_up`` to guarantee 100% lossless semantics!
    """

    weight: torch.Tensor
    weight_t: torch.Tensor
    num_experts: int
    latent_size: int
    shared_inter: int
    hidden_size: int

    @property
    def router_view(self) -> torch.Tensor:
        """Zero-copy contiguous ``[E, H]`` slice."""
        return self.weight[: self.num_experts]

    @property
    def fc1_latent_view(self) -> torch.Tensor:
        """Zero-copy contiguous ``[L, H]`` slice."""
        e = self.num_experts
        return self.weight[e : e + self.latent_size]

    @property
    def shared_up_view(self) -> torch.Tensor:
        """Zero-copy contiguous ``[S, H]`` slice."""
        return self.weight[self.num_experts + self.latent_size :]

    @property
    def router_fc1_view(self) -> PackedRouterFc1Weight:
        """Zero-copy 2-way :class:`PackedRouterFc1Weight` view of the leading ``[E + L, H]`` rows."""
        rf = self.weight[: self.num_experts + self.latent_size]
        return PackedRouterFc1Weight(
            weight=rf,
            weight_t=rf.t(),
            num_experts=self.num_experts,
            latent_size=self.latent_size,
            hidden_size=self.hidden_size,
        )


def pack_router_fc1_shared_up_weight(
    router: torch.Tensor,
    fc1_latent: torch.Tensor,
    shared_up: torch.Tensor,
) -> PackedRouterFc1SharedUpWeight:
    """Pack ``router [E, H]``, ``fc1_latent [L, H]``, and ``shared_up [S, H]`` into one contiguous tensor."""
    if router.ndim != 2 or fc1_latent.ndim != 2 or shared_up.ndim != 2:
        raise ValueError(
            "Expected 2D router, fc1_latent, and shared_up weights; got "
            f"router={tuple(router.shape)}, fc1_latent={tuple(fc1_latent.shape)}, "
            f"shared_up={tuple(shared_up.shape)}"
        )
    h = int(router.shape[1])
    if int(fc1_latent.shape[1]) != h or int(shared_up.shape[1]) != h:
        raise ValueError(
            f"Hidden size mismatch: router={h}, fc1_latent={fc1_latent.shape[1]}, "
            f"shared_up={shared_up.shape[1]}"
        )
    if fc1_latent.device != router.device:
        fc1_latent = fc1_latent.to(device=router.device)
    if fc1_latent.dtype != router.dtype:
        fc1_latent = fc1_latent.to(dtype=router.dtype)
    if shared_up.device != router.device:
        shared_up = shared_up.to(device=router.device)
    if shared_up.dtype != router.dtype:
        shared_up = shared_up.to(dtype=router.dtype)

    e_dim = int(router.shape[0])
    l_dim = int(fc1_latent.shape[0])
    s_dim = int(shared_up.shape[0])
    total_rows = e_dim + l_dim + s_dim

    if (
        router.is_contiguous()
        and fc1_latent.is_contiguous()
        and shared_up.is_contiguous()
        and router.untyped_storage().data_ptr() == fc1_latent.untyped_storage().data_ptr()
        and router.untyped_storage().data_ptr() == shared_up.untyped_storage().data_ptr()
        and router.storage_offset() == 0
        and fc1_latent.storage_offset() == e_dim * h
        and shared_up.storage_offset() == (e_dim + l_dim) * h
        and router.untyped_storage().nbytes() >= total_rows * h * router.element_size()
    ):
        packed = torch.empty(0, dtype=router.dtype, device=router.device)
        packed.set_(router.untyped_storage(), 0, (total_rows, h), (h, 1))
    else:
        packed = torch.cat((router, fc1_latent, shared_up), dim=0).contiguous()

    return PackedRouterFc1SharedUpWeight(
        weight=packed,
        weight_t=packed.t(),
        num_experts=e_dim,
        latent_size=l_dim,
        shared_inter=s_dim,
        hidden_size=h,
    )


def run_packed_router_fc1_shared_up(
    moe_input: torch.Tensor,
    packed_weight: PackedRouterFc1SharedUpWeight,
    *,
    out_buf: torch.Tensor | None = None,
    contiguous_router: bool = False,
    contiguous_latent: bool = True,
    contiguous_shared_up: bool = False,
    pdl: bool | None = None,
    max_m: int | None = None,
    linear_fn: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(router_logits [T, E], latent_in [T, L], shared_up_raw [T, S])`` in ONE BF16 GEMM."""
    e_dim = packed_weight.num_experts
    l_dim = packed_weight.latent_size
    s_dim = packed_weight.shared_inter
    if moe_input.shape[0] == 0:
        return (
            moe_input.new_empty((0, e_dim), dtype=moe_input.dtype),
            moe_input.new_empty((0, l_dim), dtype=moe_input.dtype),
            moe_input.new_empty((0, s_dim), dtype=moe_input.dtype),
        )

    fn = ml5_bf16_linear if linear_fn is None else linear_fn
    if not (sm103_pack_bf16_projs_enabled() and sm103_pack_router_fc1_enabled()):
        router_logits, latent_in = run_packed_router_fc1_latent(
            moe_input,
            packed_weight.router_fc1_view,
            contiguous_router=contiguous_router,
            contiguous_latent=contiguous_latent,
            pdl=pdl,
            max_m=max_m,
            linear_fn=fn,
        )
        w_sh = packed_weight.shared_up_view
        shared_up_raw = fn(moe_input, w_sh, weight_t=w_sh.t(), pdl=pdl, max_m=max_m)
        return router_logits, latent_in, shared_up_raw

    combined = fn(
        moe_input,
        packed_weight.weight,
        weight_t=packed_weight.weight_t,
        out=out_buf,
        pdl=pdl,
        max_m=max_m,
    )
    router_slice = combined[:, :e_dim]
    latent_slice = combined[:, e_dim : e_dim + l_dim]
    shared_slice = combined[:, e_dim + l_dim :]
    if contiguous_router:
        router_slice = router_slice.contiguous()
    if contiguous_latent:
        latent_slice = latent_slice.contiguous()
    if contiguous_shared_up:
        shared_slice = shared_slice.contiguous()
    return router_slice, latent_slice, shared_slice


@dataclass(frozen=True)
class PackedQkvIndexerWeight:
    """Load-time packed ``[qkv; idx_wq_b; idx_wk_w]`` weight view for verified co-input attention+indexer."""

    weight: torch.Tensor
    weight_t: torch.Tensor
    qkv_rows: int
    wq_b_rows: int
    wk_w_rows: int
    hidden_size: int

    @property
    def qkv_view(self) -> torch.Tensor:
        return self.weight[: self.qkv_rows]

    @property
    def wq_b_view(self) -> torch.Tensor:
        q = self.qkv_rows
        return self.weight[q : q + self.wq_b_rows]

    @property
    def wk_w_view(self) -> torch.Tensor:
        return self.weight[self.qkv_rows + self.wq_b_rows :]


def pack_qkv_indexer_weight(
    qkv: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk_w: torch.Tensor,
) -> PackedQkvIndexerWeight:
    """Pack ``qkv [QKV, H]``, ``idx_wq_b [WQ, H]``, and ``idx_wk_w [WK, H]`` into one BF16 tensor."""
    if qkv.ndim != 2 or idx_wq_b.ndim != 2 or idx_wk_w.ndim != 2:
        raise ValueError(
            "Expected 2D qkv, idx_wq_b, and idx_wk_w weights; got "
            f"qkv={tuple(qkv.shape)}, idx_wq_b={tuple(idx_wq_b.shape)}, idx_wk_w={tuple(idx_wk_w.shape)}"
        )
    h = int(qkv.shape[1])
    if int(idx_wq_b.shape[1]) != h or int(idx_wk_w.shape[1]) != h:
        raise ValueError(
            f"Hidden size mismatch: qkv={h}, idx_wq_b={idx_wq_b.shape[1]}, idx_wk_w={idx_wk_w.shape[1]}"
        )
    if idx_wq_b.device != qkv.device:
        idx_wq_b = idx_wq_b.to(device=qkv.device)
    if idx_wq_b.dtype != qkv.dtype:
        idx_wq_b = idx_wq_b.to(dtype=qkv.dtype)
    if idx_wk_w.device != qkv.device:
        idx_wk_w = idx_wk_w.to(device=qkv.device)
    if idx_wk_w.dtype != qkv.dtype:
        idx_wk_w = idx_wk_w.to(dtype=qkv.dtype)

    q_dim = int(qkv.shape[0])
    wq_dim = int(idx_wq_b.shape[0])
    wk_dim = int(idx_wk_w.shape[0])
    total_rows = q_dim + wq_dim + wk_dim

    if (
        qkv.is_contiguous()
        and idx_wq_b.is_contiguous()
        and idx_wk_w.is_contiguous()
        and qkv.untyped_storage().data_ptr() == idx_wq_b.untyped_storage().data_ptr()
        and qkv.untyped_storage().data_ptr() == idx_wk_w.untyped_storage().data_ptr()
        and qkv.storage_offset() == 0
        and idx_wq_b.storage_offset() == q_dim * h
        and idx_wk_w.storage_offset() == (q_dim + wq_dim) * h
        and qkv.untyped_storage().nbytes() >= total_rows * h * qkv.element_size()
    ):
        packed = torch.empty(0, dtype=qkv.dtype, device=qkv.device)
        packed.set_(qkv.untyped_storage(), 0, (total_rows, h), (h, 1))
    else:
        packed = torch.cat((qkv, idx_wq_b, idx_wk_w), dim=0).contiguous()

    return PackedQkvIndexerWeight(
        weight=packed,
        weight_t=packed.t(),
        qkv_rows=q_dim,
        wq_b_rows=wq_dim,
        wk_w_rows=wk_dim,
        hidden_size=h,
    )


def run_packed_qkv_indexer(
    shared_input: torch.Tensor,
    packed_weight: PackedQkvIndexerWeight,
    *,
    out_buf: torch.Tensor | None = None,
    contiguous_slices: bool = False,
    pdl: bool | None = None,
    max_m: int | None = None,
    linear_fn: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(qkv [T, QKV], q_raw [T, WQ], kw_raw [T, WK])`` in ONE BF16 GEMM on a shared input."""
    q_dim = packed_weight.qkv_rows
    wq_dim = packed_weight.wq_b_rows
    wk_dim = packed_weight.wk_w_rows
    if shared_input.shape[0] == 0:
        return (
            shared_input.new_empty((0, q_dim), dtype=shared_input.dtype),
            shared_input.new_empty((0, wq_dim), dtype=shared_input.dtype),
            shared_input.new_empty((0, wk_dim), dtype=shared_input.dtype),
        )

    fn = ml5_bf16_linear if linear_fn is None else linear_fn
    if not sm103_pack_bf16_projs_enabled():
        wq = packed_weight.qkv_view
        wwq = packed_weight.wq_b_view
        wwk = packed_weight.wk_w_view
        return (
            fn(shared_input, wq, weight_t=wq.t(), pdl=pdl, max_m=max_m),
            fn(shared_input, wwq, weight_t=wwq.t(), pdl=pdl, max_m=max_m),
            fn(shared_input, wwk, weight_t=wwk.t(), pdl=pdl, max_m=max_m),
        )

    combined = fn(
        shared_input,
        packed_weight.weight,
        weight_t=packed_weight.weight_t,
        out=out_buf,
        pdl=pdl,
        max_m=max_m,
    )
    qkv_s = combined[:, :q_dim]
    wq_s = combined[:, q_dim : q_dim + wq_dim]
    wk_s = combined[:, q_dim + wq_dim :]
    if contiguous_slices:
        return qkv_s.contiguous(), wq_s.contiguous(), wk_s.contiguous()
    return qkv_s, wq_s, wk_s


# ===========================================================================
# 3. TP-sharded mtp_eh_proj [H, 2*H] -> K-sharded or N-sharded
# ===========================================================================


@dataclass(frozen=True)
class ShardedMtpEhWeight:
    """TP-sharded ``mtp_eh`` projection weight for SM103 TEP2/TEP4/TEP8.

    Attributes:
        weight: Local shard tensor:
          - ``mode == "k"``: ``[H, (2 * H) // tp_size]`` (row-parallel, requires AllReduce).
          - ``mode == "n"``: ``[H // tp_size, 2 * H]`` (column-parallel, requires AllGather).
        weight_t: Zero-copy transposed view of ``weight``.
        mode: ``"k"`` or ``"n"``.
        tp_rank: Local tensor-parallel rank ``0 <= tp_rank < tp_size``.
        tp_size: Tensor-parallel world size (``1, 2, 4, 8``).
        hidden_size: Model hidden size ``H`` (``5632`` on full ML5).
        k_start: Start column in ``[0, 2 * H)`` owned by this rank (``0`` for ``mode == "n"``).
        k_end: End column in ``(0, 2 * H]`` owned by this rank (``2 * H`` for ``mode == "n"``).
        n_start: Start output row in ``[0, H)`` owned by this rank (``0`` for ``mode == "k"``).
        n_end: End output row in ``(0, H]`` owned by this rank (``H`` for ``mode == "k"``).
    """

    weight: torch.Tensor
    weight_t: torch.Tensor
    mode: Literal["k", "n"]
    tp_rank: int
    tp_size: int
    hidden_size: int
    k_start: int
    k_end: int
    n_start: int
    n_end: int


def shard_mtp_eh_proj_weight(
    eh_weight: torch.Tensor,
    *,
    tp_rank: int,
    tp_size: int,
    mode: Literal["k", "n"] = "k",
) -> ShardedMtpEhWeight:
    """Shard ``mtp_eh [H, 2*H]`` across ``tp_size`` ranks for rank ``tp_rank``.

    Supports:
      - ``mode="k"`` (default): shards along the input ``K = 2 * H`` dimension into
        ``[H, (2 * H) // tp_size]`` so each rank reads only ``1 / tp_size`` of the
        ``126.9 MB`` weight and sums partials via a single ``[T, H]`` AllReduce.
        For ``tp_size == 2`` on ML5 (``H = 5632``): rank 0 owns the entire ``embed``
        half ``[0:5632]`` and rank 1 owns the entire ``hidden`` half ``[5632:11264]``!
        For ``tp_size in {4, 8}``: each rank owns an exact contiguous slice strictly
        inside either the ``embed`` half or the ``hidden`` half (``k_shard = 2816`` or
        ``1408``, both exact multiples of ``128`` for SM103 CuTe-DSL ``splitk``!).
      - ``mode="n"``: shards along the output ``N = H`` dimension into
        ``[H // tp_size, 2 * H]`` (``2816/1408/704 x 11264``) and gathers outputs via
        ``AllGather`` along the last dimension (zero cross-rank FP32 sum-order change).

    Idempotent: if ``eh_weight`` is already pre-sharded to the target shard shape, wraps it
    directly without re-slicing.
    """
    if eh_weight.ndim != 2:
        raise ValueError(f"Expected 2D mtp_eh weight, got shape {tuple(eh_weight.shape)}")
    tp_size = int(tp_size)
    tp_rank = int(tp_rank)
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")
    if mode not in ("k", "n"):
        raise ValueError(f"Unsupported mtp_eh shard mode={mode!r}; expected 'k' or 'n'")

    rows, cols = int(eh_weight.shape[0]), int(eh_weight.shape[1])

    # Honor disabled rollback when eh_weight is unsharded ([H, 2*H]);
    # if eh_weight was already pre-sharded on disk/HBM, keep the sharded math so outputs stay exact.
    if tp_size == 1 or (not sm103_shard_mtp_eh_enabled() and cols == 2 * rows):
        if cols != 2 * rows:
            raise ValueError(
                f"Unsharded mtp_eh must have shape [H, 2*H]; got {tuple(eh_weight.shape)}"
            )
        w = eh_weight.contiguous()
        return ShardedMtpEhWeight(
            weight=w,
            weight_t=w.t(),
            mode=mode,
            tp_rank=0,
            tp_size=1,
            hidden_size=rows,
            k_start=0,
            k_end=cols,
            n_start=0,
            n_end=rows,
        )

    if mode == "k":
        hidden_size = rows
        full_k = 2 * hidden_size
        if full_k % tp_size != 0:
            raise ValueError(
                f"K={full_k} (2 * H={hidden_size}) is not divisible by tp_size={tp_size}"
            )
        k_shard = full_k // tp_size
        k_start = tp_rank * k_shard
        k_end = k_start + k_shard
        if cols == full_k:
            shard = eh_weight[:, k_start:k_end].contiguous()
        elif cols == k_shard:
            shard = eh_weight.contiguous()
        else:
            raise ValueError(
                f"Unexpected mtp_eh shape {tuple(eh_weight.shape)} for mode='k', tp_size={tp_size}; "
                f"expected K={full_k} or already-sharded K={k_shard}"
            )
        return ShardedMtpEhWeight(
            weight=shard,
            weight_t=shard.t(),
            mode="k",
            tp_rank=tp_rank,
            tp_size=tp_size,
            hidden_size=hidden_size,
            k_start=k_start,
            k_end=k_end,
            n_start=0,
            n_end=hidden_size,
        )

    # mode == "n" (column-parallel output shard)
    if cols % 2 != 0:
        raise ValueError(f"Expected even K=2*H for mtp_eh, got shape {tuple(eh_weight.shape)}")
    hidden_size = cols // 2
    if hidden_size % tp_size != 0:
        raise ValueError(f"H={hidden_size} is not divisible by tp_size={tp_size}")
    n_shard = hidden_size // tp_size
    n_start = tp_rank * n_shard
    n_end = n_start + n_shard
    if rows == hidden_size:
        shard = eh_weight[n_start:n_end, :].contiguous()
    elif rows == n_shard:
        shard = eh_weight.contiguous()
    else:
        raise ValueError(
            f"Unexpected mtp_eh shape {tuple(eh_weight.shape)} for mode='n', tp_size={tp_size}; "
            f"expected N={hidden_size} or already-sharded N={n_shard}"
        )
    return ShardedMtpEhWeight(
        weight=shard,
        weight_t=shard.t(),
        mode="n",
        tp_rank=tp_rank,
        tp_size=tp_size,
        hidden_size=hidden_size,
        k_start=0,
        k_end=cols,
        n_start=n_start,
        n_end=n_end,
    )


def slice_mtp_eh_input_for_k_shard(
    normed_embed: torch.Tensor,
    normed_hidden: torch.Tensor,
    sharded_weight: ShardedMtpEhWeight,
) -> torch.Tensor:
    """Build this TP rank's contiguous ``[T, k_shard]`` input slice WITHOUT full ``[T, 2*H]`` concat.

    When ``tp_size`` is even (all ML5 TEP layouts: TP2, TP4, TP8), ``[k_start, k_end)`` lies
    strictly inside either ``normed_embed`` (ranks ``< tp_size // 2``) or ``normed_hidden``
    (ranks ``>= tp_size // 2``), avoiding the full ``[T, 2 * H]`` concatenation completely!
    For odd ``tp_size`` where a slice straddles the ``H`` boundary, cleanly concatenates the
    two sub-slices.
    """
    h_dim = sharded_weight.hidden_size
    if normed_embed.shape[-1] != h_dim or normed_hidden.shape[-1] != h_dim:
        raise ValueError(
            f"Expected last dim H={h_dim}, got normed_embed={tuple(normed_embed.shape)}, "
            f"normed_hidden={tuple(normed_hidden.shape)}"
        )
    k0, k1 = sharded_weight.k_start, sharded_weight.k_end
    if k1 <= h_dim:
        t = normed_embed[:, k0:k1].contiguous()
    elif k0 >= h_dim:
        t = normed_hidden[:, k0 - h_dim : k1 - h_dim].contiguous()
    else:
        t = torch.cat(
            (normed_embed[:, k0:h_dim], normed_hidden[:, : k1 - h_dim]), dim=-1
        ).contiguous()
    if t.ndim == 2 and t.is_contiguous() and t.stride(0) != t.shape[1]:
        t = torch.as_strided(t, (int(t.shape[0]), int(t.shape[1])), (int(t.shape[1]), 1))
    return t


def run_sharded_mtp_eh_proj(
    eh_in_or_normed_embed: torch.Tensor,
    sharded_weight: ShardedMtpEhWeight,
    *,
    normed_hidden: torch.Tensor | None = None,
    tp_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    allgather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    out_buf: torch.Tensor | None = None,
    pdl: bool | None = None,
    max_m: int | None = None,
    linear_fn: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute TP-sharded ``mtp_eh_proj`` for one MTP draft step.

    Call forms:
      1. Pass pre-concatenated ``eh_in [T, 2*H]`` (with ``normed_hidden=None``), OR
      2. Pass ``normed_embed [T, H]`` and ``normed_hidden [T, H]`` separately (avoids
         materializing the full ``[T, 2*H]`` concat buffer under ``mode="k"`` on TP2/4/8!).

    Collective callbacks (required only when ``sharded_weight.tp_size > 1``):
      - ``mode == "k"``: ``tp_reduce_fn(local_partial [T, H]) -> reduced [T, H]`` (AllReduce sum).
      - ``mode == "n"``: ``allgather_fn(local_shard [T, H/tp]) -> full [T, H]`` (AllGather dim=-1).
    """
    fn = ml5_bf16_linear if linear_fn is None else linear_fn
    h_dim = sharded_weight.hidden_size
    rows = int(eh_in_or_normed_embed.shape[0])
    if rows == 0:
        return eh_in_or_normed_embed.new_empty((0, h_dim), dtype=eh_in_or_normed_embed.dtype)

    if sharded_weight.tp_size == 1:
        if normed_hidden is not None:
            eh_in = torch.cat((eh_in_or_normed_embed, normed_hidden), dim=-1).contiguous()
        else:
            eh_in = eh_in_or_normed_embed
        return fn(
            eh_in,
            sharded_weight.weight,
            weight_t=sharded_weight.weight_t,
            out=out_buf,
            pdl=pdl,
            max_m=max_m,
        )

    if sharded_weight.mode == "k":
        if tp_reduce_fn is None:
            raise ValueError(
                "run_sharded_mtp_eh_proj(mode='k') requires tp_reduce_fn when tp_size > 1"
            )
        if normed_hidden is not None:
            local_in = slice_mtp_eh_input_for_k_shard(
                eh_in_or_normed_embed, normed_hidden, sharded_weight
            )
        else:
            if eh_in_or_normed_embed.shape[-1] == 2 * h_dim:
                local_in = eh_in_or_normed_embed[
                    :, sharded_weight.k_start : sharded_weight.k_end
                ].contiguous()
            elif eh_in_or_normed_embed.shape[-1] == (sharded_weight.k_end - sharded_weight.k_start):
                local_in = eh_in_or_normed_embed.contiguous()
            else:
                raise ValueError(
                    f"Unexpected eh_in shape {tuple(eh_in_or_normed_embed.shape)} for "
                    f"mode='k', H={h_dim}, k_shard={sharded_weight.k_end - sharded_weight.k_start}"
                )
            if (
                local_in.ndim == 2
                and local_in.is_contiguous()
                and local_in.stride(0) != local_in.shape[1]
            ):
                local_in = torch.as_strided(
                    local_in,
                    (int(local_in.shape[0]), int(local_in.shape[1])),
                    (int(local_in.shape[1]), 1),
                )
        partial = fn(
            local_in,
            sharded_weight.weight,
            weight_t=sharded_weight.weight_t,
            out=out_buf,
            pdl=pdl,
            max_m=max_m,
        )
        return tp_reduce_fn(partial)

    # mode == "n" (column-parallel output shard + AllGather along dim=-1)
    if allgather_fn is None:
        raise ValueError("run_sharded_mtp_eh_proj(mode='n') requires allgather_fn when tp_size > 1")
    if normed_hidden is not None:
        eh_in = torch.cat((eh_in_or_normed_embed, normed_hidden), dim=-1).contiguous()
    else:
        eh_in = eh_in_or_normed_embed.contiguous()
    local_out = fn(
        eh_in,
        sharded_weight.weight,
        weight_t=sharded_weight.weight_t,
        out=out_buf,
        pdl=pdl,
        max_m=max_m,
    )
    return allgather_fn(local_out)


def ml5_topology_dense_shapes(
    *,
    attn_tp: int,
    include_packed_router_fc1: bool = True,
    include_packed_bf16_projs: bool | None = None,
    include_sharded_mtp_eh: bool = True,
    include_tep_down_concat: bool = True,
    include_transposed: bool = False,
) -> list[tuple[int, int]]:
    """Return the deduplicated list of BF16 dense ``(N, K)`` GEMM shapes for an ML5 layout.

    Intended for pre-capture warmup via
    :func:`~..kernels.gemm.low_m_bf16.warmup_ml5_low_m_bf16_tactics`.
    When ``include_transposed=True``, also includes eligible transposed ``(K, N)`` counterparts
    (``N % 128 == 0`` and ``K >= 128``) so eager pre-capture warmup covers every dual projection
    shape without lazy JIT compilation inside CUDA-graph capture or first decode.
    """
    if attn_tp not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported ML5 attn_tp={attn_tp}; expected one of (1, 2, 4, 8)")
    h = 5632
    shapes: list[tuple[int, int]] = [
        # 40 GDP in_proj & out_proj
        (30880 // attn_tp, h),
        (h, 2560 // attn_tp),
        # 12+3 DSA Attention qkv, o_proj, indexer wq_b & packed wk_w
        (8192 // attn_tp + 512, h),
        (h, 8192 // attn_tp),
        (1024, h),
        (136, h),
        # 36+3 MoE shared_up, shared_down, fc2_latent
        (7168 // attn_tp, h),
        (h, 7168 // attn_tp),
        (h, 1536),
        # 4 Dense MLP blocks (canonical 22528/tp)
        (22528 // attn_tp, h),
        (h, 22528 // attn_tp),
    ]
    if include_packed_router_fc1:
        shapes.append((2048, h))
        # Also include standalone router & fc1_latent for fallback / non-packed MTP or rollback paths.
        shapes.extend([(512, h), (1536, h)])
    else:
        shapes.extend([(512, h), (1536, h)])
    pack_projs = (
        sm103_pack_bf16_projs_enabled()
        if include_packed_bf16_projs is None
        else bool(include_packed_bf16_projs)
    )
    if pack_projs:
        # MTP layer 56 3-way packed [router; fc1_latent; shared_up]: 2048 + 7168 // attn_tp
        shapes.append((2048 + 7168 // attn_tp, h))
    if attn_tp > 1 and include_tep_down_concat:
        shapes.append((h, 8704 // attn_tp))
    if attn_tp > 1 and include_sharded_mtp_eh:
        shapes.append((h, (2 * h) // attn_tp))
    else:
        shapes.append((h, 2 * h))
    if include_transposed:
        return expand_shapes_with_transposed(shapes, include_transposed=True)
    return list(dict.fromkeys(shapes))


__all__ = [
    "PackedQkvIndexerWeight",
    "PackedRouterFc1SharedUpWeight",
    "PackedRouterFc1Weight",
    "ShardedMtpEhWeight",
    "ml5_bf16_linear",
    "ml5_topology_dense_shapes",
    "pack_qkv_indexer_weight",
    "pack_router_fc1_latent_weight",
    "pack_router_fc1_shared_up_weight",
    "run_packed_qkv_indexer",
    "run_packed_router_fc1_latent",
    "run_packed_router_fc1_shared_up",
    "run_sharded_mtp_eh_proj",
    "select_ml5_low_m_tactic",
    "shard_mtp_eh_proj_weight",
    "slice_mtp_eh_input_for_k_shard",
    "sm103_highbw_bf16_v2_enabled",
    "sm103_low_m_bf16_cublas_prune_enabled",
    "sm103_low_m_bf16_extended_enabled",
    "sm103_low_m_bf16_gemm_enabled",
    "sm103_pack_bf16_projs_enabled",
    "sm103_pack_router_fc1_enabled",
    "sm103_shard_mtp_eh_enabled",
]
