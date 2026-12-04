# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-sized mHC boundary: the critical half as one CuTe DSL launch.

See ``kernels/blackwell/mhc/mhc_split_boundary.py``. ``mhc_post_collapse_norm`` computes a
lagged boundary's new residual stream and the normalized input of the next sublayer; the
boundary's coefficients (``pre`` / ``post`` / ``comb`` for the *next* boundary) are computed
separately from the new residual and can run off the critical path.

The split boundary runs for at most 64 tokens, or on SM100/SM103 for up to 4096 (from 1024 rows
attention entries with a post update keep DeepGEMM's ``mega_mhc``), where the coefficients are one
CuTe DSL launch (``mHC.lagged_coefficients``): a tcgen05 kernel from 512 tokens, an mma.sync one
below. ``mhc_allreduce_post_collapse_norm`` also all-reduces the previous sublayer's
tensor-parallel partial output in the same launch: over the IPC workspace when the group is inside
one tray, or over the MNNVL fabric-memory workspace when it spans trays.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.math_utils import pad_up

from ...cute_dsl_utils import graph_safe_from_dlpack
from ...flashinfer_utils import get_env_enable_pdl


@functools.lru_cache(maxsize=None)
def _device_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (10, 0),
        (10, 3),
        (10, 7),
    )


@functools.lru_cache(maxsize=None)
def _sm103_mhc_supported() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return False
    try:
        return bool(torch.ops.trtllm.mhc_sm103_supported())
    except (AttributeError, RuntimeError):
        return False


_FOLD_MODE_CODE = {
    None: 0,
    "bf16": 1,
    "bf16_two": 2,
    "shared_add": 3,
    "fp4": 4,
    "fp4_two": 5,
}


# Split boundaries of more rows than this need the one-launch CuTe DSL coefficient half.
LOWM_MAX_TOKENS = 64
# The mma.sync coefficient kernel's largest batch (``mHC`` takes the tcgen05 one from fewer rows).
MMA_SYNC_MAX_TOKENS = 1023
_SPLIT_MAX_TOKENS = 4096


@functools.lru_cache(maxsize=None)
def split_max_tokens(mega_mhc: bool = True) -> int:
    """Rows up to which boundaries split on SM100/SM103: 1023 for boundaries that keep ``mega_mhc``
    from 1024 rows, 4096 for the others. Elsewhere ``LOWM_MAX_TOKENS``."""
    if not is_blackwell_datacenter():
        return LOWM_MAX_TOKENS
    return MMA_SYNC_MAX_TOKENS if mega_mhc else _SPLIT_MAX_TOKENS


def mhc_split_enabled(num_tokens: int, hidden_size: int, mult: int, mega_mhc: bool = True) -> bool:
    """Whether a boundary of ``num_tokens`` rows can take the split (critical + coefficient) path
    (``mega_mhc``: see :func:`split_max_tokens`); above ``LOWM_MAX_TOKENS`` rows its coefficients
    also need ``mHC.coefficient_kernel_ready``."""
    if not _device_supported():
        return False
    if mult != 4 or hidden_size % 256 or hidden_size // 8 > 1024:
        return False
    # FORCE_DETERMINISTIC keeps every boundary size on mhc_fused_hc's pinned tactic.
    return (
        0 < num_tokens <= split_max_tokens(mega_mhc)
        and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
    )


@functools.lru_cache(maxsize=None)
def _sm_count() -> int:
    return torch.cuda.get_device_properties().multi_processor_count


def _vectors(m: int, hidden: int) -> int:
    """8-wide vectors per thread of the critical half: one token per CTA fills an SM's registers,
    so batches above one wave of SMs give each thread several vectors and fit more tokens per SM."""
    if m <= _sm_count() or hidden % (32 * 8 * 4):
        return 1
    return 2 if m <= 2 * _sm_count() else 4


@functools.lru_cache(maxsize=None)
def _compiled_post_collapse_norm(
    hidden: int,
    norm_eps: float,
    post_update: bool,
    use_pdl: bool,
    quant: str | None = None,
    collapse: bool = True,
    vectors: int = 1,
    residual_after_wait: bool = False,
    moe_rows: int = 0,
):
    import cutlass
    import cutlass.cute as cute

    from ...kernels.blackwell.mhc.mhc_boundary import _mat
    from ...kernels.blackwell.mhc.mhc_split_boundary import MhcPostCollapseNormKernel

    kernel = MhcPostCollapseNormKernel(
        hidden=hidden,
        norm_eps=norm_eps,
        use_pdl=use_pdl,
        post_update=post_update,
        quant=quant,
        l2_residual=True,
        collapse=collapse,
        vectors=vectors,
        residual_after_wait=residual_after_wait,
        moe_rows=moe_rows,
    )
    m = cute.sym_int()
    bf16, f32 = cutlass.BFloat16, cutlass.Float32
    return cute.compile(
        kernel,
        _mat(bf16, m, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(f32, m, 4),
        _mat(f32, m, 16),
        _mat(f32, m, 4),
        _mat(bf16, 1, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(bf16, m, hidden),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _quantized_outputs(
    m: int, hidden: int, device: torch.device, mxfp8: bool, nvfp4_scale: torch.Tensor | None
) -> tuple[str | None, tuple[torch.Tensor, torch.Tensor] | None, int]:
    """Kernel quantization mode, its outputs shaped as the native quantizers return them
    (``torch.ops.trtllm.mxfp8_quantize(x, True)`` / ``fp4_quantize(x, scale, 16, False, False)``),
    and the global-scale address."""
    if mxfp8:
        return (
            "mxfp8",
            (
                torch.empty((m, hidden), dtype=torch.float8_e4m3fn, device=device),
                torch.empty((pad_up(m, 128) * hidden // 32,), dtype=torch.uint8, device=device),
            ),
            0,
        )
    if nvfp4_scale is not None:
        assert nvfp4_scale.dtype == torch.float32 and nvfp4_scale.numel() == 1
        return (
            "nvfp4",
            (
                torch.empty((m, hidden // 2), dtype=torch.uint8, device=device),
                torch.empty((m * hidden // 16,), dtype=torch.uint8, device=device),
            ),
            nvfp4_scale.data_ptr(),
        )
    return None, None, 0


class LamportAllReduce:
    """The one-shot Lamport all-reduce workspace of a TP group (``get_allreduce_workspace``).

    ``table`` is the slice ``[2N, 3N + 2)`` of the workspace pointer tensor: the Lamport buffer of
    every rank, then the flag and layout words that the library's one-shot kernels advance.
    """

    mnnvl = False

    def __init__(self, workspace: torch.Tensor, rank: int, nranks: int):
        if workspace.dtype != torch.int64 or workspace.numel() != 3 * nranks + 2:
            raise ValueError("unexpected all-reduce workspace layout")
        self.table = workspace[2 * nranks :].contiguous()
        self.rank = rank
        self.nranks = nranks

    def prepare(self, nbytes: int) -> torch.Tensor:
        """The kernel's workspace table for a launch writing ``nbytes`` per rank buffer."""
        return self.table


class MnnvlLamportAllReduce:
    """The MNNVL (fabric memory) Lamport workspace of a TP group spanning trays.

    It is ``MNNVLAllReduce``'s workspace for the group, so this kernel and the library's MNNVL
    all-reduce kernels advance the same triple buffer and flags. ``table`` holds the local
    buffer, the multicast buffer and the flags; the kernel reads it at run time, so it stays
    valid when the workspace is re-created at a larger size (between CUDA graph captures).
    """

    mnnvl = True

    def __init__(self, mapping):
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.nranks = mapping.tp_size
        self.table = None
        self._workspace = None
        self._views = None
        self.prepare(0)

    def prepare(self, nbytes: int) -> torch.Tensor:
        """The table for a launch writing ``nbytes`` per rank buffer (grows the workspace)."""
        from ...distributed.ops import get_or_scale_allreduce_mnnvl_workspace

        workspace = get_or_scale_allreduce_mnnvl_workspace(
            self.mapping, torch.bfloat16, nbytes or None
        )
        if workspace is not self._workspace:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the MNNVL workspace changed during CUDA graph capture")
            local = workspace["uc_buffer"]
            mcast = workspace["handle"].get_mc_buffer(tuple(local.shape), local.dtype, 0)
            flags = workspace["buffer_flags"]
            if self.table is None:
                self.table = torch.zeros((3,), dtype=torch.int64, device=flags.device)
            self.table.copy_(
                torch.tensor(
                    [local.data_ptr(), mcast.data_ptr(), flags.data_ptr()], dtype=torch.int64
                )
            )
            self._workspace = workspace
            self._views = (local, mcast, flags)
        return self.table


def mhc_lamport_allreduce(mapping, strategy) -> "LamportAllReduce | MnnvlLamportAllReduce | None":
    """The workspace for split boundaries that all-reduce their sublayer output themselves.

    A tensor-parallel group with peer access gets the IPC Lamport workspace of the one-shot
    all-reduce (AUTO / ONESHOT strategies); a group spanning trays gets the MNNVL workspace
    (AUTO / MNNVL, where MNNVL all-reduce is available). None otherwise.
    """
    from tensorrt_llm._ipc_utils import can_access_peer

    from ...distributed.ops import AllReduceStrategy, MNNVLAllReduce, get_allreduce_workspace

    if not _device_supported():
        return None
    if mapping.enable_attention_dp or mapping.tp_size not in (2, 4, 8):
        return None
    if mapping.is_multi_node():
        mnnvl = strategy in (AllReduceStrategy.AUTO, AllReduceStrategy.MNNVL)
        if mnnvl and MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16):
            return MnnvlLamportAllReduce(mapping)
        return None
    if strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.ONESHOT):
        return None
    if not can_access_peer(mapping):
        return None
    return LamportAllReduce(get_allreduce_workspace(mapping), mapping.tp_rank, mapping.tp_size)


@dataclass
class MoeUnfinalized:
    """A TP rank's MoE output before the top-k combine (``do_finalize=False``).

    ``fc2`` [P, H] holds the permuted expert rows, ``perm`` [M, top_k] int32 maps each
    (token, k) to its row (-1: not on this rank), ``scales`` [M, top_k] are the routing weights
    and ``shared`` [M, H] is the shared-expert output.
    """

    shared: torch.Tensor
    fc2: torch.Tensor
    scales: torch.Tensor
    perm: torch.Tensor

    @property
    def shape(self):
        return self.shared.shape

    def finalize(self) -> torch.Tensor:
        """The rank's partial MoE output (FP32 combine, one BF16 rounding)."""
        perm = self.perm.long()
        valid = (perm >= 0).unsqueeze(-1)
        rows = self.fc2[perm.clamp(min=0)].float() * valid
        routed = (rows * self.scales.float().unsqueeze(-1)).sum(1)
        return (routed + self.shared.float()).to(self.shared.dtype)


@dataclass
class MoeSharedAdd:
    """Deferred BF16 addition of routed MoE output and shared-expert output."""

    shared: torch.Tensor
    routed: torch.Tensor

    @property
    def shape(self):
        return self.shared.shape

    def finalize(self) -> torch.Tensor:
        return (self.shared.float() + self.routed.float()).to(self.shared.dtype)


@dataclass
class MoeCombinePlane:
    """Deferred top-k MoE combine plane (BF16 or 16e2m1xbf16) folded into PostCollapseNorm."""

    shared: torch.Tensor
    combine_quant: torch.Tensor
    combine_sf: torch.Tensor | None = None
    topk_scores: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    combine_format: str = "bf16"
    num_experts: int = 0
    two_round: bool = False

    @property
    def shape(self):
        return self.shared.shape

    def finalize(self) -> torch.Tensor:
        m, hidden = self.shared.shape
        sf = self.combine_sf
        q_u8: torch.Tensor | None = None
        sf_u16: torch.Tensor | None = None
        if self.combine_format == "16e2m1xbf16" and sf is not None:
            if self.combine_quant.dtype == torch.uint8 or self.combine_quant.stride(-1) == 1:
                q_u8 = self.combine_quant.view(torch.uint8)
            if sf.dtype == torch.uint16 or sf.stride(-1) == 1:
                sf_u16 = sf.view(torch.uint16)
        if (
            self.combine_format == "16e2m1xbf16"
            and q_u8 is not None
            and sf_u16 is not None
            and self.topk_scores is None
            and _sm103_mhc_supported()
            and hidden % 16 == 0
            and self.shared.dtype == torch.bfloat16
            and self.shared.stride(-1) == 1
            and self.shared.data_ptr() % 32 == 0
            and (m <= 1 or self.shared.stride(0) % 16 == 0)
            and q_u8.ndim == 3
            and sf_u16.ndim == 3
            and q_u8.shape[0] >= m
            and sf_u16.shape[0] >= m
            and sf_u16.shape[1] == q_u8.shape[1]
            and 0 < q_u8.shape[1] <= 32
            and q_u8.shape[2] >= hidden // 2
            and sf_u16.shape[2] >= hidden // 16
            and q_u8.stride(-1) == 1
            and q_u8.data_ptr() % 8 == 0
            and (m <= 1 or q_u8.stride(0) % 8 == 0)
            and (q_u8.shape[1] <= 1 or q_u8.stride(1) % 8 == 0)
            and sf_u16.stride(-1) == 1
            and (
                self.topk_indices is None
                or (
                    self.topk_indices.ndim == 2
                    and self.topk_indices.shape[0] >= m
                    and self.topk_indices.shape[1] >= q_u8.shape[1]
                    and self.topk_indices.stride(-1) == 1
                )
            )
        ):
            out = torch.empty((m, hidden), dtype=torch.bfloat16, device=self.shared.device)
            extra = None if self.two_round else self.shared
            idx = self.topk_indices if self.num_experts > 0 else None
            torch.ops.trtllm.mhc_topk_reduce_fp4_v256(
                self.combine_quant,
                self.combine_sf,
                idx,
                extra,
                out,
                int(self.num_experts),
                get_env_enable_pdl(),
            )
            if self.two_round:
                return (self.shared.float() + out.float()).to(torch.bfloat16)
            return out
        if self.combine_format == "16e2m1xbf16" and sf is not None:
            q_src = q_u8 if q_u8 is not None else self.combine_quant.contiguous().view(torch.uint8)
            sf_src = sf_u16 if sf_u16 is not None else sf.contiguous().view(torch.uint16)
            q_slice = q_src[:m, :, : hidden // 2]
            sf_bf16 = sf_src.view(torch.bfloat16)[:m, :, : hidden // 16].float() * (1.0 / 6.0)
            nibbles = torch.stack([q_slice & 0xF, (q_slice >> 4) & 0xF], dim=-1)
            mag = nibbles & 0x7
            exp = (mag >> 1).to(torch.int32)
            mant = (mag & 0x1).to(torch.float32)
            abs_vals = torch.where(exp == 0, mant * 0.5, torch.ldexp(2.0 + mant, exp - 2))
            vals = torch.where((nibbles & 0x8) != 0, -abs_vals, abs_vals).reshape(
                m, q_slice.shape[1], hidden // 16, 16
            )
            deq = (vals * sf_bf16.unsqueeze(-1)).reshape(m, q_slice.shape[1], hidden)
        else:
            deq = self.combine_quant[:m, :, :hidden].float()
        topk = int(self.combine_quant.shape[1])
        if self.topk_indices is not None and self.num_experts > 0:
            idx = self.topk_indices[:m, :topk]
            valid = ((idx >= 0) & (idx < self.num_experts)).unsqueeze(-1)
            deq = deq * valid
        if self.topk_scores is not None:
            deq = deq * self.topk_scores[:m, :topk].float().unsqueeze(-1)
        routed = deq.sum(1)
        if self.two_round:
            routed = routed.to(torch.bfloat16).float()
        return (routed + self.shared.float()).to(self.shared.dtype)


@functools.lru_cache(maxsize=None)
def _placeholder_moe_operands(hidden: int, device_index: int):
    dev = torch.device("cuda", device_index)
    return (
        torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
        torch.zeros((1, 1), dtype=torch.float32, device=dev),
        torch.full((1, 1), -1, dtype=torch.int32, device=dev),
        torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
    )


_EARLY_CLEAR_LOGGED: set = set()


def _early_clear(x_partial, allreduce, use_pdl: bool, m: int) -> bool:
    """Whether the MNNVL MoE-finalize boundary clears before its wait: only right behind a captured
    CuTe FC2, which starts it after its own wait."""
    if not (
        use_pdl
        and allreduce.mnnvl
        and isinstance(x_partial, MoeUnfinalized)
        and is_blackwell_datacenter()
    ):
        return False
    from ...moe.fused_moe.trtllm_gen import decode_moe

    ok, why = decode_moe.precedes(x_partial.fc2)
    if (m, why) not in _EARLY_CLEAR_LOGGED:
        _EARLY_CLEAR_LOGGED.add((m, why))
        from tensorrt_llm.logger import logger

        logger.debug(
            f"mHC MoE all-reduce boundary, {m} rows: early clear {'on' if ok else 'off'} ({why})"
        )
    return ok


@functools.lru_cache(maxsize=None)
def _compiled_allreduce_boundary(
    m: int,
    hidden: int,
    norm_eps: float,
    nranks: int,
    use_pdl: bool,
    moe: tuple | None = None,
    ctas_per_token: int = 1,
    mnnvl: bool = False,
    quant: str | None = None,
    mbar_exchange: bool = False,
    early_moe_rows: bool = False,
    early_clear: bool = False,
    own_slot: bool = False,
    handover_warp: bool = False,
    l2_prefetch: bool = False,
):
    """``moe`` = (fc2 rows, top_k, scale dtype) for the MoE-finalize input, None otherwise."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ...kernels.blackwell.mhc.mhc_split_boundary import MhcAllReduceBoundaryKernel

    kernel = MhcAllReduceBoundaryKernel(
        hidden=hidden,
        norm_eps=norm_eps,
        nranks=nranks,
        use_pdl=use_pdl,
        moe_topk=moe[1] if moe else 0,
        ctas_per_token=ctas_per_token,
        mnnvl=mnnvl,
        quant=quant,
        mbar_exchange=mbar_exchange,
        early_moe_rows=early_moe_rows,
        early_clear=early_clear,
        own_slot=own_slot,
        handover_warp=handover_warp,
        l2_prefetch=l2_prefetch,
    )
    dev = torch.device("cuda")
    x = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    res = torch.empty((m, 4 * hidden), dtype=torch.bfloat16, device=dev)
    post = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb = torch.empty((m, 16), dtype=torch.float32, device=dev)
    pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
    w = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
    table = torch.empty((3 if mnnvl else nranks + 2,), dtype=torch.int64, device=dev)
    if moe:
        rows, top_k, scale_dtype = moe
        fc2 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        scales = torch.empty((m, top_k), dtype=scale_dtype, device=dev)
        perm = torch.empty((m, top_k), dtype=torch.int32, device=dev)
        shared = x
    else:
        fc2, scales, perm, shared = _placeholder_moe_operands(hidden, torch.cuda.current_device())
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(w),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(table),
        cutlass.Int32(0),
        graph_safe_from_dlpack(fc2),
        graph_safe_from_dlpack(scales),
        graph_safe_from_dlpack(perm),
        graph_safe_from_dlpack(shared),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        stream,
    )


def mhc_allreduce_post_collapse_norm(
    x_partial: "torch.Tensor | MoeUnfinalized",
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    allreduce: "LamportAllReduce | MnnvlLamportAllReduce",
    mxfp8: bool = False,
    nvfp4_scale: torch.Tensor | None = None,
    l2_prefetch: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, ...]:
    """:func:`mhc_post_collapse_norm` of the TP sum of ``x_partial`` (one-shot all-reduce in-kernel).

    The sum is the library one-shot all-reduce's (FP32 accumulation in rank order, BF16 result),
    so the outputs equal ``mhc_post_collapse_norm(allreduce(x_partial), ...)`` bit for bit. A
    :class:`MoeUnfinalized` partial is finalized in the same launch (``x_partial.finalize()``,
    up to the FP32 summation order). ``mxfp8`` / ``nvfp4_scale`` add a quantized copy of the
    normalized output as :func:`mhc_post_collapse_norm` does. Up to two contiguous
    ``l2_prefetch`` tensors (sizes multiples of 16 bytes) are read into L2 by the launch, for a
    later kernel.
    """
    import cuda.bindings.driver as cuda
    import cutlass

    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    moe_key = None
    if isinstance(x_partial, MoeUnfinalized):
        fc2 = x_partial.fc2
        scales = x_partial.scales
        perm = x_partial.perm
        shared = x_partial.shared
        assert fc2.dtype == torch.bfloat16 and fc2.shape[-1] == hidden and fc2.is_contiguous()
        assert perm.dtype == torch.int32 and perm.shape[0] == m and perm.is_contiguous()
        assert scales.shape == perm.shape and scales.is_contiguous()
        assert shared.dtype == torch.bfloat16 and shared.is_contiguous()
        moe_key = (fc2.shape[0], perm.shape[1], scales.dtype)
        x = shared.view(m, hidden)
    else:
        x = x_partial.reshape(m, hidden).to(torch.bfloat16).contiguous()
        fc2, scales, perm, shared = _placeholder_moe_operands(hidden, x.device.index)
    pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
    post = post_mix_prev.reshape(m, mult).to(torch.float32).contiguous()
    comb = comb_mix_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
    weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=residual_prev.device)
    res_out = torch.empty_like(res_flat)
    quant, quantized, scale_addr = _quantized_outputs(m, hidden, out.device, mxfp8, nvfp4_scale)
    table = allreduce.prepare(allreduce.nranks * m * hidden * res_flat.element_size())
    # A contiguous offset view can still violate the compiled kernel's 16-byte alignment.
    res_flat, post, comb, pre, weight, fc2, scales, perm, shared = [
        t.clone() if t.data_ptr() % 16 else t
        for t in (res_flat, post, comb, pre, weight, fc2, scales, perm, shared)
    ]
    # Unfinalized MoE uses shared as x too; keep the alias to avoid a second copy.
    x = shared.view(m, hidden) if moe_key is not None else (x.clone() if x.data_ptr() % 16 else x)
    use_pdl = get_env_enable_pdl()
    fn = _compiled_allreduce_boundary(
        m,
        hidden,
        float(norm_eps),
        allreduce.nranks,
        use_pdl,
        moe_key,
        # A cluster of 4 CTAs per token for the smallest batches, when the token's warps
        # (8 channels per thread) split evenly over them.
        4 if m <= 12 and hidden % (4 * 32 * 8) == 0 else 1,
        mnnvl=allreduce.mnnvl,
        quant=quant,
        mbar_exchange=is_blackwell_datacenter(),
        early_moe_rows=is_blackwell_datacenter(),
        early_clear=_early_clear(x_partial, allreduce, use_pdl, m),
        own_slot=is_blackwell_datacenter(),
        handover_warp=is_blackwell_datacenter(),
        l2_prefetch=bool(l2_prefetch),
    )
    regions = [(t.data_ptr(), t.numel() * t.element_size()) for t in l2_prefetch] + [(0, 0)] * 2
    assert len(l2_prefetch) <= 2 and all(
        t.is_contiguous() and n % 16 == 0 for t, (_, n) in zip(l2_prefetch, regions)
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(res_flat),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(weight),
        graph_safe_from_dlpack(res_out),
        graph_safe_from_dlpack(out),
        graph_safe_from_dlpack(table),
        cutlass.Int32(allreduce.rank),
        graph_safe_from_dlpack(fc2),
        graph_safe_from_dlpack(scales),
        graph_safe_from_dlpack(perm),
        graph_safe_from_dlpack(shared),
        cutlass.Int64(quantized[0].data_ptr() if quant else 0),
        cutlass.Int64(quantized[1].data_ptr() if quant else 0),
        cutlass.Int64(scale_addr),
        cutlass.Int64(regions[0][0]),
        cutlass.Int64(regions[0][1]),
        cutlass.Int64(regions[1][0]),
        cutlass.Int64(regions[1][1]),
        stream,
    )
    if quant:
        return res_out.view(m, mult, hidden), out, quantized
    return res_out.view(m, mult, hidden), out


def mhc_post_update(
    x: torch.Tensor,
    residual_prev: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    """``mhc_post_mapping_cuda`` (``post[j] * x + sum_k comb[k][j] * residual[k]``, BF16) as one
    launch of the critical half without its collapse: the same bits, ``[M, 4, H]``."""
    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    x = x.reshape(m, hidden).contiguous()
    post = post_mix.reshape(m, mult).to(torch.float32).contiguous()
    comb = comb_mix.reshape(m, mult * mult).to(torch.float32).contiguous()
    res_out = torch.empty_like(res_flat)
    fn = _compiled_post_collapse_norm(
        hidden,
        0.0,
        True,
        get_env_enable_pdl(),
        None,
        collapse=False,
        vectors=_vectors(m, hidden),
    )
    # pre / weight / out are unused without the collapse.
    fn(x, res_flat, post, comb, post, x[:1], res_out, x, 0, 0, 0, 0)
    return res_out.view(m, mult, hidden)


def mhc_post_collapse_norm(
    x_prev: Any,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor | None,
    comb_mix_prev: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    mxfp8: bool = False,
    nvfp4_scale: torch.Tensor | None = None,
    residual_after_wait: bool = False,
    l2_prefetch: tuple[torch.Tensor, ...] = (),
    skip_bf16: bool = False,
    out_sq_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Critical half of a lagged mHC boundary.

    ``residual_prev`` is ``[M, 4, H]`` bf16 and ``pre_mix`` the previous sublayer's ``[M, 4]``
    pre gates. With ``x_prev`` (``[M, H]`` bf16), ``post_mix_prev`` (``[M, 4]``) and
    ``comb_mix_prev`` (``[M, 4, 4]``) the previous sublayer's post update is applied first;
    with ``x_prev=None`` ``residual_prev`` is the boundary's residual as is.

    Returns ``(residual, layer_input)``: the boundary's residual ``[M, 4, H]`` (``residual_prev``
    itself without a post update) and ``rmsnorm(sum_j pre[j] * residual[:, j], norm_weight)``.
    With ``mxfp8`` a third element holds ``torch.ops.trtllm.mxfp8_quantize(layer_input, True)``
    (the scales of the swizzled layout's padding rows, which no product reads, are left unwritten);
    with an FP32 ``nvfp4_scale [1]`` it holds ``fp4_quantize(layer_input, nvfp4_scale, 16, False,
    False)``. With a post update the kernel reads ``residual_prev`` before its
    programmatic-dependency wait unless ``residual_after_wait`` (see ``mHC.split_hc_lagged``).
    ``x_prev`` may also be an un-reduced MoE output (:class:`MoeSharedAdd`, :class:`MoeCombinePlane`,
    or an object with ``rows`` ``[M, k, H]`` and ``shared`` ``[M, H]`` BF16): the kernel sums it
    inline as its ``finalize()`` does. When ``out_sq_buf`` (1D FP32 CUDA tensor on
    ``residual_prev``'s device with ``>= M`` elements) is supplied, the per-token sum of squares of
    the updated residual stream is written into ``out_sq_buf[:M]`` on both paths; strided
    ``out_sq_buf`` views route through the CuTe DSL fallback so stride semantics stay exact.
    """
    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    if out_sq_buf is not None:
        if (
            not out_sq_buf.is_cuda
            or out_sq_buf.device != residual_prev.device
            or out_sq_buf.dtype != torch.float32
            or out_sq_buf.ndim != 1
            or out_sq_buf.shape[0] < m
        ):
            raise ValueError(
                "out_sq_buf must be a 1D FP32 CUDA tensor on residual_prev's device with >= M elements"
            )
    post_update = x_prev is not None
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
    weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=residual_prev.device)

    fold_mode: str | None = None
    fold_topk = 0
    fold_num_experts = 0
    fold_has_scores = False
    fold_idx_i32 = True
    fold_rows_addr = 0
    fold_sf_addr = 0
    fold_scores_addr = 0
    fold_idx_addr = 0
    plane_row_bytes = 0
    plane_k_bytes = 0
    sf_row_elems = 0
    sf_k_elems = 0
    idx_row_elems = 0

    orig_x_prev = x_prev
    rows = None
    fold_rows_keep: torch.Tensor | None = None
    fold_sf_keep: torch.Tensor | None = None
    fold_scores_keep: torch.Tensor | None = None
    fold_idx_keep: torch.Tensor | None = None
    fold_layout_ok = True
    if isinstance(x_prev, MoeSharedAdd):
        fold_mode = "shared_add"
        fold_rows_keep = x_prev.routed.reshape(m, hidden).contiguous()
        fold_rows_addr = fold_rows_keep.data_ptr()
        fold_layout_ok = fold_rows_keep.dtype == torch.bfloat16
        x_prev = x_prev.shared
    elif isinstance(x_prev, MoeCombinePlane):
        q = x_prev.combine_quant
        fold_topk = int(q.shape[1]) if q.ndim == 3 else 0
        fold_num_experts = int(x_prev.num_experts) if x_prev.topk_indices is not None else 0
        fold_has_scores = x_prev.topk_scores is not None
        if x_prev.combine_format == "16e2m1xbf16" and x_prev.combine_sf is not None:
            fold_mode = "fp4_two" if x_prev.two_round else "fp4"
            fold_rows_keep = q.view(torch.uint8)
            fold_sf_keep = x_prev.combine_sf.view(torch.uint16)
            fold_rows_addr = fold_rows_keep.data_ptr()
            fold_sf_addr = fold_sf_keep.data_ptr()
            if fold_rows_keep.ndim == 3 and fold_sf_keep.ndim == 3:
                plane_row_bytes = fold_rows_keep.stride(0)
                plane_k_bytes = fold_rows_keep.stride(1)
                sf_row_elems = fold_sf_keep.stride(0)
                sf_k_elems = fold_sf_keep.stride(1)
                fold_layout_ok = (
                    0 < fold_topk <= 32
                    and fold_rows_keep.shape[0] >= m
                    and fold_rows_keep.shape[2] == hidden // 2
                    and fold_sf_keep.shape[0] >= m
                    and fold_sf_keep.shape[1] == fold_topk
                    and fold_sf_keep.shape[2] == hidden // 16
                    and fold_rows_keep.stride(2) == 1
                    and fold_sf_keep.stride(2) == 1
                    and (m <= 1 or plane_row_bytes % 8 == 0)
                    and (fold_topk <= 1 or plane_k_bytes % 8 == 0)
                )
            else:
                fold_layout_ok = False
        else:
            fold_mode = "bf16_two" if x_prev.two_round else "bf16"
            fold_rows_keep = q
            fold_rows_addr = fold_rows_keep.data_ptr()
            if fold_rows_keep.ndim == 3:
                plane_row_bytes = fold_rows_keep.stride(0) * fold_rows_keep.element_size()
                plane_k_bytes = fold_rows_keep.stride(1) * fold_rows_keep.element_size()
                fold_layout_ok = (
                    0 < fold_topk <= 32
                    and fold_rows_keep.dtype == torch.bfloat16
                    and fold_rows_keep.shape[0] >= m
                    and fold_rows_keep.shape[2] == hidden
                    and fold_rows_keep.stride(2) == 1
                    and (m <= 1 or plane_row_bytes % 16 == 0)
                    and (fold_topk <= 1 or plane_k_bytes % 16 == 0)
                )
            else:
                fold_layout_ok = False
        if x_prev.topk_scores is not None:
            if (
                x_prev.topk_scores.ndim == 2
                and x_prev.topk_scores.shape[0] >= m
                and x_prev.topk_scores.shape[1] >= fold_topk
            ):
                fold_scores_keep = x_prev.topk_scores[:m, :fold_topk].to(torch.float32).contiguous()
                fold_scores_addr = fold_scores_keep.data_ptr()
            else:
                fold_layout_ok = False
        if x_prev.topk_indices is not None:
            fold_idx_keep = x_prev.topk_indices
            fold_idx_addr = fold_idx_keep.data_ptr()
            fold_layout_ok = (
                fold_layout_ok
                and fold_idx_keep.ndim == 2
                and fold_idx_keep.shape[0] >= m
                and fold_idx_keep.shape[1] >= fold_topk
                and fold_idx_keep.stride(1) == 1
                and fold_idx_keep.dtype in (torch.int32, torch.int64)
            )
            if fold_idx_keep.ndim == 2:
                idx_row_elems = fold_idx_keep.stride(0)
                fold_idx_i32 = fold_idx_keep.dtype == torch.int32
        x_prev = x_prev.shared
    else:
        rows = getattr(x_prev, "rows", None)
        if rows is not None and x_prev is not None:
            shared = getattr(x_prev, "shared", None)
            if shared is None:
                x_prev, rows = x_prev.finalize(), None
            else:
                assert (
                    rows.dtype == torch.bfloat16 and rows.shape[0] == m and rows.shape[2] == hidden
                )
                assert rows.stride(2) == 1 and rows.stride(1) == hidden
                assert rows.stride(0) == rows.shape[1] * hidden
                x_prev = shared

    if post_update:
        x = x_prev.reshape(m, hidden).contiguous()
        post = post_mix_prev.reshape(m, mult).to(torch.float32).contiguous()
        comb = comb_mix_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
        res_out = torch.empty_like(res_flat)
    else:
        # Unused operands of the collapse-only variant (shapes must match the compiled ones).
        x = out
        post = pre
        comb = pre.new_empty((m, mult * mult))
        res_out = res_flat
    quant, quantized, scale_addr = _quantized_outputs(m, hidden, out.device, mxfp8, nvfp4_scale)

    # SM103 unified 256-bit and Hardware-Cluster (C=5/3/2) fast path (100% lossless, fail-closed).
    # For plain PostCollapseNorm without skip_bf16/l2_prefetch/out_sq, Hardware-Cluster wins for M <= 48.
    sm103_prefer = (
        (m <= 48 and hidden == 5120 and post_update)
        or fold_mode is not None
        or skip_bf16
        or out_sq_buf is not None
        or bool(l2_prefetch)
    )
    use_sm103 = (
        sm103_prefer
        and _sm103_mhc_supported()
        and m > 0
        and hidden in (4096, 5120, 7168)
        and quant in (None, "mxfp8", "nvfp4")
        and rows is None
        and res_flat.data_ptr() % 32 == 0
        and res_out.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and out.data_ptr() % 32 == 0
        and x.data_ptr() % 32 == 0
        and pre.data_ptr() % 16 == 0
        and post.data_ptr() % 16 == 0
        and comb.data_ptr() % 16 == 0
        and (out_sq_buf is None or out_sq_buf.is_contiguous())
        and (
            fold_mode is None
            or (
                fold_layout_ok
                and fold_mode in ("fp4", "fp4_two")
                and post_update
                and fold_rows_addr % 8 == 0
            )
            or (
                fold_layout_ok
                and fold_mode in ("bf16", "bf16_two", "shared_add")
                and post_update
                and hidden == 5120
                and m <= 48
                and fold_rows_addr % 16 == 0
            )
        )
    )
    if use_sm103:
        if l2_prefetch:
            pf0_addr = l2_prefetch[0].data_ptr()
            pf0_bytes = l2_prefetch[0].numel() * l2_prefetch[0].element_size()
            if len(l2_prefetch) > 1:
                pf1_addr = l2_prefetch[1].data_ptr()
                pf1_bytes = l2_prefetch[1].numel() * l2_prefetch[1].element_size()
            else:
                pf1_addr = pf1_bytes = 0
        else:
            pf0_addr = pf0_bytes = pf1_addr = pf1_bytes = 0
        if quant is None:
            qmode = 0
        elif quant == "mxfp8":
            qmode = 2 if skip_bf16 else 1
        else:
            qmode = 3
        torch.ops.trtllm.mhc_post_collapse_norm_sm103(
            x,
            res_flat,
            post,
            comb,
            pre,
            weight,
            res_out,
            out,
            quantized[0].data_ptr() if quant else 0,
            quantized[1].data_ptr() if quant else 0,
            scale_addr,
            out_sq_buf.data_ptr() if out_sq_buf is not None else 0,
            fold_rows_addr,
            fold_sf_addr,
            fold_scores_addr,
            fold_idx_addr,
            plane_row_bytes,
            plane_k_bytes,
            sf_row_elems,
            sf_k_elems,
            idx_row_elems,
            pf0_addr,
            pf0_bytes,
            pf1_addr,
            pf1_bytes,
            float(norm_eps),
            _FOLD_MODE_CODE[fold_mode],
            fold_topk,
            fold_num_experts,
            post_update,
            fold_has_scores,
            fold_idx_i32,
            qmode,
            residual_after_wait,
            0,
            get_env_enable_pdl(),
        )
        del fold_rows_keep, fold_sf_keep, fold_scores_keep, fold_idx_keep
        if quant:
            return res_out.view(m, mult, hidden), out, quantized
        return res_out.view(m, mult, hidden), out

    if fold_mode is not None and isinstance(orig_x_prev, (MoeSharedAdd, MoeCombinePlane)):
        # Fail-closed fallback for non-SM103 or unsupported shapes: materialize the deferred MoE fold.
        x = orig_x_prev.finalize().reshape(m, hidden).contiguous()

    fn = _compiled_post_collapse_norm(
        hidden,
        float(norm_eps),
        post_update,
        get_env_enable_pdl(),
        quant,
        vectors=_vectors(m, hidden),
        residual_after_wait=residual_after_wait,
        moe_rows=0 if rows is None else rows.shape[1],
    )
    fn(
        x,
        res_flat,
        post,
        comb,
        pre,
        weight,
        res_out,
        out,
        quantized[0].data_ptr() if quant else 0,
        quantized[1].data_ptr() if quant else 0,
        scale_addr,
        0 if rows is None else rows.data_ptr(),
    )
    if out_sq_buf is not None:
        out_sq_buf[:m].copy_(res_out.float().square().sum(dim=-1))
    if quant:
        return res_out.view(m, mult, hidden), out, quantized
    return res_out.view(m, mult, hidden), out
