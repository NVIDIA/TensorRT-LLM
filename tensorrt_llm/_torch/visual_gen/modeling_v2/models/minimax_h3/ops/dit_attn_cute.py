# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100/SM103 2-CTA CuTe-DSL dense BF16 attention op wrapper."""

from __future__ import annotations

from typing import Literal, overload

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.dit_attn_cute import (
    CLUSTER_M,
    PAIR_M,
    SCALE,
    D,
    allocate_workspace,
    dit_attn_cute_available,
)
from ..kernels.dit_attn_cute import run as run_dit_attn_cute

# Minimum query and key length for dispatching dense CUTEDSL attention to the 2-CTA kernel.
# Short calls stay on cute_fmha or SDPA without launching 2-CTA cluster waves on idle SMs.
MIN_DISPATCH_SEQ_LEN = 2048
_MIN_KEY_ROWS_TO_SPLIT = 4 * 128 + 1


def _resolve_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _cluster_slots(num_sms: int) -> int:
    return max(1, num_sms // 2)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    if t.numel() == 0:
        return start, start
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride())) + 1
    return start, start + span * t.element_size()


def _is_shd_head_slice(t: torch.Tensor) -> bool:
    return (
        t.ndim == 4
        and t.shape[0] == 1
        and t.shape[3] == D
        and t.stride(3) == 1
        and t.stride(2) == D
        and (t.stride(1) % D) == 0
        and t.stride(1) >= t.shape[2] * D
    )


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, a1 = _tensor_byte_span(a)
    b0, b1 = _tensor_byte_span(b)
    if a0 == a1 or b0 == b1 or a1 <= b0 or b1 <= a0:
        return False
    if _is_shd_head_slice(a) and _is_shd_head_slice(b):
        elem = a.element_size()
        row_a = a.stride(1) * elem
        row_b = b.stride(1) * b.element_size()
        if row_a == row_b and row_a > 0:
            width_a = a.shape[2] * D * elem
            width_b = b.shape[2] * D * b.element_size()
            delta = b0 - a0
            k_lo = max(-(a.shape[1] - 1), (-delta - width_b) // row_a + 1)
            k_hi = min(b.shape[1] - 1, (-delta + width_a - 1) // row_a)
            return k_lo <= k_hi
    return True


class H3DitAttnCuteCache:
    """Pipeline-owned workspace and tail-length cache for ``h3_dit_attn_cute``.

    Satisfies ``H3SharedResource`` so ``H3AttentionRuntime.cleanup()`` releases all retained
    GPU buffers on sleep or shutdown. Uses one grow-only contiguous workspace per
    ``(device, heads)`` so varying prompt lengths do not accumulate allocations.
    """

    def __init__(self) -> None:
        self.workspaces: dict[
            tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.tail_lengths: dict[tuple[torch.device, int], torch.Tensor] = {}
        self.last_flags: torch.Tensor | None = None
        self.last_certified: torch.Tensor | None = None

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int, norm_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return reusable contiguous scratch views for ``(device, total_clusters, heads, norm_tiles)``."""
        resolved = _resolve_device(device)
        flags_len = 2 * total_clusters + 2
        partials_numel = heads * 2 * norm_tiles
        key = (resolved, heads)
        ws = self.workspaces.get(key)
        if ws is None:
            flags_buf, partials_buf, certified_buf = allocate_workspace(
                resolved, total_clusters, heads, norm_tiles
            )
            ws = (flags_buf, partials_buf.reshape(-1), certified_buf)
            self.workspaces[key] = ws
        else:
            flags_buf, partials_buf, certified_buf = ws
            if flags_buf.numel() < flags_len or partials_buf.numel() < partials_numel:
                if flags_buf.numel() < flags_len:
                    flags_buf = torch.zeros((flags_len,), dtype=torch.int32, device=resolved)
                if partials_buf.numel() < partials_numel:
                    partials_buf = torch.empty(
                        (partials_numel,), dtype=torch.float32, device=resolved
                    )
                ws = (flags_buf, partials_buf, certified_buf)
                self.workspaces[key] = ws
        flags = flags_buf[:flags_len]
        partials = partials_buf[:partials_numel].view(heads, 2, norm_tiles)
        self.last_flags = flags
        self.last_certified = certified_buf
        return flags, partials, certified_buf

    def get_tail_lengths(self, device: torch.device, valid_keys: int) -> torch.Tensor:
        """Return a cached 1-element int32 tensor ``[valid_keys]`` on ``device``."""
        resolved = _resolve_device(device)
        key = (resolved, valid_keys)
        tensor = self.tail_lengths.get(key)
        if tensor is None:
            tensor = torch.full((1,), valid_keys, dtype=torch.int32, device=resolved)
            self.tail_lengths[key] = tensor
        return tensor

    def cleanup(self) -> None:
        """Release all cached GPU workspaces, tail-length tensors, and diagnostic views."""
        self.workspaces.clear()
        self.tail_lengths.clear()
        self.last_flags = None
        self.last_certified = None


class H3DitAttnCute(OpWrapper):
    """Blackwell SM100/SM103 2-CTA CuTe-DSL BF16 non-causal self-attention for MiniMax-H3."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Square self-attention with non-tile-aligned sequence and Ulysses-8 heads",
            dict(q_len=257, kv_len=257, heads=7, head_stride_heads=7, extreme=False),
        ),
        Cell(
            "Rectangular prefix-trimmed head-sliced attention (Ulysses-4 first heads)",
            dict(q_len=513, kv_len=500, heads=13, head_stride_heads=14, extreme=False),
        ),
        Cell(
            "Pass-2 persistent multi-wave fallback with odd Q tile, K/V ring wrap, and 1-key tail",
            dict(q_len=2816, kv_len=641, heads=32, head_stride_heads=32, extreme=True),
        ),
    )

    def available(
        self,
        device: torch.device | None = None,
        *,
        capability: tuple[int, int] | None = None,
    ) -> bool:
        """Return True when the SM100/SM103 2-CTA CuTe-DSL kernel can run on ``device``."""
        return dit_attn_cute_available(device, capability=capability)

    def decline_reason(
        self,
        q: object,
        k: object,
        v: object,
        *,
        softmax_scale: float,
        min_seq_len: int = MIN_DISPATCH_SEQ_LEN,
        check_available: bool = True,
    ) -> str | None:
        """Return why a call is ineligible for ``h3_dit_attn_cute``, or None when eligible."""
        if not (
            isinstance(q, torch.Tensor)
            and isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor)
        ):
            return "Q/K/V are not tensors"
        if not q.is_cuda or k.device != q.device or v.device != q.device:
            return "Q/K/V are not on one CUDA device"
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            return f"dtype {q.dtype} is not BF16"
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return "Q/K/V are not 4D BSHD tensors"
        if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
            return "batch size is not 1"
        if q.shape[3] != D or k.shape[3] != D or v.shape[3] != D:
            return f"head_dim is not {D}"
        if q.shape[2] < 1 or k.shape[2] != q.shape[2] or v.shape[2] != q.shape[2]:
            return "Q/K/V head counts do not match"
        if k.shape[1] != v.shape[1]:
            return "K and V sequence lengths do not match"
        if q.shape[1] < min_seq_len or k.shape[1] < min_seq_len:
            return f"sequence length is below {min_seq_len}"
        if abs(float(softmax_scale) - SCALE) > 1e-6:
            return "softmax_scale does not match 1/sqrt(128)"
        if check_available and not self.available(q.device):
            return "device or CuTe-DSL target does not support SM100/SM103 2-CTA attention"
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            return "autograd is active on Q/K/V"
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        num_clusters = _cluster_slots(num_sms)
        total_clusters = q.shape[2] * -(-q.shape[1] // CLUSTER_M)
        if total_clusters <= num_clusters // 2:
            return "total 2-CTA clusters do not exceed half of the device cluster budget"
        return None

    def can_use(
        self,
        q: object,
        k: object,
        v: object,
        *,
        softmax_scale: float,
        min_seq_len: int = MIN_DISPATCH_SEQ_LEN,
        check_available: bool = True,
    ) -> bool:
        """Check per-call eligibility for ``h3_dit_attn_cute``."""
        return (
            self.decline_reason(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                min_seq_len=min_seq_len,
                check_available=check_available,
            )
            is None
        )

    @staticmethod
    def tail_split_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> int:
        """Return main query rows before an FA4 split-key tail, or 0 for one call.

        Each 2-CTA cluster covers ``CLUSTER_M`` (512) query rows on two SMs. Split the tail
        when a partial block up to ``PAIR_M`` (256) rows adds a scheduling round. Require
        ``heads`` clusters to use at most half of the device cluster slots.
        """
        if not q.is_cuda or q.shape[0] != 1 or q.shape[2] != k.shape[2] or v.shape[3] != q.shape[3]:
            return 0
        seq_q = q.shape[1]
        tail_rows = seq_q % CLUSTER_M
        main_rows = seq_q - tail_rows
        if main_rows == 0 or tail_rows == 0 or tail_rows > PAIR_M:
            return 0
        if k.shape[1] < _MIN_KEY_ROWS_TO_SPLIT:
            return 0
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        num_clusters = _cluster_slots(num_sms)
        heads = q.shape[2]
        if 2 * heads > num_clusters:
            return 0
        main_clusters = heads * (main_rows // CLUSTER_M)
        rounds_main = -(-main_clusters // num_clusters)
        rounds_single = -(-(main_clusters + heads) // num_clusters)
        return main_rows if rounds_main < rounds_single else 0

    @staticmethod
    def apart_adds_a_round(heads: int, query_rows: int, num_sms: int) -> bool:
        """Return True when attending ``heads - 1`` and ``1`` head separately adds a 2-CTA round."""
        num_clusters = _cluster_slots(num_sms)
        clusters_per_head = -(-query_rows // CLUSTER_M)
        apart = -(-(heads - 1) * clusters_per_head // num_clusters) + -(
            -clusters_per_head // num_clusters
        )
        whole = -(-heads * clusters_per_head // num_clusters)
        return apart > whole

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace_cache: H3DitAttnCuteCache | None = None,
        return_flags: Literal[False] = False,
        use_polynomial: bool | None = None,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace_cache: H3DitAttnCuteCache | None = None,
        return_flags: Literal[True],
        use_polynomial: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace_cache: H3DitAttnCuteCache | None = None,
        return_flags: bool = False,
        use_polynomial: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute non-causal BF16 self-attention using the 2-CTA CuTe-DSL kernel.

        Args:
            q: BF16 query tensor with shape ``[1, Sq, H, 128]`` on CUDA.
            k: BF16 key tensor with shape ``[1, Sk, H, 128]`` on CUDA.
            v: BF16 value tensor with shape ``[1, Sk, H, 128]`` on CUDA.
            out: Optional preallocated BF16 output tensor matching ``q.shape``.
                Must not overlap ``q``, ``k``, or ``v``.
            workspace_cache: Optional pipeline-owned scratch buffer cache.
            return_flags: Whether to return the Pass-2 retry flag tensor.
            use_polynomial: Optional override for Pass-1 cubic ``exp2`` splitting.

        Returns:
            Output tensor ``out``, or ``(out, flags)`` when ``return_flags=True``.
        """
        if out is None:
            out = q.new_empty(q.shape)
        flags = run_dit_attn_cute(
            q,
            k,
            v,
            out,
            workspace_provider=workspace_cache,
            return_flags=return_flags,
            use_polynomial=use_polynomial,
        )
        if return_flags:
            assert flags is not None
            return out, flags
        return out

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace_cache: H3DitAttnCuteCache | None = None,
        return_flags: bool = False,
        use_polynomial: bool | None = None,
        softmax_scale: float = SCALE,
    ) -> torch.Tensor:
        """Float64 non-causal self-attention reference matching the op's output dtype.

        Ignores ``out``, ``workspace_cache``, ``return_flags``, and ``use_polynomial``, which
        control kernel execution and diagnostics only.
        """
        del out, workspace_cache, return_flags, use_polynomial
        qh = q.transpose(1, 2).double()
        kh = k.transpose(1, 2).double()
        vh = v.transpose(1, 2).double()
        scores = (qh @ kh.transpose(-1, -2)) * softmax_scale
        return (scores.softmax(-1) @ vh).transpose(1, 2).to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace_cache: H3DitAttnCuteCache | None = None,
        return_flags: bool = False,
        use_polynomial: bool | None = None,
        softmax_scale: float = SCALE,
    ) -> None:
        """Validate tensor shapes, dtypes, devices, and scale for ``h3_dit_attn_cute``.

        Ignores ``workspace_cache`` and ``return_flags``, which control buffer reuse and
        diagnostics only.
        """
        del workspace_cache, return_flags
        assert q.is_cuda and k.device == q.device and v.device == q.device
        assert q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        assert q.shape[0] == 1 and k.shape[0] == 1 and v.shape[0] == 1
        assert q.shape[3] == D and k.shape[3] == D and v.shape[3] == D
        assert q.shape[2] >= 1 and k.shape[2] == q.shape[2] and v.shape[2] == q.shape[2]
        assert q.shape[1] >= 1 and k.shape[1] >= 1 and v.shape[1] == k.shape[1]
        assert use_polynomial is None or isinstance(use_polynomial, bool)
        assert abs(float(softmax_scale) - SCALE) <= 1e-6
        if out is not None:
            assert out.shape == q.shape and out.dtype == q.dtype and out.device == q.device
            for name, inp in (("q", q), ("k", k), ("v", v)):
                assert not _tensors_overlap(inp, out), f"out must not overlap {name}"


h3_dit_attn_cute = H3DitAttnCute()
