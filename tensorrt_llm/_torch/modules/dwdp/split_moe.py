# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1): run a large (BF16) MoE layer in expert windows as its parts land.

A large layer's remote experts are pulled in parts through the ordinary ring slots (``WeightBuffer`` plans the parts,
``DWDPWeightManager`` sequences them). Its FlashInfer BF16 MoE call (routing separated, unfinalized output) is then
made once per expert window -- the local experts first, then each part after its pull -- with the same arguments
except the window, and every call's rows are copied to row ``token * top_k + k`` of one buffer. The caller's
finalize reads that buffer through ``merged_idx`` and sums the slots in slot order as before, so the result is
bitwise the single call whenever each row of a windowed call equals the row of the full call.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import torch
import triton
import triton.language as tl


def split_large_enabled() -> bool:
    """TRTLLM_DWDP_SPLIT_LARGE=1: slot-sized leading parts, local experts after them; =balanced: K equal parts, local
    experts first (the first measured variant)."""
    return os.environ.get("TRTLLM_DWDP_SPLIT_LARGE", "0") in ("1", "balanced")


def split_front() -> bool:
    return os.environ.get("TRTLLM_DWDP_SPLIT_LARGE", "0") != "balanced"


def split_token_chunk() -> int:
    """TRTLLM_DWDP_SPLIT_TOKEN_CHUNK=N: at most N tokens per windowed call (0 = all tokens in one call)."""
    return int(os.environ.get("TRTLLM_DWDP_SPLIT_TOKEN_CHUNK", "0") or 0)


@triton.jit
def _merge_rows_kernel(
    dst_ptr,
    dst_idx_ptr,
    src_ptr,
    idx_ptr,
    src_rows,
    src_stride,
    dst_stride,
    base,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Slot ``pid`` of this call: if the call computed it, copy its row to row ``base + pid`` and record it."""
    pid = tl.program_id(0)
    i = tl.load(idx_ptr + pid)
    if (i >= 0) & (i < src_rows):
        offs = tl.arange(0, BLOCK)
        row = (base + pid).to(tl.int64)
        for start in tl.static_range(0, W, BLOCK):
            m = start + offs < W
            v = tl.load(src_ptr + i.to(tl.int64) * src_stride + start + offs, mask=m)
            tl.store(dst_ptr + row * dst_stride + start + offs, v, mask=m)
        tl.store(dst_idx_ptr + base + pid, (base + pid).to(dst_idx_ptr.dtype.element_ty))


def merge_rows(
    merged: torch.Tensor,
    merged_idx: torch.Tensor,
    gemm2: torch.Tensor,
    idx: torch.Tensor,
    base: int = 0,
) -> None:
    """Copy the rows ``idx`` marks valid (``0 <= idx < gemm2 rows``) to ``merged[base + slot]``; bit-exact copy."""
    n = idx.numel()
    if n == 0:
        return
    assert gemm2.stride(-1) == 1 and merged.stride(-1) == 1 and gemm2.shape[1] == merged.shape[1]
    assert merged_idx.is_contiguous() and merged_idx.numel() >= base + n
    w = merged.shape[1]
    _merge_rows_kernel[(n,)](
        merged,
        merged_idx,
        gemm2,
        idx.reshape(-1).contiguous(),
        gemm2.shape[0],
        gemm2.stride(0),
        merged.stride(0),
        base,
        W=w,
        BLOCK=min(1024, triton.next_power_of_2(w)),
        num_warps=4,
    )


@dataclass
class Window:
    """One windowed call: experts ``weights_1/2`` = experts ``offset .. offset + n`` of the call (after ``lut``)."""

    gemm1_weights: torch.Tensor
    gemm2_weights: torch.Tensor
    offset: int
    num: int
    lut: Optional[torch.Tensor] = (
        None  # [num_experts] int32: expert id -> window id (non-window ids -> num)
    )
    wait: Optional[Callable[[], None]] = None
    done: Optional[Callable[[], None]] = None


def windowed_unfinalized(
    call: Callable,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    top_k: int,
    windows: Sequence[Window],
    token_chunk: int = 0,
) -> List[torch.Tensor]:
    """Run ``call(x, ids, weights, gemm1, gemm2, offset, num) -> (gemm2_output, expert_weights, idx)`` once per
    window (and token chunk) and merge the rows. Returns ``[merged, expert_weights, merged_idx]`` with
    ``merged_idx`` shaped like the call's index and -1 where no window computed the slot."""
    num_tokens = hidden_states.shape[0]
    merged = None
    merged_idx = torch.full(
        (num_tokens * top_k,), -1, dtype=torch.int32, device=hidden_states.device
    )
    idx_shape = None
    expert_weights = None
    chunk = token_chunk if token_chunk > 0 else max(num_tokens, 1)
    for win in windows:
        if win.wait is not None:
            win.wait()
        ids_all = topk_ids if win.lut is None else win.lut[topk_ids.long()].to(topk_ids.dtype)
        for t0 in range(0, num_tokens, chunk):
            t1 = min(num_tokens, t0 + chunk)
            out = call(
                hidden_states[t0:t1],
                ids_all[t0:t1],
                topk_weights[t0:t1],
                win.gemm1_weights,
                win.gemm2_weights,
                win.offset,
                win.num,
            )
            gemm2, expert_weights, idx = out[0], out[1], out[2]
            if merged is None:
                merged = torch.empty(
                    (num_tokens * top_k, gemm2.shape[1]), dtype=gemm2.dtype, device=gemm2.device
                )
            if idx_shape is None and t1 - t0 == num_tokens:
                idx_shape = tuple(idx.shape)
            merge_rows(merged, merged_idx, gemm2, idx, base=t0 * top_k)
            del out, gemm2, idx
        if win.done is not None:
            win.done()
    if idx_shape is None:
        idx_shape = (num_tokens, top_k)
    return [merged, expert_weights, merged_idx.view(idx_shape)]


class SplitBf16OpBackend:
    """The op backend of one split BF16 layer's leaf: ``run_bf16_moe`` runs in expert windows (the local experts,
    then each part as the weight manager lands it); everything else delegates to the leaf's own op backend. A call
    that cannot run in windows (routing in the kernel, finalize in the kernel, an already windowed call) is an
    error: the ring never holds all parts of a split layer at once."""

    def __init__(self, inner, manager, layer_idx: int):
        self._inner = inner
        self._manager = manager
        self._layer_idx = layer_idx
        self._token_chunk = split_token_chunk()

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)

    def run_bf16_moe(
        self,
        router_logits,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm2_weights,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        topk_weights=None,
        topk_ids=None,
        gated_act_type=0,
        output=None,
        use_shuffled_weight=False,
        weight_layout=0,
        do_finalize=True,
        enable_pdl=None,
        tune_max_num_tokens=8192,
    ):
        if (
            router_logits is not None
            or topk_ids is None
            or do_finalize
            or local_expert_offset != 0
            or local_num_experts != num_experts
            or gemm1_weights.shape[0] != num_experts
        ):
            raise RuntimeError(
                f"DWDP RING-SPLIT: layer {self._layer_idx}'s BF16 MoE call cannot run in expert windows "
                f"(router_logits {'set' if router_logits is not None else 'None'}, do_finalize={do_finalize}, "
                f"window [{local_expert_offset}, +{local_num_experts}) of {num_experts}); unset "
                f"TRTLLM_DWDP_SPLIT_LARGE"
            )
        inner = self._inner
        common = dict(
            routing_bias=routing_bias,
            num_experts=num_experts,
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            intermediate_size=intermediate_size,
            routed_scaling_factor=routed_scaling_factor,
            routing_method_type=routing_method_type,
            gated_act_type=gated_act_type,
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=weight_layout,
            enable_pdl=enable_pdl,
            tune_max_num_tokens=tune_max_num_tokens,
        )

        def call(x, ids, weights, w1, w2, offset, num):
            return inner.run_bf16_moe(
                router_logits=None,
                hidden_states=x,
                gemm1_weights=w1,
                gemm2_weights=w2,
                local_expert_offset=offset,
                local_num_experts=num,
                topk_weights=weights,
                topk_ids=ids,
                output=None,
                do_finalize=False,
                **common,
            )

        windows = self._manager.split_windows(self._layer_idx, gemm1_weights, gemm2_weights)
        return windowed_unfinalized(
            call, hidden_states, topk_ids, topk_weights, top_k, windows, self._token_chunk
        )
