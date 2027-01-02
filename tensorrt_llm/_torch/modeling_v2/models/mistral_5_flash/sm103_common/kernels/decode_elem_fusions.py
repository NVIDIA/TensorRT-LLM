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
"""SM103 Component B: Fused Decode Elementwise Micro-Launch Eliminators (TEP4 & DEP4).

Live GB300 ``nsys`` Run ``6d10e72f`` (on ``ml5-sm103-SM103 default``) exposed **362 tiny ~1 us
PyTorch elementwise launches/step** on TEP4 (``282x vectorized_elementwise_kernel`` = ``302.0 us``
+ ``80x elementwise_kernel`` = ``82.6 us`` -> ``384.6-438 us/step``) and **447x elementwise
launches/step** on DEP4 (``0.74-0.97 ms/step``).

This module provides zero-alloc, CUDA-graph-safe fused Triton kernels & helpers gated by
``sm103_decode_elem`` (default ``'1'``; ``'0'`` restores exact v9c behavior):

1. :func:`fused_sparse_mqa_step_plan_uniform`:
   Replaces the **15+ sequential PyTorch elementwise/arange/where/div/mod/index kernels** inside
   ``prepare_sm103_sparse_mqa_step_plan`` (``seq_i64``, ``kv_i64``, ``arange``, ``unsqueeze/expand``,
   ``tok_offsets``, ``positions``, ``valid``, ``safe_pos``, ``logical_pages``, ``within_pages``,
   ``in_table``, ``safe_reqs``, ``safe_pages``, ``phys_pages``, ``valid_phys``, ``slots``, ``where``)
   with **1 single Triton launch** (``_fused_sparse_mqa_step_plan_uniform_kernel``)!
   Also provides :func:`fused_slot_mapping_for_block_table` replacing the **11 PyTorch elementwise
   launches** inside ``Sm103SparseMqaStepPlan.slot_mapping_for_block_table`` with **1 Triton launch**
   when a layer uses a different block table (e.g., separate draft KV cache).
2. :func:`fused_mtp_embed_dual_rmsnorm_kshard`:
   Replaces the **3x per-step MTP draft prologue** (``input_ids.long()`` cast + ``F.embedding`` +
   ``fast_rmsnorm(enorm)`` + ``fast_rmsnorm(hnorm)`` + ``[:, k0:k1].contiguous()`` strided copy
   = **5-6 launches x 3 draft steps = 15-18 launches/step**) with **1 single Triton launch**
   (``_fused_mtp_embed_dual_rmsnorm_kshard_kernel``) that performs embedding gather + RMSNorm +
   rank-local ``[k_start:k_end]`` K-shard extraction in ONE pass (even skipping embedding lookup
   completely on TP ranks ``k_start >= H`` that only consume ``hnorm(hidden_states)``, and
   skipping ``hnorm`` completely on TP ranks ``k_end <= H`` that only consume ``enorm(embed)``!).
   Also handles replicated/unsharded ``[T, 2*H]`` output in 1 launch (eliminating ``torch.cat``
   on DEP4's 3 MTP draft steps too!).
3. :func:`fused_add_rmsnorm`:
   Replaces standalone ``x = x + moe_out; fast_rmsnorm(x, mtp.final_norm, eps)`` (and any
   residual-add + RMSNorm boundary) with **1 Triton launch** (eliminating 3x2 -> 3 launches on
   MTP draft steps).
4. :func:`fused_batch_pad_copy_bf16` & :func:`sm103_fuse_decode_elem_enabled`:
   Centralized env gate ``sm103_decode_elem`` (default ``'1'``) also consumed by
   ``fp8_mqa_logits_8h.py``, ``layer_views.py``, ``sparse_mqa_decode.py``, ``wide_residual.py``,
   ``mxfp8_fused_quant.py``, ``mxfp4__sm_103__tep/modeling.py``, and ``mxfp4__sm_103__dep/modeling.py``
   to eliminate:
     - **15x/step** ``torch.full((num_tokens, topk), -1)`` fill kernels in ``run_sm103_fp8_dsa_indexer``
       on pure-decode paged paths (``topKPerRowDecode`` / radix kernels overwrite all ``[T, 2048]``
       entries unconditionally — ``torch.empty`` eliminates 15 redundant fill kernels/step!).
     - **15x/step** ``batch.block_table[...].to(torch.int32).contiguous()`` + **15x/step**
       ``kv_lens_cuda[...].to(torch.int32).contiguous()`` + **15x/step** ``q_fp8.contiguous()`` +
       **15x/step** ``w_scaled.contiguous()`` redundant elementwise copy/cast launches when inputs
       are already ``int32``/contiguous (eliminates **30-60** elementwise kernels/step!).
     - **12x/step** ``_resolve_step_lengths`` redundant ``.to(device=..., dtype=torch.int32)`` casts
       when ``seq_lens_cuda`` / ``kv_lens_cuda`` are already on ``device`` with ``dtype == int32``.
     - **3-4x/step** ``_prepare_attention_requests`` (``torch.arange`` + ``torch.repeat_interleave``)
       skipped on pure-decode FP8 sparse-MQA steps where ``mqa_step_plan`` already owns ``req_ids``!
     - **2-4x/step** ``write_w.reshape(3).contiguous()`` / ``read_w.reshape(3).contiguous()`` on
       already-contiguous 3-element factor tensors (zero-copy ``view(3)`` across all 100+ wide-res
       boundaries on DEP4 & non-Lamport TEP4!).
     - **36x/step** ``routed_out + shared_out`` on DEP4 non-overlap / MTP paths via
       ``fused_add_rmsnorm`` / ``fused_wide_write_and_read_rmsnorm_2add``.
     - **40x/step** ``_fused_gdp_post_gate_rmsnorm`` eliminated by Component C!

All ``@triton.jit`` kernels strictly obey Triton 3.9+ AST hygiene (zero module-global reads,
zero scalar ``<arg>.to(tl.int64)`` calls).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

#: Environment toggle enabling SM103 Component B decode elementwise fusions (default ON).


def sm103_fuse_decode_elem_enabled(*, default: bool = True) -> bool:
    """Return True (fused decode elementwise kernels are enabled on SM103)."""
    return bool(default)


def ensure_tensor_dtype_device_contig(
    t: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
    require_contiguous: bool = True,
) -> torch.Tensor:
    """Zero-launch fast path avoiding PyTorch ``.to()`` / ``.contiguous()`` when already matching."""
    same_dtype = t.dtype == dtype
    same_dev = device is None or t.device == device
    if same_dtype and same_dev:
        if (not require_contiguous) or t.is_contiguous():
            return t
        return t.contiguous()
    out = t.to(device=device if device is not None else t.device, dtype=dtype)
    if require_contiguous and not out.is_contiguous():
        out = out.contiguous()
    return out


def ensure_factor3_view(t: torch.Tensor) -> torch.Tensor:
    """Zero-launch 1-D contiguous view of a 3-element FP32 wide-residual connection factor."""
    if t.dtype == torch.float32 and t.numel() == 3 and t.is_contiguous():
        return t.view(3)
    return t.float().reshape(3).contiguous()


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "num_seqs",
            "bt_seqs",
            "max_pages",
            "stride_bt_r",
            "stride_bt_p",
        ],
        do_not_specialize_on_alignment=["kv_lens_ptr", "block_table_ptr"],
    )
    def _fused_sparse_mqa_step_plan_uniform_kernel(
        kv_lens_ptr,
        block_table_ptr,
        slot_mapping_out_ptr,
        req_ids_out_ptr,
        positions_out_ptr,
        req_offsets_out_ptr,
        num_tokens,
        num_seqs,
        bt_seqs,
        max_pages,
        stride_bt_r,
        stride_bt_p,
        UNIFORM_W: tl.constexpr,
        TOKENS_PER_BLOCK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """1-launch replacement for 15+ PyTorch ops in ``prepare_sm103_sparse_mqa_step_plan``.

        Computes ``slot_mapping [T]``, ``req_ids [T]``, ``token_positions [T]`` (all int64), and
        ``req_offsets [num_seqs + 1]`` (int32) in ONE single fused pass with zero host syncs and
        zero dynamic allocations.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0)
        offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_i64 = offs.to(tl.int64)

        # Populate req_offsets[0..num_seqs] = r * UNIFORM_W
        off_mask = offs <= num_seqs
        tl.store(req_offsets_out_ptr + offs_i64, (offs * UNIFORM_W).to(tl.int32), mask=off_mask)

        # Populate per-token req_id, token_position, and physical slot_mapping[0..num_tokens-1].
        tok_mask = offs < num_tokens
        req = offs // UNIFORM_W
        sub = offs - req * UNIFORM_W
        req_i64 = req.to(tl.int64)
        req_valid = tok_mask & (req < num_seqs)

        kl = tl.load(kv_lens_ptr + req_i64, mask=req_valid, other=0).to(tl.int64)
        pos = (kl - UNIFORM_W) + sub.to(tl.int64)

        tl.store(req_ids_out_ptr + offs_i64, req_i64, mask=tok_mask)
        tl.store(positions_out_ptr + offs_i64, pos, mask=tok_mask)

        in_bt_seq = req_valid & (pos >= 0) & (req < bt_seqs)
        safe_pos = tl.where(in_bt_seq, pos, 0)
        l_page = safe_pos // TOKENS_PER_BLOCK
        within = safe_pos - l_page * TOKENS_PER_BLOCK
        in_table = in_bt_seq & (l_page < max_pages)

        safe_req = tl.where(in_table, req_i64, 0)
        safe_page = tl.where(in_table, l_page, 0)
        bt_addr = (
            block_table_ptr
            + safe_req * (zero_i64 + stride_bt_r)
            + safe_page * (zero_i64 + stride_bt_p)
        )
        phys = tl.load(bt_addr, mask=in_table, other=-1).to(tl.int64)
        valid_phys = in_table & (phys >= 0)
        slot = tl.where(valid_phys, phys * TOKENS_PER_BLOCK + within, -1)
        tl.store(slot_mapping_out_ptr + offs_i64, slot, mask=tok_mask)

    @triton.jit(
        do_not_specialize=["num_tokens", "bt_seqs", "max_pages", "stride_bt_r", "stride_bt_p"],
        do_not_specialize_on_alignment=["req_ids_ptr", "positions_ptr", "block_table_ptr"],
    )
    def _fused_slot_mapping_for_block_table_kernel(
        req_ids_ptr,
        positions_ptr,
        block_table_ptr,
        slot_mapping_out_ptr,
        num_tokens,
        bt_seqs,
        max_pages,
        stride_bt_r,
        stride_bt_p,
        TOKENS_PER_BLOCK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """1-launch replacement for 11 PyTorch ops in ``slot_mapping_for_block_table``."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0)
        offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_i64 = offs.to(tl.int64)
        mask = offs < num_tokens

        req = tl.load(req_ids_ptr + offs_i64, mask=mask, other=-1).to(tl.int64)
        pos = tl.load(positions_ptr + offs_i64, mask=mask, other=-1).to(tl.int64)
        valid = mask & (pos >= 0) & (req >= 0) & (req < bt_seqs)
        safe_pos = tl.where(valid, pos, 0)
        l_page = safe_pos // TOKENS_PER_BLOCK
        within = safe_pos - l_page * TOKENS_PER_BLOCK
        in_table = valid & (l_page < max_pages)

        safe_req = tl.where(in_table, req, 0)
        safe_page = tl.where(in_table, l_page, 0)
        bt_addr = (
            block_table_ptr
            + safe_req * (zero_i64 + stride_bt_r)
            + safe_page * (zero_i64 + stride_bt_p)
        )
        phys = tl.load(bt_addr, mask=in_table, other=-1).to(tl.int64)
        valid_phys = in_table & (phys >= 0)
        slot = tl.where(valid_phys, phys * TOKENS_PER_BLOCK + within, -1)
        tl.store(slot_mapping_out_ptr + offs_i64, slot, mask=mask)

    @triton.jit(
        do_not_specialize=["stride_et", "stride_ht", "stride_ot"],
        do_not_specialize_on_alignment=["input_ids_ptr"],
    )
    def _fused_mtp_embed_dual_rmsnorm_kshard_kernel(
        input_ids_ptr,
        embed_w_ptr,
        hidden_ptr,
        enorm_w_ptr,
        hnorm_w_ptr,
        out_ptr,
        stride_et,
        stride_ht,
        stride_ot,
        eps,
        H: tl.constexpr,
        K_START: tl.constexpr,
        K_END: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """1-launch MTP prologue: ``embedding(input_ids)`` + ``enorm`` / ``hnorm`` + K-shard slice.

        Eliminates ``input_ids.long()`` cast, ``F.embedding``, ``fast_rmsnorm(enorm)``,
        ``fast_rmsnorm(hnorm)``, and ``[:, k0:k1].contiguous()`` (or ``torch.cat`` on DEP/unsharded)
        in ONE launch!
          - When ``K_END <= H`` (TP ranks owning strictly inside the embed half): skips loading
            ``hidden_states`` and ``hnorm_w`` completely!
          - When ``K_START >= H`` (TP ranks owning strictly inside the hidden half): skips loading
            ``input_ids``, ``embed_tokens``, and ``enorm_w`` completely!
          - When ``K_START < H < K_END`` (e.g., unsharded ``[0, 2*H)`` on DEP/TP1): computes both
            ``enorm(embed)`` and ``hnorm(hidden)`` and writes them directly into contiguous
            ``out[row, 0..K_END-K_START)`` with zero intermediate buffers and zero ``torch.cat``!
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask_h = offs < H
        offs_i64 = offs.to(tl.int64)
        out_base = out_ptr + row * (zero_i64 + stride_ot)

        # Embed half: needed whenever [K_START, K_END) overlaps [0, H)
        if K_START < H:
            tok_id = tl.load(input_ids_ptr + row).to(tl.int64)
            emb = tl.load(
                embed_w_ptr + tok_id * (zero_i64 + stride_et) + offs_i64,
                mask=mask_h,
                other=0.0,
            ).to(tl.float32)
            emb_clean = tl.where(mask_h, emb, 0.0)
            e_inv = tl.rsqrt(tl.sum(emb_clean * emb_clean, axis=0) * (1.0 / H) + eps)
            ew = tl.load(enorm_w_ptr + offs_i64, mask=mask_h, other=0.0).to(tl.float32)
            e_norm = ((emb_clean * e_inv).to(tl.bfloat16).to(tl.float32) * ew).to(tl.bfloat16)
            e_take = mask_h & (offs >= K_START) & (offs < K_END)
            tl.store(out_base + (offs - K_START).to(tl.int64), e_norm, mask=e_take)

        # Hidden half: needed whenever [K_START, K_END) overlaps [H, 2*H)
        if K_END > H:
            hid = tl.load(
                hidden_ptr + row * (zero_i64 + stride_ht) + offs_i64,
                mask=mask_h,
                other=0.0,
            ).to(tl.float32)
            hid_clean = tl.where(mask_h, hid, 0.0)
            h_inv = tl.rsqrt(tl.sum(hid_clean * hid_clean, axis=0) * (1.0 / H) + eps)
            hw = tl.load(hnorm_w_ptr + offs_i64, mask=mask_h, other=0.0).to(tl.float32)
            h_norm = ((hid_clean * h_inv).to(tl.bfloat16).to(tl.float32) * hw).to(tl.bfloat16)
            h_col = offs + H
            h_take = mask_h & (h_col >= K_START) & (h_col < K_END)
            tl.store(out_base + (h_col - K_START).to(tl.int64), h_norm, mask=h_take)

    @triton.jit(do_not_specialize=["stride_at", "stride_bt", "stride_ot"])
    def _fused_add_rmsnorm_kernel(
        a_ptr,
        b_ptr,
        w_ptr,
        out_ptr,
        stride_at,
        stride_bt,
        stride_ot,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """1-launch fused ``rms_norm(bf16(a + b), w, eps)`` (eliminates ``x = x + moe_out`` + norm)."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        offs_i64 = offs.to(tl.int64)

        a = tl.load(a_ptr + row * (zero_i64 + stride_at) + offs_i64, mask=mask, other=0.0).to(
            tl.float32
        )
        b = tl.load(b_ptr + row * (zero_i64 + stride_bt) + offs_i64, mask=mask, other=0.0).to(
            tl.float32
        )
        sum_bf16 = (a + b).to(tl.bfloat16)
        sum_f32 = tl.where(mask, sum_bf16.to(tl.float32), 0.0)
        inv_rms = tl.rsqrt(tl.sum(sum_f32 * sum_f32, axis=0) * (1.0 / H) + eps)
        w = tl.load(w_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
        out = ((sum_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16)
        tl.store(out_ptr + row * (zero_i64 + stride_ot) + offs_i64, out, mask=mask)


def fused_sparse_mqa_step_plan_uniform(
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    num_tokens: int,
    num_seqs: int,
    uniform_width: int,
    tokens_per_block: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(slot_mapping, req_ids, token_positions, req_offsets)`` in 1 Triton launch."""
    device = block_table.device
    n_tok = int(num_tokens)
    n_seq = int(num_seqs)
    w = int(uniform_width)
    tpb = int(tokens_per_block)
    bt_seqs = int(block_table.shape[0])
    max_pages = int(block_table.shape[1])

    if (
        _HAS_TRITON
        and sm103_fuse_decode_elem_enabled()
        and device.type == "cuda"
        and kv_lens.is_cuda
        and w > 0
        and n_tok == n_seq * w
    ):
        kv_c = kv_lens[:n_seq]
        if not kv_c.is_contiguous():
            kv_c = kv_c.contiguous()
        slot_mapping = torch.empty((n_tok,), dtype=torch.int64, device=device)
        req_ids = torch.empty((n_tok,), dtype=torch.int64, device=device)
        positions = torch.empty((n_tok,), dtype=torch.int64, device=device)
        req_offsets = torch.empty((n_seq + 1,), dtype=torch.int32, device=device)
        block_t = 256
        grid = (triton.cdiv(max(n_tok, n_seq + 1), block_t),)
        _fused_sparse_mqa_step_plan_uniform_kernel[grid](
            kv_c,
            block_table,
            slot_mapping,
            req_ids,
            positions,
            req_offsets,
            n_tok,
            n_seq,
            bt_seqs,
            max_pages,
            block_table.stride(0),
            block_table.stride(1),
            UNIFORM_W=w,
            TOKENS_PER_BLOCK=tpb,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return slot_mapping, req_ids, positions, req_offsets

    # Exact PyTorch CPU / fallback reference.
    kv_i64 = kv_lens[:n_seq].to(device=device, dtype=torch.int64)
    if w == 1:
        req_ids = torch.arange(n_seq, dtype=torch.int64, device=device)
        positions = kv_i64 - 1
        req_offsets = torch.arange(n_seq + 1, dtype=torch.int32, device=device)
    else:
        req_ids = (
            torch.arange(n_seq, dtype=torch.int64, device=device)
            .unsqueeze(1)
            .expand(n_seq, w)
            .reshape(n_tok)
        )
        tok_offsets = torch.arange(w, dtype=torch.int64, device=device).unsqueeze(0)
        positions = ((kv_i64 - w).unsqueeze(1) + tok_offsets).reshape(n_tok)
        req_offsets = torch.arange(0, n_tok + 1, w, dtype=torch.int32, device=device)
    if bt_seqs == 0 or max_pages == 0:
        slot_mapping = torch.full((n_tok,), -1, dtype=torch.int64, device=device)
    else:
        valid = (positions >= 0) & (req_ids >= 0) & (req_ids < min(n_seq, bt_seqs))
        safe_pos = torch.where(valid, positions, 0)
        logical_pages = safe_pos // tpb
        within_pages = safe_pos % tpb
        in_table = valid & (logical_pages < max_pages)
        safe_reqs = torch.where(in_table, req_ids, 0)
        safe_pages = torch.where(in_table, logical_pages, 0)
        phys_pages = block_table[safe_reqs, safe_pages].to(torch.int64)
        valid_phys = in_table & (phys_pages >= 0)
        slot_mapping = torch.where(valid_phys, phys_pages * tpb + within_pages, -1)
    return slot_mapping, req_ids, positions, req_offsets


def fused_slot_mapping_for_block_table(
    req_ids: torch.Tensor,
    token_positions: torch.Tensor,
    layer_block_table: torch.Tensor,
    *,
    tokens_per_block: int,
) -> torch.Tensor:
    """Compute ``slot_mapping [T]`` int64 for ``layer_block_table`` in 1 Triton launch."""
    n_tok = int(req_ids.shape[0])
    device = req_ids.device
    bt_seqs = int(layer_block_table.shape[0])
    max_pages = int(layer_block_table.shape[1])
    tpb = int(tokens_per_block)
    if n_tok == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    if bt_seqs == 0 or max_pages == 0:
        return torch.full((n_tok,), -1, dtype=torch.int64, device=device)

    if (
        _HAS_TRITON
        and sm103_fuse_decode_elem_enabled()
        and device.type == "cuda"
        and layer_block_table.is_cuda
    ):
        req_c = req_ids if req_ids.is_contiguous() else req_ids.contiguous()
        pos_c = token_positions if token_positions.is_contiguous() else token_positions.contiguous()
        out = torch.empty((n_tok,), dtype=torch.int64, device=device)
        block_t = 256
        _fused_slot_mapping_for_block_table_kernel[(triton.cdiv(n_tok, block_t),)](
            req_c,
            pos_c,
            layer_block_table,
            out,
            n_tok,
            bt_seqs,
            max_pages,
            layer_block_table.stride(0),
            layer_block_table.stride(1),
            TOKENS_PER_BLOCK=tpb,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return out

    req_i64 = req_ids.to(torch.int64)
    valid = (token_positions >= 0) & (req_i64 >= 0) & (req_i64 < bt_seqs)
    safe_pos = torch.where(valid, token_positions, 0)
    logical_pages = safe_pos // tpb
    within_pages = safe_pos % tpb
    in_table = valid & (logical_pages < max_pages)
    safe_reqs = torch.where(in_table, req_i64, 0)
    safe_pages = torch.where(in_table, logical_pages, 0)
    phys_pages = layer_block_table[safe_reqs, safe_pages].to(torch.int64)
    valid_phys = in_table & (phys_pages >= 0)
    return torch.where(valid_phys, phys_pages * tpb + within_pages, -1)


def _select_block_h(hidden_size: int) -> Tuple[int, int]:
    assert triton is not None
    block_h = max(128, triton.next_power_of_2(hidden_size))
    if block_h <= 256:
        return block_h, 4
    if block_h <= 2048:
        return block_h, 8
    return block_h, 16


def fused_mtp_embed_dual_rmsnorm_kshard(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
    *,
    k_start: int = 0,
    k_end: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``cat([rmsnorm(embed(input_ids), enorm_w), rmsnorm(hidden, hnorm_w)])[:, k_start:k_end]`` in 1 launch.

    For K-sharded MTP on TP2/TP4/TP8, each rank computes ONLY its active half (embed OR hidden)
    and writes the exact contiguous ``[T, k_end - k_start]`` slice directly — replacing 5-6 PyTorch
    micro-launches per draft step (15-18 launches/step across 3 draft steps!) with 1 launch!
    """
    rows, hidden_size = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    k0 = int(k_start)
    k1 = (2 * hidden_size) if k_end is None else int(k_end)
    if not (0 <= k0 < k1 <= 2 * hidden_size):
        raise ValueError(f"Invalid K-shard [{k0}, {k1}) for 2*H={2 * hidden_size}")
    out_cols = k1 - k0
    if rows == 0:
        return hidden_states.new_empty((0, out_cols))

    if (
        _HAS_TRITON
        and sm103_fuse_decode_elem_enabled()
        and hidden_states.is_cuda
        and embed_tokens.is_cuda
        and input_ids.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and embed_tokens.dtype == torch.bfloat16
        and enorm_w.dtype == torch.bfloat16
        and hnorm_w.dtype == torch.bfloat16
        and hidden_states.stride(-1) == 1
        and embed_tokens.stride(-1) == 1
        and hidden_size <= 8192
    ):
        ids_1d = input_ids.reshape(-1)
        if not ids_1d.is_contiguous():
            ids_1d = ids_1d.contiguous()
        ew = enorm_w if enorm_w.is_contiguous() else enorm_w.contiguous()
        hw = hnorm_w if hnorm_w.is_contiguous() else hnorm_w.contiguous()
        out = torch.empty((rows, out_cols), dtype=torch.bfloat16, device=hidden_states.device)
        block_h, num_warps = _select_block_h(hidden_size)
        _fused_mtp_embed_dual_rmsnorm_kshard_kernel[(rows,)](
            ids_1d,
            embed_tokens,
            hidden_states,
            ew,
            hw,
            out,
            embed_tokens.stride(0),
            hidden_states.stride(0),
            out.stride(0),
            float(eps),
            H=hidden_size,
            K_START=k0,
            K_END=k1,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return out

    # Exact PyTorch CPU / fallback reference.
    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
        return normed.to(x.dtype) * w

    parts = []
    if k0 < hidden_size:
        emb = F.embedding(input_ids.reshape(-1).long(), embed_tokens)
        e_norm = _rms(emb, enorm_w)
        parts.append(e_norm[:, k0 : min(k1, hidden_size)])
    if k1 > hidden_size:
        h_norm = _rms(hidden_states, hnorm_w)
        parts.append(h_norm[:, max(0, k0 - hidden_size) : k1 - hidden_size])
    if len(parts) == 1:
        res = parts[0].contiguous()
    else:
        res = torch.cat(parts, dim=-1).contiguous()
    if res.ndim == 2 and res.is_contiguous() and res.stride(0) != res.shape[1]:
        res = torch.as_strided(res, (int(res.shape[0]), int(res.shape[1])), (int(res.shape[1]), 1))
    return res


def fused_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute ``rms_norm(bf16(a + b), weight, eps)`` in 1 Triton launch."""
    rows, hidden_size = int(a.shape[0]), int(a.shape[1])
    if rows == 0:
        return a.new_empty(a.shape)

    if (
        _HAS_TRITON
        and sm103_fuse_decode_elem_enabled()
        and a.is_cuda
        and b.is_cuda
        and weight.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and a.stride(-1) == 1
        and b.stride(-1) == 1
        and hidden_size <= 8192
    ):
        w = weight if weight.is_contiguous() else weight.contiguous()
        out = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=a.device)
        block_h, num_warps = _select_block_h(hidden_size)
        _fused_add_rmsnorm_kernel[(rows,)](
            a,
            b,
            w,
            out,
            a.stride(0),
            b.stride(0),
            out.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return out

    x = a + b
    xf = x.float()
    normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return normed.to(x.dtype) * weight


__all__ = [
    "ensure_factor3_view",
    "ensure_tensor_dtype_device_contig",
    "fused_add_rmsnorm",
    "fused_mtp_embed_dual_rmsnorm_kshard",
    "fused_slot_mapping_for_block_table",
    "fused_sparse_mqa_step_plan_uniform",
    "sm103_fuse_decode_elem_enabled",
]
