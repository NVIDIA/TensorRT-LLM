# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for Triton prefill attention kernel with custom mask and paged KV cache."""

import math
from unittest import mock

import pytest
import torch
import torch.nn.functional as F


def _import_triton_prefill():
    """Import triton_prefill module directly to avoid TRT-LLM C++ bindings."""
    import importlib.util
    import os

    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "..",
        "tensorrt_llm",
        "_torch",
        "attention",
        "backends",
        "triton_prefill.py",
    )
    spec = importlib.util.spec_from_file_location("triton_prefill", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


triton_prefill = _import_triton_prefill()
triton_prefill_with_custom_mask = triton_prefill.triton_prefill_with_custom_mask


def _sdpa_reference(q, k, v, mask=None, sm_scale=None):
    """Reference attention using PyTorch SDPA.

    Args:
        q: [total_tokens, num_heads, head_dim]
        k: [total_tokens, num_kv_heads, head_dim]
        v: [total_tokens, num_kv_heads, head_dim]
        mask: list of [seq_len, seq_len] bool masks per sequence, or None
        sm_scale: softmax scale

    Returns:
        output: [total_tokens, num_heads, head_dim]
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    # Infer seq_lens from masks
    if mask is not None:
        seq_lens = [m.shape[0] for m in mask]
    else:
        seq_lens = [q.shape[0]]
    prefix_lens = [0] * len(seq_lens)
    return _sdpa_reference_with_prefix(
        q,
        k,
        v,
        prefix_k=None,
        prefix_v=None,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        mask=mask,
        sm_scale=sm_scale,
    )


def _sdpa_reference_with_prefix(
    q, k, v, prefix_k, prefix_v, seq_lens, prefix_lens, mask=None, sm_scale=None
):
    """Reference attention with optional prefix KV.

    Args:
        q: [total_extend_tokens, num_heads, head_dim]
        k: [total_extend_tokens, num_kv_heads, head_dim]
        v: [total_extend_tokens, num_kv_heads, head_dim]
        prefix_k: list of [prefix_len_i, num_kv_heads, head_dim] per seq, or None
        prefix_v: list of [prefix_len_i, num_kv_heads, head_dim] per seq, or None
        seq_lens: list of extend lengths per seq
        prefix_lens: list of prefix lengths per seq
        mask: list of per-seq masks, or None
        sm_scale: softmax scale
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    num_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    gqa_groups = num_heads // num_kv_heads

    outputs = []
    offset = 0

    if seq_lens is None:
        # Single sequence, no prefix
        seq_lens = [q.shape[0]]
        prefix_lens = [0]

    for i, (ext_len, pfx_len) in enumerate(zip(seq_lens, prefix_lens)):
        q_i = q[offset : offset + ext_len]  # [ext_len, H, D]
        k_i = k[offset : offset + ext_len]  # [ext_len, Hkv, D]
        v_i = v[offset : offset + ext_len]

        # Combine prefix + extend KV
        if pfx_len > 0 and prefix_k is not None:
            full_k = torch.cat([prefix_k[i], k_i], dim=0)  # [pfx+ext, Hkv, D]
            full_v = torch.cat([prefix_v[i], v_i], dim=0)
        else:
            full_k = k_i
            full_v = v_i

        # GQA expansion: [total_kv, Hkv, D] -> [total_kv, H, D]
        if gqa_groups > 1:
            full_k = full_k.repeat_interleave(gqa_groups, dim=1)
            full_v = full_v.repeat_interleave(gqa_groups, dim=1)

        # Compute attention: [ext_len, H, D] x [total_kv, H, D]
        # scores: [H, ext_len, total_kv]
        scores = torch.einsum("qhd,khd->hqk", q_i.float(), full_k.float()) * sm_scale

        # Apply mask
        if mask is not None and mask[i] is not None:
            mask_i = mask[i]  # [ext_len, total_kv] or [ext_len, ext_len]
            scores = scores.masked_fill(~mask_i.unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        out_i = torch.einsum("hqk,khd->qhd", attn_weights, full_v.float())
        outputs.append(out_i.to(q.dtype))
        offset += ext_len

    return torch.cat(outputs, dim=0)


def _make_causal_mask(seq_len):
    """Create a causal mask [seq_len, seq_len]."""
    return torch.arange(seq_len).unsqueeze(0) <= torch.arange(seq_len).unsqueeze(1)


def _make_bidirectional_mask(seq_len, image_start, image_end):
    """Create causal + bidirectional mask for image tokens."""
    mask = _make_causal_mask(seq_len)
    # Image tokens attend to each other bidirectionally
    mask[image_start:image_end, image_start:image_end] = True
    return mask


def _flatten_masks(masks):
    """Flatten and concatenate per-sequence masks."""
    return torch.cat([m.flatten() for m in masks], dim=0).contiguous()


# ===========================================================================
# Tests: No prefix, basic correctness
# ===========================================================================


class TestTritonPrefillNoPrefix:
    """Tests with prefix_lens=0 (only stage 2 runs)."""

    @pytest.fixture
    def device(self):
        return torch.device("cuda:0")

    def _run_no_prefix(self, q, k, v, custom_mask_tensor, sm_scale, device):
        """Run Triton kernel with no prefix."""
        num_tokens = q.shape[0]

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        prefix_lens = torch.zeros(1, dtype=torch.int32, device=device)
        page_table_indptr = torch.zeros(2, dtype=torch.int32, device=device)
        page_table_indices = torch.zeros(1, dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=None,
            prefix_lens=prefix_lens,
            page_table_indptr=page_table_indptr,
            page_table_indices=page_table_indices,
            page_size=1,
            custom_mask=custom_mask_tensor,
            sm_scale=sm_scale,
        )
        return output

    def test_causal_single_seq_hd512(self, device):
        """head_dim=512, single sequence, causal mask."""
        torch.manual_seed(42)
        seq_len, num_heads, num_kv_heads, head_dim = 64, 8, 4, 512
        sm_scale = 1.0  # Gemma4 uses scaling=1.0

        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        mask = _make_causal_mask(seq_len).to(device)
        mask_flat = mask.flatten().contiguous()

        output = self._run_no_prefix(q, k, v, mask_flat, sm_scale, device)
        ref = _sdpa_reference(q, k, v, mask=[mask], sm_scale=sm_scale)

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_bidirectional_mask_hd512(self, device):
        """head_dim=512, bidirectional mask for image tokens."""
        torch.manual_seed(42)
        seq_len, num_heads, num_kv_heads, head_dim = 128, 8, 4, 512
        sm_scale = 1.0

        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Image tokens at positions 10-30 attend bidirectionally
        mask = _make_bidirectional_mask(seq_len, 10, 30).to(device)
        mask_flat = mask.flatten().contiguous()

        output = self._run_no_prefix(q, k, v, mask_flat, sm_scale, device)
        ref = _sdpa_reference(q, k, v, mask=[mask], sm_scale=sm_scale)

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_causal_no_custom_mask(self, device):
        """Causal attention with custom_mask=None (NVFP4 fallback path).

        When trtllm-gen context cubins don't support mixed Q/KV dtypes
        (BF16 Q + FP8 KV for NVFP4 models), the Triton prefill kernel is
        called with custom_mask=None and must generate a causal mask
        internally. Result must match explicit causal mask.
        """
        torch.manual_seed(42)
        seq_len, num_heads, num_kv_heads, head_dim = 64, 8, 4, 512
        sm_scale = 1.0

        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Run with None mask (auto-causal)
        out_none = self._run_no_prefix(q, k, v, None, sm_scale, device)

        # Run with explicit causal mask
        mask = _make_causal_mask(seq_len).to(device)
        out_explicit = self._run_no_prefix(q, k, v, mask.flatten().contiguous(), sm_scale, device)

        # Both should match
        torch.testing.assert_close(out_none, out_explicit, atol=1e-5, rtol=1e-5)

        # Also match SDPA reference
        ref = _sdpa_reference(q, k, v, mask=[mask], sm_scale=sm_scale)
        torch.testing.assert_close(out_none, ref, atol=1e-2, rtol=1e-2)

    def test_gqa_num_heads_8_kv_4(self, device):
        """GQA with num_heads=8, num_kv_heads=4 (Gemma4 config)."""
        torch.manual_seed(42)
        seq_len, num_heads, num_kv_heads, head_dim = 32, 8, 4, 512
        sm_scale = 1.0

        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        mask = _make_causal_mask(seq_len).to(device)
        mask_flat = mask.flatten().contiguous()

        output = self._run_no_prefix(q, k, v, mask_flat, sm_scale, device)
        ref = _sdpa_reference(q, k, v, mask=[mask], sm_scale=sm_scale)

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_variable_length_batch(self, device):
        """Multiple sequences with different lengths."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 512
        sm_scale = 1.0
        seq_lens = [32, 64, 16]
        total = sum(seq_lens)

        q = torch.randn(total, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(total, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(total, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        masks = [_make_causal_mask(sl).to(device) for sl in seq_lens]
        mask_flat = _flatten_masks(masks)

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), dim=0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        num_ctx = len(seq_lens)
        prefix_lens = torch.zeros(num_ctx, dtype=torch.int32, device=device)
        page_table_indptr = torch.zeros(num_ctx + 1, dtype=torch.int32, device=device)
        page_table_indices = torch.zeros(1, dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=None,
            prefix_lens=prefix_lens,
            page_table_indptr=page_table_indptr,
            page_table_indices=page_table_indices,
            page_size=1,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        ref = _sdpa_reference(q, k, v, mask=masks, sm_scale=sm_scale)
        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_batch_bidirectional_mixed(self, device):
        """Batch with some seqs having image tokens, some text-only."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 256
        sm_scale = head_dim**-0.5
        seq_lens = [48, 512]
        total = sum(seq_lens)

        q = torch.randn(total, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(total, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(total, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Seq 0: pure causal, Seq 1: image tokens at 120-160
        masks = [
            _make_causal_mask(48).to(device),
            _make_bidirectional_mask(512, 120, 160).to(device),
        ]
        mask_flat = _flatten_masks(masks)

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor([0, 48, total], dtype=torch.int32, device=device)
        num_ctx = 2
        prefix_lens = torch.zeros(num_ctx, dtype=torch.int32, device=device)
        page_table_indptr = torch.zeros(num_ctx + 1, dtype=torch.int32, device=device)
        page_table_indices = torch.zeros(1, dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=None,
            prefix_lens=prefix_lens,
            page_table_indptr=page_table_indptr,
            page_table_indices=page_table_indices,
            page_size=1,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        ref = _sdpa_reference(q, k, v, mask=masks, sm_scale=sm_scale)
        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

        # Reuse the image/text batch to check compact global and sliding-window
        # masks against the dense kernel and the same independent SDPA reference.
        for window_left in (-1, 63):
            window_masks = []
            for length, mask in zip(seq_lens, masks):
                positions = torch.arange(length, device=device)
                distance = positions[:, None] - positions[None, :]
                causal = distance >= 0
                same_image = mask & ~causal
                same_image = same_image | same_image.T
                if window_left >= 0:
                    causal &= distance <= window_left
                window_masks.append(causal | same_image)
            args = dict(
                q=q,
                k=k,
                v=v,
                qo_indptr=qo_indptr,
                kv_cache=None,
                prefix_lens=prefix_lens,
                page_table_indptr=page_table_indptr,
                page_table_indices=page_table_indices,
                page_size=1,
                sm_scale=sm_scale,
            )
            # Derive interval bounds from the independent dense masks, without
            # sharing the model's interval builder with this kernel reference.
            starts, ends = [], []
            for mask in window_masks:
                positions = torch.arange(mask.shape[1], device=device)
                starts.append(torch.where(mask, positions, mask.shape[1]).min(dim=1).values)
                ends.append(torch.where(mask, positions, -1).max(dim=1).values)
            dense_output = torch.empty_like(q)
            triton_prefill_with_custom_mask(
                **args,
                output=dense_output,
                custom_mask=_flatten_masks(window_masks),
            )
            triton_prefill_with_custom_mask(
                **args,
                output=output,
                custom_mask=None,
                variable_window_token_starts=torch.cat(starts).to(torch.int32),
                variable_window_token_ends=torch.cat(ends).to(torch.int32),
                window_left=window_left,
                max_len_extend=max(seq_lens),
            )
            # Compact and dense kernels can differ in floating-point rounding.
            torch.testing.assert_close(output, dense_output, atol=1e-2, rtol=1e-2)
            ref = _sdpa_reference(q, k, v, mask=window_masks, sm_scale=sm_scale)
            torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

        # Reuse the same tensors to validate the bounds contract before launch.
        valid_starts = torch.cat(starts).to(torch.int32)
        valid_ends = torch.cat(ends).to(torch.int32)
        invalid_bounds = (
            valid_starts.to(torch.int64),
            valid_starts.unsqueeze(0),
            valid_starts[:-1],
            torch.stack((valid_starts, valid_starts), dim=1)[:, 0],
            valid_starts.cpu(),
        )
        invalid_arguments = [
            dict(variable_window_token_starts=None, variable_window_token_ends=valid_ends),
            dict(variable_window_token_starts=valid_starts, variable_window_token_ends=None),
            dict(
                variable_window_token_starts=valid_starts,
                variable_window_token_ends=valid_ends,
                custom_mask=mask_flat,
            ),
        ]
        for name in ("variable_window_token_starts", "variable_window_token_ends"):
            for bounds in invalid_bounds:
                invalid_arguments.append(
                    dict(
                        variable_window_token_starts=valid_starts,
                        variable_window_token_ends=valid_ends,
                    )
                    | {name: bounds}
                )
        with mock.patch.object(triton_prefill, "_extend_attention_fwd") as launch:
            for invalid in invalid_arguments:
                with pytest.raises(ValueError):
                    triton_prefill_with_custom_mask(
                        **(args | dict(output=output, custom_mask=None) | invalid)
                    )
            launch.assert_not_called()

    def test_head_dim_256(self, device):
        """Also works for smaller head_dim (not just 512)."""
        torch.manual_seed(42)
        seq_len, num_heads, num_kv_heads, head_dim = 64, 8, 8, 256
        sm_scale = 1.0 / math.sqrt(head_dim)

        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        mask = _make_causal_mask(seq_len).to(device)
        mask_flat = mask.flatten().contiguous()

        output = self._run_no_prefix(q, k, v, mask_flat, sm_scale, device)
        ref = _sdpa_reference(q, k, v, mask=[mask], sm_scale=sm_scale)

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

        # Check a request whose V rows begin beyond the signed int32 offset limit.
        # At BF16 the strided V needs 4 GiB; using one head keeps Q/K/output near 128 MiB each.
        packed_start = 2**18
        rows = packed_start + seq_len
        packed_v = torch.empty_strided(
            (rows, 1, head_dim), (8192, head_dim, 1), dtype=v.dtype, device=device
        )
        packed_v[packed_start:].copy_(v[:, :1])
        # The first request attends only to itself, keeping this check linear.
        positions = torch.arange(rows, dtype=torch.int32, device=device)
        starts = positions.clone()
        starts[packed_start:] = 0
        positions[packed_start:] -= packed_start
        packed_q = q[:1, :1].expand(rows, -1, -1).clone()
        packed_q[packed_start:] = q[:, :1]
        packed_k = torch.empty_like(packed_q)
        packed_k[:packed_start].zero_()
        packed_k[packed_start:] = k[:, :1]
        packed_out = torch.empty_like(packed_q)
        triton_prefill_with_custom_mask(
            q=packed_q,
            k=packed_k,
            v=packed_v,
            output=packed_out,
            qo_indptr=torch.tensor([0, packed_start, rows], dtype=torch.int32, device=device),
            kv_cache=None,
            prefix_lens=positions.new_zeros(2),
            page_table_indptr=positions.new_zeros(3),
            page_table_indices=positions.new_zeros(1),
            page_size=1,
            custom_mask=None,
            variable_window_token_starts=starts,
            variable_window_token_ends=positions,
            max_len_extend=packed_start,
            sm_scale=sm_scale,
        )
        torch.testing.assert_close(packed_out[packed_start:], output[:, :1], atol=1e-2, rtol=1e-2)


# ===========================================================================
# Tests: With prefix (paged KV cache)
# ===========================================================================


class TestTritonPrefillWithPrefix:
    """Tests with prefix_lens > 0 (both stage 1 and stage 2 run)."""

    @pytest.fixture
    def device(self):
        return torch.device("cuda:0")

    def _build_paged_cache(
        self, prefix_k_list, prefix_v_list, page_size, num_kv_heads, head_dim, device
    ):
        """Build a paged KV cache from prefix K,V tensors.

        Returns:
            kv_cache: [num_pages, 2, num_kv_heads, page_size, head_dim]
            page_table_indices: [total_pages] physical page IDs
            page_table_indptr: [batch+1] cumulative page counts
        """
        all_pages_k = []
        all_pages_v = []
        page_counts = [0]

        for pfx_k, pfx_v in zip(prefix_k_list, prefix_v_list):
            pfx_len = pfx_k.shape[0]
            n_pages = (pfx_len + page_size - 1) // page_size
            page_counts.append(page_counts[-1] + n_pages)

            for p in range(n_pages):
                start = p * page_size
                end = min(start + page_size, pfx_len)
                tokens_in_page = end - start

                page_k = torch.zeros(
                    num_kv_heads, page_size, head_dim, dtype=pfx_k.dtype, device=device
                )
                page_v = torch.zeros(
                    num_kv_heads, page_size, head_dim, dtype=pfx_v.dtype, device=device
                )
                page_k[:, :tokens_in_page, :] = pfx_k[start:end].transpose(0, 1)
                page_v[:, :tokens_in_page, :] = pfx_v[start:end].transpose(0, 1)
                all_pages_k.append(page_k)
                all_pages_v.append(page_v)

        if len(all_pages_k) == 0:
            # No prefix — create dummy cache
            kv_cache = torch.zeros(
                1, 2, num_kv_heads, page_size, head_dim, dtype=torch.bfloat16, device=device
            )
            page_table_indices = torch.zeros(1, dtype=torch.int32, device=device)
            page_table_indptr = torch.tensor(page_counts, dtype=torch.int32, device=device)
            return kv_cache, page_table_indices, page_table_indptr

        # Stack pages: [num_pages, num_kv_heads, page_size, head_dim]
        k_pages = torch.stack(all_pages_k, dim=0)
        v_pages = torch.stack(all_pages_v, dim=0)
        num_pages = k_pages.shape[0]

        # Build HND kv_cache: [num_pages, 2, num_kv_heads, page_size, head_dim]
        kv_cache = torch.stack([k_pages, v_pages], dim=1)

        # Simple identity page table (page i maps to page i)
        page_table_indices = torch.arange(num_pages, dtype=torch.int32, device=device)
        page_table_indptr = torch.tensor(page_counts, dtype=torch.int32, device=device)

        return kv_cache, page_table_indices, page_table_indptr

    def test_prefix_page_size_1(self, device):
        """Prefix with page_size=1."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 512
        sm_scale = 1.0
        page_size = 1
        prefix_len, extend_len = 16, 32

        # Generate data
        prefix_k = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        prefix_v = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        q = torch.randn(extend_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Build paged cache
        kv_cache, pt_indices, pt_indptr = self._build_paged_cache(
            [prefix_k], [prefix_v], page_size, num_kv_heads, head_dim, device
        )

        # Mask: [extend_len, prefix_len + extend_len] — causal over full range
        total_len = prefix_len + extend_len
        # Query positions are prefix_len..total_len-1 (extend portion)
        q_pos = torch.arange(prefix_len, total_len, device=device)
        kv_pos = torch.arange(total_len, device=device)
        mask = q_pos.unsqueeze(1) >= kv_pos.unsqueeze(0)  # [extend_len, total_len]
        mask_flat = mask.flatten().contiguous()

        # Run Triton
        output = torch.zeros_like(q)
        qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
        prefix_lens_t = torch.tensor([prefix_len], dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=kv_cache,
            prefix_lens=prefix_lens_t,
            page_table_indptr=pt_indptr,
            page_table_indices=pt_indices,
            page_size=page_size,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        # Reference
        ref = _sdpa_reference_with_prefix(
            q,
            k,
            v,
            prefix_k=[prefix_k],
            prefix_v=[prefix_v],
            seq_lens=[extend_len],
            prefix_lens=[prefix_len],
            mask=[mask],
            sm_scale=sm_scale,
        )

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_prefix_page_size_64(self, device):
        """Prefix with page_size=64."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 512
        sm_scale = 1.0
        page_size = 64
        prefix_len, extend_len = 100, 32  # 100 tokens = 2 pages (64+36)

        prefix_k = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        prefix_v = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        q = torch.randn(extend_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        kv_cache, pt_indices, pt_indptr = self._build_paged_cache(
            [prefix_k], [prefix_v], page_size, num_kv_heads, head_dim, device
        )

        # Causal mask over full range
        total_len = prefix_len + extend_len
        q_pos = torch.arange(prefix_len, total_len, device=device)
        kv_pos = torch.arange(total_len, device=device)
        mask = q_pos.unsqueeze(1) >= kv_pos.unsqueeze(0)
        mask_flat = mask.flatten().contiguous()

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
        prefix_lens_t = torch.tensor([prefix_len], dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=kv_cache,
            prefix_lens=prefix_lens_t,
            page_table_indptr=pt_indptr,
            page_table_indices=pt_indices,
            page_size=page_size,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        ref = _sdpa_reference_with_prefix(
            q,
            k,
            v,
            prefix_k=[prefix_k],
            prefix_v=[prefix_v],
            seq_lens=[extend_len],
            prefix_lens=[prefix_len],
            mask=[mask],
            sm_scale=sm_scale,
        )

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

    def test_prefix_bidirectional_mask(self, device):
        """Prefix contains image tokens with bidirectional attention."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 512
        sm_scale = 1.0
        page_size = 16
        prefix_len, extend_len = 144, 16

        prefix_k = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        prefix_v = torch.randn(
            prefix_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        q = torch.randn(extend_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(extend_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        kv_cache, pt_indices, pt_indptr = self._build_paged_cache(
            [prefix_k], [prefix_v], page_size, num_kv_heads, head_dim, device
        )

        # Causal mask + bidirectional for image tokens at positions 10-30 in prefix
        total_len = prefix_len + extend_len
        q_pos = torch.arange(prefix_len, total_len, device=device)
        kv_pos = torch.arange(total_len, device=device)
        mask = q_pos.unsqueeze(1) >= kv_pos.unsqueeze(0)
        # All extend queries can see image tokens 10-30 (they're in prefix, already visible via causal)
        # But image tokens 10-30 should also be visible to each other for queries at those positions
        # Since we're in extend phase, queries are at positions >= prefix_len, so causal already covers prefix
        # This test mainly verifies the mask works correctly through the paged path
        mask_flat = mask.flatten().contiguous()

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
        prefix_lens_t = torch.tensor([prefix_len], dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=kv_cache,
            prefix_lens=prefix_lens_t,
            page_table_indptr=pt_indptr,
            page_table_indices=pt_indices,
            page_size=page_size,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        ref = _sdpa_reference_with_prefix(
            q,
            k,
            v,
            prefix_k=[prefix_k],
            prefix_v=[prefix_v],
            seq_lens=[extend_len],
            prefix_lens=[prefix_len],
            mask=[mask],
            sm_scale=sm_scale,
        )

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)

        # Reuse the paged cache for a blob spanning prefix and new tokens,
        # then for generic bounds whose upper limit lies inside the prefix.
        for prefix_only in (False, True):
            starts = (q_pos - 7).clamp_min(0).to(torch.int32)
            ends = q_pos.to(torch.int32)
            if prefix_only:
                starts.fill_(69)
                ends.fill_(95)
            else:
                in_blob = q_pos < prefix_len + 8
                starts[in_blob] = 64
                ends[in_blob] = prefix_len + 7
            interval_mask = (kv_pos[None, :] >= starts[:, None]) & (
                kv_pos[None, :] <= ends[:, None]
            )
            args = dict(
                q=q,
                k=k,
                v=v,
                qo_indptr=qo_indptr,
                kv_cache=kv_cache,
                prefix_lens=prefix_lens_t,
                page_table_indptr=pt_indptr,
                page_table_indices=pt_indices,
                page_size=page_size,
                sm_scale=sm_scale,
                max_len_extend=extend_len,
            )
            dense = torch.empty_like(q)
            compact = torch.empty_like(q)
            triton_prefill_with_custom_mask(
                **args, output=dense, custom_mask=interval_mask.flatten().contiguous()
            )
            triton_prefill_with_custom_mask(
                **args,
                output=compact,
                custom_mask=None,
                variable_window_token_starts=starts,
                variable_window_token_ends=ends,
            )
            reference = _sdpa_reference_with_prefix(
                q,
                k,
                v,
                prefix_k=[prefix_k],
                prefix_v=[prefix_v],
                seq_lens=[extend_len],
                prefix_lens=[prefix_len],
                mask=[interval_mask],
                sm_scale=sm_scale,
            )
            torch.testing.assert_close(dense, reference, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(compact, reference, atol=1e-2, rtol=1e-2)

    def test_batch_mixed_prefix_lengths(self, device):
        """Batch: seq 0 has no prefix, seq 1 has prefix."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 4, 512
        sm_scale = 1.0
        page_size = 16

        ext_lens = [32, 16]
        pfx_lens = [0, 32]
        total_ext = sum(ext_lens)

        q = torch.randn(total_ext, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(total_ext, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(total_ext, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Only seq 1 has prefix
        prefix_k_1 = torch.randn(32, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        prefix_v_1 = torch.randn(32, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

        # Build paged cache for seq 1's prefix only
        kv_cache, pt_indices, pt_indptr_raw = self._build_paged_cache(
            [
                torch.zeros(0, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device),
                prefix_k_1,
            ],
            [
                torch.zeros(0, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device),
                prefix_v_1,
            ],
            page_size,
            num_kv_heads,
            head_dim,
            device,
        )

        # Masks
        masks = []
        for i, (ext_l, pfx_l) in enumerate(zip(ext_lens, pfx_lens)):
            total_l = pfx_l + ext_l
            q_pos = torch.arange(pfx_l, total_l, device=device)
            kv_pos = torch.arange(total_l, device=device)
            masks.append(q_pos.unsqueeze(1) >= kv_pos.unsqueeze(0))

        mask_flat = _flatten_masks(masks)

        output = torch.zeros_like(q)
        qo_indptr = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(ext_lens), 0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        prefix_lens_t = torch.tensor(pfx_lens, dtype=torch.int32, device=device)

        triton_prefill_with_custom_mask(
            q=q,
            k=k,
            v=v,
            output=output,
            qo_indptr=qo_indptr,
            kv_cache=kv_cache,
            prefix_lens=prefix_lens_t,
            page_table_indptr=pt_indptr_raw,
            page_table_indices=pt_indices,
            page_size=page_size,
            custom_mask=mask_flat,
            sm_scale=sm_scale,
        )

        # Reference: seq 0 has no prefix, seq 1 has prefix
        prefix_k_list = [None, prefix_k_1]
        prefix_v_list = [None, prefix_v_1]
        ref = _sdpa_reference_with_prefix(
            q,
            k,
            v,
            prefix_k=prefix_k_list,
            prefix_v=prefix_v_list,
            seq_lens=ext_lens,
            prefix_lens=pfx_lens,
            mask=masks,
            sm_scale=sm_scale,
        )

        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("kv_scale_value", [None, 0.25, 2.0])
@pytest.mark.parametrize("fp8_output", [False, True])
@pytest.mark.parametrize("head_dim", [256, 512])
def test_paged_cache_tile_cast(
    kv_scale_value: float | None, fp8_output: bool, head_dim: int
) -> None:
    """FP8 prefix attention must not allocate a BF16 copy of the KV pool."""
    if not torch.cuda.is_available():
        pytest.skip("This test requires CUDA")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Triton FP8 E4M3 cache loads require SM89 or newer")

    torch.manual_seed(42)
    device = "cuda"
    page_size, num_pages, num_heads, num_kv_heads = 16, 128, 4, 2
    compute_dtype = torch.bfloat16
    extend_lens = [7, 19, 5]
    prefix_lens = [47, 17, 0]
    # Noncontiguous physical pages, a shared page, and a partial last page.
    page_ids = [113, 7, 113, 7, 91]
    cache = torch.randn(
        num_pages,
        2,
        num_kv_heads,
        page_size,
        head_dim,
        device=device,
        dtype=compute_dtype,
    ).to(torch.float8_e4m3fn)
    q = torch.randn(sum(extend_lens), num_heads, head_dim, device=device, dtype=compute_dtype)
    k = torch.randn(sum(extend_lens), num_kv_heads, head_dim, device=device, dtype=compute_dtype)
    v = torch.randn_like(k)
    output = torch.empty_like(q, dtype=torch.float8_e4m3fn if fp8_output else compute_dtype)
    kv_scale = (
        torch.tensor([kv_scale_value], dtype=torch.float32, device=device)
        if kv_scale_value is not None
        else None
    )
    out_scale = torch.tensor([8.0], dtype=torch.float32, device=device) if fp8_output else None
    masks = [
        torch.ones(ext, pre + ext, dtype=torch.bool, device=device)
        for ext, pre in zip(extend_lens, prefix_lens)
    ]
    for mask in masks:
        mask[:, 0] = False
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        output=output,
        kv_cache=cache,
        qo_indptr=torch.tensor([0, 7, 26, 31], dtype=torch.int32, device=device),
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=device),
        page_table_indptr=torch.tensor([0, 3, 5, 5], dtype=torch.int32, device=device),
        page_table_indices=torch.tensor(page_ids, dtype=torch.int32, device=device),
        page_size=page_size,
        custom_mask=_flatten_masks(masks),
        sm_scale=head_dim**-0.5,
        kv_scale_quant_orig=kv_scale,
        out_scale=out_scale,
    )
    triton_prefill_with_custom_mask(**kwargs)  # Compile before measuring.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    triton_prefill_with_custom_mask(**kwargs)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    compute_pool_bytes = cache.numel() * q.element_size()
    assert extra < compute_pool_bytes // 2

    # Reference uses the quantized cache values, not the pre-quantization input.
    prefix_k, prefix_v = [], []
    for ids, length in zip([page_ids[:3], page_ids[3:], []], prefix_lens):
        pages = cache[ids].float()
        if kv_scale_value is not None:
            pages *= kv_scale_value
        pages = pages.to(compute_dtype)
        prefix_k.append(
            pages[:, 0].permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[:length]
        )
        prefix_v.append(
            pages[:, 1].permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[:length]
        )
    ref = _sdpa_reference_with_prefix(
        q,
        k,
        v,
        prefix_k,
        prefix_v,
        extend_lens,
        prefix_lens,
        mask=masks,
        sm_scale=head_dim**-0.5,
    )
    if fp8_output:
        # Compare in compute units so the absolute tolerance is independent of out_scale.
        torch.testing.assert_close(output.float() / out_scale, ref.float(), atol=1e-2, rtol=8e-2)
    else:
        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("extend_len, prefix_len", [(46342, 0), (46341, 1)])
def test_dense_mask_row_offsets_exceed_int32(extend_len: int, prefix_len: int) -> None:
    """The kernel must read the correct mask rows when row offsets exceed int32."""
    if not torch.cuda.is_available():
        pytest.skip("This test requires CUDA")
    device = torch.device("cuda")
    total_len = prefix_len + extend_len
    assert (extend_len - 1) * total_len > torch.iinfo(torch.int32).max
    if torch.cuda.mem_get_info()[0] < 2 * extend_len * total_len:
        pytest.skip("This test requires about 4.3 GB of free GPU memory")

    generator = torch.Generator(device=device).manual_seed(0)
    head_dim, page_size, tail = 64, 16, 64
    shape = (total_len, 1, head_dim)
    keys = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    values = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    q = torch.randn(
        (extend_len, 1, head_dim), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv_cache = torch.zeros(1, 2, 1, page_size, head_dim, dtype=torch.bfloat16, device=device)
    kv_cache[0, 0, 0, :prefix_len] = keys[:prefix_len, 0]
    kv_cache[0, 1, 0, :prefix_len] = values[:prefix_len, 0]

    # Only the last rows have offsets above int32. They use a random sparse mask.
    # Every other row sees one key.
    mask = torch.zeros(extend_len, total_len, dtype=torch.bool, device=device)
    mask[:, prefix_len] = True
    tail_mask = torch.rand(tail, total_len, device=device, generator=generator) < 1e-3
    tail_mask[::2, :prefix_len] = True
    tail_mask[1::2, :prefix_len] = False
    tail_mask[:, -1] = True
    mask[-tail:] = tail_mask

    output = torch.zeros_like(q)
    triton_prefill_with_custom_mask(
        q=q,
        k=keys[prefix_len:],
        v=values[prefix_len:],
        output=output,
        qo_indptr=torch.tensor([0, extend_len], dtype=torch.int32, device=device),
        kv_cache=kv_cache,
        prefix_lens=torch.tensor([prefix_len], dtype=torch.int32, device=device),
        page_table_indptr=torch.tensor([0, 1], dtype=torch.int32, device=device),
        page_table_indices=torch.zeros(1, dtype=torch.int32, device=device),
        page_size=page_size,
        custom_mask=mask.view(-1),
        sm_scale=1.0 / math.sqrt(head_dim),
    )
    torch.cuda.synchronize()  # Report a kernel memory fault here.

    scores = q[-tail:, 0].float() @ keys[:, 0].float().T / math.sqrt(head_dim)
    weights = scores.masked_fill(~tail_mask, float("-inf")).softmax(dim=-1)
    expected = (weights @ values[:, 0].float()).to(q.dtype)
    torch.testing.assert_close(output[-tail:, 0], expected, atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "extend_lens, expected_indptr",
    [
        ([46340, 1], [0, 46340 * 46340, 46340 * 46340 + 1]),
        ([46341, 1], [0, 2147488281, 2147488282]),
    ],
)
def test_mask_indptr_is_int64(extend_lens, expected_indptr) -> None:
    """Mask offsets must not wrap when the dense mask exceeds int32."""
    qo_indptr = torch.tensor([0, extend_lens[0], sum(extend_lens)], dtype=torch.int32)
    num_contexts = len(extend_lens)
    with mock.patch.object(triton_prefill, "_extend_attention_fwd") as launch:
        triton_prefill_with_custom_mask(
            q=torch.zeros(1, 1, 8),
            k=torch.zeros(1, 1, 8),
            v=torch.zeros(1, 1, 8),
            output=torch.zeros(1, 1, 8),
            qo_indptr=qo_indptr,
            kv_cache=None,
            prefix_lens=torch.zeros(num_contexts, dtype=torch.int32),
            page_table_indptr=torch.zeros(num_contexts + 1, dtype=torch.int32),
            page_table_indices=torch.empty(0, dtype=torch.int32),
            page_size=16,
            custom_mask=torch.ones(1, dtype=torch.bool),  # The launch is mocked.
            sm_scale=0.125,
        )
    mask_indptr = launch.call_args.kwargs["mask_indptr"]
    assert mask_indptr.dtype == torch.int64
    assert mask_indptr.tolist() == expected_indptr


def test_fp8_output_saturates() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 output requires SM89 or newer")
    q = torch.ones((3, 2, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.ones((3, 1, 64), dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(k, 300.0)
    v[:, :, 32:] = -300.0
    output = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    triton_prefill_with_custom_mask(
        q=q,
        k=k,
        v=v,
        output=output,
        qo_indptr=torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        kv_cache=None,
        prefix_lens=torch.zeros(1, dtype=torch.int32, device="cuda"),
        page_table_indptr=torch.zeros(2, dtype=torch.int32, device="cuda"),
        page_table_indices=torch.empty(0, dtype=torch.int32, device="cuda"),
        page_size=16,
        custom_mask=torch.ones(9, dtype=torch.bool, device="cuda"),
        sm_scale=0.125,
        out_scale=torch.tensor([2.0], dtype=torch.float32, device="cuda"),
    )
    torch.testing.assert_close(output.float(), v.expand_as(q).float().sign() * 448)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])
