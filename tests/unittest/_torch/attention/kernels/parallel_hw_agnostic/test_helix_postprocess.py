# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from parameterized import parameterized

import tensorrt_llm
from tensorrt_llm._torch.attention.attention import (
    Attention,
    _helix_nccl_post_alltoall,
    _helix_nccl_pre_alltoall,
    _helix_post_process,
    _helix_sanitize_empty_kv,
    _helix_zero_kv_mask,
)


class _FakeAttnMetadata:
    """Minimal stand-in exposing only the fields _helix_zero_kv_mask reads."""

    def __init__(self, kv_lens_cuda=None, seq_lens_cuda=None):
        self.kv_lens_cuda = kv_lens_cuda
        self.seq_lens_cuda = seq_lens_cuda

    @property
    def num_seqs(self):
        return self.seq_lens_cuda.shape[0]


def baseline(gathered_o, gathered_stats, kv_lora_rank, scale, native_v1=False, native_v2=False):
    """Reference implementation (libtorch)

    Args:
        gathered_o: Input tensor
            - native_v1=False, native_v2=False: [cp_size, num_tokens, num_heads * kv_lora_rank]
            - native_v1=True (cp_dim=2): [num_tokens, num_heads, cp_size, kv_lora_rank]
            - native_v2=True (cp_dim=1): [num_tokens, cp_size, num_heads, kv_lora_rank]
        gathered_stats: Stats tensor
            - native_v1=False, native_v2=False: [cp_size, num_tokens, num_heads, 2]
            - native_v1=True (cp_dim=2): [num_tokens, num_heads, cp_size, 2]
            - native_v2=True (cp_dim=1): [num_tokens, cp_size, num_heads, 2]
        kv_lora_rank: KV LoRA rank
        scale: Scale factor
        native_v1: Whether to use native V1 layout (cp_dim=2).
        native_v2: Whether to use native V2 layout (cp_dim=1).
    """
    if native_v2:
        # Native V2 layout: cp_dim=1.
        # [num_tokens, cp_size, num_heads, 2] -> reduce over cp_size (dim=1).
        global_max = gathered_stats[..., 0].max(dim=1, keepdim=True)[0]
        corrected_max = gathered_stats[..., 0] - global_max
        corrected_max_exp = torch.exp(corrected_max)
        corrected_sum = gathered_stats[..., 1] * corrected_max_exp
        global_sum = corrected_sum.sum(dim=1, keepdim=True)
        correction = (gathered_stats[..., 1] * corrected_max_exp / global_sum).unsqueeze(-1)
        gathered_o_fp32 = gathered_o.to(torch.float32)
        corrected_o = gathered_o_fp32 * correction
        # Sum over cp_size dimension (dim=1), result: [num_tokens, num_heads, kv_lora_rank]
        corrected_o = corrected_o.sum(dim=1)
        # Reshape to [num_tokens, num_heads * kv_lora_rank]
        corrected_o = corrected_o.view(corrected_o.shape[0], -1)
    elif native_v1:
        # Native V1 layout: cp_dim=2.
        # [num_tokens, num_heads, cp_size]
        global_max = gathered_stats[..., 0].max(dim=-1, keepdim=True)[0]
        corrected_max = gathered_stats[..., 0] - global_max
        corrected_max_exp = torch.exp(corrected_max)
        corrected_sum = gathered_stats[..., 1] * corrected_max_exp
        global_sum = corrected_sum.sum(dim=-1, keepdim=True)
        correction = (gathered_stats[..., 1] * corrected_max_exp / global_sum).unsqueeze(-1)
        gathered_o_fp32 = gathered_o.to(torch.float32)
        corrected_o = gathered_o_fp32 * correction
        # Sum over cp_size dimension (dim=2), result: [num_tokens, num_heads, kv_lora_rank]
        corrected_o = corrected_o.sum(dim=2)
        # Reshape to [num_tokens, num_heads * kv_lora_rank]
        corrected_o = corrected_o.view(corrected_o.shape[0], -1)
    else:
        # Original layout: cp_dim=0
        # [cp_size, num_tokens, num_heads]
        global_max = gathered_stats[..., 0].max(dim=0, keepdim=True)[0]
        corrected_max = gathered_stats[..., 0] - global_max
        corrected_max_exp = torch.exp(corrected_max)
        corrected_sum = gathered_stats[..., 1] * corrected_max_exp
        global_sum = corrected_sum.sum(dim=0, keepdim=True)
        correction = (gathered_stats[..., 1] * corrected_max_exp / global_sum).unsqueeze(-1)
        gathered_o_fp32 = gathered_o.to(torch.float32).view(*correction.shape[:-1], kv_lora_rank)
        corrected_o = gathered_o_fp32 * correction
        # [num_tokens, num_heads * kv_lora_rank]
        corrected_o = corrected_o.view(*gathered_o.shape[:-1], -1).sum(dim=0)

    return corrected_o.to(gathered_o.dtype) * scale


class TestHelixPostProcess(unittest.TestCase):
    def setUp(self):
        tensorrt_llm.logger.set_level("warning")
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)

    def _test_helix_postprocess(
        self,
        cp_size,
        num_tokens,
        num_heads,
        kv_lora_rank,
        scale,
        dtype,
        native_v1=False,
        native_v2=False,
    ):
        """Test helix postprocessing with given parameters.

        Args:
            cp_size: Context parallelism size.
            num_tokens: Number of tokens.
            num_heads: Number of attention heads.
            kv_lora_rank: KV LoRA rank.
            scale: Scale factor.
            dtype: Data type (float16 or bfloat16).
            native_v1: Whether to use native V1 layout (cp_dim=2).
            native_v2: Whether to use native V2 layout (cp_dim=1).
        """
        device = torch.device("cuda")

        if native_v2:
            # Native V2 layout: [num_tokens, cp_size, num_heads, kv_lora_rank].
            gathered_o = torch.empty(
                num_tokens, cp_size, num_heads, kv_lora_rank, dtype=dtype, device=device
            ).uniform_(-1, 1)
            # gathered_stats: [num_tokens, cp_size, num_heads, 2].
            gathered_stats = torch.empty(
                num_tokens, cp_size, num_heads, 2, dtype=torch.float32, device=device
            )
            gathered_o_max = torch.max(gathered_o, dim=-1, keepdim=True)[0]
            gathered_stats[..., 0] = gathered_o_max[..., 0]
            gathered_o_sum = torch.sum(torch.exp(gathered_o - gathered_o_max), dim=-1)
            gathered_stats[..., 1] = gathered_o_sum

            # Call the custom operator with cp_dim=1 (V2).
            output = torch.ops.trtllm.helix_post_process_native(
                gathered_o, gathered_stats, scale, 1
            )
        elif native_v1:
            # Native V1 layout: [num_tokens, num_heads, cp_size, kv_lora_rank].
            gathered_o = torch.empty(
                num_tokens, num_heads, cp_size, kv_lora_rank, dtype=dtype, device=device
            ).uniform_(-1, 1)
            # gathered_stats: [num_tokens, num_heads, cp_size, 2].
            gathered_stats = torch.empty(
                num_tokens, num_heads, cp_size, 2, dtype=torch.float32, device=device
            )
            gathered_o_max = torch.max(gathered_o, dim=-1, keepdim=True)[0]
            gathered_stats[..., 0] = gathered_o_max[..., 0]
            gathered_o_sum = torch.sum(torch.exp(gathered_o - gathered_o_max), dim=-1)
            gathered_stats[..., 1] = gathered_o_sum

            # Call the custom operator with cp_dim=2 (V1).
            output = torch.ops.trtllm.helix_post_process_native(
                gathered_o, gathered_stats, scale, 2
            )
        else:
            # Original layout: [cp_size, num_tokens, num_heads, kv_lora_rank].
            gathered_o_init = torch.empty(
                cp_size, num_tokens, num_heads, kv_lora_rank, dtype=dtype, device=device
            ).uniform_(-1, 1)
            # gathered_stats: [cp_size, num_tokens, num_heads, 2].
            gathered_stats = torch.empty(
                cp_size, num_tokens, num_heads, 2, dtype=torch.float32, device=device
            )
            gathered_o_max = torch.max(gathered_o_init, dim=-1, keepdim=True)[0]
            gathered_stats[..., 0] = gathered_o_max[..., 0]
            gathered_o_sum = torch.sum(torch.exp(gathered_o_init - gathered_o_max), dim=-1)
            gathered_stats[..., 1] = gathered_o_sum

            gathered_o = gathered_o_init.view(cp_size, num_tokens, num_heads * kv_lora_rank)

            # Call the custom operator.
            output = torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, scale)

        # Compute baseline.
        expected_output = baseline(
            gathered_o,
            gathered_stats,
            kv_lora_rank,
            scale,
            native_v1=native_v1,
            native_v2=native_v2,
        )

        # Compare results.
        torch.testing.assert_close(output, expected_output, atol=1e-3, rtol=1e-2)

    @parameterized.expand(
        [
            # (cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2)
            # Original layout.
            (4, 8, 2, 64, 1.0, torch.float16, False, False),
            (8, 16, 4, 128, 0.5, torch.float16, False, False),
            (16, 32, 8, 256, 2.0, torch.float16, False, False),
            (4, 8, 2, 64, 1.0, torch.bfloat16, False, False),
            (8, 16, 4, 128, 0.5, torch.bfloat16, False, False),
            (16, 32, 8, 256, 2.0, torch.bfloat16, False, False),
            # Native V1 layout (cp_dim=2).
            (4, 8, 2, 64, 1.0, torch.float16, True, False),
            (8, 16, 4, 128, 0.5, torch.float16, True, False),
            (16, 32, 8, 256, 2.0, torch.float16, True, False),
            (4, 8, 2, 64, 1.0, torch.bfloat16, True, False),
            (8, 16, 4, 128, 0.5, torch.bfloat16, True, False),
            (16, 32, 8, 256, 2.0, torch.bfloat16, True, False),
            # Native V2 layout (cp_dim=1).
            (4, 8, 2, 64, 1.0, torch.float16, False, True),
            (8, 16, 4, 128, 0.5, torch.float16, False, True),
            (16, 32, 8, 256, 2.0, torch.float16, False, True),
            (4, 8, 2, 64, 1.0, torch.bfloat16, False, True),
            (8, 16, 4, 128, 0.5, torch.bfloat16, False, True),
            (16, 32, 8, 256, 2.0, torch.bfloat16, False, True),
        ]
    )
    def test_helix_postprocess_basic(
        self, cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2
    ):
        """Test basic helix postprocessing functionality."""
        self._test_helix_postprocess(
            cp_size,
            num_tokens,
            num_heads,
            kv_lora_rank,
            scale,
            dtype,
            native_v1=native_v1,
            native_v2=native_v2,
        )

    @parameterized.expand(
        [
            # (cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2)
            # Edge cases for original layout.
            (1, 1, 1, 16, 1.0, torch.float16, False, False),  # Minimal sizes.
            (256, 1, 1, 16, 1.0, torch.float16, False, False),  # Max cp_size.
            (128, 1, 1, 16, 1.0, torch.float16, False, False),  # Single token.
            (4, 8, 1, 16, 1.0, torch.float16, False, False),  # Single head.
            (4, 8, 2, 2048, 1.0, torch.float16, False, False),  # Large kv_lora_rank.
            # Edge cases for native V1 layout.
            (1, 1, 1, 16, 1.0, torch.float16, True, False),  # Minimal sizes.
            (256, 1, 1, 16, 1.0, torch.float16, True, False),  # Max cp_size.
            (128, 1, 1, 16, 1.0, torch.float16, True, False),  # Single token.
            (4, 8, 1, 16, 1.0, torch.float16, True, False),  # Single head.
            # Note: Large kv_lora_rank (2048) exceeds MAX_KV_LORA_BYTES for native kernel.
            # Edge cases for native V2 layout.
            (1, 1, 1, 16, 1.0, torch.float16, False, True),  # Minimal sizes.
            (256, 1, 1, 16, 1.0, torch.float16, False, True),  # Max cp_size.
            (128, 1, 1, 16, 1.0, torch.float16, False, True),  # Single token.
            (4, 8, 1, 16, 1.0, torch.float16, False, True),  # Single head.
        ]
    )
    def test_helix_postprocess_edge_cases(
        self, cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2
    ):
        """Test edge cases with minimal dimensions."""
        self._test_helix_postprocess(
            cp_size,
            num_tokens,
            num_heads,
            kv_lora_rank,
            scale,
            dtype,
            native_v1=native_v1,
            native_v2=native_v2,
        )

    @parameterized.expand(
        [
            # (cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2)
            (16, 16, 64, 512, 1.0, torch.float16, False, False),
            (16, 16, 64, 512, 1.0, torch.bfloat16, False, False),
            (16, 16, 64, 512, 1.0, torch.float16, True, False),
            (16, 16, 64, 512, 1.0, torch.bfloat16, True, False),
            (16, 16, 64, 512, 1.0, torch.float16, False, True),
            (16, 16, 64, 512, 1.0, torch.bfloat16, False, True),
        ]
    )
    def test_helix_postprocess_large_inputs(
        self, cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype, native_v1, native_v2
    ):
        """Test with larger inputs to ensure performance and correctness."""
        self._test_helix_postprocess(
            cp_size,
            num_tokens,
            num_heads,
            kv_lora_rank,
            scale,
            dtype,
            native_v1=native_v1,
            native_v2=native_v2,
        )

    def test_helix_postprocess_empty_rank_noop(self):
        """A CP rank that owns no KV blocks (num_total_blocks < cp_size) must be a
        no-op in the combine: it contributes (-inf, 0) softmax stats and a zeroed
        partial output. The result must match combining only the non-empty ranks
        and stay finite.

        This mirrors the Python post-sanitization in _helix_post_process, which
        forces zero-local-KV rows to (-inf, 0) and zeros their partial output
        before this op runs.
        """
        device = torch.device("cuda")
        cp_size, num_tokens, num_heads, kv_lora_rank = 4, 8, 2, 64
        dtype = torch.float16
        scale = 1.0

        gathered_o = torch.empty(
            cp_size, num_tokens, num_heads, kv_lora_rank, dtype=dtype, device=device
        ).uniform_(-1, 1)
        gathered_stats = torch.empty(
            cp_size, num_tokens, num_heads, 2, dtype=torch.float32, device=device
        )
        gathered_o_max = torch.max(gathered_o, dim=-1, keepdim=True)[0]
        gathered_stats[..., 0] = gathered_o_max[..., 0]
        gathered_stats[..., 1] = torch.sum(torch.exp(gathered_o - gathered_o_max), dim=-1)

        # Mark the highest CP rank as "empty" (rank 0 always owns block 0, so it
        # is never empty). Empty rank: (-inf, 0) stats and zeroed partial output.
        empty = cp_size - 1
        gathered_stats[empty, ..., 0] = float("-inf")
        gathered_stats[empty, ..., 1] = 0.0
        gathered_o[empty] = 0.0

        gathered_o_v = gathered_o.view(cp_size, num_tokens, num_heads * kv_lora_rank)
        output = torch.ops.trtllm.helix_post_process(gathered_o_v, gathered_stats, scale)

        # Reference: combine only the non-empty ranks.
        expected = baseline(
            gathered_o_v[:empty].contiguous(),
            gathered_stats[:empty].contiguous(),
            kv_lora_rank,
            scale,
        )

        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-2)

    def test_helix_postprocess_invalid_inputs(self):
        """Test error handling for invalid inputs (non-native)"""
        device = torch.device("cuda")

        # Test with wrong tensor dimensions
        gathered_o = torch.randn(4, 8, 128, dtype=torch.float16, device=device)
        gathered_stats = torch.randn(4, 8, 3, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)
        gathered_stats = torch.randn(4, 8, 2, 1, dtype=torch.float32, device=device)
        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)

        # Test with wrong data types
        gathered_o = torch.randn(4, 8, 128, dtype=torch.float32, device=device)
        gathered_stats = torch.randn(4, 8, 2, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)

        # Test with non-contiguous tensors
        gathered_o = torch.randn(4, 8, 128, dtype=torch.float16, device=device).transpose(0, 1)
        gathered_stats = torch.randn(4, 8, 2, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)

    def test_helix_postprocess_native_invalid_inputs(self):
        """Test error handling for invalid inputs (native layout)"""
        device = torch.device("cuda")

        # Test with wrong cp_dim (only cp_dim=1 and cp_dim=2 are supported).
        gathered_o = torch.randn(8, 2, 4, 64, dtype=torch.float16, device=device)
        gathered_stats = torch.randn(8, 2, 4, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 0)
        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 3)

        # Test with wrong tensor dimensions (3D instead of 4D)
        gathered_o = torch.randn(8, 2, 256, dtype=torch.float16, device=device)
        gathered_stats = torch.randn(8, 2, 4, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 2)

        # Test with wrong data types
        gathered_o = torch.randn(8, 2, 4, 64, dtype=torch.float32, device=device)
        gathered_stats = torch.randn(8, 2, 4, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 2)

        # Test with non-contiguous tensors
        gathered_o = torch.randn(8, 2, 4, 64, dtype=torch.float16, device=device).transpose(0, 1)
        gathered_stats = torch.randn(8, 2, 4, 2, dtype=torch.float32, device=device)

        with pytest.raises(RuntimeError):
            torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 2)

    @parameterized.expand([("empty",), ("not_a_divisor",)])
    def test_alltoall_helix_native_rejects_bad_zero_kv_mask_length(self, case):
        """Reject mask lengths that cannot map all-to-all entries to tokens."""
        device = torch.device("cuda")
        num_tokens, cp_size, value_dim = 8, 2, 64
        partial_o = torch.randn(num_tokens, cp_size, value_dim, dtype=torch.float16, device=device)
        softmax_stats = torch.randn(num_tokens, cp_size, 2, dtype=torch.float32, device=device)
        workspace = torch.zeros(cp_size, 8, dtype=torch.uint64, device=device)
        mask_size = 0 if case == "empty" else 3
        mask = torch.zeros(mask_size, dtype=torch.bool, device=device)

        with pytest.raises(RuntimeError, match="must divide the all-to-all entry count"):
            torch.ops.trtllm.alltoall_helix_native(
                partial_o, softmax_stats, workspace, 0, cp_size, mask
            )

    @parameterized.expand(
        [
            # (layout,) — "nccl", "fifo_v1", "fifo_v2".
            ("nccl",),
            ("fifo_v1",),
            ("fifo_v2",),
        ]
    )
    def test_helix_postprocess_alignment_requirements(self, layout):
        """Test alignment requirements for all layouts."""
        device = torch.device("cuda")

        # For float16 (2 bytes), kv_lora_rank must be multiple of 8 for 16-byte alignment.
        if layout == "fifo_v1":
            # V1 layout: [num_tokens, num_heads, cp_size, kv_lora_rank].
            # This should work (kv_lora_rank = 64 is multiple of 8).
            gathered_o = torch.randn(8, 2, 4, 64, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(8, 2, 4, 2, dtype=torch.float32, device=device)

            try:
                torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 2)
            except RuntimeError as e:
                pytest.fail(f"Should not raise error for valid alignment: {e}")

            # Test with kv_lora_rank that doesn't satisfy alignment requirements.
            gathered_o = torch.randn(8, 1, 4, 4, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(8, 1, 4, 2, dtype=torch.float32, device=device)
            with pytest.raises(RuntimeError):
                torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 2)
        elif layout == "fifo_v2":
            # V2 layout: [num_tokens, cp_size, num_heads, kv_lora_rank].
            # This should work (kv_lora_rank = 64 is multiple of 8).
            gathered_o = torch.randn(8, 4, 2, 64, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(8, 4, 2, 2, dtype=torch.float32, device=device)

            try:
                torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 1)
            except RuntimeError as e:
                pytest.fail(f"Should not raise error for valid alignment: {e}")

            # Test with kv_lora_rank that doesn't satisfy alignment requirements.
            gathered_o = torch.randn(8, 4, 1, 4, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(8, 4, 1, 2, dtype=torch.float32, device=device)
            with pytest.raises(RuntimeError):
                torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 1)
        else:
            # NCCL layout.
            # This should work (kv_lora_rank = 64 is multiple of 8).
            gathered_o = torch.randn(4, 8, 2 * 64, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(4, 8, 2, 2, dtype=torch.float32, device=device)

            try:
                torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)
            except RuntimeError as e:
                pytest.fail(f"Should not raise error for valid alignment: {e}")

            # Test with kv_lora_rank that doesn't satisfy alignment requirements.
            gathered_o = torch.randn(4, 8, 4, dtype=torch.float16, device=device)
            gathered_stats = torch.randn(4, 8, 1, 2, dtype=torch.float32, device=device)
            with pytest.raises(RuntimeError):
                torch.ops.trtllm.helix_post_process(gathered_o, gathered_stats, 1.0)


class TestHelixZeroKvMask(unittest.TestCase):
    """Unit tests for the per-token zero-local-KV mask helper.

    kv_lens_cuda is per-sequence, so the helper must expand it to per-token using
    seq_lens_cuda. This matters when a sequence spans multiple tokens (e.g.
    speculative decoding), where num_tokens != num_seqs.
    """

    @parameterized.expand([(False,), (True,)])
    def test_mla_derives_empty_mask_from_corrected_global_positions(self, is_cuda_graph):
        from tensorrt_llm._torch.attention.mla import MLA

        num_tokens = 3
        num_heads = 2
        kv_lora_rank = 4
        positions = torch.tensor([31, 36, 20], dtype=torch.int32)
        attn_metadata = SimpleNamespace(
            helix_position_offsets=positions,
            helix_kv_bounds=None,
            kv_cache_manager=SimpleNamespace(tokens_per_block=32),
            _helix_spec_tokens_valid=True,
            num_contexts=0,
            num_generations=1,
            is_cuda_graph=is_cuda_graph,
        )
        attn_backend = Mock()
        attn_backend.forward.return_value = torch.empty(num_tokens, num_heads * kv_lora_rank)
        mla = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: True, cp_rank=1),
            num_heads_tp=num_heads,
            num_heads_tp_cp=num_heads,
            kv_lora_rank=kv_lora_rank,
            aux_stream=None,
            ln_events=None,
        )
        q = torch.empty(num_tokens, 1)

        with (
            patch("tensorrt_llm._torch.attention.mla._helix_zero_kv_mask") as generic_mask,
            patch("tensorrt_llm._torch.attention.mla._helix_post_process") as post_process,
        ):
            MLA._attn_forward_gen(
                mla,
                attn_backend,
                q,
                q,
                q,
                None,
                attn_metadata,
            )

        generic_mask.assert_not_called()
        actual_mask = post_process.call_args.kwargs["zero_kv_mask"]
        torch.testing.assert_close(actual_mask, torch.tensor([True, False, True]))
        assert post_process.call_args.kwargs["is_cuda_graph"] is is_cuda_graph

    @parameterized.expand([(False,), (True,)])
    def test_attention_forwards_zero_kv_mask_and_cuda_graph_flag(self, is_cuda_graph):
        num_tokens = 3
        attn = SimpleNamespace(mapping=Mock(), num_heads_tp_cp=2, head_dim=4)
        attn_metadata = SimpleNamespace(is_cuda_graph=is_cuda_graph)
        partial_o = torch.empty(num_tokens, 8)
        softmax_stats = torch.empty(num_tokens, 2, 2)

        with (
            patch("tensorrt_llm._torch.attention.attention._helix_zero_kv_mask") as generic_mask,
            patch("tensorrt_llm._torch.attention.attention._helix_post_process") as post_process,
        ):
            Attention._helix_post_process(
                attn,
                partial_o,
                softmax_stats,
                attn_metadata,
            )

        generic_mask.assert_called_once_with(attn_metadata, num_tokens)
        assert post_process.call_args.kwargs["zero_kv_mask"] is generic_mask.return_value
        assert post_process.call_args.kwargs["is_cuda_graph"] is is_cuda_graph

    def test_single_token_per_seq(self):
        # Plain decode: one token per sequence, so per-seq == per-token.
        # Seq 1 owns zero KV blocks on this rank.
        meta = _FakeAttnMetadata(
            kv_lens_cuda=torch.tensor([5, 0, 7], dtype=torch.int32),
            seq_lens_cuda=torch.tensor([1, 1, 1], dtype=torch.int32),
        )
        mask = _helix_zero_kv_mask(meta, num_tokens=3)
        expected = torch.tensor([False, True, False])
        torch.testing.assert_close(mask, expected)

    def test_multi_token_per_seq_spec_dec(self):
        # Speculative decoding: each gen sequence spans multiple tokens, so the
        # per-sequence empty flag must be expanded by seq_lens (num_tokens=9).
        meta = _FakeAttnMetadata(
            kv_lens_cuda=torch.tensor([5, 0, 7], dtype=torch.int32),
            seq_lens_cuda=torch.tensor([3, 3, 3], dtype=torch.int32),
        )
        mask = _helix_zero_kv_mask(meta, num_tokens=9)
        expected = torch.tensor([False, False, False, True, True, True, False, False, False])
        torch.testing.assert_close(mask, expected)

    def test_generation_slice_with_contexts(self):
        # MLA passes only the generation slice: seq 0 is context, seqs 1-2 are
        # generations spanning 2 tokens each (num_tokens=4). Seq 1 is empty.
        meta = _FakeAttnMetadata(
            kv_lens_cuda=torch.tensor([10, 0, 4], dtype=torch.int32),
            seq_lens_cuda=torch.tensor([8, 2, 2], dtype=torch.int32),
        )
        mask = _helix_zero_kv_mask(meta, num_tokens=4, seq_start=1, num_seqs=2)
        expected = torch.tensor([True, True, False, False])
        torch.testing.assert_close(mask, expected)

    def test_returns_none_without_buffers(self):
        # Missing either buffer disables masking.
        assert _helix_zero_kv_mask(_FakeAttnMetadata(), num_tokens=4) is None
        meta = _FakeAttnMetadata(kv_lens_cuda=torch.tensor([0, 1]))
        assert _helix_zero_kv_mask(meta, num_tokens=2) is None

    def test_sanitize_forces_noop_and_clears_nan(self):
        # Empty-rank rows (with NaNs from zero-key softmax) must become a no-op:
        # zeroed partial output and (-inf, 0) softmax stats.
        partial_o = torch.tensor([[1.0, 2.0], [float("nan"), float("nan")], [3.0, 4.0]])
        softmax_stats = torch.tensor(
            [
                [[0.5, 1.0]],
                [[float("nan"), 0.0]],
                [[0.7, 2.0]],
            ]
        )
        mask = torch.tensor([False, True, False])
        out_o, out_stats = _helix_sanitize_empty_kv(partial_o, softmax_stats, mask)

        assert torch.isfinite(out_o).all()
        torch.testing.assert_close(out_o[1], torch.zeros(2))
        # Non-masked rows are untouched.
        torch.testing.assert_close(out_o[0], torch.tensor([1.0, 2.0]))
        assert out_stats[1, 0, 0] == float("-inf")
        assert out_stats[1, 0, 1] == 0.0

    def test_sanitize_none_mask_is_passthrough(self):
        partial_o = torch.randn(3, 2)
        softmax_stats = torch.randn(3, 1, 2)
        out_o, out_stats = _helix_sanitize_empty_kv(partial_o, softmax_stats, None)
        assert out_o is partial_o
        assert out_stats is softmax_stats


class TestHelixNcclReformatCompile(unittest.TestCase):
    """The NCCL path compiles its reformat for CUDA-graph batches only.

    CUDA-graph batches are padded to the captured batch sizes, so their compiles
    land in graph warmup. Any other batch carries an arbitrary generation-token
    count and must not compile a new variant mid-serving. A server can also
    capture more batch sizes than dynamo's default recompile limit, and every
    one of them must still compile rather than silently run eagerly.

    The test runs CP rank 0 of two in one process: the all-to-all is replaced by
    one that returns rank 0's own chunks next to those of a peer rank, which owns
    KV for every token.
    """

    cp_size = 2
    num_heads = 4
    kv_lora_rank = 64

    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    @staticmethod
    def _num_compiled(fn):
        return len(torch._dynamo.eval_frame._debug_get_cache_entry_list(fn.__code__))

    def _make_partials(self, num_tokens) -> tuple[torch.Tensor, torch.Tensor]:
        partial_o = torch.randn(
            num_tokens, self.num_heads * self.kv_lora_rank, dtype=torch.bfloat16, device="cuda"
        )
        softmax_stats = torch.empty(num_tokens, self.num_heads, 2, device="cuda")
        softmax_stats[..., 0].normal_(0.0, 2.0)
        softmax_stats[..., 1].uniform_(0.5, 2.0)
        return partial_o, softmax_stats

    def _make_inputs(self, num_tokens):
        partial_o, softmax_stats = self._make_partials(num_tokens)
        # Rank 0 owns no KV for every third token, and the attention kernel
        # leaves NaN in those rows.
        zero_kv_mask = torch.arange(num_tokens, device="cuda") % 3 == 0
        partial_o[zero_kv_mask] = float("nan")
        # Keep valid statistics so only the sender mask can suppress the NaN partial.
        peer_chunks = _helix_nccl_pre_alltoall(*self._make_partials(num_tokens), None, self.cp_size)
        return partial_o, softmax_stats, zero_kv_mask, peer_chunks

    def _post_process(self, inputs, is_cuda_graph):
        partial_o, softmax_stats, zero_kv_mask, peer_chunks = inputs
        mapping = SimpleNamespace(
            cp_config={"use_nccl_for_alltoall": True},
            cp_size=self.cp_size,
            cp_group=list(range(self.cp_size)),
        )

        def alltoall_to_rank0(chunks, group):
            return [
                torch.stack([chunks[i], peer_chunks[i]]) for i in range(0, len(chunks), len(group))
            ]

        with patch("tensorrt_llm._torch.attention.attention.alltoall_helix", alltoall_to_rank0):
            return _helix_post_process(
                partial_o,
                softmax_stats,
                mapping,
                self.num_heads // self.cp_size,
                self.kv_lora_rank,
                zero_kv_mask=zero_kv_mask,
                is_cuda_graph=is_cuda_graph,
            )

    def test_eager_batches_do_not_compile(self):
        for num_tokens in (3, 7, 18, 30):
            output = self._post_process(self._make_inputs(num_tokens), is_cuda_graph=False)
            assert torch.isfinite(output).all()
        assert self._num_compiled(_helix_nccl_pre_alltoall) == 0
        assert self._num_compiled(_helix_nccl_post_alltoall) == 0

    def test_every_cuda_graph_shape_compiles(self):
        # Pin the process-wide limit to dynamo's default: other test modules
        # collected into the same process can raise it at import time.
        recompile_limit = 8
        num_shapes = recompile_limit + 1
        with torch._dynamo.config.patch(recompile_limit=recompile_limit):
            for num_tokens in range(1, num_shapes + 1):
                inputs = self._make_inputs(num_tokens)
                graph_output = self._post_process(inputs, is_cuda_graph=True)
                eager_output = self._post_process(inputs, is_cuda_graph=False)
                torch.testing.assert_close(graph_output, eager_output, rtol=0, atol=0)
        assert self._num_compiled(_helix_nccl_pre_alltoall) == num_shapes
        assert self._num_compiled(_helix_nccl_post_alltoall) == num_shapes


@pytest.mark.parametrize("cp_dim", [0, 1, 2], ids=["nccl", "fifo-v2", "fifo-v1"])
def test_helix_lse_empty_rows(cp_dim):
    """Each layout must ignore empty partials and return zero for all-empty rows."""
    torch.manual_seed(42)
    partial = torch.randn(4, 8, 3, 512, dtype=torch.bfloat16, device="cuda")
    lse = torch.randn(4, 8, 3, 1, device="cuda") * 80
    lse[3] = -torch.inf
    partial[3] = torch.nan
    lse[:, 0] = -torch.inf
    partial[:, 0] = torch.nan
    weights = (lse.double() * math.log(2)).softmax(dim=0).nan_to_num()
    expected = torch.where(weights > 0, partial.double() * weights, 0).sum(dim=0).flatten(1)
    output = _combine_partials(partial, lse, cp_dim, True)
    torch.testing.assert_close(output.double(), expected, atol=1e-3, rtol=1e-2)
    assert torch.count_nonzero(output[0]) == 0


def _combine_partials(partial, stats, cp_dim, is_lse):
    if cp_dim == 0:
        return torch.ops.trtllm.helix_post_process(partial.flatten(2), stats, 1.0, is_lse)
    else:
        order = (1, 0, 2, 3) if cp_dim == 1 else (1, 2, 0, 3)
        return torch.ops.trtllm.helix_post_process_native(
            partial.permute(order).contiguous(),
            stats.permute(order).contiguous(),
            1.0,
            cp_dim,
            is_lse,
        )


@pytest.mark.parametrize("cp_dim", [0, 1, 2], ids=["nccl", "fifo-v2", "fifo-v1"])
def test_helix_max_sum_empty_rows(cp_dim):
    partial = torch.full((8, 8, 1, 512), torch.nan, dtype=torch.bfloat16, device="cuda")
    stats = torch.zeros(8, 8, 1, 2, device="cuda")
    stats[..., 0] = -torch.inf
    # Token 0 is all empty. Token 1 has one live source beside NaN scratch.
    stats[0, 1:3, :, 0] = 0
    stats[0, 1:3, :, 1] = 1
    partial[0, 1:3] = 7
    # Token 2 also has a live NaN source whose weight underflows in FP32.
    stats[1, 2, :, 0] = -110
    stats[1, 2, :, 1] = 1
    # Separating multiply and add rounds this BF16 result up to 1.3984375.
    stats[:, 3, :, 0] = 0
    stats[:, 3, :, 1] = 32
    stats[0, 3, :, 1] = 64
    partial[:, 3] = 0
    partial[1, 3] = 13 / 256
    partial[2, 3] = 12.5

    output = _combine_partials(partial, stats, cp_dim, False)
    assert torch.count_nonzero(output[0]) == 0
    assert (output[1] == 7).all()
    assert output[2].isnan().all()
    assert (output[3] == 1.390625).all()


@pytest.mark.parametrize("cp_dim", [0, 1, 2], ids=["nccl", "fifo-v2", "fifo-v1"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_helix_max_sum_nan_sum(cp_dim, dtype):
    # Go beyond NUM_PRE_LOAD so both the main loop and the tail see empty ranks.
    partial = torch.full((16, 8, 1, 512), torch.nan, dtype=dtype, device="cuda")
    stats = torch.zeros(16, 8, 1, 2, device="cuda")
    stats[..., 0] = -torch.inf
    stats[[0, 15], :, :, 0] = 0
    stats[[0, 15], :, :, 1] = 1
    partial[0] = 2
    partial[15] = 4
    # A NaN sum with a finite partial must not be treated as an empty rank.
    stats[15, 0, :, 1] = torch.nan
    stats[0, 1, :, 1] = torch.nan

    output = _combine_partials(partial, stats, cp_dim, False)
    assert output[:2].isnan().all()
    assert (output[2:] == 3).all()


if __name__ == "__main__":
    unittest.main()
