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
"""Multi-GPU tests for Attention2DAttention.

Multi-GPU tests run their logic on the rank pool in _worker_pool.py.
Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_attn2d_attention.py -v
"""

import contextlib
import math
import os

os.environ["TLLM_DISABLE_MPI"] = "1"

from typing import Callable

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.backends import Attention2DAttention
from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco
from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import FlashAttn4Attention
from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import (
    _flash_attn_fwd as _fa4_fwd,
)
from tensorrt_llm._torch.visual_gen.attention.backends.interface import AttentionTensorLayout
from tensorrt_llm._torch.visual_gen.attention.backends.utils import create_attention
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.visual_gen.args import AttentionConfig, DeCoQuantAttentionConfig

from ._worker_pool import run_distributed

# FA4 kernel availability (separate from the combine kernel used by Attention2DAttention)
_flash_attn4_available = _fa4_fwd is not None


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Test-only inner backend: VanillaAttention with LSE output
# =============================================================================


@contextlib.contextmanager
def _ieee_fp32_matmul():
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved


class _LSEVanillaAttention(nn.Module):
    """VanillaAttention extended with LSE output for Attention2DAttention tests.

    Computes attention manually so that both the output and the log-sum-exp
    values are available, as required by Attention2DAttention.
    """

    def __init__(self, num_heads: int, head_dim: int, num_kv_heads: int | None = None):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self._preferred_layout = AttentionTensorLayout.NHD
        self.kv_seq_lens = []
        self.kv_inputs = []
        self.saw_key_padding_mask = False

    def _expand_kv_heads(
        self, k_t: torch.Tensor, v_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_heads == self.num_kv_heads:
            return k_t, v_t
        repeat_factor = self.num_heads // self.num_kv_heads
        k_t = k_t.repeat_interleave(repeat_factor, dim=1)
        v_t = v_t.repeat_interleave(repeat_factor, dim=1)
        return k_t, v_t

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return self._preferred_layout

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return False

    @classmethod
    def support_lse(cls) -> bool:
        return True

    def forward(self, q, k, v, batch_size=None, seq_len=None, **kwargs):
        q_t = q.transpose(1, 2).float()
        k_t = k.transpose(1, 2).float()
        v_t = v.transpose(1, 2).float()
        k_t, v_t = self._expand_kv_heads(k_t, v_t)
        key_padding_mask = kwargs.get("key_padding_mask")
        attn_mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        out = F.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attn_mask,
            scale=self.scale,
            enable_gqa=self.num_heads != self.num_kv_heads,
        )
        return out.to(q.dtype).transpose(1, 2).contiguous()

    def forward_with_lse(self, q, k, v, batch_size=None, seq_len=None, **kwargs):
        """Return (output [B, S, H, D], lse [B, H, S])."""
        self.kv_seq_lens.append(k.shape[1])
        self.kv_inputs.append((k, v))
        q_t = q.transpose(1, 2).float()  # [B, H_q, S_q, D]
        k_t = k.transpose(1, 2).float()  # [B, H_kv, S_k, D]
        v_t = v.transpose(1, 2).float()  # [B, H_kv, S_k, D]
        k_t, v_t = self._expand_kv_heads(k_t, v_t)
        key_padding_mask = kwargs.get("key_padding_mask")
        self.saw_key_padding_mask = self.saw_key_padding_mask or key_padding_mask is not None
        # NGC PyTorch images set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. This stub must be exact
        # fp32 attention so the comparison isolates the gather/all_to_all/combine path.
        with _ieee_fp32_matmul():
            scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * self.scale  # [B, H, S_q, S_k]
            if key_padding_mask is not None:
                scores = scores.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)  # [B, H, S_q]
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_t)  # [B, H, S_q, D]
        return out.to(q.dtype).transpose(1, 2).contiguous(), lse


# =============================================================================
# Distributed helpers
# =============================================================================


def run_test_in_distributed(world_size: int, test_fn: Callable, use_cuda: bool = True):
    if use_cuda and torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(
        world_size, test_fn, dist_backend="nccl" if use_cuda else "gloo", preload=("tensorrt_llm",)
    )


def _make_process_groups(rank, world_size, row_size, col_size):
    """Create row and col process groups for a single-CFG-group Attention2D mesh.

    Returns (row_pg, col_pg) for the calling rank.
    """
    mesh_size = row_size * col_size
    assert world_size == mesh_size, f"world_size ({world_size}) must equal row_size * col_size"

    row_pg = None
    col_pg = None

    for r in range(row_size):
        ranks = [r * col_size + c for c in range(col_size)]
        pg = dist.new_group(ranks, use_local_synchronization=True)
        if rank in ranks:
            row_pg = pg

    for c in range(col_size):
        ranks = [r * col_size + c for r in range(row_size)]
        pg = dist.new_group(ranks, use_local_synchronization=True)
        if rank in ranks:
            col_pg = pg

    return row_pg, col_pg


# =============================================================================
# Test logic (module-level so the pool can pickle it by reference)
# =============================================================================


def _logic_attn2d_forward(rank, world_size):
    """Basic forward pass: output shape is [B, S/P, H, D] and values are finite."""
    row_size, col_size = 2, 2
    batch, seq_per_rank, num_heads, head_dim = 2, 8, 8, 64
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    # No mask (None) and explicit FULL mask are both valid
    output = attn(q, k, v, batch_size=batch)
    assert output.shape == q.shape, f"Rank {rank}: expected {q.shape}, got {output.shape}"
    assert torch.isfinite(output).all(), f"Rank {rank}: output contains non-finite values"

    output_full = attn(q, k, v, batch_size=batch, attention_mask=PredefinedAttentionMask.FULL)
    assert output_full.shape == q.shape


def _logic_attn2d_vs_standard(rank, world_size):
    """Attention2DAttention output matches standard full-sequence SDPA on every shard."""
    row_size, col_size = 2, 2
    batch, num_heads, head_dim = 2, 8, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size  # 32

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    # Each rank takes its shard; all ranks build from the same full tensors.
    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    attn2d_output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    # Reference: standard full-sequence SDPA
    scale = 1.0 / math.sqrt(head_dim)
    q_std = q_full.transpose(1, 2).float()  # [B, H, S, D]
    k_std = k_full.transpose(1, 2).float()
    v_std = v_full.transpose(1, 2).float()
    std_output = F.scaled_dot_product_attention(q_std, k_std, v_std, scale=scale)
    std_output = std_output.transpose(1, 2).to(attn2d_output.dtype)  # [B, S, H, D]

    expected_shard = std_output[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        attn2d_output,
        expected_shard,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: Attention2D output differs from standard attention",
    )


def _logic_attn2d_replicated_kv_unequal_lengths_impl(
    rank, world_size, use_fa4, row_size=1, col_size=2, unequal_lengths=True
):
    """Partition replicated context and exclude text and generated padding tails."""
    if use_fa4 and not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    batch, num_heads = 2, 4
    head_dim = 128 if use_fa4 else 16
    dtype = torch.bfloat16 if use_fa4 else torch.float32
    generated_len = 5
    seq_per_rank = 3
    generated_padded_len = seq_per_rank * world_size
    context_len = 5
    context_lengths = [2, context_len] if unequal_lengths else [context_len] * batch
    device = torch.device(f"cuda:{rank}")

    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)
    inner = (
        FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
        if use_fa4
        else _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    )
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(
        batch, generated_padded_len, num_heads, head_dim, device=device, dtype=dtype
    )
    k_full = torch.randn(
        batch, generated_padded_len, num_heads, head_dim, device=device, dtype=dtype
    )
    v_full = torch.randn(
        batch, generated_padded_len, num_heads, head_dim, device=device, dtype=dtype
    )
    context_k = torch.randn(batch, context_len, num_heads, head_dim, device=device, dtype=dtype)
    context_v = torch.randn(batch, context_len, num_heads, head_dim, device=device, dtype=dtype)

    start = rank * seq_per_rank
    end = start + seq_per_rank
    output = attn(
        q_full[:, start:end].contiguous(),
        k_full[:, start:end].contiguous(),
        v_full[:, start:end].contiguous(),
        attention_mask=PredefinedAttentionMask.FULL,
        replicated_k=context_k,
        replicated_v=context_v,
        replicated_k_lengths=(
            torch.tensor(context_lengths, dtype=torch.int32) if unequal_lengths else None
        ),
        global_generated_seq_len=generated_len,
    )
    if not use_fa4:
        if not unequal_lengths:
            context_start = context_len * rank // col_size
            context_end = context_len * (rank + 1) // col_size
            valid_generated_len = min(max(generated_len - rank * seq_per_rank, 0), seq_per_rank)
            expected_kv_seq_lens = [valid_generated_len + context_end - context_start]
        elif (row_size, col_size) == (1, 2):
            expected_kv_seq_lens = [5] if rank == 0 else [2, 5]
        else:
            expected_kv_seq_lens = [7, 10]
        assert isinstance(inner, _LSEVanillaAttention)
        assert inner.kv_seq_lens == expected_kv_seq_lens
        assert not inner.saw_key_padding_mask

        context_start = context_len * (rank % col_size) // col_size
        context_end = context_len * (rank % col_size + 1) // col_size
        for call_idx, (k_input, v_input) in enumerate(inner.kv_inputs):
            batched_call = k_input.shape[0] == batch
            batch_slice = slice(None) if batched_call else slice(call_idx, call_idx + 1)
            text_end = max(context_start, min(context_lengths[call_idx], context_end))
            for actual, context in ((k_input, context_k), (v_input, context_v)):
                expected_text = context[batch_slice, context_start:text_end]
                torch.testing.assert_close(
                    actual[:, : text_end - context_start], expected_text, rtol=0, atol=0
                )

    reference = []
    for batch_idx, text_len in enumerate(context_lengths):
        k_valid = torch.cat(
            [
                context_k[batch_idx : batch_idx + 1, :text_len],
                k_full[batch_idx : batch_idx + 1, :generated_len],
            ],
            dim=1,
        )
        v_valid = torch.cat(
            [
                context_v[batch_idx : batch_idx + 1, :text_len],
                v_full[batch_idx : batch_idx + 1, :generated_len],
            ],
            dim=1,
        )
        reference.append(
            F.scaled_dot_product_attention(
                q_full[batch_idx : batch_idx + 1, :generated_len].transpose(1, 2).float(),
                k_valid.transpose(1, 2).float(),
                v_valid.transpose(1, 2).float(),
                scale=1.0 / math.sqrt(head_dim),
            )
            .transpose(1, 2)
            .to(output.dtype)
        )
    reference = torch.cat(reference, dim=0)

    valid_in_shard = max(0, min(end, generated_len) - start)
    if valid_in_shard > 0:
        torch.testing.assert_close(
            output[:, :valid_in_shard],
            reference[:, start : start + valid_in_shard],
            rtol=1e-2 if use_fa4 else 1e-4,
            atol=1e-2 if use_fa4 else 1e-4,
            msg=f"Rank {rank}: replicated K/V padding changed Attention2D output",
        )


def _logic_attn2d_replicated_kv_unequal_lengths(rank, world_size):
    _logic_attn2d_replicated_kv_unequal_lengths_impl(rank, world_size, use_fa4=False)


def _logic_attn2d_replicated_kv_equal_lengths(rank, world_size):
    _logic_attn2d_replicated_kv_unequal_lengths_impl(
        rank,
        world_size,
        use_fa4=False,
        unequal_lengths=False,
    )


def _logic_attn2d_replicated_kv_padded_generated(rank, world_size):
    _logic_attn2d_replicated_kv_unequal_lengths_impl(
        rank,
        world_size,
        use_fa4=False,
        row_size=2,
        col_size=1,
    )


def _logic_attn2d_fa4_replicated_kv_unequal_lengths(rank, world_size):
    _logic_attn2d_replicated_kv_unequal_lengths_impl(rank, world_size, use_fa4=True)


def _logic_attn2d_invalid_mask(rank, world_size):
    """Attention2DAttention raises ValueError for non-FULL attention mask or key_padding_mask."""
    row_size, col_size = 2, 2
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=8, head_dim=64)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    q = torch.randn(2, 8, 8, 64, device=device)
    k = torch.randn(2, 8, 8, 64, device=device)
    v = torch.randn(2, 8, 8, 64, device=device)

    with pytest.raises(ValueError, match="FULL"):
        attn(q, k, v, batch_size=2, attention_mask=PredefinedAttentionMask.CAUSAL)
    with pytest.raises(ValueError, match="key_padding_mask"):
        attn(
            q,
            k,
            v,
            batch_size=2,
            key_padding_mask=torch.ones(2, 8, dtype=torch.bool, device=device),
        )


def _logic_attn2d_asymmetric_mesh_1x4(rank, world_size):
    """1x4 mesh: no row all-gather (row_size=1), all K/V gathered via col_size=4."""
    row_size, col_size = 1, 4
    batch, num_heads, head_dim = 2, 8, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert output.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {output.shape}"
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(output.dtype)
    )
    expected_shard = ref[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        output,
        expected_shard,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: 1x4 mesh output differs from standard attention",
    )


def _logic_attn2d_asymmetric_mesh_4x1(rank, world_size):
    """4x1 mesh: all Q gathered via row_size=4, no col all-gather (col_size=1)."""
    row_size, col_size = 4, 1
    batch, num_heads, head_dim = 2, 8, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert output.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {output.shape}"
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(output.dtype)
    )
    expected_shard = ref[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        output,
        expected_shard,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: 4x1 mesh output differs from standard attention",
    )


def _logic_attn2d_gqa(rank, world_size):
    """GQA (H_kv < H_q) with equal Q/KV sequence lengths on a 2x2 mesh."""
    row_size, col_size = 2, 2
    batch, num_heads, num_kv_heads, head_dim = 2, 8, 2, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim, num_kv_heads=num_kv_heads)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_kv_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_kv_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    attn2d_output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    scale = 1.0 / math.sqrt(head_dim)
    q_std = q_full.transpose(1, 2).float()
    k_std = k_full.transpose(1, 2).float()
    v_std = v_full.transpose(1, 2).float()
    std_output = F.scaled_dot_product_attention(q_std, k_std, v_std, scale=scale, enable_gqa=True)
    std_output = std_output.transpose(1, 2).to(attn2d_output.dtype)

    expected_shard = std_output[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        attn2d_output,
        expected_shard,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: Attention2D GQA output differs from standard attention",
    )


def _logic_attn2d_cross_attention(rank, world_size):
    """Cross-attention with different Q/KV lengths and GQA on a 2x2 mesh."""
    row_size, col_size = 2, 2
    batch, num_heads, num_kv_heads, head_dim = 2, 8, 2, 64
    seq_per_rank_q = 8
    seq_per_rank_kv = 4
    seq_full_q = seq_per_rank_q * world_size
    seq_full_kv = seq_per_rank_kv * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim, num_kv_heads=num_kv_heads)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full_q, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full_kv, num_kv_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full_kv, num_kv_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank_q : (rank + 1) * seq_per_rank_q].contiguous()
    k_shard = k_full[:, rank * seq_per_rank_kv : (rank + 1) * seq_per_rank_kv].contiguous()
    v_shard = v_full[:, rank * seq_per_rank_kv : (rank + 1) * seq_per_rank_kv].contiguous()

    attn2d_output = attn(q_shard, k_shard, v_shard, batch_size=batch)
    assert attn2d_output.shape == q_shard.shape

    scale = 1.0 / math.sqrt(head_dim)
    q_std = q_full.transpose(1, 2).float()
    k_std = k_full.transpose(1, 2).float()
    v_std = v_full.transpose(1, 2).float()
    std_output = F.scaled_dot_product_attention(q_std, k_std, v_std, scale=scale, enable_gqa=True)
    std_output = std_output.transpose(1, 2).to(attn2d_output.dtype)

    expected_shard = std_output[:, rank * seq_per_rank_q : (rank + 1) * seq_per_rank_q]
    torch.testing.assert_close(
        attn2d_output,
        expected_shard,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: Attention2D cross-attention output differs from standard attention",
    )


# =============================================================================
# Test classes
# =============================================================================


class TestAttn2DAttention:
    """Tests for Attention2DAttention module."""

    def test_attn2d_forward(self):
        """Forward pass returns correct shape and finite values (2x2 mesh)."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_forward, use_cuda=True)

    def test_attn2d_vs_standard_attention(self):
        """Attention2DAttention output matches standard full-sequence SDPA (2x2 mesh)."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_vs_standard, use_cuda=True)

    def test_attn2d_replicated_kv_unequal_lengths(self):
        """A 1x2 mesh matches full attention with unequal context lengths."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_attn2d_replicated_kv_unequal_lengths,
            use_cuda=True,
        )

    def test_attn2d_replicated_kv_equal_lengths(self):
        """A 1x2 mesh keeps uniform context on one batched attention call."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_attn2d_replicated_kv_equal_lengths,
            use_cuda=True,
        )

    def test_attn2d_replicated_kv_padded_generated(self):
        """A 2x1 mesh excludes generated padding after the K/V row gather."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_attn2d_replicated_kv_padded_generated,
            use_cuda=True,
        )

    def test_attn2d_invalid_mask_raises(self):
        """CAUSAL mask or key_padding_mask raises ValueError."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_invalid_mask, use_cuda=True)


class TestAttn2DAttentionMeshVariants:
    """Attention2DAttention with asymmetric mesh configurations."""

    def test_attn2d_1x4_mesh(self):
        """1x4 mesh: row_size=1 (no row all-gather), col_size=4."""
        run_test_in_distributed(
            world_size=4, test_fn=_logic_attn2d_asymmetric_mesh_1x4, use_cuda=True
        )

    def test_attn2d_4x1_mesh(self):
        """4x1 mesh: row_size=4, col_size=1 (no col all-gather)."""
        run_test_in_distributed(
            world_size=4, test_fn=_logic_attn2d_asymmetric_mesh_4x1, use_cuda=True
        )


class TestAttn2DAttentionGQAAndCrossAttention:
    """Attention2DAttention with GQA and cross-attention."""

    def test_attn2d_gqa(self):
        """GQA with H_kv < H_q on a 2x2 mesh."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_gqa, use_cuda=True)

    def test_attn2d_cross_attention(self):
        """Cross-attention with different Q/KV lengths and GQA on a 2x2 mesh."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_cross_attention, use_cuda=True)


def _logic_attn2d_fa4_vs_standard(rank, world_size):
    """Attention2DAttention with FlashAttn4 inner backend matches standard SDPA (2x2 mesh).

    2x2 mesh: both row_size and col_size are 2.  After gathering, Q and K/V have the
    same full sequence length, so FA4 runs with equal Q/KV lengths and _combine is
    called with N=2 partial results.
    """
    if not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    row_size, col_size = 2, 2
    batch, num_heads, head_dim = 1, 8, 128
    seq_per_rank = 16
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert output.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {output.shape}"
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(output.dtype)
    )
    expected_shard = ref[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        output,
        expected_shard,
        rtol=1e-2,
        atol=1e-2,
        msg=f"Rank {rank}: FA4 Attention2D output differs from standard attention",
    )


def _logic_attn2d_fa4_asymmetric_1x4(rank, world_size):
    """Attention2DAttention with FlashAttn4 inner backend matches standard SDPA (1x4 mesh).

    1x4 mesh: row_size=1, col_size=4.  Q is NOT gathered (row_size=1), so FA4 runs with
    asymmetric Q/KV sequence lengths — Q has shard_seq tokens while K/V have the full
    4*shard_seq tokens.  The output reduce-scatter (_combine) is also skipped (row_size=1),
    so this exercises FA4 with non-square Q/KV without the combine kernel.
    """
    if not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    row_size, col_size = 1, 4
    batch, num_heads, head_dim = 1, 8, 128
    seq_per_rank = 16
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert output.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {output.shape}"
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(output.dtype)
    )
    expected_shard = ref[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        output,
        expected_shard,
        rtol=1e-2,
        atol=1e-2,
        msg=f"Rank {rank}: FA4 1x4 mesh output differs from standard attention",
    )


def _logic_attn2d_fa4_asymmetric_4x1(rank, world_size):
    """Attention2DAttention with FlashAttn4 inner backend matches standard SDPA (4x1 mesh).

    4x1 mesh: row_size=4, col_size=1.  Q is gathered across all 4 ranks so FA4 sees
    equal Q/KV lengths.  K/V are NOT gathered (col_size=1).  The output reduce-scatter
    calls _combine with N=4 partial results, exercising flash_attn_combine with a larger
    fan-in than the symmetric 2x2 case (N=2).
    """
    if not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    row_size, col_size = 4, 1
    batch, num_heads, head_dim = 1, 8, 128
    seq_per_rank = 16
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)

    inner = FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
    except ImportError:
        pytest.skip("flash_attn_combine JIT kernels not available")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    output = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert output.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {output.shape}"
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(output.dtype)
    )
    expected_shard = ref[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        output,
        expected_shard,
        rtol=1e-2,
        atol=1e-2,
        msg=f"Rank {rank}: FA4 4x1 mesh output differs from standard attention",
    )


class TestFlashAttn4Forward:
    """Smoke tests for FlashAttn4Attention.forward directly (single GPU, no wrapping)."""

    def test_fa4_forward_returns_correct_shape(self):
        """FlashAttn4Attention.forward runs end-to-end and returns the correct shape."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        assert _flash_attn4_available, (
            "FlashAttn4 JIT kernels not available; expected on the Blackwell CI runner"
        )

        batch, seq, num_heads, head_dim = 1, 16, 8, 128
        device = torch.device("cuda:0")

        inner = FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
        q = torch.randn(batch, seq, num_heads, head_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(batch, seq, num_heads, head_dim, device=device, dtype=torch.bfloat16)
        v = torch.randn(batch, seq, num_heads, head_dim, device=device, dtype=torch.bfloat16)

        out = inner.forward(q=q, k=k, v=v)
        assert out.shape == q.shape, f"Expected {q.shape}, got {out.shape}"
        assert torch.isfinite(out).all(), "Output contains non-finite values"


def _logic_attn2d_cudnn_vs_standard(rank, world_size, *, row_size, col_size):
    """Attention2D with the BF16 cuDNN inner backend matches SDPA.

    The row merge reads cuDNN's LSE as [B, H, S]; peaked logits make each partial output
    differ, so a mis-laid-out LSE gives a visibly wrong merge.
    """
    batch, num_heads, head_dim = 2, 8, 128
    seq_per_rank = 128
    seq_full = seq_per_rank * world_size
    device = torch.device(f"cuda:{rank}")
    row_pg, col_pg = _make_process_groups(rank, world_size, row_size, col_size)
    attn = Attention2DAttention(
        CuDNNAttention(num_heads=num_heads, head_dim=head_dim), row_pg, col_pg
    )

    g = torch.Generator(device=device).manual_seed(42)

    def randn(scale=1.0):
        """Seeded [B, S, H, D] BF16 tensor, equal on every rank."""
        shape = (batch, seq_full, num_heads, head_dim)
        return (torch.randn(shape, device=device, generator=g) * scale).bfloat16()

    q_full, k_full, v_full = randn(3.0), randn(), randn()
    rows = slice(rank * seq_per_rank, (rank + 1) * seq_per_rank)
    output = attn(
        q_full[:, rows].contiguous(),
        k_full[:, rows].contiguous(),
        v_full[:, rows].contiguous(),
        batch_size=batch,
    )
    ref = F.scaled_dot_product_attention(
        q_full.transpose(1, 2).float(),
        k_full.transpose(1, 2).float(),
        v_full.transpose(1, 2).float(),
    ).transpose(1, 2)
    torch.testing.assert_close(
        output.float(),
        ref[:, rows],
        rtol=2e-2,
        atol=2e-2,
        msg=f"Rank {rank}: cuDNN Attention2D output differs from standard attention",
    )


def _logic_attn2d_cudnn_2x2(rank, world_size):
    _logic_attn2d_cudnn_vs_standard(rank, world_size, row_size=2, col_size=2)


def _logic_attn2d_cudnn_4x1(rank, world_size):
    _logic_attn2d_cudnn_vs_standard(rank, world_size, row_size=4, col_size=1)


class TestAttn2DAttentionCuDNN:
    """Attention2DAttention with the BF16 cuDNN inner backend."""

    def test_attn2d_cudnn_2x2_mesh(self):
        """cuDNN inner backend, 2x2 mesh: the LSE row merge of 2 partials matches SDPA."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_cudnn_2x2, use_cuda=True)

    def test_attn2d_cudnn_4x1_mesh(self):
        """cuDNN inner backend, 4x1 mesh: the LSE row merge of 4 partials matches SDPA."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_cudnn_4x1, use_cuda=True)


def _logic_attn2d_deco_1x2(rank: int, world_size: int) -> None:
    """Attention2D (1x2 mesh) with the DeCo-Attention inner backend matches single-call DeCo error."""
    batch, num_heads, head_dim, seq_per_rank = 1, 4, 128, 1024
    seq_full = seq_per_rank * world_size
    device = torch.device(f"cuda:{rank}")
    row_pg, col_pg = _make_process_groups(rank, world_size, 1, 2)
    assert deco._deco_import_error is None, deco._deco_import_error
    recipe = DeCoQuantAttentionConfig(v_dtype="fp8", qk_smoothing=True)
    inner = create_attention(
        backend="CUTEDSL",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=head_dim,
        attention_config=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
    )

    g = torch.Generator(device=device).manual_seed(42)
    shape = (batch, seq_full, num_heads, head_dim)
    q, k, v = (torch.randn(shape, device=device, generator=g) for _ in range(3))
    offsets = torch.randn((world_size, num_heads, head_dim), device=device, generator=g)
    k = k + 2.0 * offsets.repeat_interleave(seq_per_rank, dim=0).unsqueeze(0)
    q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    rows = slice(rank * seq_per_rank, (rank + 1) * seq_per_rank)

    # On the 1x2 mesh, inner calls take 2048 queries and 1024 keys, so the cross-attention threshold applies.
    saved = deco.MIN_SEQ_LEN, deco.MIN_CROSS_SEQ_LEN
    orig_prepare = deco.deco_attention.prepare
    prep_calls = 0

    def counting_prepare(*args, **kwargs):
        nonlocal prep_calls
        prep_calls += 1
        return orig_prepare(*args, **kwargs)

    deco.MIN_SEQ_LEN = deco.MIN_CROSS_SEQ_LEN = 1
    deco.deco_attention.prepare = counting_prepare
    try:
        attn = Attention2DAttention(inner, row_pg, col_pg)
        output = attn(
            q[:, rows].contiguous(),
            k[:, rows].contiguous(),
            v[:, rows].contiguous(),
            batch_size=batch,
            token_tags=Modality.VISUAL,
        )
        assert prep_calls >= 1, f"Rank {rank}: DeCo prepare did not run"
        whole = inner.forward(q, k, v, token_tags=Modality.VISUAL)[:, rows]

        # 1-D modality tags (per-shard or full mesh) follow row (Q) and col (K/V) gathers.
        full_tags = (torch.arange(seq_full, device=device, dtype=torch.int32) < 64).int()
        seen_tags: list[tuple[object, object]] = []
        orig_lse = inner.forward_with_lse

        def recording_lse(*args, **kwargs):
            seen_tags.append((kwargs.get("token_tags"), kwargs.get("kv_token_tags")))
            return orig_lse(*args, **kwargs)

        inner.forward_with_lse = recording_lse
        try:
            tagged_out = attn(
                q[:, rows].contiguous(),
                k[:, rows].contiguous(),
                v[:, rows].contiguous(),
                batch_size=batch,
                token_tags=full_tags[rows].contiguous(),
            )
            full_tag_out = attn(
                q[:, rows].contiguous(),
                k[:, rows].contiguous(),
                v[:, rows].contiguous(),
                batch_size=batch,
                token_tags=full_tags,
            )
        finally:
            inner.forward_with_lse = orig_lse

        assert len(seen_tags) == 2
        for q_t, kv_t in seen_tags:
            assert torch.equal(q_t, full_tags)
            assert torch.equal(kv_t, full_tags[rows])
        assert torch.equal(tagged_out, full_tag_out)
    finally:
        deco.deco_attention.prepare = orig_prepare
        deco.MIN_SEQ_LEN, deco.MIN_CROSS_SEQ_LEN = saved

    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
    ).transpose(1, 2)[:, rows]
    error = float((output.float() - ref).norm() / ref.norm())
    whole_error = float((whole.float() - ref).norm() / ref.norm())
    assert error < 1.5 * whole_error, f"Rank {rank}: error {error}, one call {whole_error}"
    tagged_error = float((tagged_out.float() - ref).norm() / ref.norm())
    assert tagged_error < 1.5 * whole_error, (
        f"Rank {rank}: tagged error {tagged_error}, one call {whole_error}"
    )


class TestAttn2DAttentionDeCo:
    """Attention2DAttention with the DeCo-Attention inner backend."""

    def test_attn2d_deco_1x2_mesh(self, require_deco_kernels) -> None:
        """DeCo inner backend, 1x2 mesh: the LSE row merge of 2 partials."""
        require_deco_kernels("fp8")
        run_test_in_distributed(world_size=2, test_fn=_logic_attn2d_deco_1x2, use_cuda=True)


class TestAttn2DAttentionFlashAttn4:
    """Attention2DAttention using FlashAttn4 as the inner backend (production path)."""

    def test_attn2d_fa4_vs_standard(self):
        """FlashAttn4 inner backend: output matches standard full-sequence SDPA (2x2 mesh)."""
        run_test_in_distributed(world_size=4, test_fn=_logic_attn2d_fa4_vs_standard, use_cuda=True)

    def test_attn2d_fa4_replicated_kv_unequal_lengths(self):
        """FA4 uses exact per-sample text prefixes on a 1x2 mesh."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_attn2d_fa4_replicated_kv_unequal_lengths,
            use_cuda=True,
        )

    def test_attn2d_fa4_1x4_mesh(self):
        """FA4 with 1x4 mesh: asymmetric Q/KV lengths, no _combine call."""
        run_test_in_distributed(
            world_size=4, test_fn=_logic_attn2d_fa4_asymmetric_1x4, use_cuda=True
        )

    def test_attn2d_fa4_4x1_mesh(self):
        """FA4 with 4x1 mesh: _combine called with N=4 partial results."""
        run_test_in_distributed(
            world_size=4, test_fn=_logic_attn2d_fa4_asymmetric_4x1, use_cuda=True
        )


def _logic_init_guard_no_lse(rank, world_size):
    """Inner backend with support_lse()=False raises RuntimeError."""

    class _NoLSEBackend(nn.Module):
        num_heads = 8
        head_dim = 64
        _preferred_layout = AttentionTensorLayout.NHD

        @property
        def preferred_layout(self):
            return self._preferred_layout

        @classmethod
        def support_lse(cls):
            return False

        @classmethod
        def support_fused_qkv(cls):
            return False

    pg = dist.new_group([0], use_local_synchronization=True)
    try:
        Attention2DAttention(_NoLSEBackend(), pg, pg)
        raise AssertionError("Expected RuntimeError or ImportError")
    except ImportError:
        pass  # flash_attn_combine not built; guard not reachable — acceptable
    except RuntimeError as e:
        assert "support_lse" in str(e), f"Unexpected RuntimeError: {e}"


def _logic_init_guard_missing_head_attrs(rank, world_size):
    """Inner backend missing head_dim/num_heads raises RuntimeError."""

    class _NoHeadAttrsBackend(nn.Module):
        _preferred_layout = AttentionTensorLayout.NHD

        @property
        def preferred_layout(self):
            return self._preferred_layout

        @classmethod
        def support_lse(cls):
            return True

        @classmethod
        def support_fused_qkv(cls):
            return False

    pg = dist.new_group([0], use_local_synchronization=True)
    try:
        Attention2DAttention(_NoHeadAttrsBackend(), pg, pg)
        raise AssertionError("Expected RuntimeError or ImportError")
    except ImportError:
        pass  # flash_attn_combine not built; guards not reachable — acceptable
    except RuntimeError as e:
        assert "head_dim" in str(e) or "num_heads" in str(e), f"Unexpected RuntimeError: {e}"


@pytest.mark.cpu_only
class TestAttn2DAttentionInitGuards:
    """Attention2DAttention.__init__ rejects invalid inner backends."""

    def test_missing_support_lse_raises(self):
        """Inner backend with support_lse()=False raises RuntimeError."""
        run_test_in_distributed(world_size=1, test_fn=_logic_init_guard_no_lse, use_cuda=False)

    def test_missing_head_attrs_raises(self):
        """Inner backend missing head_dim or num_heads raises RuntimeError."""
        run_test_in_distributed(
            world_size=1, test_fn=_logic_init_guard_missing_head_attrs, use_cuda=False
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
