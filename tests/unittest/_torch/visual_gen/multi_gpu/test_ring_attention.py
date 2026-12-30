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
"""Multi-GPU tests for RingAttention and Ring + Ulysses composition.

Uses the same spawn pattern as test_attn2d_attention.py.  Process groups for
ring (``cp`` dim) and Ulysses (``ulysses`` dim) match ``VisualGenMapping``:
mesh layout ``cfg-tp-cp-ulysses`` with shape ``(1, 1, ring_size, ulysses_size)``.

Ring-only: ``ulysses_size=1``, ``ring_size=world_size``.

Composition matches ``attention.py``: ``UlyssesAttention(RingAttention(inner))``.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_ring_attention.py -v
"""

import functools
import math
import os

os.environ["TLLM_DISABLE_MPI"] = "1"

from typing import Callable, Optional, Tuple
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.backends import RingAttention, UlyssesAttention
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

__extra_import_path__ = [".."]

_flash_attn4_available = _fa4_fwd is not None


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Test-only inner backend: VanillaAttention with LSE output (RingAttention)
# =============================================================================


class _LSEVanillaAttention(nn.Module):
    """Inner backend with ``forward_with_lse`` for RingAttention tests."""

    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self._preferred_layout = AttentionTensorLayout.NHD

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
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=self.scale)
        return out.to(q.dtype).transpose(1, 2).contiguous()

    def forward_with_lse(self, q, k, v, batch_size=None, seq_len=None, **kwargs):
        q_t = q.transpose(1, 2).float()
        k_t = k.transpose(1, 2).float()
        v_t = v.transpose(1, 2).float()
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * self.scale
        lse = torch.logsumexp(scores, dim=-1)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_t)
        return out.to(q.dtype).transpose(1, 2).contiguous(), lse


# =============================================================================
# Distributed helpers
# =============================================================================


def run_test_in_distributed(world_size: int, test_fn: Callable) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(world_size, test_fn, dist_backend="nccl", preload=("tensorrt_llm",))


def _cp_ulysses_mesh_groups(
    ring_size: int, ulysses_size: int
) -> Tuple[dist.ProcessGroup, Optional[dist.ProcessGroup]]:
    """DeviceMesh (1,1,ring_size,ulysses_size) matching VisualGenMapping axis order.

    Returns ``(ring_group, ulysses_group)``.  ``ulysses_group`` is ``None`` when
    ``ulysses_size == 1``.
    """
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    mesh = init_device_mesh(
        device_type,
        (1, 1, ring_size, ulysses_size),
        mesh_dim_names=("cfg", "tp", "cp", "ulysses"),
    )
    ring_pg = mesh["cp"].get_group()
    uly_pg = mesh["ulysses"].get_group() if ulysses_size > 1 else None
    return ring_pg, uly_pg


def _seq_shard_bounds(rank: int, world_size: int, seq_full: int) -> Tuple[int, int]:
    """Contiguous global-token shard for rank (same linear order as cp-major, uly-minor)."""
    assert seq_full % world_size == 0
    chunk = seq_full // world_size
    return rank * chunk, (rank + 1) * chunk


# =============================================================================
# Ring only (1D cp group)
# =============================================================================


def _logic_ring_vs_standard(rank, world_size):
    """Ring output on each rank matches the corresponding SDPA sequence shard."""
    ring_size, ulysses_size = world_size, 1
    assert dist.get_world_size() == ring_size * ulysses_size
    batch, num_heads, head_dim = 2, 8, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ring_pg, _ = _cp_ulysses_mesh_groups(ring_size, ulysses_size)

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    lo, hi = _seq_shard_bounds(rank, world_size, seq_full)
    q_shard = q_full[:, lo:hi].contiguous()
    k_shard = k_full[:, lo:hi].contiguous()
    v_shard = v_full[:, lo:hi].contiguous()

    inner = _LSEVanillaAttention(num_heads=num_heads, head_dim=head_dim)
    attn = RingAttention(inner, ring_pg)
    ring_out = attn(q_shard, k_shard, v_shard, batch_size=batch)

    assert ring_out.shape == q_shard.shape, (
        f"Rank {rank}: expected {q_shard.shape}, got {ring_out.shape}"
    )
    assert torch.isfinite(ring_out).all(), f"Rank {rank}: non-finite output"

    scale = 1.0 / math.sqrt(head_dim)
    q_std = q_full.transpose(1, 2).float()
    k_std = k_full.transpose(1, 2).float()
    v_std = v_full.transpose(1, 2).float()
    std_output = F.scaled_dot_product_attention(q_std, k_std, v_std, scale=scale)
    std_output = std_output.transpose(1, 2).to(ring_out.dtype)
    expected = std_output[:, lo:hi]

    torch.testing.assert_close(
        ring_out,
        expected,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: RingAttention differs from SDPA reference",
    )


def _logic_ring_invalid_mask(rank, world_size):
    """RingAttention rejects non-FULL masks and key_padding_mask for self-attention."""
    ring_size, ulysses_size = world_size, 1
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ring_pg, _ = _cp_ulysses_mesh_groups(ring_size, ulysses_size)
    inner = _LSEVanillaAttention(num_heads=8, head_dim=64)
    attn = RingAttention(inner, ring_pg)

    q = torch.randn(2, 8, 8, 64, device=device)
    k = torch.randn(2, 8, 8, 64, device=device)
    v = torch.randn(2, 8, 8, 64, device=device)

    with pytest.raises(NotImplementedError, match="only supports FULL attention mask"):
        attn(q, k, v, batch_size=2, attention_mask=PredefinedAttentionMask.CAUSAL)
    with pytest.raises(NotImplementedError, match="key_padding_mask"):
        attn(
            q,
            k,
            v,
            batch_size=2,
            key_padding_mask=torch.ones(2, 8, dtype=torch.bool, device=device),
        )


def _logic_ring_fa4_vs_standard(rank, world_size):
    """Ring with FlashAttn4 inner matches SDPA reference shards."""
    if not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    ring_size, ulysses_size = world_size, 1
    batch, num_heads, head_dim = 1, 8, 128
    seq_per_rank = 16
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ring_pg, _ = _cp_ulysses_mesh_groups(ring_size, ulysses_size)

    inner = FlashAttn4Attention(num_heads=num_heads, head_dim=head_dim)
    attn = RingAttention(inner, ring_pg)

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    lo, hi = _seq_shard_bounds(rank, world_size, seq_full)
    q_shard = q_full[:, lo:hi].contiguous()
    k_shard = k_full[:, lo:hi].contiguous()
    v_shard = v_full[:, lo:hi].contiguous()

    ring_out = attn(q_shard, k_shard, v_shard, batch_size=batch)

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(ring_out.dtype)
    )
    expected = ref[:, lo:hi]
    torch.testing.assert_close(
        ring_out,
        expected,
        rtol=1e-2,
        atol=1e-2,
        msg=f"Rank {rank}: Ring FA4 differs from SDPA reference",
    )


# =============================================================================
# Ring + Ulysses: UlyssesAttention(RingAttention(inner))
# =============================================================================


def _logic_ring_ulysses_forward(rank, world_size):
    """ring_size=2, ulysses_size=2 on 4 GPUs: finite output, correct shape."""
    ring_size, ulysses_size = 2, 2
    assert world_size == ring_size * ulysses_size

    batch, seq_per_rank, num_heads, head_dim = 2, 8, 8, 64
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    ring_pg, uly_pg = _cp_ulysses_mesh_groups(ring_size, ulysses_size)
    assert uly_pg is not None

    inner = _LSEVanillaAttention(num_heads=num_heads // ulysses_size, head_dim=head_dim)
    attn = UlyssesAttention(RingAttention(inner, ring_pg), uly_pg)

    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    output = attn(q, k, v, batch_size=batch)
    assert output.shape == q.shape, f"Rank {rank}: expected {q.shape}, got {output.shape}"
    assert torch.isfinite(output).all(), f"Rank {rank}: non-finite output"


def _logic_ring_ulysses_vs_standard(rank, world_size):
    """Combined parallelism matches SDPA on full sequence; compare local shard."""
    ring_size, ulysses_size = 2, 2
    assert world_size == ring_size * ulysses_size

    batch, num_heads, head_dim = 2, 8, 64
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ring_pg, uly_pg = _cp_ulysses_mesh_groups(ring_size, ulysses_size)

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    lo, hi = _seq_shard_bounds(rank, world_size, seq_full)
    q_shard = q_full[:, lo:hi].contiguous()
    k_shard = k_full[:, lo:hi].contiguous()
    v_shard = v_full[:, lo:hi].contiguous()

    inner = _LSEVanillaAttention(num_heads=num_heads // ulysses_size, head_dim=head_dim)
    attn = UlyssesAttention(RingAttention(inner, ring_pg), uly_pg)
    combo_out = attn(q_shard, k_shard, v_shard, batch_size=batch)

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(combo_out.dtype)
    )
    expected = ref[:, lo:hi]

    torch.testing.assert_close(
        combo_out,
        expected,
        rtol=1e-3,
        atol=1e-3,
        msg=f"Rank {rank}: Ring+Ulysses differs from SDPA reference",
    )


def _logic_ring_ulysses_fa4_vs_standard(rank, world_size):
    """Ring + Ulysses with FA4 inner matches SDPA shards."""
    if not _flash_attn4_available:
        pytest.skip("FlashAttn4 JIT kernels not available")

    ring_size, ulysses_size = 2, 2
    batch, num_heads, head_dim = 1, 8, 128
    seq_per_rank = 16
    seq_full = seq_per_rank * world_size

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ring_pg, uly_pg = _cp_ulysses_mesh_groups(ring_size, ulysses_size)

    inner = FlashAttn4Attention(num_heads=num_heads // ulysses_size, head_dim=head_dim)
    attn = UlyssesAttention(RingAttention(inner, ring_pg), uly_pg)

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    lo, hi = _seq_shard_bounds(rank, world_size, seq_full)
    q_shard = q_full[:, lo:hi].contiguous()
    k_shard = k_full[:, lo:hi].contiguous()
    v_shard = v_full[:, lo:hi].contiguous()

    combo_out = attn(q_shard, k_shard, v_shard, batch_size=batch)

    scale = 1.0 / math.sqrt(head_dim)
    ref = (
        F.scaled_dot_product_attention(
            q_full.transpose(1, 2).float(),
            k_full.transpose(1, 2).float(),
            v_full.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(combo_out.dtype)
    )
    expected = ref[:, lo:hi]

    torch.testing.assert_close(
        combo_out,
        expected,
        rtol=1e-2,
        atol=1e-2,
        msg=f"Rank {rank}: Ring+Ulysses FA4 differs from SDPA reference",
    )


# =============================================================================
# Test classes
# =============================================================================


class TestRingAttention:
    """Ring CP only (``ulysses_size=1``), mesh ``cp = world_size``."""

    def test_ring_vs_standard_attention(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_vs_standard)

    def test_ring_invalid_mask_raises(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_invalid_mask)


def _logic_ring_cudnn_vs_standard(rank, world_size):
    """Ring with the BF16 cuDNN inner backend matches SDPA.

    Ring merges blocks by cuDNN's LSE read as [B, H, S]; peaked logits make each block's
    output differ, so a mis-laid-out LSE gives a visibly wrong merge.
    """
    batch, num_heads, head_dim = 2, 8, 128
    seq_per_rank = 128
    seq_full = seq_per_rank * world_size
    device = torch.device(f"cuda:{rank}")
    ring_pg, _ = _cp_ulysses_mesh_groups(world_size, 1)
    attn = RingAttention(CuDNNAttention(num_heads=num_heads, head_dim=head_dim), ring_pg)

    g = torch.Generator(device=device).manual_seed(42)

    def randn(scale=1.0):
        """Seeded [B, S, H, D] BF16 tensor, equal on every rank."""
        shape = (batch, seq_full, num_heads, head_dim)
        return (torch.randn(shape, device=device, generator=g) * scale).bfloat16()

    q_full, k_full, v_full = randn(3.0), randn(), randn()
    lo, hi = _seq_shard_bounds(rank, world_size, seq_full)
    ring_out = attn(
        q_full[:, lo:hi].contiguous(),
        k_full[:, lo:hi].contiguous(),
        v_full[:, lo:hi].contiguous(),
        batch_size=batch,
    )
    ref = F.scaled_dot_product_attention(
        q_full.transpose(1, 2).float(),
        k_full.transpose(1, 2).float(),
        v_full.transpose(1, 2).float(),
    ).transpose(1, 2)
    torch.testing.assert_close(
        ring_out.float(),
        ref[:, lo:hi],
        rtol=2e-2,
        atol=2e-2,
        msg=f"Rank {rank}: Ring cuDNN differs from SDPA reference",
    )


def _logic_ring_deco_vs_standard(rank: int, world_size: int) -> None:
    """Ring with the DeCo-Attention inner backend matches single-call DeCo error."""
    batch, num_heads, head_dim, seq_per_rank = 1, 4, 128, 1024
    seq_full = seq_per_rank * world_size
    device = torch.device(f"cuda:{rank}")
    ring_pg, _ = _cp_ulysses_mesh_groups(world_size, 1)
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
        attn = RingAttention(inner, ring_pg)
        output = attn(
            q[:, rows].contiguous(),
            k[:, rows].contiguous(),
            v[:, rows].contiguous(),
            batch_size=batch,
            token_tags=Modality.VISUAL,
        )
        assert prep_calls == world_size, (
            f"Rank {rank}: expected {world_size} DeCo calls, got {prep_calls}"
        )
        whole = inner.forward(q, k, v, token_tags=Modality.VISUAL)[:, rows]

        # 1-D modality tags (per-shard or full sequence) rotate with remote K/V shards.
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

        assert len(seen_tags) == 2 * world_size
        for call_idx in range(2):
            for step in range(world_size):
                q_t, kv_t = seen_tags[call_idx * world_size + step]
                src_rank = (rank - step) % world_size
                src_rows = slice(src_rank * seq_per_rank, (src_rank + 1) * seq_per_rank)
                assert torch.equal(q_t, full_tags[rows])
                if step == 0:
                    assert kv_t is None
                else:
                    assert torch.equal(kv_t, full_tags[src_rows])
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


class TestRingAttentionDeCo:
    """Ring with the DeCo-Attention inner backend."""

    def test_ring_deco_vs_standard(self, require_deco_kernels) -> None:
        require_deco_kernels("fp8")
        run_test_in_distributed(world_size=2, test_fn=_logic_ring_deco_vs_standard)


class TestRingAttentionCuDNN:
    """Ring with the BF16 cuDNN inner backend."""

    def test_ring_cudnn_vs_standard(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_cudnn_vs_standard)


class TestRingAttentionFlashAttn4:
    """Ring with FA4 inner (production-style)."""

    def test_ring_fa4_vs_standard(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_fa4_vs_standard)


class TestRingUlyssesAttention:
    """``UlyssesAttention(RingAttention(inner))`` on 4 GPUs (2×2 cp × ulysses)."""

    def test_ring_ulysses_forward(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_ulysses_forward)

    def test_ring_ulysses_vs_standard_attention(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_ulysses_vs_standard)


class TestRingUlyssesAttentionFlashAttn4:
    """Ring + Ulysses with FA4 inner."""

    def test_ring_ulysses_fa4_vs_standard(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_ring_ulysses_fa4_vs_standard)


class TestRingAttentionInitGuards:
    @pytest.mark.cpu_only
    def test_inner_without_lse_raises(self) -> None:
        class _NoLSEBackend(nn.Module):
            num_heads = 8
            head_dim = 64
            preferred_layout = AttentionTensorLayout.NHD

            @classmethod
            def support_lse(cls) -> bool:
                return False

            @classmethod
            def support_fused_qkv(cls) -> bool:
                return False

        with pytest.raises(ValueError, match="LSE"):
            RingAttention(_NoLSEBackend(), Mock(spec=dist.ProcessGroup))


def _logic_attention_ignore_steps(
    rank: int, world_size: int, *, parallelism: str, backend: str = "CUTEDSL"
) -> None:
    """L2: compare sharded attention output with same-input full-sequence FP32 SDPA.

    BF16 steps are transparent apart from BF16 rounding and partial-softmax merges;
    the NVFP4 step is lossy. Unequal K/V shard means exercise LSE merge weights.
    """
    from test_common.visual_gen_quantization import (
        assert_quantization_routes,
        observe_quantization_paths,
    )

    from tensorrt_llm._torch.visual_gen.attention.backends.utils import create_attention
    from tensorrt_llm.visual_gen.args import (
        AttentionConfig,
        QuantAttentionConfig,
        SageQuantAttentionConfig,
    )

    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(42)
    heads, head_dim = 4, 128
    shard_length = 128
    full_values = [
        torch.randn(
            1, shard_length * world_size, heads, head_dim, dtype=torch.bfloat16, device=device
        )
        * 0.3
        for _ in range(3)
    ]
    full_values[0].add_(0.25)
    for shard in range(world_size):
        start, end = shard * shard_length, (shard + 1) * shard_length
        sign = -1 if shard == 0 else 1
        full_values[1][:, start:end].add_(sign * 0.25)
        full_values[2][:, start:end].add_(sign * 0.5)
    start, end = rank * shard_length, (rank + 1) * shard_length
    values = [value[:, start:end].contiguous() for value in full_values]
    expected = F.scaled_dot_product_attention(
        *(value.transpose(1, 2).float() for value in full_values)
    ).transpose(1, 2)[:, start:end]
    from tensorrt_llm._torch.visual_gen.attention.attention import Attention

    holder = torch.nn.Module()
    attention = Attention.__new__(Attention)
    torch.nn.Module.__init__(attention)
    holder.attention = attention
    state = {}
    attention._attention_metadata_state = state
    attention._quantization_excluded = False
    wrapper = UlyssesAttention if parallelism == "ulysses" else RingAttention
    recipe = (
        SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=16)
        if backend == "TRTLLM"
        else QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")
    )
    for ignored in (False, True):
        selected = create_attention(
            backend=backend,
            layer_idx=0,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            num_heads=heads // world_size if parallelism == "ulysses" else heads,
            attention_metadata_state={},
            attention_config=AttentionConfig(
                backend=backend,
                quant_attention_config=None if ignored else recipe,
            ),
        )
        setattr(
            attention,
            "_bf16_attn" if ignored else "_attn",
            wrapper(selected, process_group=dist.group.WORLD),
        )
    with observe_quantization_paths(holder) as trace:
        for step in range(3):
            trace.step = step
            state["attention_quant_ignored"] = step in (0, 2)
            selected = holder.attention.attn
            if backend == "TRTLLM":
                from unittest.mock import patch

                with patch.object(
                    selected, "_forward_fused", wraps=selected._forward_fused
                ) as fused:
                    selected(*values)
                    assert fused.call_count == int(step in (0, 2))
                continue
            actual = selected(*values).float()
            difference = actual - expected
            reference_norm = expected.norm().item()
            assert reference_norm > 0
            relative_l2 = difference.norm().item() / reference_norm
            cosine = F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item()
            max_abs = difference.abs().max().item()
            mean_shift = difference.mean(dim=(0, 1)).abs().max().item()
            quantized = step == 1
            metrics = (
                f"{parallelism}, rank={rank}, step={step}, quantized={quantized}: "
                f"relative_l2={relative_l2:.6g}, cosine={cosine:.6g}, "
                f"max_abs={max_abs:.6g}, channel_mean_shift={mean_shift:.6g}"
            )
            print(metrics, flush=True)
            assert relative_l2 <= (0.05 if quantized else 0.01), metrics
            assert cosine >= (0.999 if quantized else 0.9999), metrics
            torch.testing.assert_close(
                actual,
                expected,
                rtol=0.08 if quantized else 0.01,
                atol=0.02 if quantized else 0.002,
                msg=metrics,
            )
    assert_quantization_routes(
        trace,
        {
            (step, "attention", "attention"): "bf16" if step in (0, 2) else "quantized"
            for step in range(3)
        },
    )


@pytest.mark.parametrize("wrapper", ["ulysses", "ring"])
def test_attention_ignore_steps_with_sequence_parallel(wrapper: str) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Quantized CuTe DSL attention requires Blackwell")
    run_test_in_distributed(
        2, functools.partial(_logic_attention_ignore_steps, parallelism=wrapper)
    )


def test_attention_ignore_steps_preserves_trtllm_fused_qkv() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Representative SAGE kernels require Blackwell")
    run_test_in_distributed(
        2, functools.partial(_logic_attention_ignore_steps, parallelism="ulysses", backend="TRTLLM")
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
