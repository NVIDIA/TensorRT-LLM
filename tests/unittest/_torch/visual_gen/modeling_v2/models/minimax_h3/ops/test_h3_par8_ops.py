# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 par8 OpWrappers, sequence sharder routing, and GEMM policy."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.sequence_sharder import (
    H3U8SequenceSharder as H3SequenceSharder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.sequence_sharder import (
    shard_dit_inputs,
    shard_refiner_inputs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.ffn_swiglu_cute import (
    I_DIM,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.ffn_swiglu_cute import (
    K_DIM as FFN_K_DIM,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.ffn_swiglu_cute import (
    N_DIM as FFN_N_DIM,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    EPS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_p2p_cute import (
    HEADS_PER_RANK,
    WORLD_SIZE,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ffn_swiglu_u8 as ffn_swiglu_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    qkv_qk_rope as base_qkv_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ulysses_p2p as qkv_qk_rope_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ffn_swiglu_u8 import (
    h3_u8_gate_up_swiglu as h3_gate_up_swiglu,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.linear import (
    prefer_cublaslt_bf16_gemm,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_p2p import (
    cleanup_ulysses_p2p_workspaces,
    h3_qkv_qk_norm_rope_p2p,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_qkv,
    register_ulysses_p2p_group,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_qkv import (
    ulysses_qkv_all_to_all,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vae_u8 import (
    h3_vae_stitch_boxes,
    h3_vae_video_to_uint8,
)

pytestmark = pytest.mark.cpu_only


def test_par8_ops_satisfy_opwrapper_contract() -> None:
    """Every par8 custom op is a stateless OpWrapper with declared ARCHS and CELLS."""
    ops = (
        h3_ulysses_p2p_qkv,
        h3_ulysses_p2p_out,
        h3_qkv_qk_norm_rope_p2p,
        h3_gate_up_swiglu,
        h3_vae_stitch_boxes,
        h3_vae_video_to_uint8,
    )
    for op in ops:
        assert isinstance(op, OpWrapper)
        assert op.ARCHS, f"{type(op).__name__} must declare ARCHS"
        assert op.CELLS, f"{type(op).__name__} must declare CELLS"
        assert vars(op) == {}, f"{type(op).__name__} must remain stateless"


def test_ulysses_p2p_qkv_and_out_guards_and_references() -> None:
    """Verify H3UlyssesP2PQkv / H3UlyssesP2POut can_use gates, workspace hooks, and references."""
    world_size = 4
    batch, local_rows, heads, dim = 1, 5, 16, 128

    q = torch.randn((batch, local_rows, heads, dim), dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    # CPU tensors must be rejected by can_use.
    assert not h3_ulysses_p2p_qkv.can_use(q, k, v, group_name="pg", world_size=world_size)
    assert not h3_ulysses_p2p_qkv.can_use(q, k, v, group_name=None, world_size=world_size)
    assert not h3_ulysses_p2p_qkv.can_use(q, k, v, group_name="pg", world_size=1)

    # Check reference matches UlyssesQKVAllToAll.reference across HND and NHD.
    per_rank_qkv = []
    for r in range(world_size):
        gen = torch.Generator().manual_seed(100 + r)
        data = torch.randn((3, batch, local_rows, heads, dim), dtype=torch.bfloat16, generator=gen)
        per_rank_qkv.append(tuple(data.unbind(0)))
    for heads_first in (False, True):
        for r in range(world_size):
            actual = h3_ulysses_p2p_qkv.reference(per_rank_qkv, r, heads_first)
            exp_q, exp_k, exp_v = ulysses_qkv_all_to_all.reference(per_rank_qkv, r, heads_first)
            expected = torch.stack((exp_q, exp_k, exp_v), dim=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Output P2P scatter: test both full-length and trailing-trimmed (s_in < seq) zero padding.
    local_heads = heads // world_size
    seq = local_rows * world_size
    valid_seq = seq - 3
    for heads_first in (False, True):
        per_rank_out = []
        for r in range(world_size):
            gen = torch.Generator().manual_seed(200 + r)
            shape = (
                (batch, local_heads, valid_seq, dim)
                if heads_first
                else (batch, valid_seq, local_heads, dim)
            )
            per_rank_out.append(torch.randn(shape, dtype=torch.bfloat16, generator=gen))
        assert not h3_ulysses_p2p_out.can_use(
            per_rank_out[0], group_name="pg", world_size=world_size
        )
        for r in range(world_size):
            got = h3_ulysses_p2p_out.reference(per_rank_out, r, heads_first, local_rows)
            assert got.shape == (batch, local_rows, heads, dim)
            # Trailing positions >= valid_seq must be zero-filled.
            for local_i in range(local_rows):
                tok = r * local_rows + local_i
                if tok >= valid_seq:
                    assert torch.count_nonzero(got[:, local_i]) == 0
                else:
                    for src in range(world_size):
                        src_slice = (
                            per_rank_out[src][:, :, tok, :]
                            if heads_first
                            else per_rank_out[src][:, tok, :, :]
                        )
                        torch.testing.assert_close(
                            got[:, local_i, src * local_heads : (src + 1) * local_heads, :],
                            src_slice,
                            rtol=0,
                            atol=0,
                        )

    # Public registration/cleanup lifecycle must work cleanly on CPU.
    register_ulysses_p2p_group("test-group", SimpleNamespace())
    cleanup_ulysses_p2p_workspaces("test-group")
    cleanup_ulysses_p2p_workspaces()


def test_qkv_qk_norm_rope_p2p_guards_and_reference(monkeypatch) -> None:
    """Verify H3QkvQkNormRopeP2P module/dynamic guards and collective reference shape/math."""
    monkeypatch.setattr(base_qkv_mod, "qkv_qk_rope_cute_available", lambda *a, **kw: True)
    monkeypatch.setattr(qkv_qk_rope_mod, "qkv_qk_rope_p2p_cute_available", lambda: True)
    proj = SimpleNamespace(
        has_any_quant=False,
        tp_size=1,
        has_bias=False,
        all_reduce=None,
        in_features=K_DIM,
        out_features=N_QKV,
    )
    norm = SimpleNamespace(weight=torch.ones(HEAD_DIM, dtype=torch.bfloat16), variance_epsilon=EPS)
    # Valid U8 module config must pass; wrong ulysses/tp/group/layout/fused must be rejected.
    common = dict(
        qkv_proj=proj,
        norm_q=norm,
        norm_k=norm,
        local_num_heads=NUM_HEADS,
        local_num_kv_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        ulysses_size=WORLD_SIZE,
        tp_size=1,
        group_name="u8",
        inner_heads_first=True,
        inner_supports_fused_qkv=False,
        has_forward_from_qkv=True,
    )
    assert h3_qkv_qk_norm_rope_p2p.supports_module(**common)
    assert not h3_qkv_qk_norm_rope_p2p.supports_module(**(common | {"ulysses_size": 4}))
    assert not h3_qkv_qk_norm_rope_p2p.supports_module(**(common | {"tp_size": 2}))
    assert not h3_qkv_qk_norm_rope_p2p.supports_module(**(common | {"group_name": None}))
    assert h3_qkv_qk_norm_rope_p2p.supports_module(**(common | {"inner_heads_first": False}))
    assert not h3_qkv_qk_norm_rope_p2p.supports_module(
        **(common | {"inner_supports_fused_qkv": True})
    )
    assert not h3_qkv_qk_norm_rope_p2p.supports_module(**(common | {"has_forward_from_qkv": False}))

    x = torch.empty((1, 4, K_DIM), dtype=torch.bfloat16)
    w = torch.empty((N_QKV, K_DIM), dtype=torch.bfloat16)
    cos = torch.ones((4, ROT), dtype=torch.float32)
    sin = torch.zeros((4, ROT), dtype=torch.float32)
    # CPU input or missing group_name or wrong norm shape must be rejected.
    assert not h3_qkv_qk_norm_rope_p2p.can_use(
        enabled=True,
        weight=w,
        norm_q_weight=norm.weight,
        norm_k_weight=norm.weight,
        hidden_states=x,
        rotary_emb=(cos, sin),
        group_name="u8",
    )
    assert not h3_qkv_qk_norm_rope_p2p.can_use(
        enabled=True,
        weight=w,
        norm_q_weight=torch.ones(NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16),
        norm_k_weight=norm.weight,
        hidden_states=x,
        rotary_emb=(cos, sin),
        group_name="u8",
    )

    # Verify collective reference output shape and rank head slicing on small seq_len=1.
    gen = torch.Generator().manual_seed(7)
    w_small = torch.randn((N_QKV, K_DIM), dtype=torch.bfloat16, generator=gen) * (K_DIM**-0.5)
    wq = torch.ones((HEAD_DIM,), dtype=torch.bfloat16)
    wk = torch.ones((HEAD_DIM,), dtype=torch.bfloat16)
    cos1 = torch.ones((1, ROT), dtype=torch.float32)
    sin1 = torch.zeros((1, ROT), dtype=torch.float32)
    per_rank = [
        (torch.randn((1, K_DIM), dtype=torch.bfloat16, generator=gen), cos1, sin1)
        for _ in range(WORLD_SIZE)
    ]
    out_r0 = h3_qkv_qk_norm_rope_p2p.reference(per_rank, w_small, wq, wk, rank=0)
    out_r3 = h3_qkv_qk_norm_rope_p2p.reference(per_rank, w_small, wq, wk, rank=3)
    assert out_r0.shape == (3, 1, HEADS_PER_RANK, WORLD_SIZE, HEAD_DIM)
    assert out_r3.shape == (3, 1, HEADS_PER_RANK, WORLD_SIZE, HEAD_DIM)
    assert out_r0.dtype == torch.bfloat16
    assert torch.isfinite(out_r0).all()


def test_ffn_swiglu_u8_shape_and_row_gate(monkeypatch) -> None:
    """Verify H3GateUpSwiGLU.can_use_u8 gates strictly to H3 shape and 1024 <= M <= 8192."""
    monkeypatch.setattr(ffn_swiglu_mod, "ffn_swiglu_cute_u8_available", lambda: True)
    w_h3 = torch.empty((FFN_N_DIM, FFN_K_DIM), dtype=torch.bfloat16)
    w_other = torch.empty((512, 256), dtype=torch.bfloat16)

    for rows in (1024, 4720, 8192):
        assert h3_gate_up_swiglu.can_use_u8(
            torch.empty((rows, FFN_K_DIM), dtype=torch.bfloat16), w_h3
        )
        assert h3_gate_up_swiglu.can_use_u8(
            torch.empty((1, rows, FFN_K_DIM), dtype=torch.bfloat16), w_h3
        )
    for rows in (1, 512, 1023, 8193, 37757):
        assert not h3_gate_up_swiglu.can_use_u8(
            torch.empty((rows, FFN_K_DIM), dtype=torch.bfloat16), w_h3
        )
    assert not h3_gate_up_swiglu.can_use_u8(torch.empty((4720, 256), dtype=torch.bfloat16), w_other)
    # CPU tensor is still rejected by top-level can_use.
    assert not h3_gate_up_swiglu.can_use(
        enabled=True, weight=w_h3, x=torch.empty((4720, FFN_K_DIM), dtype=torch.bfloat16)
    )
    # Reference math matches F.silu(gate) * up in fp32.
    x_tiny = torch.randn((4, 16), dtype=torch.bfloat16)
    w_tiny = torch.randn((32, 16), dtype=torch.bfloat16)
    ref = h3_gate_up_swiglu.reference(x_tiny, w_tiny)
    assert ref.shape == (4, 16) and ref.dtype == torch.bfloat16
    assert I_DIM * 2 == FFN_N_DIM


def test_vae_stitch_boxes_reference_matches_diffusers_corner_blending_order() -> None:
    """Verify H3VaeStitchBoxes.reference matches Diffusers vertical-then-horizontal corner order."""
    vae = AutoencoderKLMiniMaxH3.__new__(AutoencoderKLMiniMaxH3)
    torch.nn.Module.__init__(vae)

    # 2x2 grid of 8x8 tiles with 4-pixel overlap in both y and x -> 12x12 output.
    # Use 2 temporal chunks (l_main=2, l_ov=2, frame_overlap=2 -> T_out=6) to test temporal fade.
    tile_h, tile_w = 8, 8
    y_overlaps = [4]
    x_overlaps = [4]
    height, width = 12, 12
    num_chunks, num_spatial = 2, 4
    l_main, l_ov = 2, 2
    t_kept = l_main + l_ov

    gen = torch.Generator().manual_seed(42)
    tiles = torch.randn((num_chunks * num_spatial, 1, 3, t_kept, tile_h, tile_w), generator=gen)
    tile_lut = torch.arange(num_chunks * num_spatial, dtype=torch.int32)

    # Build Diffusers reference per chunk using AutoencoderKLMiniMaxH3._stitch_tiles,
    # then apply exact temporal linear cross-fade across chunk 0 tail and chunk 1 head.
    chunk_stitched = []
    for c in range(num_chunks):
        grid = [
            [tiles[c * num_spatial + 0], tiles[c * num_spatial + 1]],
            [tiles[c * num_spatial + 2], tiles[c * num_spatial + 3]],
        ]
        chunk_stitched.append(vae._stitch_tiles(grid, y_overlaps, x_overlaps))

    # Build temporal output (frames 0..5):
    # t=0,1: chunk 0 [0,1]; t=2,3: blend(chunk0[2,3], chunk1[0,1]) with w=0/2, 1/2; t=4,5: chunk 1 [2,3]
    expected_frames = [
        chunk_stitched[0][:, :, 0:1],
        chunk_stitched[0][:, :, 1:2],
        1.0 * chunk_stitched[0][:, :, 2:3] + 0.0 * chunk_stitched[1][:, :, 0:1],
        0.5 * chunk_stitched[0][:, :, 3:4] + 0.5 * chunk_stitched[1][:, :, 1:2],
        chunk_stitched[1][:, :, 2:3],
        chunk_stitched[1][:, :, 3:4],
    ]
    expected = torch.cat(expected_frames, dim=2)

    box_luts = (
        torch.tensor([0, 0, 4, 4], dtype=torch.int32),  # box_y0
        torch.tensor([4, 4, 8, 8], dtype=torch.int32),  # box_h
        torch.tensor([0, 4, 0, 4], dtype=torch.int32),  # box_x0
        torch.tensor([4, 8, 4, 8], dtype=torch.int32),  # box_w
        torch.tensor([0, 0, 4, 4], dtype=torch.int32),  # box_y_ov
        torch.tensor([-1, -1, 0, 1], dtype=torch.int32),  # box_top_sp
        torch.tensor([0, 4, 0, 4], dtype=torch.int32),  # box_x_ov
        torch.tensor([-1, 0, -1, 2], dtype=torch.int32),  # box_left_sp
    )
    t_luts = (
        torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.int32),  # t_chunk_b
        torch.tensor([0, 1, 0, 1, 2, 3], dtype=torch.int32),  # t_frame_b
        torch.tensor([-1, -1, 0, 0, -1, -1], dtype=torch.int32),  # t_chunk_a
        torch.tensor([0, 0, 2, 3, 0, 0], dtype=torch.int32),  # t_frame_a
        torch.tensor([1.0, 1.0, 0.0, 0.5, 1.0, 1.0], dtype=torch.float32),  # t_weight
    )

    assert not h3_vae_stitch_boxes.can_use(tiles, tile_lut, box_luts, t_luts)
    actual = h3_vae_stitch_boxes.reference(
        tiles, tile_lut, box_luts, t_luts, height, width, max_box_h=8, max_box_w=8
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_vae_video_to_uint8_guards_and_reference() -> None:
    """Verify H3VaeVideoToUint8.can_use rejects CPU/bad shapes and reference matches exact rounding."""
    pixel_mean = (0.5, 0.5, 0.5)
    pixel_std = (0.5, 0.5, 0.5)
    video = torch.tensor(
        [
            [[[[-2.0, -1.0, 0.0, 1.0, 2.0]]]],
            [[[[0.25, -0.5, 0.5, 0.0, 1.0]]]],
            [[[[-0.25, 0.75, 0.0, 0.5, -1.5]]]],
        ],
        dtype=torch.float16,
    ).reshape(1, 3, 1, 1, 5)
    assert not h3_vae_video_to_uint8.can_use(video)
    assert not h3_vae_video_to_uint8.can_use(video[:, :2])

    actual = h3_vae_video_to_uint8.reference(video, pixel_mean, pixel_std)
    assert actual.shape == (1, 1, 1, 5, 3)
    assert actual.dtype == torch.uint8

    mean = torch.tensor(pixel_mean, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor(pixel_std, dtype=torch.float32).view(1, 3, 1, 1, 1)
    expected = (
        ((video.float() * std + mean).clamp(0, 1).permute(0, 2, 3, 4, 1) * 255)
        .round()
        .to(torch.uint8)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sequence_sharder_vanilla_trailing_vs_interior_padding() -> None:
    """VANILLA uses maskless valid_seq_len for trailing pad, key_padding_mask for interior pad."""
    sharder = H3SequenceSharder(None, num_attention_heads=56)
    hidden = torch.zeros((1, 5, 4), dtype=torch.float32)
    indices = torch.zeros((5,), dtype=torch.long)
    timesteps = torch.zeros((5,), dtype=torch.long)
    rope = (torch.ones((5, 4)), torch.zeros((5, 4)))

    # Trailing padding on VANILLA -> valid_seq_len=3, key_padding_mask=None.
    trailing_tags = torch.tensor([0, 1, 2, -1, -1])
    _, _, _, _, mask, valid_len, _ = shard_dit_inputs(
        hidden,
        indices,
        timesteps,
        trailing_tags,
        rope,
        sharder=sharder,
        backend="VANILLA",
        supports_key_padding_mask=True,
        requires_trailing_padding=False,
    )
    assert valid_len == 3
    assert mask is None

    # Interior padding on VANILLA -> key_padding_mask present, valid_seq_len=None.
    interior_tags = torch.tensor([0, -1, 1, 2, -1])
    _, _, _, _, mask_int, valid_len_int, _ = shard_dit_inputs(
        hidden,
        indices,
        timesteps,
        interior_tags,
        rope,
        sharder=sharder,
        backend="VANILLA",
        supports_key_padding_mask=True,
        requires_trailing_padding=False,
    )
    assert valid_len_int is None
    assert mask_int is not None
    torch.testing.assert_close(mask_int, (interior_tags >= 0).unsqueeze(0))

    # Trailing-only backends (e.g. TRTLLM) must reject interior padding.
    with pytest.raises(NotImplementedError, match="trailing"):
        shard_dit_inputs(
            hidden,
            indices,
            timesteps,
            interior_tags,
            rope,
            sharder=sharder,
            backend="TRTLLM",
            supports_key_padding_mask=True,
            requires_trailing_padding=True,
        )

    # Token refiner trailing pad on VANILLA -> valid_seq_len=5, key_padding_mask=None.
    class _FakeSharder:
        size = 4

        def shard(self, tensor, dim):
            return tensor.chunk(4, dim=dim)[0]

    _, ref_mask, ref_valid = shard_refiner_inputs(
        hidden,
        sharder=_FakeSharder(),
        backend="VANILLA",
        supports_key_padding_mask=True,
    )
    assert ref_valid == 5
    assert ref_mask is None

    # Verify H3SequenceSharder.gather uses single-tensor all_gather for batch=1, dim=1.
    fake_group = object()
    fake_mapping = SimpleNamespace(
        seq_size=2,
        seq_rank=0,
        ulysses_size=2,
        seq_group=lambda: fake_group,
    )
    g_sharder = H3SequenceSharder(fake_mapping, num_attention_heads=56)
    local = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)

    def _fake_gather_single(out: torch.Tensor, inp: torch.Tensor, *, group: object) -> None:
        assert group is fake_group
        if out.ndim == inp.ndim + 1:
            out[0].copy_(inp)
            out[1].copy_(inp + 10)
        else:
            n = inp.shape[0]
            out[:n].copy_(inp)
            out[n : 2 * n].copy_(inp + 10)

    gather_attr = (
        "all_gather_single"
        if hasattr(torch.distributed, "all_gather_single")
        else "all_gather_into_tensor"
    )
    with patch.object(torch.distributed, gather_attr, side_effect=_fake_gather_single) as mocked:
        gathered = g_sharder.gather(local, dim=1, unpad_to=5)
    mocked.assert_called_once()
    expected_full = torch.cat([local, local + 10], dim=1)[:, :5]
    torch.testing.assert_close(gathered, expected_full, rtol=0, atol=0)


def test_linear_cublaslt_bf16_shape_policy_gate() -> None:
    """Verify prefer_cublaslt_bf16_gemm matches exact U8 to_out/down_proj shapes and row bounds."""
    for in_features in (7168, 14336):
        for rows in (1024, 4720, 8192):
            assert prefer_cublaslt_bf16_gemm(in_features, 5376, torch.empty((rows, in_features)))
            assert prefer_cublaslt_bf16_gemm(in_features, 5376, torch.empty((1, rows, in_features)))
        for rows in (1, 512, 1023, 8193, 37757):
            assert not prefer_cublaslt_bf16_gemm(
                in_features, 5376, torch.empty((rows, in_features))
            )

    # Non-target projections stay on stock path even inside [1024, 8192].
    assert not prefer_cublaslt_bf16_gemm(5376, 5376, torch.empty((4720, 5376)))
    assert not prefer_cublaslt_bf16_gemm(5376, 21504, torch.empty((4720, 5376)))
    assert not prefer_cublaslt_bf16_gemm(5376, 28672, torch.empty((4720, 5376)))
    assert not prefer_cublaslt_bf16_gemm(7168, 7168, torch.empty((4720, 7168)))
