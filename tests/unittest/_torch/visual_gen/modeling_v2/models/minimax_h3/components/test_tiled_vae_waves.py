# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 distributed VAE wave scheduling, overlap hooks, and VANILLA trim."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as vae_mod
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.dense_attention import (
    H3DenseAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    AudioOverlapState,
    TiledAutoencoderKLMiniMaxH3,
    _assign_distributed_tiles,
    _extract_kept_frames,
    _plan_distributed_waves,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.vae import (
    cleanup_audio_vae_graphs,
    cleanup_vae_caches,
    decode_audio_graphed,
    defer_audio_vae_clone,
)

pytestmark = pytest.mark.cpu_only


def test_plan_distributed_waves_covers_production_and_edge_cases() -> None:
    """Verify deterministic wave partitioning for VAE8 production (25, 21) -> (21, 4) and edges."""
    assert _plan_distributed_waves(0, 21) == ()
    assert _plan_distributed_waves(25, 21) == (21, 4)
    assert _plan_distributed_waves(4, 21) == (4,)
    assert _plan_distributed_waves(4, 2) == (2, 2)
    assert _plan_distributed_waves(5, 1) == (1, 1, 1, 1, 1)

    for slots in (1, 5, 12, 25, 42, 64):
        for max_wave in (1, 4, 16, 21):
            plan = _plan_distributed_waves(slots, max_wave)
            assert sum(plan) == slots
            assert all(1 <= w <= max_wave for w in plan)


def test_assign_distributed_tiles_symmetric_and_rank0_asymmetric_196() -> None:
    """Verify exact symmetric and Rank-0 asymmetric [21, 25x7] coverage for 196 tiles on 8 GPUs."""
    total_tiles, world_size = 196, 8
    wave_plan = _plan_distributed_waves(slots=25, max_wave=21)
    assert wave_plan == (21, 4)

    # Symmetric mode: audio_owner_rank=None -> [25, 25, 25, 25, 24, 24, 24, 24].
    sym_owner, sym_map, sym_asym = _assign_distributed_tiles(
        total_tiles, world_size, wave_plan, audio_owner_rank=None
    )
    assert not sym_asym
    assert [len(t) for t in sym_owner] == [25, 25, 25, 25, 24, 24, 24, 24]
    assert sorted(g for tiles in sym_owner for g in tiles) == list(range(total_tiles))
    for g, (r, s) in enumerate(sym_map):
        assert sym_owner[r][s] == g

    # Asymmetric Rank-0 audio-owner mode: Rank 0 runs 21 body tiles (0 tail), Ranks 1..7 run 25 each.
    asym_owner, asym_map, use_asym = _assign_distributed_tiles(
        total_tiles, world_size, wave_plan, audio_owner_rank=0
    )
    assert use_asym
    assert [len(t) for t in asym_owner] == [21, 25, 25, 25, 25, 25, 25, 25]
    assert sum(len(t) for t in asym_owner) == total_tiles
    assert sorted(g for tiles in asym_owner for g in tiles) == list(range(total_tiles))
    for g, (r, s) in enumerate(asym_map):
        assert asym_owner[r][s] == g
        if r == 0:
            assert s < 21

    # Overflow beyond (world_size - 1) * slots + body_slots must fall back cleanly to symmetric.
    full_owner, full_map, full_asym = _assign_distributed_tiles(
        200, world_size, wave_plan, audio_owner_rank=0
    )
    assert not full_asym
    assert [len(t) for t in full_owner] == [25] * 8
    assert sorted(g for tiles in full_owner for g in tiles) == list(range(200))
    for g, (r, s) in enumerate(full_map):
        assert full_owner[r][s] == g


def test_extract_kept_frames_single_and_split_ranges() -> None:
    """Verify _extract_kept_frames slices contiguous and split temporal ranges identically."""
    raw = torch.arange(2 * 3 * 10 * 2 * 2, dtype=torch.float32).reshape(2, 3, 10, 2, 2)
    single = _extract_kept_frames(raw, ((2, 6),))
    assert single.is_contiguous()
    torch.testing.assert_close(single, raw[:, :, 2:6], rtol=0, atol=0)

    split = _extract_kept_frames(raw, ((1, 4), (6, 9)))
    assert split.is_contiguous()
    torch.testing.assert_close(
        split, torch.cat([raw[:, :, 1:4], raw[:, :, 6:9]], dim=2), rtol=0, atol=0
    )


def test_vae_overlap_context_and_cleanup_lifecycle(monkeypatch) -> None:
    """Verify public audio_overlap_context, defer_audio_vae_clone, and cleanup hooks."""
    vae = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    torch.nn.Module.__init__(vae)

    with vae.audio_overlap_context(0, None) as state:
        assert isinstance(state, AudioOverlapState)
        assert not state.wave_event_recorded
        state.wave_event_recorded = True
    assert state.wave_event_recorded

    # Exception safety restores previous state cleanly.
    with pytest.raises(RuntimeError, match="boom"):
        with vae.audio_overlap_context(0, None):
            raise RuntimeError("boom")

    # Cleanup clears internal caches cleanly even on CPU.
    vae._vae_cg_cache = {"dummy": False}
    vae._vae_stitch_box_lut_cache = {"dummy": ()}
    vae.cleanup()
    assert vae._vae_cg_cache == {}
    assert vae._vae_stitch_box_lut_cache == {}

    # Audio VAE defer_audio_vae_clone controls static_out cloning in decode_audio_graphed.
    dummy_audio = torch.nn.Linear(4, 4)
    static_in = torch.zeros((2, 4, 3))
    static_out = torch.ones((2, 1, 6))

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    fake_graph = _FakeGraph()
    monkeypatch.setattr(
        vae_mod, "_ensure_audio_graph_entry", lambda *_a, **_k: (fake_graph, static_in, static_out)
    )
    denorm = torch.full((2, 4, 3), 2.5)
    cloned = decode_audio_graphed(dummy_audio, denorm)
    assert cloned is not static_out
    torch.testing.assert_close(cloned, static_out, rtol=0, atol=0)
    with defer_audio_vae_clone(dummy_audio):
        deferred = decode_audio_graphed(dummy_audio, denorm)
        assert deferred is static_out
    post = decode_audio_graphed(dummy_audio, denorm)
    assert post is not static_out
    assert fake_graph.replays == 3

    cleanup_vae_caches(vae)
    cleanup_vae_caches()
    cleanup_audio_vae_graphs(dummy_audio)
    cleanup_audio_vae_graphs()


def test_vanilla_dense_attention_valid_seq_len_trim_and_return_unpadded() -> None:
    """Verify H3DenseAttention VANILLA valid_seq_len maskless trimming on CPU."""
    config = DiffusionModelConfig(attention_metadata_state={})
    attn = H3DenseAttention(
        config, "VANILLA", num_heads=4, head_dim=16, layer_idx=0, sparse_params=None
    )
    assert attn.heads_first
    assert attn.supports_return_unpadded

    gen = torch.Generator().manual_seed(11)
    q = torch.randn((1, 4, 12, 16), generator=gen)
    k = torch.randn((1, 4, 12, 16), generator=gen)
    v = torch.randn((1, 4, 12, 16), generator=gen)
    # Poison trailing padded positions to prove trimmed SDPA never reads them.
    v[:, :, 9:, :] = 1e4

    expected_unpadded = F.scaled_dot_product_attention(
        q[:, :, :9, :], k[:, :, :9, :], v[:, :, :9, :], scale=attn.scale
    )
    actual_unpadded = attn.forward(
        q, k, v, valid_seq_len=9, discard_padded_queries=True, return_unpadded=True
    )
    assert actual_unpadded.shape == (1, 4, 9, 16)
    torch.testing.assert_close(actual_unpadded, expected_unpadded, rtol=1e-5, atol=1e-5)

    actual_padded = attn.forward(
        q, k, v, valid_seq_len=9, discard_padded_queries=True, return_unpadded=False
    )
    assert actual_padded.shape == (1, 4, 12, 16)
    torch.testing.assert_close(actual_padded[:, :, :9, :], expected_unpadded, rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(actual_padded[:, :, 9:, :]) == 0

    # valid_seq_len == 0 edge case.
    empty_unpadded = attn.forward(
        q, k, v, valid_seq_len=0, discard_padded_queries=True, return_unpadded=True
    )
    assert empty_unpadded.shape == (1, 4, 0, 16)
    zero_padded = attn.forward(
        q, k, v, valid_seq_len=0, discard_padded_queries=True, return_unpadded=False
    )
    assert zero_padded.shape == q.shape and torch.count_nonzero(zero_padded) == 0

    # Invalid valid_seq_len must raise ValueError.
    with pytest.raises(ValueError, match="valid_seq_len"):
        attn.forward(q, k, v, valid_seq_len=13, discard_padded_queries=True)


def test_plan_distributed_waves_asymmetric_single_wave_25() -> None:
    """Verify R2 Asymmetric Single-Wave (25,) plan for 196 tiles on 8 GPUs (Rank 0 = 21, 1..7 = 25)."""
    wave_plan = _plan_distributed_waves(slots=25, max_wave=25)
    assert wave_plan == (25,)

    owner, tile_map, use_asym = _assign_distributed_tiles(
        total_tiles=196, world_size=8, wave_plan=wave_plan, audio_owner_rank=0
    )
    assert use_asym
    assert [len(t) for t in owner] == [21, 25, 25, 25, 25, 25, 25, 25]
    assert sorted(g for tiles in owner for g in tiles) == list(range(196))
    for g, (r, s) in enumerate(tile_map):
        assert owner[r][s] == g
        if r == 0:
            assert s < 21

    # Symmetric single-wave (no audio owner): [25, 25, 25, 25, 24, 24, 24, 24].
    sym_owner, sym_map, sym_asym = _assign_distributed_tiles(
        total_tiles=196, world_size=8, wave_plan=wave_plan, audio_owner_rank=None
    )
    assert not sym_asym
    assert [len(t) for t in sym_owner] == [25, 25, 25, 25, 24, 24, 24, 24]
    assert sorted(g for tiles in sym_owner for g in tiles) == list(range(196))
    for g, (r, s) in enumerate(sym_map):
        assert sym_owner[r][s] == g
