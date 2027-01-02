# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u2_sequence_sharder_uneven_gather(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components import (
        sequence_sharder as seq_sharder_mod,
    )

    vgm = VisualGenMapping(world_size=2, rank=rank, tp_size=1, ulysses_size=2)
    sharder = seq_sharder_mod.H3SequenceSharder(vgm, num_attention_heads=56)
    full_seq = torch.arange(1 * 17 * 8, device=device, dtype=torch.bfloat16).view(1, 17, 8)
    token_counts = (10, 7)
    local_slice = full_seq[:, :10] if rank == 0 else full_seq[:, 10:]
    gathered_seq = sharder.gather(local_slice, dim=1, unpad_to=17, token_counts=token_counts)
    torch.testing.assert_close(gathered_seq, full_seq, rtol=0, atol=0)
    dist.barrier()


def _check_u2_vae_ce_p2p_ring(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components.tiled_vae import (
        _get_vae_ce_pool,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            vae_pool = _get_vae_ce_pool(group, device)
            clip_shape = (1, 3, 4, 16, 16)
            clip_nbytes = int(torch.empty(clip_shape, dtype=torch.float16).nbytes)
            assert vae_pool.ensure_capacity(clip_nbytes)
            for clip_idx in range(3):
                slot = clip_idx & 1
                gen_c = torch.Generator().manual_seed(100 + clip_idx)
                ref_clip = torch.randn(clip_shape, generator=gen_c).to(
                    device=device, dtype=torch.float16
                )
                if rank == 1:
                    if vae_pool._r1_slot_needs_free_sig[slot]:
                        with torch.cuda.stream(vae_pool.ce_stream):
                            vae_pool.wait_signal(vae_pool.free_channel(slot))
                    vae_pool.ce_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(vae_pool.ce_stream):
                        vae_pool.push_clip_async(slot, ref_clip.contiguous(), clip_nbytes)
                        vae_pool.put_signal(vae_pool.data_channel(slot))
                    vae_pool._r1_slot_needs_free_sig[slot] = True
                else:
                    vae_pool.wait_signal(vae_pool.data_channel(slot))
                    recv_clip = vae_pool.local_slot_view(slot, clip_shape, torch.float16).clone()
                    vae_pool.put_signal(vae_pool.free_channel(slot))
                    torch.testing.assert_close(recv_clip, ref_clip, rtol=0, atol=0)
            torch.cuda.synchronize(device)
            dist.barrier()
    finally:
        state.cleanup()


@pytest.mark.no_xdist
def test_u2_sequence_sharder_uneven_gather() -> None:
    run_sm100_ranks(2, _check_u2_sequence_sharder_uneven_gather)


@pytest.mark.no_xdist
def test_u2_vae_ce_p2p_ring() -> None:
    run_sm100_ranks(2, _check_u2_vae_ce_p2p_ring)
