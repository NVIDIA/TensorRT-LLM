# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU parity test for ``_slice_stats_1cta_kernel`` against ``_slice_stats_kernel``.

Exercises the ``total >= 512`` single-CTA path with finite temperature rows, rows whose earlier
or later chunks are all ``-inf`` (masked/padded logits), all-``-inf`` rows, and greedy rows
(including ties, ``-inf``, and ``NaN``).
"""

import pytest
import torch
import triton

from tensorrt_llm._torch.speculative.group_sharded_sampling import (
    _BLOCK,
    _NO_INDEX,
    GREEDY_TEMPERATURE_THRESHOLD,
    _slice_stats_1cta_kernel,
    _slice_stats_kernel,
)


def _pack_params(temperatures: list[float], device: torch.device) -> torch.Tensor:
    n = len(temperatures)
    t_f32 = torch.tensor(temperatures, dtype=torch.float32, device=device)
    t_bits = t_f32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    params = torch.zeros((n, 3), dtype=torch.int64, device=device)
    params[:, 0] = t_bits
    return params.reshape(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_slice_stats_1cta_matches_slice_stats_with_masked_chunks():
    device = torch.device("cuda")
    total = 512
    local_vocab = 3 * _BLOCK + 77
    vocab_offset = 1024
    num_chunks = triton.cdiv(local_vocab, _BLOCK)
    chunks_pad = triton.next_power_of_2(num_chunks)
    nranks = 2
    rank = 0

    gen = torch.Generator(device=device).manual_seed(2026)
    logits = torch.randn((total, local_vocab), dtype=torch.bfloat16, device=device, generator=gen)

    # Row buckets covering all finite/masked/greedy corner cases at total >= 512:
    #   [0..127]:   finite sampled rows (T=1.0 and T=0.7)
    #   [128..191]: chunk 0 all -inf, remaining chunks finite (earlier masked chunk)
    #   [192..255]: chunks 0 and 1 all -inf, later chunks finite (multi-chunk leading mask)
    #   [256..319]: middle/final chunks all -inf, earlier chunks finite
    #   [320..351]: all chunks -inf (fully masked sampled row)
    #   [352..511]: greedy rows (T=0.0), including leading -inf, exact ties, all -inf, and NaN
    logits[128:192, :_BLOCK] = float("-inf")
    logits[192:256, : 2 * _BLOCK] = float("-inf")
    logits[256:288, _BLOCK : 2 * _BLOCK] = float("-inf")
    logits[288:320, 2 * _BLOCK :] = float("-inf")
    logits[320:352, :] = float("-inf")

    logits[352:400, :_BLOCK] = float("-inf")
    logits[400:432, :] = 1.5  # exact tie across all chunks
    logits[432:464, :] = float("-inf")
    logits[464:480, _BLOCK + 13] = float("nan")
    logits[464:480, 2 * _BLOCK + 1] = float("nan")  # the first NaN wins across chunks
    logits[480:496, 2 * _BLOCK + 5] = float("nan")
    logits[480:496, :_BLOCK] = float("-inf")

    temperatures = [(1.0 if r % 2 == 0 else 0.7) if r < 352 else 0.0 for r in range(total)]
    params = _pack_params(temperatures, device)
    calls = torch.tensor([7], dtype=torch.int64, device=device)

    # Reference multi-CTA _slice_stats_kernel
    part_a_ref = torch.empty((total, num_chunks), dtype=torch.float32, device=device)
    part_b_ref = torch.empty((total, num_chunks), dtype=torch.int32, device=device)
    tickets = torch.zeros((total,), dtype=torch.int32, device=device)
    peer0_ref = torch.zeros((nranks, total, 2), dtype=torch.int64, device=device)
    peer1_ref = torch.zeros((nranks, total, 2), dtype=torch.int64, device=device)
    peers_ref = torch.tensor(
        [peer0_ref.data_ptr(), peer1_ref.data_ptr()], dtype=torch.int64, device=device
    )
    _slice_stats_kernel[(total, num_chunks)](
        logits,
        logits.stride(0),
        params,
        part_a_ref,
        part_b_ref,
        tickets,
        calls,
        peers_ref,
        0,
        total,
        local_vocab,
        vocab_offset,
        num_chunks,
        rank,
        GREEDY_TEMPERATURE_THRESHOLD,
        NRANKS=nranks,
        BLOCK=_BLOCK,
        CHUNKS_PAD=chunks_pad,
        NO_INDEX=_NO_INDEX,
    )

    # Single-CTA _slice_stats_1cta_kernel (used for total >= 512)
    part_a_1cta = torch.empty((total, num_chunks), dtype=torch.float32, device=device)
    part_b_1cta = torch.empty((total, num_chunks), dtype=torch.int32, device=device)
    peer0_1cta = torch.zeros((nranks, total, 2), dtype=torch.int64, device=device)
    peer1_1cta = torch.zeros((nranks, total, 2), dtype=torch.int64, device=device)
    peers_1cta = torch.tensor(
        [peer0_1cta.data_ptr(), peer1_1cta.data_ptr()], dtype=torch.int64, device=device
    )
    _slice_stats_1cta_kernel[(total,)](
        logits,
        logits.stride(0),
        params,
        part_a_1cta,
        part_b_1cta,
        calls,
        peers_1cta,
        0,
        total,
        local_vocab,
        vocab_offset,
        num_chunks,
        rank,
        GREEDY_TEMPERATURE_THRESHOLD,
        NRANKS=nranks,
        BLOCK=_BLOCK,
        NO_INDEX=_NO_INDEX,
        num_warps=4,
    )
    torch.cuda.synchronize()

    # Both peers must receive identical entries.
    assert torch.equal(peer0_1cta, peer1_1cta)
    assert torch.equal(peer0_ref, peer1_ref)

    # Verify call tag on every published row.
    expected_tag = 7
    assert torch.all((peer0_1cta[rank, :, 0] >> 32) == expected_tag)
    assert torch.all((peer0_1cta[rank, :, 1] >> 32) == expected_tag)

    # Sampled rows [0..351]: decode (top, mass) and compare against _slice_stats_kernel.
    ref_top = (peer0_ref[rank, :352, 0] & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    ref_mass = (peer0_ref[rank, :352, 1] & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    got_top = (peer0_1cta[rank, :352, 0] & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    got_mass = (peer0_1cta[rank, :352, 1] & 0xFFFFFFFF).to(torch.int32).view(torch.float32)

    # Finite & partially-masked rows [0..319] must have finite top and strictly positive finite mass
    # (no -inf - (-inf) = NaN poisoning from earlier masked chunks).
    assert torch.all(torch.isfinite(got_top[:320]))
    assert torch.all(torch.isfinite(got_mass[:320])) and torch.all(got_mass[:320] > 0)
    assert torch.equal(got_top[:320], ref_top[:320])
    assert torch.allclose(got_mass[:320], ref_mass[:320], rtol=1e-5, atol=1e-5)

    # Fully masked rows [320..351]: top == -inf and mass == 0.0 (no NaN).
    assert torch.all(got_top[320:352] == float("-inf"))
    assert torch.all(got_mass[320:352] == 0.0)
    assert torch.equal(got_top[320:352], ref_top[320:352])
    assert torch.equal(got_mass[320:352], ref_mass[320:352])

    # Per-chunk partial tables match for all sampled rows (consumed by _select_kernel).
    assert torch.equal(part_a_1cta[:352], part_a_ref[:352])
    assert torch.allclose(
        part_b_1cta[:352].view(torch.float32),
        part_b_ref[:352].view(torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    # Greedy rows [352..511]: bitwise identical (value bits and argmax token index).
    assert torch.equal(peer0_1cta[rank, 352:, :], peer0_ref[rank, 352:, :])
