# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the SM103 direct stores against the original TMA epilogue."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import launch_gb300


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not gen_fmha.gen_fmha_device_supported(torch.cuda.current_device()),
    reason="The staged generation kernels require SM103",
)
@torch.inference_mode()
def test_mxfp8_decode_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check dispatch, all output bytes, scale padding and counter reuse across graph replays."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import kernel_gb300 as kernels

    # Record each dispatch, including cache hits shared by different query counts.
    choices = []

    class RecordingCache(dict):
        def get(self, key, default=None):
            choices.append((key[1], key[-1]))
            return super().get(key, default)

    monkeypatch.setattr(launch_gb300, "_COMPILED", RecordingCache())
    fp8 = torch.float8_e4m3fn
    generator = torch.Generator(device="cuda").manual_seed(103)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator, dtype=torch.float32)

    # A mistaken load from row -1 reads a nonzero guard row instead of unowned memory.
    backing = torch.ones((4097, 512), device="cuda").to(fp8)
    bank = backing[1:]
    bank.copy_(randn(4096, 512))
    sinks = randn(64)
    angles = randn(64, 32)
    table = torch.stack((angles.cos(), angles.sin()), dim=1)
    counter = torch.empty(1, device="cuda", dtype=torch.uint32)
    # A 2048-entry physical stride must not change the logical SWA boundary.
    for tokens, width, expected, dynamic in (
        (257, 128, kernels.SparseMlaSwa128SM103, False),
        (511, 129, kernels.SparseMlaAttentionSM103V4, False),
        (512, 512, kernels.SparseMlaAttentionSM103V4, True),
        (513, 640, kernels.SparseMlaAttentionSM103V4, True),
    ):
        q = randn(tokens, 64, 512).to(fp8)
        indices = torch.randint(
            len(bank), (tokens, 2048), device="cuda", generator=generator, dtype=torch.int32
        )[:, :width]
        rows = torch.arange(tokens, device="cuda", dtype=torch.int32)
        lengths = rows % (width + 1)
        positions = rows % len(table)
        metadata = SimpleNamespace(
            gen_fmha_bank=(bank, 0),
            prepared_indices=indices,
            prepared_lens=lengths,
            prepared_counter=counter,
            mla_bmm1_scale=torch.tensor([0.0, 0.25], device="cuda"),
            mla_bmm2_scale=torch.tensor([0.75], device="cuda"),
        )
        shape = (8, tokens, 4096)
        out = torch.empty(shape, device="cuda", dtype=fp8)
        scales = torch.empty(
            8 * ((tokens + 127) // 128) * 128 * 128, device="cuda", dtype=torch.uint8
        )
        # This contiguous view permits TMA but excludes both 256-bit store kernels.
        ref = torch.empty(out.numel() + 16, device="cuda", dtype=fp8)[16:].view(shape)
        ref_scales = torch.empty_like(scales)

        def run(data: torch.Tensor, sf: torch.Tensor) -> None:
            gen_fmha.gen_sparse_attention(q, metadata, sinks, None, (data, sf, positions, table))

        if width == 129:
            # The last row of this view has no space for a complete 64-key tile.
            metadata.prepared_indices = torch.empty_strided(
                (tokens, width), (2048, 1), dtype=torch.int32, device="cuda"
            )
            with pytest.raises(ValueError, match="last padded tile"):
                run(out, scales)
            metadata.prepared_indices = indices
        choices.clear()
        counter.fill_(37)
        run(ref, ref_scales)
        assert counter.item() == 37
        run(out, scales)
        assert choices == [(kernels.SparseMlaAttentionGB300, False), (expected, dynamic)]
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), (tokens, width)
        assert torch.equal(scales, ref_scales), (tokens, width)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(out, scales)
        for step in range(2):
            lengths.fill_(width)
            lengths[:5] = rows[:5] * 32
            if step:
                lengths[5::2] = width // 2
                # Exercise zero rows inside full and partial gather groups on replay.
                indices[5::2, 3] = -1
                indices[6::2, -1] = -1
            positions.add_(1).remainder_(len(table))
            q.copy_(randn(*q.shape))
            run(ref, ref_scales)
            counter.fill_(37)
            scales.fill_(255)
            out.view(torch.uint8).fill_(255)
            graph.replay()
            assert counter.item() == (0 if dynamic else 37)
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), (tokens, width)
            assert torch.equal(scales, ref_scales), (tokens, width)
