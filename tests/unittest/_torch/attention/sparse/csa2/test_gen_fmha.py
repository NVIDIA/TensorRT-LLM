# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the SM103 direct stores against the original TMA epilogue."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import launch_gb300

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not gen_fmha.gen_fmha_device_supported(torch.cuda.current_device()),
    reason="The staged generation kernels require SM103",
)


@pytest.mark.parametrize(
    ("argument", "shape", "stride", "dtype", "device"),
    [
        ("indices", (512, 192), (384, 2), torch.int32, "cuda"),
        ("indices", (512, 192), (193, 1), torch.int32, "cuda"),
        ("indices", (512, 0), (192, 1), torch.int32, "cuda"),
        ("indices", (512, 193), (192, 1), torch.int32, "cuda"),
        ("indices", (512, 704), (704, 1), torch.int32, "cuda"),
        ("lengths", (512, 1), (1, 1), torch.int32, "cuda"),
        ("lengths", (512,), (2,), torch.int32, "cuda"),
        ("work_counter", (1,), (1,), torch.int64, "cuda"),
        ("work_counter", (2,), (1,), torch.uint32, "cuda"),
        ("work_counter", (1,), (1,), torch.uint32, "cpu"),
    ],
)
def test_invalid_decode_inputs(monkeypatch, argument, shape, stride, dtype, device) -> None:
    """Reject invalid layouts and counters before the first dynamic launch."""
    # A missing check must fail the test without launching a kernel on invalid pointers.
    monkeypatch.setattr(launch_gb300, "_COMPILED", Mock())
    inputs = dict(
        indices=torch.empty((512, 192), dtype=torch.int32, device="cuda"),
        lengths=torch.empty(512, dtype=torch.int32, device="cuda"),
        work_counter=torch.empty(1, dtype=torch.uint32, device="cuda"),
    )
    inputs[argument] = torch.empty_strided(shape, stride, dtype=dtype, device=device)
    fp8 = torch.float8_e4m3fn
    q = torch.empty((512, 64, 512), dtype=fp8, device="cuda")
    scale = torch.ones(1, device="cuda")
    with pytest.raises(ValueError, match=argument):
        launch_gb300.sparse_mla_attention_gb300(
            q=q,
            bank_ptr=q.data_ptr(),
            sinks=torch.empty(64, device="cuda"),
            scale=scale,
            vscale=scale,
            out=None,
            epi="rope_mxfp8",
            positions=torch.empty(512, dtype=torch.int32, device="cuda"),
            rope_table=torch.empty((1, 2, 32), dtype=torch.float32, device="cuda"),
            out_fp8=torch.empty((8, 512, 4096), dtype=fp8, device="cuda"),
            out_scale=torch.empty(8 * 512 * 128, dtype=torch.uint8, device="cuda"),
            **inputs,
        )


# A stalled CUDA call can block the main thread during replay or counter readback.
@pytest.mark.timeout(120, method="thread")
@torch.inference_mode()
def test_mxfp8_decode_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check dispatch, all output bytes, scale padding and counter reuse across graph replays."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import kernel_gb300 as kernels
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    # Exercise CuTe even on builds that include the native exact-softmax kernel.
    monkeypatch.setattr(gen_fmha, "_gen_fmha_sm103_op_supported", lambda _device: False)
    # Record each dispatch, including cache hits shared by different query counts.
    choices = []

    class RecordingCache(dict):
        def get(self, key, default=None):
            choices.append((key[1], key[-1]))
            return super().get(key, default)

    monkeypatch.setattr(launch_gb300, "_COMPILED", RecordingCache())
    fp8 = torch.float8_e4m3fn
    generator = torch.Generator(device="cuda").manual_seed(103)

    def randn(*dims: int) -> torch.Tensor:
        return torch.randn(dims, device="cuda", generator=generator, dtype=torch.float32)

    # A mistaken load from row -1 reads a nonzero guard row instead of unowned memory.
    backing = torch.ones((4097, 512), device="cuda").to(fp8)
    bank = backing[1:]
    bank.copy_(randn(4096, 512))
    sinks = randn(64)
    angles = randn(64, 32)
    table = torch.stack((angles.cos(), angles.sin()), dim=1)
    score_scale = 0.25
    counter = torch.empty(1, device="cuda", dtype=torch.uint32)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    # At least one CTA must claim more than two full rings of tokens.
    ring_tokens = 32 * sms + 1
    # A 2048-entry physical stride must not change the logical SWA boundary.
    for tokens, width, expected, dynamic in (
        (2 * sms + 1, 128, kernels.SparseMlaSwa128SM103, False),
        (511, 129, kernels.SparseMlaGlobalSM103, False),
        (512, 512, kernels.SparseMlaGlobalSM103, True),
        (ring_tokens, 640, kernels.SparseMlaGlobalSM103, True),
        (513, 640, kernels.SparseMlaGlobalSM103, True),
    ):
        if tokens == ring_tokens:
            # Keep each token short and reuse a query to bound the memory cost.
            q = randn(1, 64, 512).to(fp8).expand(tokens, -1, -1).contiguous()
        else:
            q = randn(tokens, 64, 512).to(fp8)
        indices = torch.randint(
            len(bank), (tokens, 2048), device="cuda", generator=generator, dtype=torch.int32
        )[:, :width]
        rows = torch.arange(tokens, device="cuda", dtype=torch.int32)
        lengths = rows % (65 if tokens == ring_tokens else width + 1)
        positions = rows % len(table)
        metadata = SimpleNamespace(
            gen_fmha_bank=(bank, 0),
            prepared_indices=indices,
            prepared_lens=lengths,
            prepared_counter=counter,
            mla_bmm1_scale=torch.tensor([0.0, score_scale], device="cuda"),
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

        candidate_indices = indices
        if width == 129:
            # The final row ends at column 129. Exercise both a short list and
            # a full list on replay, always using padded storage for the reference.
            candidate_indices = torch.empty_strided(
                (tokens, width), (2048, 1), dtype=torch.int32, device="cuda"
            ).copy_(indices)
            lengths[-1] = 120
            bf16 = torch.empty_like(q, dtype=torch.bfloat16)
            expected_bf16 = torch.empty_like(bf16)
            gen_fmha.gen_sparse_attention(q, metadata, sinks, expected_bf16)
            metadata.prepared_indices = candidate_indices
            with patch.object(torch.nn.functional, "pad", wraps=torch.nn.functional.pad) as pad:
                gen_fmha.gen_sparse_attention(q, metadata, sinks, bf16)
                pad.assert_called_once()
                assert pad.call_args.args[1] == (0, 63)
            assert torch.equal(bf16, expected_bf16)

        def run(data: torch.Tensor, sf: torch.Tensor) -> None:
            metadata.prepared_indices = indices if data is ref else candidate_indices
            gen_fmha.gen_sparse_attention(q, metadata, sinks, None, (data, sf, positions, table))

        choices.clear()
        counter.fill_(37)
        run(ref, ref_scales)
        assert counter.item() == 37
        if dynamic:
            counter.zero_()
        run(out, scales)
        assert choices == [(kernels.SparseMlaAttentionGB300, False), (expected, dynamic)]
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), (tokens, width)
        assert torch.equal(scales, ref_scales), (tokens, width)
        if tokens == 512:
            metadata.prepared_counter = None
            out.view(torch.uint8).fill_(255)
            scales.fill_(255)
            run(out, scales)
            assert choices[-1] == (kernels.SparseMlaGlobalSM103, False)
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
            assert torch.equal(scales, ref_scales)
            metadata.prepared_counter = counter

        if tokens == ring_tokens:
            assert counter.item() == 0
            continue

        graph = torch.cuda.CUDAGraph()
        with patch.object(counter, "zero_", wraps=counter.zero_) as reset:
            with torch.cuda.graph(graph):
                if tokens == 512:
                    # Standalone launches must capture their own counter reset.
                    launch_gb300.sparse_mla_attention_gb300(
                        q,
                        bank.data_ptr(),
                        indices,
                        lengths,
                        sinks,
                        metadata.mla_bmm1_scale[1:],
                        metadata.mla_bmm2_scale,
                        None,
                        epi="rope_mxfp8",
                        positions=positions,
                        rope_table=table,
                        out_fp8=out,
                        out_scale=scales,
                        pdl=TRTLLM_ENABLE_PDL,
                        work_counter=counter,
                    )
                else:
                    if dynamic:
                        # Bank staging writes zero on every replay.
                        counter.fill_(0)
                    run(out, scales)
            assert choices[-1] == (expected, dynamic)
            assert reset.call_count == int(tokens == 512)
        for step in range(3 if width == 640 else 2):
            lengths.fill_(width)
            lengths[:5] = rows[:5] * 32
            if step == 1:
                lengths[5::2] = width // 2
                # Exercise zero rows inside full and partial gather groups on replay.
                indices[5::2, 3] = -1
                indices[6::2, -1] = -1
                if candidate_indices is not indices:
                    candidate_indices.copy_(indices)
            positions.add_(1).remainder_(len(table))
            if step == 2:
                # The kernel visits tiles 1, 2, 0, 3, 4 first. Only the first 32 Q components
                # contribute to QK. Scores 0, 8 and 16 force zero, one or two rescales.
                assert 32 * score_scale > kernels.RESCALE_LOG2
                q.zero_()
                q[:, :, :32].fill_(1)
                bank[:3, :32].copy_(torch.arange(3, device="cuda", dtype=torch.float32)[:, None])
                indices.zero_()
                indices[1::3, :64] = 1
                indices[2::3, :64] = 1
                indices[2::3, 256:320] = 2
                lengths.fill_(width)
            else:
                q.copy_(randn(*q.shape))
            run(ref, ref_scales)
            counter.fill_(37)
            scales.fill_(255)
            out.view(torch.uint8).fill_(255)
            graph.replay()
            assert counter.item() == (0 if dynamic else 37)
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), (tokens, width)
            assert torch.equal(scales, ref_scales), (tokens, width)
