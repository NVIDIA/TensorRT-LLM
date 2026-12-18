# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The window attention boundary against attention over explicit key spans.

On CUDA the boundary runs compiled FlexAttention; the GPU tests check it at the real Praxis-1 window
sizes against the dense SDPA reference and float32 attention over the key spans, and record what
each backend passes to the compiled FlexAttention.
"""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import (
    window_attention as window_attention_op,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import (
    dense_window_attention,
    window_attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import (
    CLEAN,
    GLOBAL,
    NOISED,
    WindowLayout,
)

CPU = torch.device("cpu")
# Encoder windows with a DROID-like grid (8 x 26 tokens per latent frame) and a YAM-like grid
# (8 x 39), 2 latent frames per chunk; globals are 4 registers, the anchor frame and 6 text tokens.
WINDOWS = {
    "droid_first_call": WindowLayout(
        num_global=4 + 208 + 6, frames=2, tokens_per_frame=208, chunk_frames=2
    ),
    "droid_later_call": WindowLayout(
        num_global=4 + 208 + 6, frames=4, tokens_per_frame=208, chunk_frames=2, num_clean_frames=2
    ),
    "yam_later_call": WindowLayout(
        num_global=4 + 312 + 6, frames=4, tokens_per_frame=312, chunk_frames=2, num_clean_frames=2
    ),
    "decoder_later_call": WindowLayout(num_global=4, frames=4, tokens_per_frame=64, chunk_frames=2),
}


def _key_spans(window: WindowLayout, kind: int, chunk: int) -> torch.Tensor:
    """Keys a query of ``kind`` in ``chunk`` reads: the global prefix plus chunk-causal spans."""
    tpf, chunk_tokens = window.tokens_per_frame, window.chunk_frames * window.tokens_per_frame
    clean_chunks = window.num_clean_frames // window.chunk_frames
    noised_start = window.num_global
    clean_start = noised_start + window.frames * tpf
    spans = [range(window.num_global)]
    if kind == NOISED:
        spans.append(range(clean_start, clean_start + min(chunk, clean_chunks) * chunk_tokens))
        start = noised_start + chunk * chunk_tokens
        spans.append(range(start, start + chunk_tokens))
    elif kind == CLEAN:
        spans.append(range(clean_start, clean_start + (chunk + 1) * chunk_tokens))
    return torch.tensor([i for span in spans for i in span])


def _span_attention(q, k, v, window: WindowLayout) -> torch.Tensor:
    """Float64 softmax attention of every query group over its key spans."""
    kinds, chunks = window.kinds_and_chunks(CPU)
    group = q.shape[1] // k.shape[1]
    q, k, v = (
        q.double(),
        k.double().repeat_interleave(group, 1),
        v.double().repeat_interleave(group, 1),
    )
    out = torch.empty_like(q)
    for kind in (GLOBAL, NOISED, CLEAN):
        for chunk in chunks[kinds == kind].unique().tolist():
            rows = ((kinds == kind) & (chunks == chunk)).nonzero()[:, 0]
            keys = _key_spans(window, kind, chunk)
            scores = q[:, :, rows] @ k[:, :, keys].transpose(-1, -2) / math.sqrt(q.shape[-1])
            out[:, :, rows] = scores.softmax(dim=-1) @ v[:, :, keys]
    return out


def _qkv(window: WindowLayout, *, heads: int, kv_heads: int, dim: int, dtype: torch.dtype):
    g = torch.Generator().manual_seed(window.num_tokens)
    shape = (1, heads, window.num_tokens, dim)
    q = torch.randn(shape, generator=g)
    k, v = (torch.randn(1, kv_heads, window.num_tokens, dim, generator=g) for _ in range(2))
    return q.to(dtype), k.to(dtype), v.to(dtype)


@pytest.mark.parametrize("name", list(WINDOWS))
def test_window_attention_matches_attention_over_key_spans(name):
    window = WINDOWS[name]
    q, k, v = _qkv(window, heads=4, kv_heads=2, dim=16, dtype=torch.float32)
    out = window_attention(q, k, v, window)
    assert out.shape == q.shape and out.dtype == torch.float32
    torch.testing.assert_close(out.double(), _span_attention(q, k, v, window), rtol=1e-5, atol=1e-5)


def test_window_attention_in_bfloat16():
    window = WINDOWS["droid_later_call"]
    q, k, v = _qkv(window, heads=4, kv_heads=2, dim=16, dtype=torch.bfloat16)
    out = window_attention(q, k, v, window)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.double(), _span_attention(q, k, v, window), rtol=2e-2, atol=2e-2)


def test_window_attention_rejects_a_sequence_of_another_layout():
    window = WINDOWS["droid_first_call"]
    q, k, v = _qkv(window, heads=2, kv_heads=1, dim=8, dtype=torch.float32)
    with pytest.raises(ValueError, match="queries for a window"):
        window_attention(q[:, :, 1:], k[:, :, 1:], v[:, :, 1:], window)


def test_the_cpu_reference_runs_on_sdpa_math(monkeypatch):
    """On CPU the reference runs SDPA's math kernel, not the CPU flash kernel (see its doc)."""
    window = WINDOWS["droid_first_call"]
    q, k, v = _qkv(window, heads=4, kv_heads=2, dim=16, dtype=torch.float32)
    sdpa = F.scaled_dot_product_attention
    enabled = []

    def record(*args, **kwargs):
        enabled.append(
            (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled())
        )
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(window_attention_op.F, "scaled_dot_product_attention", record)
    out = dense_window_attention(q, k, v, window)
    assert enabled == [(False, True)]
    torch.testing.assert_close(out.double(), _span_attention(q, k, v, window), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention path runs on CUDA")
@pytest.mark.parametrize("flex_backend", ["flash", "triton"])
def test_flex_block_mask_matches_the_dense_mask_on_cuda(flex_backend):
    window = WINDOWS["yam_later_call"]
    q, k, v = _qkv(window, heads=24, kv_heads=8, dim=128, dtype=torch.bfloat16)
    out = window_attention(q.cuda(), k.cuda(), v.cuda(), window, flex_backend=flex_backend)
    torch.testing.assert_close(
        out.double().cpu(), _span_attention(q, k, v, window), rtol=2e-2, atol=2e-2
    )


def _praxis_window(tokens_per_frame: int, *, chunks: int, decoder: bool) -> WindowLayout:
    """A window of ``chunks`` noised chunks of 6 latent frames, as one Praxis-1 call sees it.

    The encoder's global prefix is 4 registers, the anchor frame and 24 text tokens, and a later
    call has a clean copy of its first chunk; the decoder's prefix is the 4 registers.
    """
    if decoder:
        return WindowLayout(
            num_global=4, frames=6 * chunks, tokens_per_frame=tokens_per_frame, chunk_frames=6
        )
    return WindowLayout(
        num_global=4 + tokens_per_frame + 24,
        frames=6 * chunks,
        tokens_per_frame=tokens_per_frame,
        chunk_frames=6,
        num_clean_frames=6 * (chunks - 1),
    )


# Tokens per latent frame: DROID 8 x 26 in the encoder and 16 x 52 in the decoder; YAM 8 x 39 and
# 16 x 78. A first call denoises one chunk, a later call two.
PRAXIS_WINDOWS = {
    f"{rig}_{tower}_{call}_call": _praxis_window(
        tokens * (4 if tower == "decoder" else 1), chunks=chunks, decoder=tower == "decoder"
    )
    for rig, tokens in (("droid", 8 * 26), ("yam", 8 * 39))
    for tower in ("encoder", "decoder")
    for call, chunks in (("first", 1), ("later", 2))
}
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention runs on CUDA")


def _cuda_qkv(window: WindowLayout, *, heads: int = 24, kv_heads: int = 8, dim: int = 128):
    g = torch.Generator(device="cuda").manual_seed(window.num_tokens)

    def randn(h: int) -> torch.Tensor:
        shape = (1, h, window.num_tokens, dim)
        return torch.randn(shape, generator=g, device="cuda", dtype=torch.bfloat16)

    return randn(heads), randn(kv_heads), randn(kv_heads)


def _span_attention_fp32(q, k, v, window: WindowLayout, rows_per_step: int = 2048) -> torch.Tensor:
    """Float32 softmax attention of every query group over its key spans, on the GPU."""
    kinds, chunks = window.kinds_and_chunks(CPU)
    group = q.shape[1] // k.shape[1]
    q, k, v = (
        q.float(),
        k.float().repeat_interleave(group, 1),
        v.float().repeat_interleave(group, 1),
    )
    out = torch.empty_like(q)
    with sdpa_kernel(SDPBackend.MATH):
        for kind in (GLOBAL, NOISED, CLEAN):
            for chunk in chunks[kinds == kind].unique().tolist():
                rows = ((kinds == kind) & (chunks == chunk)).nonzero()[:, 0].to(q.device)
                keys = _key_spans(window, kind, chunk).to(q.device)
                for step in rows.split(rows_per_step):
                    out[:, :, step] = F.scaled_dot_product_attention(
                        q[:, :, step], k[:, :, keys], v[:, :, keys]
                    )
    return out


def _assert_bf16_attention_close(out: torch.Tensor, expected: torch.Tensor) -> None:
    assert out.dtype == torch.bfloat16 and out.shape == expected.shape
    rel_l2 = ((out.float() - expected).norm() / expected.norm()).item()
    assert rel_l2 < 1e-2, f"rel-L2 {rel_l2:.3e}"
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


# What window_attention passes to the compiled FlexAttention per GPU major and backend: the kernel
# options (None for the default Triton kernel) and the (query, key) block sizes of the block mask.
# SM120 has no CuTe flash kernel for the block mask, so both backends run the default kernel.
COMPILED_CALLS = {
    10: {"flash": ({"BACKEND": "FLASH"}, (256, 128)), "triton": (None, (128, 128))},
    12: {"flash": (None, (128, 128)), "triton": (None, (128, 128))},
}
GPU_MAJOR = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None
# The window that runs both backends; the other windows run the default one.
BACKEND_WINDOW = "yam_encoder_later_call"


@needs_cuda
@pytest.mark.parametrize("name", [name for name in PRAXIS_WINDOWS if name != BACKEND_WINDOW])
def test_flex_attention_matches_the_references_on_praxis_windows(name):
    """Compiled FlexAttention and the dense SDPA reference at the real window sizes."""
    window = PRAXIS_WINDOWS[name]
    q, k, v = _cuda_qkv(window)
    expected = _span_attention_fp32(q, k, v, window)
    _assert_bf16_attention_close(window_attention(q, k, v, window), expected)
    _assert_bf16_attention_close(dense_window_attention(q, k, v, window), expected)


@needs_cuda
def test_each_backend_compiles_its_kernel_on_the_yam_later_window(monkeypatch):
    """Both backends and the dense reference against one float32 reference.

    The test records what each backend passes to the compiled FlexAttention: its kernel options
    and the block sizes of its block mask.
    """
    if GPU_MAJOR == 10:
        # The flash backend needs flash_attn.cute, which the B200 CI image provides (see
        # test_fa4_cutlass_compatibility.py): a missing provider fails here instead of falling back.
        assert window_attention_op._upstream_fa4_available(), "flash_attn.cute does not import"
    compiled = window_attention_op._compiled_flex_attention()
    calls = []

    def recording(*args, block_mask, kernel_options, **kwargs):
        calls.append((kernel_options, block_mask.BLOCK_SIZE))
        return compiled(*args, block_mask=block_mask, kernel_options=kernel_options, **kwargs)

    monkeypatch.setattr(window_attention_op, "_compiled_flex_attention", lambda: recording)
    window = PRAXIS_WINDOWS[BACKEND_WINDOW]
    q, k, v = _cuda_qkv(window)
    expected = _span_attention_fp32(q, k, v, window)
    _assert_bf16_attention_close(dense_window_attention(q, k, v, window), expected)
    for backend in ("flash", "triton"):
        calls.clear()
        out = window_attention(q, k, v, window, flex_backend=backend)
        _assert_bf16_attention_close(out, expected)
        if GPU_MAJOR in COMPILED_CALLS:
            assert calls == [COMPILED_CALLS[GPU_MAJOR][backend]], backend


@pytest.mark.parametrize(
    "major, fa4, backend, expected",
    [
        (10, True, "flash", ({"BACKEND": "FLASH"}, 256)),
        (10, False, "flash", (None, 128)),
        (10, True, "triton", (None, 128)),
        (12, True, "flash", (None, 128)),
    ],
    ids=["sm100_flash", "sm100_flash_without_fa4", "sm100_triton", "sm120_flash"],
)
def test_kernel_options_by_architecture_and_flash_provider(
    monkeypatch, major, fa4, backend, expected
):
    """The flash backend falls back to the default kernel where flash_attn.cute does not import."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (major, 0))
    monkeypatch.setattr(window_attention_op, "_upstream_fa4_available", lambda: fa4)
    options = window_attention_op._flex_kernel_options(backend, CPU)
    assert (options, window_attention_op._q_block_size(options, CPU)) == expected
