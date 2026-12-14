# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLA Triton kernels whose element offsets pass 2**31.

The kernels place each sequence, batch element or row by multiplying a token, chunk or row
index by a head or feature stride. With 64 value heads and K = V = 128, the rows of `v`, `w`,
`u` and `o` pass element 2**31 at token 262,144 and the chunk states in `h` at chunk 2048;
`q` and `k`, with 16 heads, stay below it until token 1,048,576. Each case puts the inputs it
checks past such a point and compares them with the same inputs run where their offsets are
small: alone, or against a PyTorch reference.

Every case needs its peak memory free on the device, measured on the current kernels and
given in GiB next to it, and skips otherwise.
"""

import gc

import pytest
import torch

from tensorrt_llm._torch.modules.fla.chunk import chunk_gated_delta_rule
from tensorrt_llm._torch.modules.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from tensorrt_llm._torch.modules.fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from tensorrt_llm._torch.modules.fla.cumsum import chunk_local_cumsum
from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update
from tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from tensorrt_llm._torch.modules.fla.l2norm import l2norm_fwd
from tensorrt_llm._torch.modules.fla.layernorm_gated import _layer_norm_fwd
from tensorrt_llm._torch.modules.fla.solve_tril import solve_tril

NUM_K_HEADS, NUM_V_HEADS, HEAD_DIM, CHUNK = 16, 64, 128, 64
TAIL = 100

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
        reason="BF16 Triton kernels require CUDA compute capability >= 8.0",
    ),
    # Each case checks device-wide free memory before it allocates.
    pytest.mark.no_xdist,
]


@pytest.fixture(autouse=True)
def _release_device_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _require_free_gib(gib: int) -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free device memory")


def _gen():
    return torch.Generator(device="cuda").manual_seed(2026)


def _randn(gen, *shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", generator=gen, dtype=dtype)


def _unit(gen, *shape):
    x = _randn(gen, *shape)
    return x / x.norm(dim=-1, keepdim=True)


def _operands(total: int, quiet_prefix: int = 0):
    """Unit-norm q/k, negative log gates and sigmoid beta; the first `quiet_prefix`
    tokens have zero k, v and g, so they leave a zero state unchanged."""
    gen = _gen()
    q = _unit(gen, 1, total, NUM_K_HEADS, HEAD_DIM)
    k = _unit(gen, 1, total, NUM_K_HEADS, HEAD_DIM)
    v = _randn(gen, 1, total, NUM_V_HEADS, HEAD_DIM)
    g = -torch.nn.functional.softplus(
        torch.randn(1, total, NUM_V_HEADS, device="cuda", generator=gen) - 3
    )
    beta = torch.randn(1, total, NUM_V_HEADS, device="cuda", generator=gen).sigmoid()
    k[:, :quiet_prefix] = 0
    v[:, :quiet_prefix] = 0
    g[:, :quiet_prefix] = 0
    return q, k, v, g, beta


@pytest.mark.parametrize(
    "layout, prefix_chunks, gib",
    [
        ("second_sequence", 2048, 17),
        ("one_sequence", 2048, 17),
        ("no_cu_seqlens", 2048, 17),
        ("second_sequence", 4096, 33),
        ("batch", 4096, 35),
    ],
    ids=lambda x: str(x) if isinstance(x, str) or x > 64 else f"{x}GiB",
)
@torch.inference_mode()
def test_chunk_gated_delta_rule_past_int32_offsets(layout: str, prefix_chunks: int, gib: int):
    """`second_sequence`: the tail is a second packed sequence that starts after
    `prefix_chunks` full chunks. `one_sequence`: the tail ends one sequence whose first
    `prefix_chunks` chunks leave its zero state unchanged. `no_cu_seqlens`: the same
    sequence as `one_sequence`, run as a batch of one. `batch`: the tail is the last
    element of a batch of 512-token sequences that starts after `prefix_chunks` chunks."""
    _require_free_gib(gib)
    prefix = prefix_chunks * CHUNK
    tail_len = 8 * CHUNK if layout == "batch" else TAIL
    total = prefix + tail_len
    quiet = prefix if layout in ("one_sequence", "no_cu_seqlens") else 0
    q, k, v, g, beta = _operands(total, quiet_prefix=quiet)
    tail = slice(prefix, total)
    ref_q, ref_k, ref_v, ref_g, ref_beta = (x[:, tail] for x in (q, k, v, g, beta))
    cu_seqlens = ref_cu_seqlens = None
    if layout == "batch":
        q, k, v, g, beta = (x.view(-1, tail_len, *x.shape[2:]) for x in (q, k, v, g, beta))
    elif layout != "no_cu_seqlens":
        bounds = [0, prefix, total] if layout == "second_sequence" else [0, total]
        cu_seqlens = torch.tensor(bounds, dtype=torch.long, device="cuda")
        ref_cu_seqlens = torch.tensor([0, tail_len], dtype=torch.long, device="cuda")

    ref_o, ref_state = chunk_gated_delta_rule(
        ref_q,
        ref_k,
        ref_v,
        ref_g,
        ref_beta,
        output_final_state=True,
        cu_seqlens=ref_cu_seqlens,
    )
    o, state = chunk_gated_delta_rule(
        q, k, v, g, beta, output_final_state=True, cu_seqlens=cu_seqlens
    )

    o = o[-1:] if layout == "batch" else o[:, tail]
    torch.testing.assert_close(o, ref_o, rtol=0, atol=0)
    torch.testing.assert_close(state[-1:], ref_state, rtol=0, atol=0)


@torch.inference_mode()
def test_chunk_states_of_late_sequences():
    """With K = V = 256, the initial, chunk and final states of sequence-head 32,768 and later
    start past element 2**31. The grid has at most 65,535 sequence-heads, so with K = V = 128
    these offsets stay below 2**31."""
    _require_free_gib(22)
    num_seqs, seq_len, dim = 513, 16, 256
    total = num_seqs * seq_len
    gen = _gen()
    k = _unit(gen, 1, total, NUM_K_HEADS, dim)
    w = _randn(gen, 1, total, NUM_V_HEADS, dim).mul_(0.05)
    u = _randn(gen, 1, total, NUM_V_HEADS, dim)
    # Each sequence is one chunk, so its gate is the cumulative log decay within it.
    g = -torch.rand(1, num_seqs, seq_len, NUM_V_HEADS, device="cuda", generator=gen).mul_(0.05)
    g = g.cumsum(2).view(1, total, NUM_V_HEADS)
    h0 = _randn(gen, num_seqs, NUM_V_HEADS, dim, dim, dtype=torch.float32).mul_(0.1)
    cu_seqlens = torch.arange(0, total + 1, seq_len, dtype=torch.long, device="cuda")

    h, v_new, ht = chunk_gated_delta_rule_fwd_h(
        k, w, u, g=g, initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens
    )
    last = slice(total - seq_len, total)
    ref_h, ref_v_new, ref_ht = chunk_gated_delta_rule_fwd_h(
        k[:, last],
        w[:, last],
        u[:, last],
        g=g[:, last],
        initial_state=h0[-1:].clone(),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.long, device="cuda"),
    )

    # Each sequence is one chunk, so its chunk state is the last in `h`.
    torch.testing.assert_close(h[:, -1:], ref_h, rtol=0, atol=0)
    torch.testing.assert_close(v_new[:, last], ref_v_new, rtol=0, atol=0)
    torch.testing.assert_close(ht[-1:], ref_ht, rtol=0, atol=0)


@torch.inference_mode()
def test_chunk_scaled_dot_kkt_late_batch_element():
    """The last of 513 sequences of 1024 tokens starts at token 524,288, where its rows of
    A start at element 2**31 (64 heads * 64 columns)."""
    _require_free_gib(11)
    batch, seq_len = 513, 1024
    gen = _gen()
    k = _unit(gen, batch, seq_len, NUM_K_HEADS, HEAD_DIM)
    beta = torch.rand(batch, seq_len, NUM_V_HEADS, device="cuda", generator=gen)
    g = -torch.rand(batch, seq_len, NUM_V_HEADS, device="cuda", generator=gen).mul_(0.05)
    g = chunk_local_cumsum(g, chunk_size=CHUNK)

    A = chunk_scaled_dot_kkt_fwd(k, beta, g)
    ref = chunk_scaled_dot_kkt_fwd(k[-1:], beta[-1:], g[-1:])

    torch.testing.assert_close(A[-1:], ref, rtol=0, atol=0)


def _strictly_lower_chunks(gen, batch: int, seq_len: int, heads: int, block: int):
    A = _randn(gen, batch, seq_len, heads, block, dtype=torch.float32).mul_(0.1)
    mask = torch.ones(block, block, device="cuda").tril(-1)
    A.view(batch, seq_len // block, block, heads, block).mul_(mask[:, None, :])
    return A


@torch.inference_mode()
def test_solve_tril_rows_past_int32_offsets():
    """64-row blocks: the first sequence has rows past 2**31 // (64 heads * 64) = 524,288,
    which the per-row loads reach, and the second starts past it."""
    _require_free_gib(15)
    first = 2**31 // (NUM_V_HEADS * CHUNK) + 2 * CHUNK
    total = first + 2 * CHUNK
    A = _strictly_lower_chunks(_gen(), 1, total, NUM_V_HEADS, CHUNK)
    cu_seqlens = torch.tensor([0, first, total], dtype=torch.long, device="cuda")

    Ai = solve_tril(A, cu_seqlens=cu_seqlens, output_dtype=torch.bfloat16)

    # Chunks are independent, so the last two chunks of each sequence on their own are
    # the reference.
    for end in (first, total):
        rows = slice(end - 2 * CHUNK, end)
        ref = solve_tril(
            A[:, rows].contiguous(),
            cu_seqlens=torch.tensor([0, 2 * CHUNK], dtype=torch.long, device="cuda"),
            output_dtype=torch.bfloat16,
        )
        torch.testing.assert_close(Ai[:, rows], ref, rtol=0, atol=0)


@torch.inference_mode()
def test_solve_tril_32_late_batch_element():
    """32-row blocks: the last of 1023 sequences of 1056 tokens starts past token
    2**31 // (64 heads * 32) = 1,048,576."""
    _require_free_gib(17)
    batch, seq_len, block = 1023, 1056, 32
    A = _strictly_lower_chunks(_gen(), batch, seq_len, NUM_V_HEADS, block)

    Ai = solve_tril(A, output_dtype=torch.bfloat16)
    ref = solve_tril(A[-1:].contiguous(), output_dtype=torch.bfloat16)

    # The 32-row merge does not write the upper right 16 x 16 block of each inverse, so
    # compare the lower triangle only.
    lower = torch.ones(block, block, dtype=torch.bool, device="cuda").tril()[:, None, :]

    def lower_part(x):
        return torch.where(lower, x.view(-1, block, NUM_V_HEADS, block), 0)

    torch.testing.assert_close(lower_part(Ai[-1:]), lower_part(ref), rtol=0, atol=0)


@pytest.mark.parametrize(
    "kernel, layout, shape, gib",
    [
        # [B, T, H]: the last batch element starts at element 1022 * 33,280 * 64 > 2**31.
        ("scalar", "batch", (1023, 33_280, NUM_V_HEADS), 9),
        # [1, H, T]: the last head starts at element 63 * 34,087,104 > 2**31.
        ("scalar", "head_first", (1, NUM_V_HEADS, 34_087_104), 9),
        # [B, T, H, S]: the last batch element starts at element 512 * 512 * 64 * 128 = 2**31.
        ("vector", "batch", (513, 512, NUM_V_HEADS, HEAD_DIM), 9),
        # [1, H, T, S]: the last head starts at element 63 * 266,368 * 128 > 2**31.
        ("vector", "head_first", (1, NUM_V_HEADS, 266_368, HEAD_DIM), 9),
        # [1, H, T, S]: the last head starts at element 2048 * 1,048,576 = 2**31; with S = 1
        # only the head offset passes 2**31.
        ("vector", "head_first", (1, 2049, 1_048_576, 1), 9),
    ],
    ids=[
        "scalar-batch",
        "scalar-head_first",
        "vector-batch",
        "vector-head_first",
        "vector-head_first-2049_heads",
    ],
)
@torch.inference_mode()
def test_chunk_local_cumsum_past_int32_offsets(kernel: str, layout: str, shape, gib: int):
    """The chunk-local cumulative sum of the last batch element or head matches PyTorch."""
    _require_free_gib(gib)
    head_first = layout == "head_first"
    g = _randn(_gen(), *shape)

    out = chunk_local_cumsum(
        g, chunk_size=CHUNK, head_first=head_first, output_dtype=torch.bfloat16
    )

    if head_first:
        last, got = g[:, -1:], out[:, -1:]
        time_dim = 2
    else:
        last, got = g[-1:], out[-1:]
        time_dim = 1
    chunks = last.shape[time_dim] // CHUNK
    chunked = last.float().unflatten(time_dim, (chunks, CHUNK))
    ref = chunked.cumsum(time_dim + 1).flatten(time_dim, time_dim + 1).to(torch.bfloat16)
    torch.testing.assert_close(got, ref)


@torch.inference_mode()
def test_l2norm_wide_rows_past_int32_offsets():
    """Rows wider than 512 take the one-row-per-program kernel; the last rows of a
    [2**21 + 16, 1024] input start past element 2**31."""
    _require_free_gib(9)
    x = _randn(_gen(), 2**21 + 16, 1024)

    y = l2norm_fwd(x)

    torch.testing.assert_close(y[-16:], l2norm_fwd(x[-16:].contiguous()), rtol=0, atol=0)


@torch.inference_mode()
def test_layer_norm_gated_rows_past_int32_offsets():
    """The last rows of a [2**24 + 16, 128] input start past element 2**31."""
    _require_free_gib(9)
    rows, cols = 2**24 + 16, 128
    gen = _gen()
    x = _randn(gen, rows, cols)
    weight = _randn(gen, cols)

    y, _, rstd = _layer_norm_fwd(x, weight, None, 1e-6, is_rms_norm=True)
    ref_y, _, ref_rstd = _layer_norm_fwd(x[-16:].contiguous(), weight, None, 1e-6, is_rms_norm=True)

    torch.testing.assert_close(y[-16:], ref_y, rtol=0, atol=0)
    torch.testing.assert_close(rstd[-16:], ref_rstd, rtol=0, atol=0)


def _recurrent_operands(batch: int, seq_len: int):
    gen = _gen()
    q = _unit(gen, batch, seq_len, NUM_K_HEADS, HEAD_DIM)
    k = _unit(gen, batch, seq_len, NUM_K_HEADS, HEAD_DIM)
    v = _randn(gen, batch, seq_len, NUM_V_HEADS, HEAD_DIM)
    a = _randn(gen, batch, seq_len, NUM_V_HEADS)
    b = _randn(gen, batch, seq_len, NUM_V_HEADS)
    return q, k, v, a, b


@torch.inference_mode()
def test_fused_recurrent_late_batch_element():
    """The last of 513 sequences of 512 tokens starts at token 262,144, where its rows of
    `v` and `o` start at element 2**31."""
    _require_free_gib(11)
    q, k, v, a, b = _recurrent_operands(513, 512)
    g = -torch.nn.functional.softplus(a.float() - 3)
    beta = b.float().sigmoid()

    def run(*args):
        return fused_recurrent_gated_delta_rule_update(*args, disable_state_update=True)

    o = run(q, k, v, g, beta)
    ref = run(*(x[-1:] for x in (q, k, v, g, beta)))

    torch.testing.assert_close(o[-1:], ref, rtol=0, atol=0)


@torch.inference_mode()
def test_fused_sigmoid_gating_late_batch_element():
    """The same layout through the fused sigmoid gating kernel."""
    _require_free_gib(11)
    q, k, v, a, b = _recurrent_operands(513, 512)
    gen = _gen()
    A_log = torch.rand(NUM_V_HEADS, device="cuda", generator=gen)
    dt_bias = torch.rand(NUM_V_HEADS, device="cuda", generator=gen)

    def run(q, k, v, a, b):
        return fused_sigmoid_gating_delta_rule_update(
            A_log, a, dt_bias, 1.0, 20.0, q, k, v, b, None, None
        )

    o = run(q, k, v, a, b)
    ref = run(*(x[-1:] for x in (q, k, v, a, b)))

    torch.testing.assert_close(o[-1:], ref, rtol=0, atol=0)
