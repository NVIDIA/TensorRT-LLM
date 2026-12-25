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
from collections.abc import Iterator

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
# Tokens after the crossing point: two chunks, the second one partial. A one-sequence tail
# starts from an all-zero state, so its first chunk can match even when its chunk state is read
# from a wrapped offset; only the second chunk shows the error.
TAIL = 100
assert TAIL > CHUNK

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
        reason="BF16 Triton kernels require CUDA compute capability >= 8.0",
    ),
    # Each case checks device-wide free memory before it allocates.
    pytest.mark.no_xdist,
]


@pytest.fixture(autouse=True)
def _release_device_memory() -> Iterator[None]:
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _require_free_gib(gib: int) -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free device memory")


def _gen() -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(2026)


def _randn(gen: torch.Generator, *shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", generator=gen, dtype=dtype)


def _unit(gen: torch.Generator, *shape: int) -> torch.Tensor:
    x = _randn(gen, *shape)
    return x / x.norm(dim=-1, keepdim=True)


def _operands(total: int, quiet_prefix: int = 0) -> tuple[torch.Tensor, ...]:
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
        ("one_sequence", 2048, 17),
        ("second_sequence", 4096, 33),
    ],
    ids=["one_sequence-2048_chunks", "second_sequence-4096_chunks"],
)
@torch.inference_mode()
def test_chunk_gated_delta_rule_past_int32_offsets(
    layout: str, prefix_chunks: int, gib: int
) -> None:
    """`one_sequence`: the tail ends one sequence whose first `prefix_chunks` chunks leave its
    zero state unchanged. `second_sequence`: the tail is a second packed sequence that starts
    after `prefix_chunks` full chunks."""
    _require_free_gib(gib)
    prefix = prefix_chunks * CHUNK
    total = prefix + TAIL
    one_sequence = layout == "one_sequence"
    operands = _operands(total, quiet_prefix=prefix if one_sequence else 0)
    bounds = [0, total] if one_sequence else [0, prefix, total]

    ref_o, ref_state = chunk_gated_delta_rule(
        *(x[:, prefix:] for x in operands),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, TAIL], dtype=torch.long, device="cuda"),
    )
    o, state = chunk_gated_delta_rule(
        *operands,
        output_final_state=True,
        cu_seqlens=torch.tensor(bounds, dtype=torch.long, device="cuda"),
    )

    torch.testing.assert_close(o[:, prefix:], ref_o, rtol=0, atol=0)
    torch.testing.assert_close(state[-1:], ref_state, rtol=0, atol=0)


@pytest.mark.parametrize("indexed", [False, True], ids=["new_state", "indexed"])
@torch.inference_mode()
def test_chunk_states_of_late_sequences(indexed: bool) -> None:
    """With K = V = 256, the initial, chunk and final states of sequence-head 32,768 and later
    start past element 2**31. The grid has at most 65,535 sequence-heads, so with K = V = 128
    these offsets stay below 2**31. `new_state`: the final states go to a new tensor.
    `indexed`: the states are slots of a pool that the kernel updates in place, as GDN prefill
    runs it."""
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

    last = slice(total - seq_len, total)
    last_h0 = h0[-1:].clone()

    def run(
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
        h0: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        slots = torch.arange(h0.shape[0], dtype=torch.int32, device="cuda") if indexed else None
        h, v_new, ht = chunk_gated_delta_rule_fwd_h(
            k,
            w,
            u,
            g=g,
            initial_state=h0,
            initial_state_indices=slots,
            output_final_state=not indexed,
            inplace_indexed_state_update=indexed,
            cu_seqlens=cu_seqlens,
        )
        return h, v_new, h0 if indexed else ht

    h, v_new, ht = run(k, w, u, g, h0, cu_seqlens)
    ref_h, ref_v_new, ref_ht = run(
        *(x[:, last] for x in (k, w, u, g)),
        last_h0,
        torch.tensor([0, seq_len], dtype=torch.long, device="cuda"),
    )

    # Each sequence is one chunk, so its chunk state is the last in `h`.
    torch.testing.assert_close(h[:, -1:], ref_h, rtol=0, atol=0)
    torch.testing.assert_close(v_new[:, last], ref_v_new, rtol=0, atol=0)
    torch.testing.assert_close(ht[-1:], ref_ht, rtol=0, atol=0)


@torch.inference_mode()
def test_chunk_scaled_dot_kkt_past_int32_offsets() -> None:
    """The second packed sequence starts at token 524,288, where its rows of A start at
    element 2**31 (64 heads * 64 columns)."""
    _require_free_gib(11)
    first = 2**31 // (NUM_V_HEADS * CHUNK)
    total = first + TAIL
    gen = _gen()
    k = _unit(gen, 1, total, NUM_K_HEADS, HEAD_DIM)
    beta = torch.rand(1, total, NUM_V_HEADS, device="cuda", generator=gen)
    g = -torch.rand(1, total, NUM_V_HEADS, device="cuda", generator=gen).mul_(0.05)

    def run(
        k: torch.Tensor, beta: torch.Tensor, g: torch.Tensor, bounds: list[int]
    ) -> torch.Tensor:
        cu_seqlens = torch.tensor(bounds, dtype=torch.long, device="cuda")
        g = chunk_local_cumsum(g, chunk_size=CHUNK, cu_seqlens=cu_seqlens)
        return chunk_scaled_dot_kkt_fwd(k, beta, g, cu_seqlens=cu_seqlens)

    A = run(k, beta, g, [0, first, total])
    ref = run(*(x[:, first:] for x in (k, beta, g)), [0, TAIL])

    torch.testing.assert_close(A[:, first:], ref, rtol=0, atol=0)


def _strictly_lower_chunks(seq_len: int, heads: int, block: int) -> torch.Tensor:
    A = _randn(_gen(), 1, seq_len, heads, block, dtype=torch.float32).mul_(0.1)
    mask = torch.ones(block, block, device="cuda").tril(-1)
    A.view(1, seq_len // block, block, heads, block).mul_(mask[:, None, :])
    return A


@torch.inference_mode()
def test_solve_tril_rows_past_int32_offsets() -> None:
    """64-row blocks: the first sequence has rows past 2**31 // (64 heads * 64) = 524,288,
    which the per-row loads reach, and the second starts past it."""
    _require_free_gib(15)
    first = 2**31 // (NUM_V_HEADS * CHUNK) + 2 * CHUNK
    total = first + 2 * CHUNK
    A = _strictly_lower_chunks(total, NUM_V_HEADS, CHUNK)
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
def test_solve_tril_32_past_int32_offsets() -> None:
    """32-row blocks: the second packed sequence, two blocks long, starts at token
    2**31 // (64 heads * 32) = 1,048,576."""
    _require_free_gib(17)
    block = 32
    first = 2**31 // (NUM_V_HEADS * block)
    total = first + 2 * block
    A = _strictly_lower_chunks(total, NUM_V_HEADS, block)

    def run(A: torch.Tensor, bounds: list[int]) -> torch.Tensor:
        cu_seqlens = torch.tensor(bounds, dtype=torch.long, device="cuda")
        return solve_tril(A, cu_seqlens=cu_seqlens, output_dtype=torch.bfloat16)

    Ai = run(A, [0, first, total])
    ref = run(A[:, first:].contiguous(), [0, 2 * block])

    # The 32-row merge does not write the upper right 16 x 16 block of each inverse, so
    # compare the lower triangle only.
    lower = torch.ones(block, block, dtype=torch.bool, device="cuda").tril()[:, None, :]

    def lower_part(x: torch.Tensor) -> torch.Tensor:
        return torch.where(lower, x.view(-1, block, NUM_V_HEADS, block), 0)

    torch.testing.assert_close(lower_part(Ai[:, first:]), lower_part(ref), rtol=0, atol=0)


@pytest.mark.parametrize(
    "layout, shape",
    [
        # [1, H, T]: the last head starts at element 63 * 34,087,104 > 2**31.
        ("head_first", (1, NUM_V_HEADS, 34_087_104)),
        # [1, H, T, S]: the last head starts at element 2048 * 1,048,576 = 2**31; with S = 1
        # only the head offset passes 2**31.
        ("head_first", (1, 2049, 1_048_576, 1)),
        # [1, T, H] packed: the second sequence starts at token 2**31 // 64 = 33,554,432,
        # element 2**31.
        ("second_sequence", (1, 2**25 + 2 * CHUNK, NUM_V_HEADS)),
        # [1, T, H, S] packed: the second sequence starts at element 2**21 * 1024 = 2**31; with
        # S = 1 only the product of its first token and the head count passes 2**31.
        ("second_sequence", (1, 2**21 + 2 * CHUNK, 1024, 1)),
    ],
    ids=[
        "scalar-head_first",
        "vector-head_first-2049_heads",
        "scalar-second_sequence",
        "vector-second_sequence-1024_heads",
    ],
)
@torch.inference_mode()
def test_chunk_local_cumsum_past_int32_offsets(layout: str, shape: tuple[int, ...]) -> None:
    """The chunk-local cumulative sum of the last head or packed sequence matches PyTorch.
    3D shapes take the scalar kernel and 4D shapes the vector kernel. The packed second
    sequence is two chunks long."""
    _require_free_gib(9)
    head_first = layout == "head_first"
    g = _randn(_gen(), *shape)
    cu_seqlens = None
    if not head_first:
        bounds = [0, shape[1] - 2 * CHUNK, shape[1]]
        cu_seqlens = torch.tensor(bounds, dtype=torch.long, device="cuda")

    out = chunk_local_cumsum(
        g,
        chunk_size=CHUNK,
        cu_seqlens=cu_seqlens,
        head_first=head_first,
        output_dtype=torch.bfloat16,
    )

    time_dim = 2 if head_first else 1
    tail = slice(-1, None) if head_first else slice(-2 * CHUNK, None)
    last, got = g[:, tail], out[:, tail]
    chunked = last.float().unflatten(time_dim, (-1, CHUNK))
    ref = chunked.cumsum(time_dim + 1).flatten(time_dim, time_dim + 1).to(torch.bfloat16)
    torch.testing.assert_close(got, ref)


@torch.inference_mode()
def test_l2norm_wide_rows_past_int32_offsets() -> None:
    """Rows wider than 512 take the one-row-per-program kernel; the last rows of a
    [2**21 + 16, 1024] input start past element 2**31."""
    _require_free_gib(9)
    x = _randn(_gen(), 2**21 + 16, 1024)

    y = l2norm_fwd(x)

    torch.testing.assert_close(y[-16:], l2norm_fwd(x[-16:].contiguous()), rtol=0, atol=0)


@torch.inference_mode()
def test_layer_norm_gated_rows_past_int32_offsets() -> None:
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


def _recurrent_operands(batch: int, seq_len: int) -> tuple[torch.Tensor, ...]:
    gen = _gen()
    q = _unit(gen, batch, seq_len, NUM_K_HEADS, HEAD_DIM)
    k = _unit(gen, batch, seq_len, NUM_K_HEADS, HEAD_DIM)
    v = _randn(gen, batch, seq_len, NUM_V_HEADS, HEAD_DIM)
    a = _randn(gen, batch, seq_len, NUM_V_HEADS)
    b = _randn(gen, batch, seq_len, NUM_V_HEADS)
    return q, k, v, a, b


@torch.inference_mode()
def test_fused_recurrent_late_batch_element() -> None:
    """The last of 513 sequences of 512 tokens starts at token 262,144, where its rows of
    `v` and `o` start at element 2**31."""
    _require_free_gib(11)
    q, k, v, a, b = _recurrent_operands(513, 512)
    g = -torch.nn.functional.softplus(a.float() - 3)
    beta = b.float().sigmoid()

    def run(*args: torch.Tensor) -> torch.Tensor:
        return fused_recurrent_gated_delta_rule_update(*args, disable_state_update=True)

    o = run(q, k, v, g, beta)
    ref = run(*(x[-1:] for x in (q, k, v, g, beta)))

    torch.testing.assert_close(o[-1:], ref, rtol=0, atol=0)


@torch.inference_mode()
def test_fused_recurrent_late_state_slot() -> None:
    """Slot 2,048 of the state pool and of the intermediate-state buffer starts at element
    2,048 * 64 * 128 * 128 = 2**31."""
    _require_free_gib(9)
    q, k, v, a, b = _recurrent_operands(1, 1)
    g = -torch.nn.functional.softplus(a.float() - 3)
    beta = b.float().sigmoid()
    state = _randn(_gen(), 1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)

    def run(slots: int) -> tuple[torch.Tensor, ...]:
        """Runs one step on the last of `slots` slots; returns its output and both states."""
        pool = state.new_zeros(slots, *state.shape[1:])
        pool[-1:] = state
        steps = state.new_zeros(slots, 1, *state.shape[1:])
        o = fused_recurrent_gated_delta_rule_update(
            q,
            k,
            v,
            g,
            beta,
            initial_state_source=pool,
            initial_state_indices=torch.tensor([slots - 1], dtype=torch.int32, device="cuda"),
            intermediate_states_buffer=steps,
            cache_steps=1,
        )
        return o, pool[-1:].clone(), steps[-1:].clone()

    for got, ref in zip(run(2049), run(1)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@torch.inference_mode()
def test_fused_sigmoid_gating_late_batch_element() -> None:
    """The same layout through the fused sigmoid gating kernel."""
    _require_free_gib(11)
    q, k, v, a, b = _recurrent_operands(513, 512)
    gen = _gen()
    A_log = torch.rand(NUM_V_HEADS, device="cuda", generator=gen)
    dt_bias = torch.rand(NUM_V_HEADS, device="cuda", generator=gen)

    def run(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log, a, dt_bias, 1.0, 20.0, q, k, v, b, None, None
        )

    o = run(q, k, v, a, b)
    ref = run(*(x[-1:] for x in (q, k, v, a, b)))

    torch.testing.assert_close(o[-1:], ref, rtol=0, atol=0)
