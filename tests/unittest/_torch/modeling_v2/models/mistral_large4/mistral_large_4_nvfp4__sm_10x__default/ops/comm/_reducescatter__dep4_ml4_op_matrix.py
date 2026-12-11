# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ML4 dep4 reduce-scatter cells, bf16 error bound, padded MoE round trip, and decode graphs."""

import torch

DEADLINE_S = 900


def _check_bf16_reduction(rank, scatter):
    from _collective_graphs import warm_up
    from _dep4 import HIDDEN, WORLD, assert_exact

    def chunk(src, dest, rows, seed):
        gen = torch.Generator(device="cuda").manual_seed((seed * 977 + src) * 131 + dest + 1)
        return torch.randn(
            (rows, HIDDEN), generator=gen, device="cuda", dtype=torch.float32
        ).bfloat16()

    def input_for(rows, seed):
        return torch.cat([chunk(rank.index, d, rows, seed) for d in rank.group])

    for rows in (1, 16, 2048, 32768):
        seed = 8000 + rows
        x = input_for(rows, seed)
        out = scatter(x)
        for _ in range(3 if rows <= 2048 else 1):
            assert_exact(scatter(x), out, f"repeat at {rows} rows")

        exact = torch.zeros((rows, HIDDEN), device="cuda", dtype=torch.float32)
        abs_sum = torch.zeros_like(exact)
        for src in rank.group:
            contribution = chunk(src, rank.index, rows, seed).float()
            exact += contribution
            abs_sum += contribution.abs()
        # Sequential sums in bf16 can differ from rounding the fp32 sum once.
        assert (out != exact.bfloat16()).float().mean().item() > 0.05
        error = out.float() - exact
        assert (error.abs() <= (WORLD - 1) * 2.0**-8 * abs_sum).all(), rows
        rel_l2 = error.norm() / exact.norm()
        cosine = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), exact.reshape(-1), dim=0
        )
        assert rel_l2 < 5e-3 and cosine > 0.99999, (rows, rel_l2, cosine)
        del x, out, exact, abs_sum, contribution, error
        rank.barrier()

    x = input_for(16, 8500)
    eager = scatter(x)
    warm_up(lambda: scatter(x), rank.barrier)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = scatter(x)
    for _ in range(8):
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(captured, eager, "captured bf16 sum")


def _check_padded_moe_round_trip(rank, scatter):
    from _collective_inputs import scatter_block
    from _dep4 import HIDDEN, WORLD, assert_exact

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (
        allgather__dep4_ml4,
    )

    allgather = allgather__dep4_ml4.allgather

    counts = (1, 4, 13, 16)
    padded = max(counts)
    inputs = [
        scatter_block(r, 0, n, 10500, torch.bfloat16, (HIDDEN,), amp=7)
        for r, n in enumerate(counts)
    ]
    padded_inputs = [torch.nn.functional.pad(x, (0, 0, 0, padded - len(x))) for x in inputs]
    gathered = rank.call(allgather, padded_inputs[rank.index])
    assert_exact(gathered, torch.cat(padded_inputs), "padded allgather")

    partial = (gathered.float() * ((rank.index + 1) / WORLD)).bfloat16()
    pad_mask = (
        torch.arange(padded, device="cuda")[None, :] >= torch.tensor(counts, device="cuda")[:, None]
    )
    partial[pad_mask.reshape(-1)] = 0
    reduced = scatter(partial)
    assert reduced.shape == (padded, HIDDEN)
    rows = counts[rank.index]
    scale = sum((r + 1) / WORLD for r in rank.group)
    assert_exact(
        reduced[:rows], (inputs[rank.index].float() * scale).bfloat16(), "dep4 MoE round trip"
    )
    assert reduced[rows:].count_nonzero().item() == 0


def _checks(rank):
    import pytest
    from _collective_inputs import scatter_block, scatter_input
    from _dep4 import (
        HIDDEN,
        WORLD,
        assert_exact,
        check_decode_graphs,
        check_first_capture,
        check_fresh_output,
    )
    from _validating import validating

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (
        reducescatter__dep4_ml4,
    )

    reducescatter = reducescatter__dep4_ml4.reducescatter

    def make_input(rows, seed, dtype=torch.bfloat16, trailing=(HIDDEN,)):
        return scatter_input(rank.index, [rows] * WORLD, seed, dtype, trailing)

    def reference(rows, seed, dtype=torch.bfloat16, trailing=(HIDDEN,)):
        return reducescatter.reference(
            [scatter_block(r, rank.index, rows, seed, dtype, trailing) for r in rank.group]
        )

    def scatter(x):
        return rank.call(reducescatter, x)

    check_first_capture(rank, make_input, scatter, reference)
    assert reducescatter.CELLS
    for cell in reducescatter.CELLS:
        spec = cell.spec
        args = spec["rows_per_rank"], cell.seed_base() % 1000000, spec["dtype"], spec["trailing"]
        x = make_input(*args)
        with validating(reducescatter):
            out = rank.call(reducescatter, x, spec["sizes"])
        assert out.shape == (spec["rows_per_rank"], *spec["trailing"])
        assert out.device == x.device and out.is_contiguous()
        assert_exact(out, reference(*args), cell.why)
        del x, out
        rank.barrier()

    check_fresh_output(make_input, scatter, reference)

    _check_bf16_reduction(rank, scatter)
    _check_padded_moe_round_trip(rank, scatter)

    def prefill(step):
        rows = (2048, 8192, 32768, 13, 3)[step]
        seed = 610000 + step
        assert_exact(scatter(make_input(rows, seed)), reference(rows, seed), "eager prefill")

    check_decode_graphs(rank, make_input, scatter, reference, lambda rows: (rows, HIDDEN), prefill)

    x = make_input(4, 92000)
    for invalid, sizes in (
        (x[:, ::2], None),
        (x.new_empty(()), None),
        (x[:-1], None),
        (x, [4] * (WORLD - 1)),
        (x, [4] * (WORLD + 1)),
        (x, [2] * WORLD),
        (x, [6] * WORLD),
    ):
        with pytest.raises(AssertionError):
            reducescatter.is_valid(invalid, sizes, rank.group, rank.process_group)
    for dtype in (torch.float8_e4m3fn, torch.bool, torch.float64):
        with pytest.raises(AssertionError, match="not summable"):
            reducescatter.is_valid(x.to(dtype), None, rank.group, rank.process_group)
    assert_exact(scatter(x), reference(4, 92000), "after guard refusals")


if __name__ == "__main__":
    from _dep4 import run

    run(__file__, DEADLINE_S, _checks)
