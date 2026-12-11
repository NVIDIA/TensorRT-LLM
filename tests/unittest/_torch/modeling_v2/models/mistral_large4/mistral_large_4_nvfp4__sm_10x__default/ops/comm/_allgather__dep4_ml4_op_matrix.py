# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ML4 dep4 allgather cells, decode graphs, and attention-DP token-count synchronization."""

import random

import torch
import torch.distributed as dist

DEADLINE_S = 1200


def _check_attention_dp_steps(rank, make_input, collective, reference):
    from _dep4 import BATCH_SIZES, MOE_LAYERS, WORLD, assert_exact

    host_group = dist.new_group(backend="gloo")
    rng = random.Random(90210)
    pending = []
    for step in range(6):
        if step % 3 == 0:
            counts = [rng.choice(BATCH_SIZES)] * WORLD
        else:
            counts = [rng.randint(1, 16 if step % 3 == 1 else 512) for _ in rank.group]
        observed = [None] * WORLD
        dist.all_gather_object(observed, counts[rank.index], group=host_group)
        assert observed == counts
        rows = max(counts)
        for layer in range(MOE_LAYERS):
            seed = 130000 + 1000 * step + 13 * layer
            pending.append((rows, seed, collective(make_input(rows, seed))))
    for rows, seed, output in pending:
        assert_exact(output, reference(rows, seed), "padded attention-DP gather")
    rank.barrier()


def _checks(rank):
    import pytest
    from _collective_inputs import gather_payload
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
        allgather__dep4_ml4,
    )

    allgather = allgather__dep4_ml4.allgather

    def make_input(rows, seed, dtype=torch.bfloat16, trailing=(HIDDEN,)):
        return gather_payload(rank.index, rows, seed, dtype, trailing)

    def reference(rows, seed, dtype=torch.bfloat16, trailing=(HIDDEN,)):
        return allgather.reference(
            [gather_payload(r, rows, seed, dtype, trailing) for r in rank.group]
        )

    def gather(x):
        return rank.call(allgather, x)

    if rank.process_group is not None:
        check_first_capture(rank, make_input, gather, reference)

    assert allgather.CELLS
    for cell in allgather.CELLS:
        spec = cell.spec
        args = spec["rows"], cell.seed_base() % 100000, spec["dtype"], spec["trailing"]
        x = make_input(*args)
        with validating(allgather):
            out = rank.call(allgather, x, spec["sizes"])
        assert out.shape == (spec["rows"] * WORLD, *spec["trailing"])
        assert out.device == x.device and out.is_contiguous()
        assert_exact(out, reference(*args), cell.why)
        del x, out
        rank.barrier()

    check_fresh_output(make_input, gather, reference)

    def prefill(step):
        rows = (2048, 8192, 32768, 1500, 32768)[step]
        seed = 610000 + step
        assert_exact(gather(make_input(rows, seed)), reference(rows, seed), "eager prefill")
        sizes = [(11 * step + 3 * r) % 97 for r in rank.group]
        x = make_input(sizes[rank.index], seed)
        expected = allgather.reference(
            [gather_payload(r, n, seed, x.dtype, (HIDDEN,)) for r, n in enumerate(sizes)]
        )
        assert_exact(rank.call(allgather, x, sizes), expected, "ragged prefill")

    check_decode_graphs(
        rank,
        make_input,
        gather,
        reference,
        lambda rows: (WORLD * rows, HIDDEN),
        eager_step=prefill if rank.process_group is not None else None,
    )
    if rank.process_group is not None:
        _check_attention_dp_steps(rank, make_input, gather, reference)

    x = make_input(4, 93000)
    for invalid, sizes in (
        (x[:, ::2], None),
        (x.new_empty(()), None),
        (x, [4] * (WORLD - 1)),
        (x, [4] * (WORLD + 1)),
    ):
        with pytest.raises(AssertionError):
            allgather.is_valid(invalid, sizes, rank.group, rank.process_group)


if __name__ == "__main__":
    from _dep4 import run

    run(__file__, DEADLINE_S, _checks)
