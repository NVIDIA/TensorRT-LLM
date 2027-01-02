# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU certification matrix for ``comm/mnnvl_vocab_allgather_cast``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lockstep as ls  # noqa: E402

DEADLINE_S = 300
R = None
entry = None
validating = None


def check_certified_cells() -> None:
    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_vocab_allgather_cast import (
        mnnvl_vocab_gather_args,
    )

    cells = [c for c in entry.CELLS if c.spec["world"] == R.world]
    assert cells, f"no cells for world={R.world}"
    max_rows = max(c.spec["rows"] for c in cells)
    max_shard = max(c.spec["shard"] for c in cells)
    ws_args = mnnvl_vocab_gather_args(R.mapping, max_rows=max_rows, shard=max_shard)

    for i, cell in enumerate(cells):
        s = cell.spec
        rows, shard, special = s["rows"], s["shard"], s["special"]
        ws_args = mnnvl_vocab_gather_args(R.mapping, max_rows=max_rows, shard=max_shard)
        inputs = []
        for r in range(R.world):
            gen = torch.Generator(device="cuda").manual_seed(400 + 37 * i + r)
            inputs.append(
                (torch.randn((rows, shard), generator=gen, device="cuda") * 2.0).bfloat16()
            )
        if special:
            for t in inputs:
                t[0, 0] = 0.0
                t[0, 1] = -0.0  # triggers 0x80000000 sentinel replacement
                t[0, 2] = float("inf")
                t[0, 3] = float("-inf")
                t[0, 4] = float("nan")
        with validating(entry):
            got = entry(inputs[R.rank], **ws_args)
        ref = entry.reference(inputs)
        assert got.dtype == torch.float32 and got.shape == ref.shape
        torch.testing.assert_close(got, ref, atol=0, rtol=0, equal_nan=True)
        assert R.same_on_ranks(got), f"{cell.why}: rank disagreement"

    # Regression (zongfeijing): near-8MiB tail (TP4, 31 x 33824) rotated through all 3 Lamport slots.
    if R.world == 4:
        tail_rows, tail_shard = 31, 33824
        tail_args = mnnvl_vocab_gather_args(R.mapping, max_rows=tail_rows, shard=tail_shard)
        for slot_step in range(3):
            tail_inputs = [
                (
                    torch.randn(
                        (tail_rows, tail_shard),
                        generator=torch.Generator(device="cuda").manual_seed(
                            700 + 13 * slot_step + r
                        ),
                        device="cuda",
                    )
                    * 1.5
                ).bfloat16()
                for r in range(R.world)
            ]
            with validating(entry):
                got_tail = entry(tail_inputs[R.rank], **tail_args)
            ref_tail = entry.reference(tail_inputs)
            torch.testing.assert_close(got_tail, ref_tail, atol=0, rtol=0)
            assert R.same_on_ranks(got_tail), f"slot {slot_step}: rank disagreement"

    # Regression (zongfeijing): 1-element (2-byte) misaligned slice rejected by is_valid, staged cleanly by kernel.
    ws_args = mnnvl_vocab_gather_args(R.mapping, max_rows=1, shard=40960)
    misaligned_inputs = [
        (
            torch.empty((40961,), dtype=torch.bfloat16, device="cuda")
            .uniform_(-1, 1)[1:]
            .view(1, 40960)
            if r == 0
            else torch.randn(
                (1, 40960),
                generator=torch.Generator(device="cuda").manual_seed(810 + r),
                device="cuda",
            ).bfloat16()
        )
        for r in range(R.world)
    ]
    misaligned_inputs[0].copy_(
        torch.randn(
            (1, 40960), generator=torch.Generator(device="cuda").manual_seed(810), device="cuda"
        ).bfloat16()
    )
    if R.rank == 0:
        try:
            with validating(entry):
                entry(misaligned_inputs[0], **ws_args)
        except AssertionError:
            pass
        else:
            raise AssertionError("expected 16-byte alignment guard to fail")
    R.barrier()
    got_mis = entry(misaligned_inputs[R.rank], **ws_args)
    ref_mis = entry.reference(misaligned_inputs)
    torch.testing.assert_close(got_mis, ref_mis, atol=0, rtol=0)
    assert R.same_on_ranks(got_mis), "misaligned staging rank disagreement"

    # Guard checks: unaligned shard width
    bad_shard = torch.empty((1, 12), dtype=torch.bfloat16, device="cuda")
    try:
        with validating(entry):
            entry(bad_shard, **ws_args)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected shard alignment guard to fail")
    R.barrier()


def main() -> int:
    global R, entry, validating
    args = ls.parse_args(sys.argv[1:])
    if not args.rank_worker:
        ls.spawn(__file__, args, DEADLINE_S)
        return 0

    os.environ["TLLM_TEST_MNNVL"] = "1"
    R = ls.Rank(args)
    try:
        from tensorrt_llm._torch.modeling_v2.catalog.comm import mnnvl_vocab_allgather_cast

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _validating import validating as _validating  # noqa: E402

        entry = mnnvl_vocab_allgather_cast.mnnvl_vocab_allgather_cast
        validating = _validating
        return ls.run_checks(R, [check_certified_cells])
    finally:
        os.environ.pop("TLLM_TEST_MNNVL", None)


if __name__ == "__main__":
    raise SystemExit(main())
