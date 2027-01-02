# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU certification matrix for ``comm/ll_allgather``."""

from __future__ import annotations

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
    from tensorrt_llm._torch.modeling_v2.catalog.comm.ll_allgather import build_ll_allgather

    cells = [c for c in entry.CELLS if c.spec["world"] == R.world]
    assert cells, f"no cells for world={R.world}"
    gatherer = build_ll_allgather(R.mapping)
    assert gatherer is not None, "no peer memory available for LowLatencyAllGather"
    for i, cell in enumerate(cells):
        s = cell.spec
        rows, width, dtype = s["rows"], s["width"], s["dtype"]
        inputs = []
        for r in range(R.world):
            g = torch.Generator(device="cuda").manual_seed(600 + 29 * i + r)
            x = torch.randn((rows, width), generator=g, device="cuda").to(dtype)
            x[0, :3] = torch.tensor([-0.0, float("inf"), float("-inf")]).to(dtype)
            inputs.append(x)
        with validating(entry):
            got = entry(gatherer, inputs[R.rank])
        ref = entry.reference(inputs)
        assert got.dtype == ref.dtype and got.shape == ref.shape
        as_int = torch.int16 if dtype == torch.bfloat16 else torch.int32
        assert torch.equal(got.view(as_int), ref.view(as_int)), f"{cell.why}: bit mismatch"
        assert R.same_on_ranks(got), f"{cell.why}: rank disagreement"

    bad = torch.empty((1, 1, 8), dtype=torch.bfloat16, device="cuda")
    try:
        with validating(entry):
            entry(gatherer, bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected 2D guard to fail")
    R.barrier()


def main() -> int:
    global R, entry, validating
    args = ls.parse_args(sys.argv[1:])
    if not args.rank_worker:
        ls.spawn(__file__, args, DEADLINE_S)
        return 0

    R = ls.Rank(args)
    from tensorrt_llm._torch.modeling_v2.catalog.comm import ll_allgather

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _validating import validating as _validating  # noqa: E402

    entry = ll_allgather.ll_allgather
    validating = _validating
    return ls.run_checks(R, [check_certified_cells])


if __name__ == "__main__":
    raise SystemExit(main())
