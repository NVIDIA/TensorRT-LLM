# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU certification matrix for ``comm/tp2_allreduce_norm``."""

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
    from tensorrt_llm._torch.modeling_v2.catalog.comm.tp2_allreduce_norm import (
        RESIDUAL_RMS_NORM,
        RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
        build_tp2_allreduce_norm,
    )

    cells = [c for c in entry.CELLS if c.spec["world"] == R.world]
    assert cells, f"no cells for world={R.world}"
    runners = {
        2048: build_tp2_allreduce_norm(R.mapping, hidden=2048, max_tokens=4096),
        4096: build_tp2_allreduce_norm(R.mapping, hidden=4096, max_tokens=4096),
    }
    scale = torch.tensor([0.05], dtype=torch.float32, device="cuda")

    for i, cell in enumerate(cells):
        s = cell.spec
        rows, hidden, eps, fop = s["rows"], s["hidden"], s["eps"], s["fusion_op"]
        runner = runners[hidden]
        g_w = torch.Generator(device="cuda").manual_seed(200 + i)
        norm_weight = (1.0 + 0.1 * torch.randn((hidden,), generator=g_w, device="cuda")).bfloat16()
        xs = [
            ls.exact_bf16(
                torch.Generator(device="cuda").manual_seed(2000 + 17 * i + r),
                (rows, hidden),
                -8,
                9,
                0.125,
            )
            for r in range(R.world)
        ]
        residual = ls.exact_bf16(
            torch.Generator(device="cuda").manual_seed(300 + i), (rows, hidden), -8, 9, 0.125
        )
        sc = None if fop == RESIDUAL_RMS_NORM else scale
        with validating(entry):
            out = entry(runner, xs[R.rank], residual, norm_weight, eps, fusion_op=fop, scale=sc)
        ref = entry.reference(xs, residual, norm_weight, eps, fusion_op=fop, scale=sc)
        assert torch.equal(out[-1], ref[-1]), f"{cell.why}: residual mismatch"
        if fop in (RESIDUAL_RMS_NORM, RESIDUAL_RMS_NORM_OUT_QUANT_FP8):
            torch.testing.assert_close(out[0], ref[0], rtol=2e-2, atol=2e-2)
        if sc is not None:
            q_idx = 1 if fop == RESIDUAL_RMS_NORM_OUT_QUANT_FP8 else 0
            torch.testing.assert_close(
                out[q_idx].float() * scale,
                ref[q_idx].float() * scale,
                rtol=7e-2,
                atol=1e-2,
            )
        assert R.same_on_ranks(*out), f"{cell.why}: rank disagreement"

    # Guard check on oversized row count
    too_big = torch.empty((4097, 4096), dtype=torch.bfloat16, device="cuda")
    w4 = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
    try:
        with validating(entry):
            entry(runners[4096], too_big, too_big, w4, 1e-5)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected row bound guard to fail")
    R.barrier()


def main() -> int:
    global R, entry, validating
    args = ls.parse_args(sys.argv[1:])
    if not args.rank_worker:
        args.world_size = args.world_size or 2
        ls.spawn(__file__, args, DEADLINE_S)
        return 0

    R = ls.Rank(args)
    from tensorrt_llm._torch.modeling_v2.catalog.comm import tp2_allreduce_norm

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _validating import validating as _validating  # noqa: E402

    entry = tp2_allreduce_norm.tp2_allreduce_norm
    validating = _validating
    return ls.run_checks(R, [check_certified_cells])


if __name__ == "__main__":
    raise SystemExit(main())
