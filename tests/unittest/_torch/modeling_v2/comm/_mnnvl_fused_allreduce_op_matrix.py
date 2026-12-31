# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU certification matrix for ``comm/mnnvl_fused_allreduce``."""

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


def _ulp_assert(got: torch.Tensor, ref: torch.Tensor, tag: str) -> None:
    o, r = got.float().reshape(-1, got.shape[-1]), ref.float().reshape(-1, ref.shape[-1])
    row = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    elem_ulp = ((o - r).abs() / row).max().item() / (2.0**-8)
    rel_rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item()
    assert elem_ulp <= 5.0 and rel_rms <= 1.25 * (2.0**-8), (
        f"{tag}: elem_ulp={elem_ulp:.2f}, rel_rms={rel_rms:.3e}"
    )


def check_certified_cells() -> None:
    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_fused_allreduce import (
        build_mnnvl_fused_allreduce,
    )

    cells = [c for c in entry.CELLS if c.spec["world"] == R.world]
    assert cells, f"no cells for world={R.world}"
    runner = build_mnnvl_fused_allreduce(R.mapping, hidden_size=4096, dtype=torch.bfloat16)
    g_w = torch.Generator(device="cuda").manual_seed(101)
    norm_weight = (1.0 + 0.1 * torch.randn((4096,), generator=g_w, device="cuda")).bfloat16()
    scale = torch.tensor([0.05], dtype=torch.float32, device="cuda")

    for i, cell in enumerate(cells):
        s = cell.spec
        rows, eps, fp8 = s["rows"], s["eps"], s["fp8"]
        xs = [
            ls.exact_bf16(
                torch.Generator(device="cuda").manual_seed(1000 + 31 * i + r),
                (rows, 4096),
                -8,
                9,
                0.125,
            )
            for r in range(R.world)
        ]
        residual = ls.exact_bf16(
            torch.Generator(device="cuda").manual_seed(500 + i), (rows, 4096), -8, 9, 0.125
        )
        sc = scale if fp8 else None
        with validating(entry):
            out = entry(runner, residual, norm_weight, eps, x=xs[R.rank], scale=sc, norm_out=True)
        ref = entry.reference(xs, residual, norm_weight, eps, scale=sc, norm_out=True)
        assert torch.equal(out[-1], ref[-1]), f"{cell.why}: residual mismatch"
        _ulp_assert(out[0], ref[0], f"{cell.why} norm")
        if fp8:
            torch.testing.assert_close(
                out[1].float() * scale,
                ref[0].float().clamp(-448.0 * 0.05, 448.0 * 0.05),
                rtol=7e-2,
                atol=1e-2,
            )
        assert R.same_on_ranks(*out), f"{cell.why}: rank disagreement"

    # Guard checks (no collective launch happens when is_valid fails before runner)
    bad_res = torch.empty((1, 2048), dtype=torch.bfloat16, device="cuda")
    try:
        with validating(entry):
            entry(runner, bad_res, norm_weight, 1e-5, x=bad_res)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected hidden mismatch guard to fail")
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
        from tensorrt_llm._torch.modeling_v2.catalog.comm import mnnvl_fused_allreduce

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _validating import validating as _validating  # noqa: E402

        entry = mnnvl_fused_allreduce.mnnvl_fused_allreduce
        validating = _validating
        return ls.run_checks(R, [check_certified_cells])
    finally:
        os.environ.pop("TLLM_TEST_MNNVL", None)


if __name__ == "__main__":
    raise SystemExit(main())
