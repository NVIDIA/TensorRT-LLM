# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU certification matrix for ``comm/tp_group_alltoall_merge``."""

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
    from tensorrt_llm._torch.modeling_v2.catalog.comm.tp_group_alltoall_merge import (
        build_tp_group_exchange,
    )

    cells = [c for c in entry.CELLS if c.spec["world"] == R.world]
    assert cells, f"no cells for world={R.world}"

    for i, cell in enumerate(cells):
        s = cell.spec
        g_size, p_cnt, t_len, hh, d_len = s["group_size"], s["p"], s["t"], s["hh"], s["d"]
        ex = build_tp_group_exchange(
            R.mapping,
            group_size=g_size,
            max_bytes=256 * 1024,
            max_merge_rows=256,
            num_channels=2,
        )
        assert ex is not None, "no peer memory available for TPGroupExchange"
        try:
            sg = R.rank // g_size
            member_idx = R.rank % g_size
            all_o = []
            all_lse = []
            for m_id in range(g_size):
                global_r = sg * g_size + m_id
                g = torch.Generator(device="cuda").manual_seed(900 + 41 * i + global_r)
                o = (
                    torch.randn((g_size, p_cnt, t_len, hh, d_len), generator=g, device="cuda") * 0.5
                ).bfloat16()
                lse = torch.randn((g_size, p_cnt, t_len, hh), generator=g, device="cuda") * 2.0
                all_o.append(o)
                all_lse.append(lse)
            out = torch.empty((t_len, hh, d_len), dtype=torch.bfloat16, device="cuda")
            with validating(entry):
                got = entry(ex, all_o[member_idx], all_lse[member_idx], out=out, channel=0)
            ref = entry.reference(all_o, all_lse, member_idx=member_idx)
            assert got.shape == ref.shape and got.dtype == torch.bfloat16
            torch.testing.assert_close(got.float(), ref.float(), rtol=1e-2, atol=1e-2)

            if p_cnt == 1:
                o_4d = all_o[member_idx].squeeze(1)
                lse_3d = all_lse[member_idx].squeeze(1)
                out_4d = torch.empty((t_len, hh, d_len), dtype=torch.bfloat16, device="cuda")
                with validating(entry):
                    got_4d = entry(ex, o_4d, lse_3d, out=out_4d, channel=0)
                ref_4d = entry.reference(
                    [t.squeeze(1) for t in all_o],
                    [t.squeeze(1) for t in all_lse],
                    member_idx=member_idx,
                )
                torch.testing.assert_close(got_4d.float(), ref_4d.float(), rtol=1e-2, atol=1e-2)

            try:
                with validating(entry):
                    entry(ex, all_o[member_idx], all_lse[member_idx], out=out, channel=9)
            except AssertionError:
                pass
            else:
                raise AssertionError("expected channel guard to fail")
            R.barrier()
        finally:
            ex.close()


def main() -> int:
    global R, entry, validating
    args = ls.parse_args(sys.argv[1:])
    if not args.rank_worker:
        ls.spawn(__file__, args, DEADLINE_S)
        return 0

    R = ls.Rank(args)
    from tensorrt_llm._torch.modeling_v2.catalog.comm import tp_group_alltoall_merge

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _validating import validating as _validating  # noqa: E402

    entry = tp_group_alltoall_merge.tp_group_alltoall_merge
    validating = _validating
    return ls.run_checks(R, [check_certified_cells])


if __name__ == "__main__":
    raise SystemExit(main())
