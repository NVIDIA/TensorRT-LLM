#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU routing contract; execute the pinned target's actual Python branches with recorder operations, not GPU math."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch

REL = "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    assert torch.version.cuda is None
    f = a.root / REL
    src = ast.parse(f.read_text())
    names = {"_TpPartial", "_hc_ar_inject_defers", "_tp_partial", "_hc_site"}
    src.body = [n for n in src.body if getattr(n, "name", None) in names]
    assert len(src.body) == 4
    events = []

    def reduce(x):
        events.append("stock")
        return x.clone()

    def join(x, h, g, buf, flags):
        assert (buf, flags) == (12, 34)
        events.append("joined")
        return h.contiguous().clone()

    def first(h, block, g, n, w, c, cols, eps, shared, gate):
        events.append(
            ("no-block" if block is None else "inject") + ("+combine" if shared is not None else "")
        )
        assert (block is None) == (g is None)
        return h.clone() if block is not None else h, None, 19 if cols == 260 else None, None

    def mix(*args):
        events.append("mix")
        return 23

    ns: dict[str, Any] = {
        "torch": torch,
        "NamedTuple": NamedTuple,
        "_HC_ROWS_TC_MIN_ROWS": 1,
        "_HC_ROWS_TC_MAX_ROWS": 16,
        "_HC_AR_INJECT_MIN_ROWS": 33,
        "_HC_RSTD_MIN_ROWS": 3072,
        "qwen4_exp_hc_decode_rows_first": first,
        "qwen4_exp_hc_decode_rows_mix": mix,
        "native_ops": SimpleNamespace(hc_mnnvl_inject=join),
    }
    exec(compile(src, str(f), "exec"), ns)
    report = {}
    for label, r, on, graph, allow, combine, unaligned, want in [
        ("four folded", 4, True, True, True, False, False, "joined/no-block/mix"),
        ("one plain", 1, True, True, True, False, False, "joined/no-block/mix"),
        ("flag off", 4, False, True, True, False, False, "stock/inject/mix"),
        ("eager", 4, True, False, True, False, False, "stock/inject/mix"),
        ("uncertified rows", 8, True, True, True, False, False, "stock/inject/mix"),
        ("separate expert fork", 4, True, True, False, True, False, "stock/inject+combine/mix"),
        ("deferred operand fallback", 4, True, True, True, True, False, "stock/inject+combine/mix"),
        ("uncertified offset", 4, True, True, True, False, True, "stock/inject/mix"),
    ]:
        for final in (False, True):
            events.clear()
            c = SimpleNamespace(
                hc_mnnvl_workspace=(12, 34) if on else None,
                _decode_graph_step=graph,
                hc_rows_tc=True,
                hc_lowrank=256,
                hc_count=4,
                eps=1e-6,
                tp_sum=reduce,
            )
            d = torch.bfloat16
            part = torch.zeros((r, 2048), dtype=d)
            h = torch.zeros((r, 8208), dtype=d)[:, int(unaligned) : 8192 + int(unaligned)]
            g = torch.ones((r, 4), dtype=d)
            x = ns["_tp_partial"](c, part, allow_hc_mnnvl=allow)
            pre = tuple(events)
            result = ns["_hc_site"](
                c,
                h,
                x,
                g,
                None,
                None,
                None,
                not final,
                part if combine else None,
                g[:, :1] if combine else None,
            )
            assert (
                "/".join(events) == want
                and result[0].data_ptr() != h.data_ptr()
                and result[1:] == (23, None if final else 19)
            )
            if not allow:
                assert pre == ("stock",), "expert sum must precede the separate stream join"
            report[label] = dict(events=events.copy(), before_site=pre, final_returns_None=True)
    print(
        json.dumps(
            dict(
                scope="dispatch only, no real collective, CUDA values or timing",
                torch=torch.__version__,
                cases=report,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
