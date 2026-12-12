#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks of source and host dispatch, not a simulation of floating-point arithmetic."""

from __future__ import annotations

import ast
import functools
import json
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, NamedTuple

BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
TARGET = Path(
    "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default"
)
OP = TARGET / "ops/ssm/gdn_in_proj_conv__verify.py"
MM = TARGET / "ops/gemm/low_m_bf16_mm__decode.py"
MODEL = TARGET / "modeling.py"
TEST = Path("tests/unittest/_torch/modeling_v2/models/qwen4_exp") / TARGET.name / "test_ssm_ops.py"
Warp = namedtuple("Warp", "output_tile token_tile k_tile stages b_loaders")


def tree_subset(source, keep, env: dict[str, Any]) -> dict[str, Any]:
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if keep(n)]
    exec(compile(tree, "<selected host functions>", "exec"), env)
    return env


def named(tree, name):
    return next(n for n in tree.body if getattr(n, "name", None) == name)


class LegacyExtent(ast.NodeTransformer):
    count = 0

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr == "conv_dim":
            self.count += 1
            return ast.Name(id="CONV_DIM", ctx=ast.Load())
        return node


def check_bodies(before, after):
    old, new = ast.parse(before), ast.parse(after)
    helpers = (
        "_ldg_i32p",
        "_ldg_bf16p",
        "_stg_bf16",
        "_round_bf16",
        "_mul_bf16",
        "_add_rn",
        "_silu",
    )
    for name in helpers:
        assert ast.dump(named(old, name)) == ast.dump(named(new, name)), name
    old, new = [named(t, "_InProjConvKernel") for t in (old, new)]
    assert ast.dump(named(old, "__call__")) == ast.dump(named(new, "__call__"))
    transform = LegacyExtent()
    assert ast.dump(named(old, "kernel")) == ast.dump(transform.visit(named(new, "kernel")))
    assert transform.count == 3
    return {"unchanged": list(helpers) + ["CuTe launcher", "entire CuTe kernel except 3 C extents"]}


def dispatch(mm, op, model):
    # Substitutes only FI's tactic constructor/validator on this CPU (never a numerical oracle).
    fw = NS(WarpSplitKTactic=Warp, validate_tactic=lambda *a: None)
    direct = NS(
        DirectTactic=namedtuple("Direct", "bs outputs rows_per_block"),
        default_tactic=lambda *a: NS(rows_per_block=1),
        validate_tactic=lambda *a: None,
    )
    plans = tree_subset(
        mm,
        lambda n: getattr(n, "name", None) in ("_Plan", "_d", "_w", "plan")
        or (
            isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name)
            and n.target.id == "_TABLE"
        ),
        dict(_fi_warp=fw, _fi_direct=direct, functools=functools, NamedTuple=NamedTuple),
    )
    lowm = NS(plan=plans["plan"])
    env = tree_subset(
        op,
        lambda n: isinstance(n, ast.Assign) or getattr(n, "name", "") == "fused_tactic",
        dict(_fw=fw, _lowm=lowm, GdnInProjConv=lambda: None),
    )
    fused = env["fused_tactic"]
    assert env["QWEN4_TP4"] == (2048, 3088, 2048)
    assert lowm.plan(4, 3088, 2048) == ("warp", (16, 8, 256, 8, 2))
    assert fused(4, 3088, 2048) == Warp(16, 8, 256, 8, 2)
    assert all(fused(m, 3088, 2048) is None for m in (1, 2, 3, 8, 12, 16, 17))
    assert fused(4, 3328, 2048) is None and fused(4, 12352, 2048) is None
    assert all(fused(m) is None for m in (1, 2, 17))
    assert all(fused(m) == lowm.plan(m, 4128, 2560).tactic for m in (3, 4, 6, 8, 16))
    gate = tree_subset(
        model,
        lambda n: getattr(n, "name", "") == "_gdn_in_proj_conv_tactic",
        dict(
            _GDN_IN_PROJ_CONV_DIM=2560,
            _GDN_IN_PROJ_N_OUT=4128,
            _Q4_GDN_IN_PROJ_GEOMETRY=env["QWEN4_TP4"],
            _gdn_in_proj_conv_fused_tactic=fused,
            torch=NS(bfloat16="bf16", int32="i32"),
        ),
    )["_gdn_in_proj_conv_tactic"]

    def tensor(shape, strides, dtype):
        return NS(
            shape=shape,
            dtype=dtype,
            is_contiguous=lambda: True,
            stride=lambda i=None: strides if i is None else strides[i],
        )

    x = tensor((4, 2048), (2048, 1), "bf16")
    w, cw = tensor((2048, 3088), (1, 2048), "bf16"), tensor((2048, 4), (4, 1), "bf16")
    core = NS(
        conv_dim=2048, _bound=NS(pools=NS(conv=[NS(dtype="bf16")]), int_conv=[NS(dtype="bf16")])
    )
    indices = tensor((1,), (1,), "i32")
    args = (core, x, NS(in_proj_dec=w, conv_w=cw), indices, (indices,), 0)
    assert gate(*args, 4) is None
    core.q4_gdn_in_proj_conv = True
    assert gate(*args, 4) == Warp(16, 8, 256, 8, 2) and gate(*args, 2) is None
    core._bound.int_conv[0].dtype = "fp32"
    assert gate(*args, 4) is None
    core._bound.int_conv[0].dtype = "bf16"
    for kind, t in [("warp", (16, 8, 128, 11, 2)), ("direct", (64, 2, 1)), ("cublas", ())]:
        lowm.plan = lambda *args: plans["_Plan"](kind, t)
        try:
            gate(*args, 4)
        except RuntimeError as exc:
            assert "Qwen4 GDN fusion refused" in str(exc) and kind in str(exc)
        else:
            raise AssertionError("changed baseline plan did not fail fast")
    return {
        "control_plan_at_M4_N3088_K2048": ["warp", 16, 8, 256, 8, 2],
        "refusals_checked": [
            "other M/N/K",
            "default off",
            "non-c1",
            "fp32 window",
            "changed warp tactic",
            "direct",
            "cublas",
        ],
        "legacy_M": [1, 2, 3, 4, 6, 8, 16, 17],
    }


def main():
    root = Path(sys.argv[1]).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *map(str, args)], text=True)

    assert git("rev-parse", "HEAD").strip() == BASE
    paths = set(git("diff", "--name-only", BASE).splitlines())
    assert paths == set(map(str, (MODEL, OP, TEST))), paths

    def base(path):
        return git("show", f"{BASE}:{path}")

    for path in paths:
        compile((root / path).read_bytes(), path, "exec")
    model = (root / MODEL).read_text()
    for name in ("_gdn_verify", "_decode_projection", "_step_projection"):
        assert ast.dump(named(ast.parse(base(MODEL)), name)) == ast.dump(
            named(ast.parse(model), name)
        )
    op = (root / OP).read_text()
    assert base(MM) == (root / MM).read_text()
    print(
        json.dumps(
            {
                "base": BASE,
                "syntax_checked": sorted(paths),
                **check_bodies(base(OP), op),
                "host_logic_only": dispatch(base(MM), op, model),
                "gpu_executed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
