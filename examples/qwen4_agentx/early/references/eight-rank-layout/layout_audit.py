#!/usr/bin/python3.11 -I
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU source/shape audit, not an engine or a timing emulator. Run with python3.11 -I -B."""

from __future__ import annotations
import __future__

import argparse
import ast
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PIN = "b6155672f2fe81d47a8e239121daf13e201f6465"
FAMILY = "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp"
TARGET = FAMILY + "/qwen3_8_flash_next_fp8__sm_10x__default"
FIXTURE = (
    "tests/unittest/_torch/modeling_v2/models/qwen4_exp/"
    "qwen4_35b_a3b_bf16__sm_103__tp1/test_routing.py"
)
ENV = dict(
    os.environ,
    TZ="UTC",
    LC_ALL="C",
    PATH="/usr/bin:/bin",
    GIT_OPTIONAL_LOCKS="0",
    GIT_NO_LAZY_FETCH="1",
    GIT_PAGER="cat",
)


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["/usr/bin/git", "-C", str(repo), *args], env=ENV)


def select_defs(text: str, names: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute just the named pure definitions/initializers, not library imports or GPU code."""
    nodes: list[ast.stmt] = []
    found: set[str] = set()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            key = node.name
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            key = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
        else:
            continue
        if key in names:
            nodes.append(node)
            found.add(key)
    assert found == set(names), (found, names)
    ns = dict(extra or {})
    exec(
        compile(
            ast.Module(nodes, type_ignores=[]),
            "<selected pinned definitions>",
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        ns,
    )
    return ns


def rank_shapes(s):
    router = select_defs(s["route"], ["_LAYOUTS", "layout"])["layout"]
    mamba = select_defs(s["mamba"], ["mamba_effective_tp_size"])["mamba_effective_tp_size"]
    fixture = select_defs(s["fixture"], ["_CONFIG"])["_CONFIG"]
    cfg, vcfg = [SimpleNamespace(**fixture[k]) for k in ("text_config", "vision_config")]
    declared = (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_experts,
        cfg.num_attention_heads,
        cfg.linear_num_value_heads,
        cfg.vocab_size,
    )
    assert declared == select_defs(s["model"], ["_QWEN4_35B_A3B_SHAPE"])["_QWEN4_35B_A3B_SHAPE"]
    assert cfg.num_experts_per_tok == 8 and cfg.moe_intermediate_size == 512
    w = select_defs(
        s["weights"],
        [
            "FP8_BLOCK",
            "IN_PROJ_ROW_ALIGN",
            "moe_tpb_enabled",
            "attention_tp_size",
            "_heads",
            "rank_dims",
            "tpb_blocks",
        ],
        dict(
            SimpleNamespace=SimpleNamespace,
            mamba_effective_tp_size=mamba,
            moe_tpb_requested=lambda: True,
            PLE_TABLE_DTYPE="e4m3",
        ),
    )
    share = select_defs(s["pool"], ["_share"])["_share"]
    table = select_defs(s["low_m"], ["_d", "_w", "_TABLE"])["_TABLE"]
    cute = select_defs(s["cute"], ["GEOMETRIES"])["GEOMETRIES"]
    # tp_size=world, one PP, one CP, four physical GPUs per node unless explicitly local.
    cases = [
        ("tp4", 4, 4, 1, False, 4),
        ("tep4", 4, 1, 4, False, 4),
        ("tp8", 8, 8, 1, False, 4),
        ("tep8", 8, 1, 8, False, 4),
        ("tp8_moetp4_ep2", 8, 4, 2, False, 4),
        ("dep8", 8, 1, 8, True, 4),
        ("tp8_single_host", 8, 8, 1, False, 8),
    ]
    expected = ["tp4", "tep4", None, None, None, "dep8", None]
    result, blocks = {}, {}
    for (label, world, mt, ep, dp, per_node), want in zip(cases, expected, strict=True):
        by_rank = []
        for r in range(world):
            m = SimpleNamespace(
                world_size=world,
                tp_size=world,
                tp_rank=r,
                rank=r,
                pp_size=1,
                cp_size=1,
                moe_cluster_size=1,
                attn_tp_size=world,
                moe_tp_size=mt,
                moe_ep_size=ep,
                enable_lm_head_tp_in_adp=False,
                enable_attention_dp=dp,
                is_multi_node=lambda: world > per_node,
                has_cp_helix=lambda: False,
            )
            assert router(m) == want
            d = w["rank_dims"](cfg, vcfg, m, mtp_enabled=True, dtype="bf16")
            assert (d.heads_kv, d.kv_head_start) == share(2, 1 if dp else world, 0 if dp else r)
            by_rank.append(d)
        d = by_rank[0]
        shapes = [(d.attn_in_rows, d.hidden), (d.in_proj_rows, d.hidden), (d.hidden, d.q_width)]
        assert d.q_width == d.value_dim
        result[label] = dict(
            route=want,
            rr_eligible_if_requested=d.moe_tpb,
            heads_qkv=[d.heads_q, d.heads_kv],
            kv_ids=[a.kv_head_start for a in by_rank],
            gdn_heads=[d.num_k_heads, d.num_v_heads],
            cute=(d.num_k_heads, d.num_v_heads) in cute,
            gdn_in_live=sum(d.in_proj_split),
            gdn_conv=d.conv_dim,
            local_whole_experts=d.local_experts,
            whole_inter=d.moe_inter,
            local_vocab=d.vocab // (1 if dp else world),
            nk_M4={
                str(k): next((t[0] for b, t in table.get(k, ()) if b >= 4), "cublas")
                for k in shapes
            },
        )
        if label in ("tp4", "tp8"):
            owners = Counter(b for a in by_rank for b in w["tpb_blocks"](a))
            assert set(owners) == {(e, b) for e in range(256) for b in range(4)}
            blocks[label] = dict(
                unique=len(owners),
                enumerated=owners.total(),
                multiplicities=sorted(set(owners.values())),
            )
    assert blocks["tp4"]["multiplicities"] == [1] and blocks["tp8"]["multiplicities"] == [2]
    assert result["tp8"]["nk_M4"] == {
        "(2304, 2048)": "cublas",
        "(1552, 2048)": "cublas",
        "(2048, 512)": "warp",
    }
    assert result["tp4"]["cute"] and not result["tp8"]["cute"] and not result["tep8"]["cute"]
    return result, blocks


def numerical_counterexample():
    # Positive finite E4M3FN; the example is not a tie. One row: 64 ones followed by 64 threes.
    values = [m * 2**-9 for m in range(8)] + [
        (1 + m / 8) * 2 ** (e - 7) for e in range(1, 16) for m in range(8) if (e, m) != (15, 7)
    ]

    def one_after_roundtrip(amax):
        scale = amax / 448
        code = min(values, key=lambda x: abs(x - 1 / scale))
        return {"code_value": code, "dequantized": code * scale}

    full, half = one_after_roundtrip(3), one_after_roundtrip(1)
    assert full["code_value"] == 144 and half["code_value"] == 448
    return dict(first_element_of_128=full, first_element_of_independent_64=half)


def route_examples() -> dict[str, dict[str, list[int]]]:
    """Ownership only. Count 128-channel block-equivalents for a single row, not kernel time."""
    cases = {
        "balanced": [32 * j for j in range(8)],
        "two_in_each_of_four": [32 * (j // 2) + j % 2 for j in range(8)],
        "same_window": list(range(8)),
    }
    result = {}
    for name, ids in cases.items():
        windows = [4 * sum(e // 32 == r for e in ids) for r in range(8)]
        blocks = [sum((e + b) % 8 == r for e in ids for b in range(4)) for r in range(8)]
        assert sum(windows) == sum(blocks) == 32
        result[name] = dict(ids=ids, tp4_rr=[8] * 4, eight_windows=windows, hypothetical_rr8=blocks)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path, help="checkout with the public baseline object")
    args = p.parse_args()
    paths = dict(
        route=FAMILY + "/routing.py",
        weights=TARGET + "/weights.py",
        model=TARGET + "/modeling.py",
        pool=TARGET + "/pool.py",
        low_m=TARGET + "/ops/gemm/low_m_bf16_mm__decode.py",
        cute=TARGET + "/ops/ssm/gdn_cached_replay_cute__verify.py",
        fixture=FIXTURE,
        mamba="tensorrt_llm/_torch/pyexecutor/config_utils.py",
    )
    src = {key: git(args.repo, "show", f"{PIN}:{path}").decode() for key, path in paths.items()}
    layouts, blocks = rank_shapes(src)
    print(
        json.dumps(
            dict(
                revision=PIN,
                layouts=layouts,
                block_owners=blocks,
                synthetic_examples=route_examples(),
                independent_scale=numerical_counterexample(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
