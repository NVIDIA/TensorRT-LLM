#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-only GB300 dispatch probe; --time adds an isolated rotating-weight A/B race."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

PKG = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default"
PLAN = "warp", (16, 8, 256, 8, 2)
M, N, K, C = 4, 3088, 2048, 2048
LAYERS, REPLAYS, BLOCKS = 30, 12, 5


def require(ok, message):
    if not ok:
        raise RuntimeError("NO-GO: " + message)


def fingerprint(root, manifest, module):
    path = Path(module.__file__).resolve()
    rel = path.relative_to(root).as_posix()
    entries = manifest["targets"] + manifest["unchanged_dependencies"]
    expected = next(row for row in entries if row["path"] == rel)["patched_sha256"]
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    require(got == expected, f"{path}: {got} != {expected}")
    return {"path": str(path), "sha256": got}


def make_layer(torch):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x, w, cw = rand(M, K) * 0.5, rand(N, K).mul_(0.03).t(), rand(C, 4) * 0.4
    # Same per-slot gap as an interleaved pool, different backing stores for A and B.
    page, win = rand(4, 3, C, 3), rand(4, M, C, 3)
    return (x, w, cw, (page, win), (page.clone(), win.clone()))


def calls(model, op, slots, rows, tactic):
    def baseline(layer):
        x, w, cw, (page, win), _ = layer
        proj = model._decode_projection(x, w)
        conv = model.causal_conv1d_token_major(
            proj[:, :C], 1, page[:, 1], cw, slots, win, rows, -1, True, True
        )
        return proj, conv

    def fused(layer):
        x, w, cw, _, (page, win) = layer
        return op.gdn_in_proj_conv(x, w, cw, page[:, 1], slots, win, rows, -1, M, tactic, True)

    return baseline, fused


def bitcheck(torch, a, b, layer):
    for label, x, y in zip(("projection", "conv", "pool", "windows"), a + layer[3], b + layer[4]):
        require(
            torch.equal(x.view(torch.int16), y.view(torch.int16)), f"{label} differs in raw bits"
        )


def capture(torch, fn, layers):
    # Separate layer operands: the synthetic chain measures two actual launches vs one, not a
    # single repeatedly L2-resident weight. It does not model the rest of a decode step.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in layers:
            fn(layer)
    return graph


def race(torch, baseline, fused, first):
    from cuda.bindings import driver

    err, l2 = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, torch.cuda.current_device()
    )
    require(err == driver.CUresult.CUDA_SUCCESS and l2 > 0, "cannot verify device L2 size")
    weight_bytes = LAYERS * N * K * 2
    require(weight_bytes > 2 * l2, "weight working set is not larger than twice L2")
    layers = [first] + [make_layer(torch) for _ in range(LAYERS - 1)]
    for layer in layers:
        bitcheck(torch, baseline(layer), fused(layer), layer)
    torch.cuda.synchronize()
    graphs = [capture(torch, fn, layers) for fn in (baseline, fused)]
    for _ in range(3):
        for g in graphs:
            g.replay()
    torch.cuda.synchronize()

    def elapsed(graph):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        stop.record()
        stop.synchronize()
        return 1000 * start.elapsed_time(stop) / (REPLAYS * LAYERS)

    abba = [[elapsed(graphs[i]) for i in (0, 1, 1, 0)] for _ in range(BLOCKS)]
    gains = [(a + a2 - b - b2) / 2 for a, b, b2, a2 in abba]
    noise = median(abs(a - a2) for a, _, _, a2 in abba)
    return {
        "unit": "us/layer",
        "timing_scope": "isolated graph, not device step",
        "l2_bytes": l2,
        "weight_bytes": weight_bytes,
        "ABBA": abba,
        "gains": gains,
        "median_gain": median(gains),
        "median_A_A2_gap": noise,
        "screen_pass": min(gains) > 0 and median(gains) > noise,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path, help="full, patched editable checkout")
    ap.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("target-manifest.json")
    )
    ap.add_argument("--time", action="store_true", help="also compare CUDA-event ABBA blocks")
    args = ap.parse_args()
    import torch

    require(torch.cuda.get_device_capability() == (10, 3), "requires SM103")
    root, manifest = args.repo.resolve(), json.loads(args.manifest.read_text())
    model, lowm, op, conv = [
        importlib.import_module(PKG + "." + name)
        for name in (
            "modeling",
            "ops.gemm.low_m_bf16_mm__decode",
            "ops.ssm.gdn_in_proj_conv__verify",
            "ops.ssm.causal_conv1d_token_major__verify",
        )
    ]
    hashes = [fingerprint(root, manifest, module) for module in (model, lowm, op, conv)]
    require(model._DECODE_PROJ_PDL and model._GDN_CONV_PDL_WAIT, "control runs with PDL enabled")
    plan = lowm.plan(M, N, K)
    require((plan.kind, plan.tactic) == PLAN, f"actual low-M plan is {plan!r}, expected {PLAN!r}")
    torch.manual_seed(23349)
    layer = make_layer(torch)
    x, w, cw, (page, win), _ = layer
    slots, rows = (torch.tensor([v], device="cuda", dtype=torch.int32) for v in (2, 1))
    core = NS(
        conv_dim=C, q4_gdn_in_proj_conv=True, _bound=NS(pools=NS(conv=[page[:, 1]]), int_conv=[win])
    )
    tactic = model._gdn_in_proj_conv_tactic(
        core, x, NS(in_proj_dec=w, conv_w=cw), slots, (rows,), 0, M
    )
    fi = lowm._fi_warp
    require(
        tactic == fi.WarpSplitKTactic(*plan.tactic), "model gate did not return the actual tactic"
    )
    baseline, fused = calls(model, op, slots, rows, tactic)
    with patch.object(fi, "run_warp_splitk_dense", wraps=fi.run_warp_splitk_dense) as a:
        gold = baseline(layer)
    require(
        a.call_count == 1 and a.call_args.args[-1] == tactic,
        "reference did not dispatch the expected FI tactic",
    )
    with patch.object(op, "_launch", wraps=op._launch) as b:
        test = fused(layer)
    require(
        b.call_count == 1 and b.call_args.args[-2] == tactic,
        "fused entry did not launch the identical tactic",
    )
    bitcheck(torch, gold, test, layer)
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "flashinfer": version("flashinfer-python"),
        "flashinfer_kernel_sha256": hashlib.sha256(Path(fi.__file__).read_bytes()).hexdigest(),
        "loaded": hashes,
        "actual_plan": plan,
        "dispatch_and_bits": "pass",
    }
    timings = race(torch, baseline, fused, layer) if args.time else None
    if timings is not None:
        result["race"] = timings
    print(json.dumps(result, indent=2), flush=True)
    if timings is not None:
        require(timings["screen_pass"], "isolated gain is not repeatable above A/A2 drift")


if __name__ == "__main__":
    main()
