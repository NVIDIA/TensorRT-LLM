# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unscored MPS diagnostic. Render a diff against the caller's own pinned source, without changing it."""

import argparse
import ast
import difflib
import hashlib
from pathlib import Path

ENTRIES = ("_executor_loop", "_executor_loop_overlap")
EXEC = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
POOL = "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/pool.py"
PINS = {
    EXEC: "3fa05ab40374edc6fa5278c9d6c678e9ed3c0f4e6a76dbccc3a04631bb3334b4",
    POOL: "5f42caefb6d6379f67db50bb62a2792fb78121bd6efca4ce048ae9f41c9ffec1",
}
LIMIT = {"context": 27 << 30, "generation": 56 << 30}
HOST = {"context": 96 << 30, "generation": 64 << 30}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def witness_sm(method):
    import os

    import torch

    role = os.environ["TRTLLM_DISAGG_ROLE"]
    cap = os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"]
    need(
        role in LIMIT
        and method in ENTRIES
        and cap in ("50", "100")
        and (role != "generation" or cap == "100"),
        "Unexpected role or cap.",
    )
    need(
        torch.cuda.is_initialized() and torch.cuda.current_device() == 0,
        "Not the selected execution-thread context.",
    )
    device = torch.cuda.get_device_properties(0)
    n = device.multi_processor_count
    need(
        (device.major, device.minor) == (10, 3) and type(n) is int and n > 0, "Unexpected hardware."
    )
    print("AGENTX_MPS_SM", role, method, cap, n, flush=True)


def witness_pool(cm, kv, index, ssm, ple):
    import os

    role = os.environ["TRTLLM_DISAGG_ROLE"]
    need(role in LIMIT and cm.mapping.rank == 0, "Unexpected model rank.")
    quotas = {type(t).__name__: t.quota for t in cm.impl.init_config.cache_tiers}
    device = quotas["GpuCacheTierConfig"]
    host = quotas["HostCacheTierConfig"]
    need(
        len(quotas) == 2
        and type(device) is int
        and 0 < device <= LIMIT[role]
        and host == HOST[role],
        "Allocation does not meet the fixed-pool contract.",
    )

    def extent(values):
        ns = {int(t.shape[0]) for t in values}
        need(len(ns) == 1 and min(ns) > 0, "Unequal or empty extents.")
        return ns.pop()

    print(
        "AGENTX_MPS_POOL",
        role,
        device,
        host,
        extent(p.k for p in kv.values()),
        extent(index.values()),
        extent(ssm.values()),
        int(ple.shape[0]),
        flush=True,
    )


def render(rel, data):
    need(hashlib.sha256(data).hexdigest() == PINS[rel], "Wrong source for this hook.")
    s = data.decode()
    ls = s.splitlines(True)
    package = "tensorrt_llm._torch.pyexecutor.mps_allocation"
    if rel == EXEC:
        (cls,) = (
            q for q in ast.parse(s).body if isinstance(q, ast.ClassDef) and q.name == "PyExecutor"
        )
        points = []
        for m in ENTRIES:
            (fn,) = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == m)
            need(
                [ast.unparse(n) for n in fn.body[:2]]
                == [
                    "torch.cuda.set_device(self.device_id)",
                    "CUASSERT(cudart.cudaSetDevice(self.device_id))",
                ],
                "Moved context setup.",
            )
            points.append((fn.body[1].end_lineno, m))
        for n, m in sorted(points, reverse=True):
            ls.insert(n, f"        from {package} import witness_sm\n        witness_sm({m!r})\n")
        out = "".join(ls)
    else:
        anchor = "    return RankPools(pool_idx, index_cache, position_cache, kv, conv, ssm, (ple_conv, ple_ngram))\n"
        need(s.count(anchor) == 1, "Ambiguous pool bind.")
        out = s.replace(
            anchor,
            "    if not cm.is_estimating_kv_cache:\n"
            f"        from {package} import witness_pool\n"
            "        witness_pool(cm, kv, index_cache, ssm, ple_conv)\n" + anchor,
        )
    compile(out, rel, "exec")
    return "".join(
        difflib.unified_diff(s.splitlines(True), out.splitlines(True), "a/" + rel, "b/" + rel)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_root", type=Path)
    ap.add_argument("which", choices=["sm", "pool"])
    a = ap.parse_args()
    r = EXEC if a.which == "sm" else POOL
    print(render(r, (a.source_root / r).read_bytes()), end="")


if __name__ == "__main__":
    main()
