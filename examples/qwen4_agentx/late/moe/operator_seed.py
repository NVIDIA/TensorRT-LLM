# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emit a named experiment preimage to stdout. No checkout edits, compiler or imports from the input."""

import argparse
import hashlib
import sys
from pathlib import Path

STOCK = "64d61994f4089d353b58344a654eeb8e7dce1d999ff9b44891a95b3a6eeb2d84"
END = "} // anonymous\n} // kernels::fp8_block_moe_tpb\nTRTLLM_MV2_NAMESPACE_END\n"


def prefix(text, marker):
    if text.count(marker) != 1:
        raise ValueError("expected one source boundary")
    return text[: text.index(marker)]


def seed(mode, source):
    if hashlib.sha256(source).hexdigest() != STOCK:
        raise ValueError("not the pinned TensorRT-LLM FP8 expert translation unit")
    text = source.decode("utf-8")
    if mode == "resident":
        # Keep the producer through its last per-cluster store. The separate finalizer
        # replaces the rank-local grid reduction and is not part of this preimage.
        return prefix(text, "    // ---- past the grid counter") + "#endif\n}\n\n" + END
    if mode != "collective":
        raise ValueError("unknown preimage")
    text = prefix(text, "int smemOptinTpb(int device)\n")
    decl = (
        "template <class Geo, int CS, bool kSh>\n"
        "__global__ void __launch_bounds__(Geo::kThreads, 1) fp8BlockMoeTpbKernel("
    )
    marker = "    static_assert(!kSh || CS == 4,"
    if text.count(decl) != 1 or text.count(marker) != 1:
        raise ValueError("kernel declaration changed")
    return (
        text.replace(
            decl, 'extern "C" __global__ void __launch_bounds__(192, 1) q4_expert_stock('
        ).replace(
            marker,
            "    using Geo = Qwen4A3b; constexpr int CS = 4; constexpr bool kSh = true;\n" + marker,
        )
        + END
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("resident", "collective"))
    ap.add_argument("source", type=Path, help="the single published fp8BlockMoeTpb.cu file")
    args = ap.parse_args()
    sys.stdout.buffer.write(seed(args.mode, args.source.read_bytes()).encode("utf-8"))
