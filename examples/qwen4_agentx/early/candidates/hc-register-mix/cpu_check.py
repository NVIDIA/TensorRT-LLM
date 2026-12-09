#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the candidate's weight packing with distinct integer tags and all BF16 bit patterns on CPU."""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def layouts(reg):
    import torch

    # The production packer only moves data. Integers as unique tags check every mapping,
    # including duplicates/missing coordinates which a small BF16-valued ramp could conceal.
    h, k, c = 2048, 256, 4
    tags = torch.arange(c * h * k, dtype=torch.int32).view(c * h, k)
    pair = torch.arange(h // 2)[:, None, None, None]
    load_i = torch.arange(8)[None, :, None, None]
    lane = torch.arange(32)[None, None, :, None]
    z = torch.arange(8)[None, None, None, :]
    row = ((lane // 4) % 4) * h + pair * 2 + lane // 16
    col = (2 * load_i + z // 4) * 16 + ((z // 2) % 2) * 8 + 2 * (lane % 4) + z % 2
    assert torch.equal(reg.pack_up(tags.t()), (row * k + col).int())
    bf = ((tags % 65536).to(torch.int16)).view(torch.bfloat16)
    assert torch.equal(reg.pack_up(bf.t()).view(torch.int16), (row * k + col).to(torch.int16))
    logical = torch.arange(k)
    physical = ((logical // 2) % 4) * 64 + (logical // 8) * 2 + logical % 2
    assert torch.equal(torch.sort(physical).values, logical)
    words = torch.empty_like(logical)
    words[physical] = logical
    expect = col.expand(1, 8, 32, 8)[0]
    assert torch.equal(words.view(4, 8, 8).permute(1, 0, 2).repeat(1, 8, 1), expect)
    # Enumerate each active MMA lane and its stream half: no row-8 register is consumed;
    # exactly one writer per [row,h], and the values picked from its partner are streams 2,3.
    for rows in (1, 4):
        seen = collections.Counter()
        for lane_i in range(32):
            g, tid = divmod(lane_i, 4)
            if g >= rows or tid % 2:
                continue
            out = tid // 2
            channels = [(2 * t + e) for t in (tid, tid ^ 1) for e in range(2)]
            assert channels == [4 * out + i for i in range(4)]
            seen[(g, out)] += 1
        assert len(seen) == 2 * rows and set(seen.values()) == {1}
    return {
        "unique_up_coordinates": c * h * k,
        "bf16_word_equality": True,
        "bijective_low_columns": k,
        "unique_mma_output_writers_rows": [1, 4],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="checkout with the register-mix patch applied")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized() and __debug__
    code = (
        args.repo
        / "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp"
        / "qwen3_8_flash_next_fp8__sm_10x__default/ops/hc/register_mix__decode.py"
    ).read_bytes()
    assert (
        hashlib.sha256(code).hexdigest()
        == "263b1a0629df3401de365c7433ad6a0346947406dd9f0ce3b8e17a278cecea3a"
    )
    tree = ast.parse(code)
    keep = {"_HIDDEN", "_STREAMS", "_RANK", "_STEPS", "_LOADS"}
    tree.body = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in keep
        )
        or getattr(n, "name", "") == "pack_up"
    ]
    scope = {"torch": torch}
    exec(compile(tree, "<pack_up and constants>", "exec"), scope)
    print(json.dumps(layouts(SimpleNamespace(pack_up=scope["pack_up"])), sort_keys=True))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
