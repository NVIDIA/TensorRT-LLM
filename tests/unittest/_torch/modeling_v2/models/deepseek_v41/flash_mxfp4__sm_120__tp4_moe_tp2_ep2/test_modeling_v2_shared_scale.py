# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test the SM120 loader and Triton kernels independently of the routed MoE extension."""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models import deepseek_v41

E4M3 = torch.float8_e4m3fn


def _python_module(relative: str) -> ModuleType:
    # Import just the Python implementation on CPU and other Blackwell hosts. Importing the
    # target package also requires its SM120-only native extension, unused by these functions.
    target = "flash_mxfp4__sm_120__tp4_moe_tp2_ep2"
    path = Path(deepseek_v41.__file__).parent / target / relative
    spec = importlib.util.spec_from_file_location(
        f"{deepseek_v41.__name__}.{target}.{path.stem}", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_only
def test_loaded_pieces_decode_to_the_checkpoint_slices() -> None:
    """Overlapping K128 blocks share activation scales and contribute each down column once."""
    reference = _python_module("ops/moe/shared_expert_fp8_1x128.py")
    scales = torch.ones((512, 2))
    scales[-1, 1] = 2.0**-127
    assert torch.equal(reference.row_scales(reference.packed_row_scales(scales), 256), scales)

    load_shared_expert = _python_module("moe_weights.py").load_shared_expert
    hidden, inter, tp = 128, 2304, 4
    part, pp = inter // tp, 640
    ckpt = {}
    for w in ("w1", "w3", "w2"):
        rows, cols = (hidden, inter) if w == "w2" else (inter, hidden)
        ckpt[w + ".weight"] = torch.ones(rows, cols).to(E4M3)
        code = torch.full((rows // 32, cols // 32), 127, dtype=torch.uint8)
        if w == "w2":
            code[:, 20:24] += 20
        else:
            code[20:24] += 20
        ckpt[w + ".scale"] = code.view(torch.float8_e8m0fnu) if w == "w3" else code
    expected = torch.ones(inter, device="cpu")
    expected[640:768] = 2**20
    total = torch.zeros(hidden, inter, device="cpu")
    for rank in range(tp):
        se = SimpleNamespace(
            part=part,
            part_p=pp,
            w13=torch.empty(2 * pp, hidden, dtype=E4M3, device="cpu"),
            w13_s=torch.empty(2 * pp, hidden // 128, device="cpu"),
            w2=torch.empty(hidden, pp, dtype=E4M3, device="cpu"),
            w2_s=torch.empty(hidden, pp // 128, device="cpu"),
        )
        load_shared_expert(se, ckpt, "", "cpu", tp, rank)
        start = rank * part // 128 * 128
        got13 = se.w13.float() * se.w13_s.repeat_interleave(128, 1)
        assert torch.equal(got13, expected[start : start + pp].repeat(2)[:, None].expand_as(got13))
        got2 = se.w2.float() * se.w2_s.repeat_interleave(128, 1)
        assert (got2 != 0).sum().item() == hidden * part
        total[:, start : start + pp] += got2
    assert torch.equal(total, expected.expand_as(total))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="requires Blackwell FP8 and PDL",
)
def test_shared_decode_extreme_product() -> None:
    """Check the two SM120 accumulators before and after cancellation inside a split."""
    kernels = _python_module("kernels/moe/shared_decode.py")

    m, n, k = 16, 64, 256
    g = torch.full((m, 2 * k), 16.0, dtype=torch.bfloat16, device="cuda")
    g[:, k:] = 24 * 2.0**-23
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    xq = torch.full((m, k), 384.0, device="cuda").to(E4M3)
    xs = torch.full((m, 2), 2.0**-23, dtype=torch.float32, device="cuda")
    sw = torch.full((n, 2), 2.0**-127, dtype=torch.float32, device="cuda")

    def run_down(w, limit):
        out.fill_(float("nan"))
        kernels._down_kernel[(1,)](
            g,
            w,
            sw,
            out,
            m,
            2 * k,
            k,
            2,
            n,
            448.0,
            -448.0,
            INTER=k,
            TM=m,
            BN=n,
            HAS_LIMIT=limit > 0,
            LIMIT=limit,
            NUM_STAGES=2,
            num_warps=4,
            launch_pdl=True,
        )

    for second, bits in ((0.0, 0x90), (-256.0, 0x30)):
        w = torch.full((n, k), 384.0, device="cuda")
        w[:, 128:] = second
        w = w.to(E4M3)
        for split in (1, 2):
            partials = torch.empty((split, m, n), device="cuda", dtype=torch.float32)
            counters = torch.zeros(4, device="cuda", dtype=torch.int32)
            # With two splits the second partial is -1.5 * 2**-127. FTZ would
            # drop it and lose the exact subnormal sum (BF16 bits 0x0030).
            for _ in range(split):
                out.fill_(float("nan"))
                kernels._gate_up_kernel[(4, split)](
                    xq,
                    xs,
                    w,
                    sw,
                    out,
                    partials,
                    counters,
                    m,
                    k,
                    2,
                    n,
                    K=k,
                    TM=m,
                    BN=16,
                    SUB=2 // split,
                    SPLIT=split,
                    NUM_STAGES=3,
                    num_warps=4,
                    launch_pdl=True,
                )
                assert (out.view(torch.int16) == bits).all()
                assert not counters.any()
        for limit in (0.0, 16.0, 2.0**54, 2.0**55):
            run_down(w, limit)
            assert (out.view(torch.int16) == bits).all()

    # With both halves at 2**57, the K128 dot times the activation
    # scale overflows FP32 before the weight scale can bring it back.
    # The exact sum is 256 * 448 * min(2**57, limit)**2 * 2**-127.
    g.fill_(2.0**57)
    w = torch.full((n, k), 448.0, device="cuda").to(E4M3)
    for limit, expected in ((0.0, 14.0), (2.0**57, 14.0), (2.0**54, 0.21875)):
        run_down(w, limit)
        assert (out == expected).all()
