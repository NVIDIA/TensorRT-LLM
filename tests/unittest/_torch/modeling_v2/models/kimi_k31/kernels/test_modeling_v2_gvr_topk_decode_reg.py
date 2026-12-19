# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused correctness test for the register-resident GVR top-k kernel."""

import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    gvr_topk_decode_host as host,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    gvr_topk_decode_reg as device,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103, cutedsl=True)


def test_register_kernel_selects_exact_topk_for_varlen_rows() -> None:
    rows, width, top_k = 4, 1024, 512
    plan = host.route(rows, width, width, top_k, num_sms=148, sm_version=103)
    assert (plan["kernel"], plan["tpl"]) == (
        "reg",
        (256, 1, 8, 1, True, True, False, 1024),
    )

    generator = torch.Generator(device="cuda").manual_seed(31)
    order = torch.rand((rows, width), generator=generator, device="cuda").argsort(dim=1)
    logits = (order.float() - width // 2) * 0.25
    lengths = torch.tensor([1024, 1000, 768, 513], dtype=torch.int32, device="cuda")
    out = torch.full((rows, top_k), -1, dtype=torch.int32, device="cuda")

    compiled = device.get_compiled__reg(plan["tpl"], varlen=True, hint_free=True)
    runtime = plan["rt"]
    smem_bytes = device.STATIC_BYTES + plan["smem"]
    compiled(
        logits,
        out,
        lengths,
        out,
        width,
        runtime["CMP"],
        runtime["QC"],
        smem_bytes,
    )
    torch.cuda.synchronize()

    for row, length in enumerate(lengths.tolist()):
        expected = logits[row, :length].topk(top_k).indices.int().sort().values
        actual = out[row].sort().values
        assert torch.equal(actual, expected)
        assert torch.all((out[row] >= 0) & (out[row] < length))
        assert torch.all(actual[1:] != actual[:-1])
