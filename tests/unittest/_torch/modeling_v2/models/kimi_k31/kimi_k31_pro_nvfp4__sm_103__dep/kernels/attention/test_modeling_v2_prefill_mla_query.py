# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


def test_ragged_prefill_absorption_matches_bf16_bmm_and_preserves_rope_columns() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.attention import (
        prefill_mla_query,
    )

    rows = 4097
    generator = torch.Generator(device="cuda").manual_seed(558)
    q = torch.randn((rows, 96, 192), device="cuda", dtype=torch.bfloat16, generator=generator)
    q[:2, :, :128].mul_(128)
    w = torch.randn((96, 512, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    nope, pe = q.split((128, 64), dim=-1)
    raw = torch.full((rows + 1, 128, 576), 0xA5, device="cuda", dtype=torch.uint8)
    padded = torch.full((rows + 1, 128, 72), 19.0, device="cuda", dtype=q.dtype)[..., 8:]
    prefill_mla_query.write_prefill_mla_query(
        nope, w, pe, raw[:rows].view(torch.float8_e4m3fn), padded[:rows]
    )

    reference = torch.bmm(nope.transpose(0, 1), w.transpose(1, 2))
    for head in range(0, 96, 8):
        part = reference[head : head + 8].transpose(0, 1)
        expected = part.float().clamp(-448, 448).to(torch.float8_e4m3fn)
        assert torch.equal(raw[:rows, head : head + 8, :512], expected.view(torch.uint8))
    assert torch.count_nonzero(raw[:rows, 96:, :512]) == 0
    assert torch.equal(padded[:rows, :96], pe)
    assert torch.count_nonzero(padded[:rows, 96:]) == 0
    assert torch.all(raw[:, :, 512:] == 0xA5)
    assert torch.all(raw[rows] == 0xA5)
    assert torch.all(padded[rows] == 19)
