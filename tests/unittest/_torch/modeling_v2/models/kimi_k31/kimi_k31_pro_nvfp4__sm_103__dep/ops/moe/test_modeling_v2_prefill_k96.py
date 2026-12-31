# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
    dep_nvfp4_megamoe as mega,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp  # noqa: E402


def test_k96_persistent_prefill_handles_partial_expert_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    for name in (mega._CTX_MOE_TACTIC_ENV, mega._CTX_MOE_RING_ENV, mega._CTX_MOE_CHUNK_ENV):
        monkeypatch.delenv(name, raising=False)
    rows, experts, hidden, intermediate = 1024, 16, 512, 512
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    generator = torch.Generator(device=device).manual_seed(9531)

    def encoded(shape: tuple[int, ...], low: int, high: int) -> torch.Tensor:
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device=device, generator=generator
        )

    # Each row has a live first route. Other experts independently exercise both sides of
    # the 128-row cutoff, full 256-row tiles, and the partial tile of a multi-tile expert.
    counts = torch.tensor(
        [1024, 1, 63, 127, 128, 129, 192, 255, 256, 257, 383, 384, 385, 512, 641, 900],
        device=device,
    )
    ws = mega.build_nvfp4_megamoe_workspace(
        None, 0, 1, experts, hidden, intermediate, 16, rows, device, rungs=(rows,), zero_eplb=True
    )
    bucket = ws.buckets[-1]
    live = torch.arange(rows, device=device)[:, None] < counts
    bucket.topk_idx.copy_(torch.where(live, torch.arange(experts, device=device), -1))
    bucket.topk_weights.copy_(
        torch.rand((rows, experts), device=device, generator=generator) * live
    )
    bucket.activation.copy_(encoded(tuple(bucket.activation.shape), 0, 256))
    bucket.activation_sf.copy_(encoded(tuple(bucket.activation_sf.shape), 32, 60))
    fc1_shape, fc2_shape = (
        (experts, 2 * intermediate, hidden // 2),
        (experts, hidden, intermediate // 2),
    )
    fc1 = encoded(fc1_shape, 0, 256)
    fc2 = encoded(fc2_shape, 0, 256)
    sf1 = encoded((experts, 2 * intermediate * hidden // 64), 68, 136)
    sf2 = encoded((experts, hidden * intermediate // 64), 68, 136)
    alpha = torch.full((experts,), 0.125, device=device)
    weights = (fc1, sf1, fc2, sf2, alpha, alpha, torch.ones_like(alpha))
    reference = mega.run_bucket(ws, bucket, *weights, {}, rows).clone()
    opt = bucket._replace(wsf_e4_tactic=replace(bucket.wsf_e4_tactic, prefill_k96=True))
    for packed in (True, False):
        kernel = mega._build_kernel(
            1, experts, hidden, intermediate, 16, rows, ws.situ, opt.wsf_e4_tactic, wsf_e4=packed
        )
        assert kernel.name().endswith("_k96") is packed
    optimized = ws._replace(buckets=(opt,))
    actual = mega.run_bucket(optimized, opt, *weights, {}, rows).clone()
    assert torch.count_nonzero(reference)
    assert_within_ulp(actual, reference, element_ulp=2.0, rms_ulp=0.5)
    # Scales 6 and 7 are read through scale ID two by the second K96 operation.
    opt.activation_sf[:, 6::16].zero_()
    opt.activation_sf[:, 7::16].zero_()
    changed = mega.run_bucket(optimized, opt, *weights, {}, rows)
    assert not torch.allclose(actual, changed, rtol=2e-2, atol=5e-2)
