# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 attn_res_add_rmsnorm_persistent_fwd entry (engine persistent attn_res op)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_add_rmsnorm_persistent_fwd import (  # noqa: E501
    attn_res_add_rmsnorm_persistent_fwd as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

from ._k31_attn_res_inputs import OUT_EPS, RMS_EPS, assert_mix_close, mix_inputs  # noqa: E402

assert torch.cuda.is_available(), "the persistent attn_res op requires a CUDA device"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("the engine attn_res ops run on the sm_100 family", allow_module_level=True)

CELLS = op.CELLS


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:40] + str(c.spec) for c in CELLS])
def test_certified_cells(cell) -> None:
    prefix, addend, block, weights = mix_inputs(
        cell.spec, seed=zlib.crc32(repr(cell.spec).encode()) % 2**31
    )
    args = (prefix, addend if cell.spec["add"] else None, block, *weights, RMS_EPS, OUT_EPS)
    with validating(op):
        updated, out = op(*args)
    ref_updated, ref_out = op.reference(*args)
    assert torch.equal(updated.view(torch.int16), ref_updated.view(torch.int16))
    # Each element within one BF16 step per rounding; no bound on how many differ.
    assert_mix_close(out, ref_out, weights[2], max_fraction=None)


def test_upper_verify_post_add_graph(monkeypatch) -> None:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("the post-add handoff uses CuTe DSL")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import (
        rubin_attn_res_persistent_x as kernel,
    )

    device = torch.cuda.current_device()
    if not kernel._full_sm103(device) or not kernel._default_pdl():
        pytest.skip("the post-add handoff needs PDL on a full SM103 device")
    rows, n = 198, 7
    x, add, bank, weights = mix_inputs(dict(rows=rows, candidates=n, add=True), seed=517)
    args = (x, add, bank, *weights, RMS_EPS, OUT_EPS)
    key = (device, n)
    ready = set()
    monkeypatch.setattr(kernel, "_warm_post_adds", ready)
    raw_args = (
        x.view(rows, 1, -1),
        add.view(rows, 1, -1),
        bank.view(n - 1, rows, 1, -1),
        *weights,
        RMS_EPS,
        OUT_EPS,
    )
    torch.ops.trtllm.attn_res_add_rmsnorm_persistent_fwd(*raw_args)
    op(x, add, bank[:1], *weights, RMS_EPS, OUT_EPS)
    assert (device, 2) not in ready
    untouched, _ = op(x, None, bank, *weights, RMS_EPS, OUT_EPS)
    assert untouched is x
    assert key not in ready
    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold):
        cold_values = op(*args)
    assert key not in ready
    op(*args)
    assert key in ready
    warm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(warm):
        warm_values = op(*args)
    for _ in range(2):
        bank.neg_()
        add.neg_()
        expected = torch.ops.trtllm.attn_res_add_rmsnorm_persistent_fwd(*raw_args)
        cold.replay()
        warm.replay()
        for x_cold, x_warm, ref in zip(cold_values, warm_values, expected, strict=True):
            bits = ref.reshape_as(x_cold).view(torch.uint8)
            assert torch.equal(x_cold.view(torch.uint8), bits)
            assert torch.equal(x_warm.view(torch.uint8), bits)
