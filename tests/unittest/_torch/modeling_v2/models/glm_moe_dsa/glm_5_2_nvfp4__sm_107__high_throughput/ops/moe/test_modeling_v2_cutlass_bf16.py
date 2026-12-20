# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM MTP: check the BF16 checkpoint shard against its local CUTLASS partials."""

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("The high-throughput GLM target requires SM107", allow_module_level=True)

from tensorrt_llm._torch import mmap_utils  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput import (  # noqa: E402, E501
    _weight_loader,
    weights,
)
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.moe.cutlass_bf16 import (  # noqa: E402, E501
    cutlass_bf16_moe as op,
)


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda cell: cell.why)
def test_mtp_cutlass_bf16(cell, monkeypatch: pytest.MonkeyPatch) -> None:
    ep_size, rank, rows = (cell.spec[key] for key in ("ep_size", "ep_rank", "rows"))
    alltoall = cell.spec["alltoall"]
    if alltoall and not torch.ops.trtllm.is_oss_cutlass_moe():
        pytest.skip("CUTLASS all-to-all requires USING_OSS_CUTLASS_MOE_GEMM")
    count = 256 // ep_size
    start = rank * count
    h, i = 256, 128
    loader = weights.GlmCutlassBf16WeightLoader(
        hidden=h, intermediate=i, num_experts=256, ep_size=ep_size, ep_rank=rank
    )
    experts = torch.nn.Module()
    with torch.device("cuda"):
        loader.register(experts)
        # Positive powers of two make SiLU(32*x) round to 32*x. Swapping
        # gate and up would instead evaluate SiLU(x), with the same FC1 shape.
        x = torch.ones(rows, h, dtype=torch.bfloat16)
        x[::2] *= 2
        gate = torch.zeros(count, i, h, dtype=x.dtype)
        up = torch.zeros_like(gate)
        down = torch.zeros(count, h, i, dtype=x.dtype)
        gate[:, 0, 0] = 32
        up[:, 0, 0] = 1
        down[:, :, 0] = 1 + torch.arange(count)[:, None] % 4
        ids = torch.arange(8, dtype=torch.int32).repeat(rows, 1)
        ids[:, 0] = start
        ids[:, 2] = start + count - 1
        if not alltoall:
            ids[-1] = torch.arange(8, dtype=torch.int32)
        scores = torch.arange(1, 9, dtype=torch.float32).repeat(rows, 1) / 16

    prefix = "model.layers.78.mlp.experts"
    matrices = (("gate_proj", gate), ("up_proj", up), ("down_proj", down))
    if not alltoall:
        matrices = tuple((proj, matrix.cpu()) for proj, matrix in matrices)
    checkpoint = {
        f"{prefix}.{start + j}.{proj}.weight": matrix[j]
        for j in range(count)
        for proj, matrix in matrices
    }
    shard = _weight_loader._expert_weights(prefix, checkpoint)
    advised = set()

    def record_pageout(tensor: torch.Tensor, mode: str) -> None:
        assert torch.cuda.current_stream().query()
        assert mode == "pageout"
        advised.add(tensor.data_ptr())

    monkeypatch.setenv("TLLM_PAGEOUT_HOST_WEIGHTS", "1")
    monkeypatch.setattr("tensorrt_llm._utils.is_device_integrated", lambda: False)
    monkeypatch.setattr(mmap_utils, "advise_tensor_pageout", record_pageout)
    loader.load(experts, [shard])
    assert advised == {src.data_ptr() for src in checkpoint.values() if not src.is_cuda}

    kwargs = dict(
        ep_size=ep_size,
        ep_rank=rank,
        use_fused_finalize=not alltoall,
        tune_max_num_tokens=256,
        tuner_num_tokens=rows - 1 if alltoall else None,
        top_k=8,
    )
    expected = op.reference(x, ids, scores, torch.cat((up, gate), dim=1), down, **kwargs)
    out = torch.empty_like(x) if alltoall else None
    with validating(op):
        if not alltoall:
            # A bad last projection must leave the first expert intact for the valid call.
            bad = dict(shard)
            bad[f"{start}.w3.weight"] = gate[0]
            bad[f"{start + count - 1}.w2.weight"] = down[-1].half()
            with pytest.raises(ValueError, match=rf"{start + count - 1}\.w2\.weight"):
                loader.load(experts, [bad])
            with pytest.raises(AssertionError, match="hidden widths"):
                op(x[:, :128].contiguous(), ids, scores, experts.w3_w1_weight, down, **kwargs)
            with pytest.raises(AssertionError, match="BF16"):
                op(x.half(), ids, scores, experts.w3_w1_weight, down, **kwargs)
        actual = op(x, ids, scores, experts.w3_w1_weight, experts.w2_weight, out=out, **kwargs)
    if out is not None:
        assert actual is out
    # Row zero has SiLU(64) * 2 and two local picks with down multipliers 1 and 4.
    assert expected[0, 0] == 128 * (1 + 3 * 4) / 16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
