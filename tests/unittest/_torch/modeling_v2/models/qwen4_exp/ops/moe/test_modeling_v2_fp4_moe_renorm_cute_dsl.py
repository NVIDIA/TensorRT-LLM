# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/moe/fp4_moe_renorm_cute_dsl.

The experts use the shared test helpers' drawn NVFP4 codes and
power-of-two scales, so every weight is exact; this entry's layout is built
from their raw per-expert tensors by the default target's `weights.py` transforms,
so the test also pins those. Per cell: inside the routed entry's band against
the fp32 reference. Beyond the cells: the guard against a per-expert FC2 input
scale.
"""

import zlib
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch import cute_dsl_utils
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp4_moe_renorm_cute_dsl import (  # noqa: E501
    fp4_moe_renorm_cute_dsl as op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp4_moe_renorm_cute_dsl import (  # noqa: E501
    prepare_cute_dsl_moe_runners,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (  # noqa: E501
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    weights as W,
)

__extra_import_path__ = ["../../../../moe", "~/tests/unittest/_torch/modeling_v2"]
import _fp4_moe_test_utils as H  # noqa: E402
from _fp4_moe_test_utils import many_expert_layer  # noqa: E402,F401 — fixture by name
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "fp4_moe_renorm_cute_dsl requires a CUDA device"

DEV = "cuda"
G1 = 137.0  # activation global scale, as the pre-routed entry's test draws it
_CAPABILITY = torch.cuda.get_device_capability()

pytestmark = pytest.mark.skipif(
    not archs.fast_path("cute_dsl_moe", _CAPABILITY)
    or (_CAPABILITY == archs.SM_107 and not cute_dsl_utils.IS_CUTLASS_DSL_RUBIN_AVAILABLE),
    reason="the CuTe DSL MoE does not run on this GPU",
)


@pytest.fixture(scope="module")
def runners():
    spec = op.CELLS[0].spec
    return prepare_cute_dsl_moe_runners(
        spec["num_experts"], spec["top_k"], rubin=_CAPABILITY == archs.SM_107
    )


@pytest.fixture(scope="module")
def cute_dsl_experts(many_expert_layer) -> Iterator[tuple[torch.Tensor, ...]]:  # noqa: F811
    """This entry's operands from the raw expert tensors, through `weights.py`."""
    _, ref = many_expert_layer()
    up_p, gt_p, up_s, gt_s, dn_p, dn_s = ref["raw"]
    e = up_p.shape[0]
    layout = SimpleNamespace(
        trunk_moe_backend="CUTEDSL",
        cutedsl_rubin_layout=_CAPABILITY == archs.SM_107,
    )
    fc1_w = torch.stack([W._expert_fc1_w((up_p[i], gt_p[i]), layout) for i in range(e)])
    fc1_s = torch.stack([W._expert_fc1_s((up_s[i], gt_s[i]), layout) for i in range(e)])
    fc2_w = dn_p.contiguous()
    fc2_s = torch.stack([W._expert_fc2_s_cd(dn_s[i], None) for i in range(e)])
    yield fc1_w, fc1_s, fc2_w, fc2_s


def _cute_dsl(experts, data, sf, logits, g2, spec, runners, *, out=None):
    fc1_w, fc1_s, fc2_w, fc2_s = experts
    s1, sg, s2 = H._scalars(spec["num_experts"], G1, g2)
    gsf = torch.tensor([g2], dtype=torch.float32, device=DEV)
    return op(
        logits,
        data,
        sf,
        fc1_w,
        fc1_s,
        sg,
        fc2_w,
        fc2_s,
        s2,
        gsf,
        spec["num_experts"],
        spec["top_k"],
        runners=runners,
        out=out,
    )


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(
            cell,
            marks=pytest.mark.skipif(
                cell.spec.get("capability", _CAPABILITY) != _CAPABILITY,
                reason="the cell requires a different GPU architecture",
            ),
        )
        for cell in op.CELLS
    ],
    ids=lambda cell: cell.why[:44],
)
def test_certified_cells(cell, certifying, many_expert_layer, cute_dsl_experts, runners):  # noqa: F811
    certifying(op)
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    args, ref, data, sf, x, logits, _, _, g2, _ = H.renorm_operands(
        many_expert_layer(), spec, seed, renorm_moe_routing_op
    )
    y = _cute_dsl(cute_dsl_experts, data, sf, logits, g2, spec, runners)
    assert y.shape == (spec["tokens"], spec["hidden"]) and y.dtype == torch.bfloat16
    with true_fp32_matmul():
        exp = op.reference(logits, x, spec["top_k"], ref["up"], ref["gate"], ref["down"], g2)
    H._compare(y, exp.to(torch.bfloat16))


def test_guard_refuses_a_per_expert_fc2_scale(many_expert_layer, cute_dsl_experts, runners):  # noqa: F811
    spec = {**op.CELLS[0].spec, "tokens": 1024}
    args, ref, data, sf, x, logits, _, _, g2, _ = H.renorm_operands(
        many_expert_layer(), spec, 9, renorm_moe_routing_op
    )
    fc1_w, fc1_s, fc2_w, fc2_s = cute_dsl_experts
    s1, sg, s2 = H._scalars(spec["num_experts"], G1, g2)
    with validating(op), pytest.raises(AssertionError):
        op(
            logits,
            data,
            sf,
            fc1_w,
            fc1_s,
            sg,
            fc2_w,
            fc2_s,
            s2,
            s2,
            spec["num_experts"],
            spec["top_k"],
            runners=runners,
        )


def test_caller_supplied_out_overwrites_nans(many_expert_layer, cute_dsl_experts, runners):  # noqa: F811
    tokens = 1 if _CAPABILITY == archs.SM_107 else 4096
    spec = {**op.CELLS[0].spec, "tokens": tokens}
    _, ref, data, sf, x, logits, _, _, g2, _ = H.renorm_operands(
        many_expert_layer(), spec, 17, renorm_moe_routing_op
    )
    out = torch.full((tokens, spec["hidden"]), float("nan"), dtype=torch.bfloat16, device=DEV)
    with validating(op):
        y = _cute_dsl(cute_dsl_experts, data, sf, logits, g2, spec, runners, out=out)
    assert y is out and not torch.isnan(y).any()
    with true_fp32_matmul():
        exp = op.reference(logits, x, spec["top_k"], ref["up"], ref["gate"], ref["down"], g2)
    H._compare(y, exp.to(torch.bfloat16))


def test_guard_refuses_misaligned_out(many_expert_layer, cute_dsl_experts, runners):  # noqa: F811
    spec = {**op.CELLS[0].spec, "tokens": 1}
    _, _, data, sf, _, logits, _, _, g2, _ = H.renorm_operands(
        many_expert_layer(), spec, 19, renorm_moe_routing_op
    )
    buf = torch.empty((1, spec["hidden"] + 1), dtype=torch.bfloat16, device=DEV)
    misaligned = buf[:, 1:]
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with validating(op), pytest.raises(AssertionError, match="16-byte aligned"):
        _cute_dsl(cute_dsl_experts, data, sf, logits, g2, spec, runners, out=misaligned)


@pytest.mark.skipif(_CAPABILITY != archs.SM_107, reason="CUDA graph capture is certified on SM107")
def test_sm107_cuda_graph_replay(many_expert_layer, cute_dsl_experts, runners):  # noqa: F811
    spec = {**op.CELLS[0].spec, "tokens": 1}
    _, ref, data1, sf1, x1, logits1, _, _, g2_1, _ = H.renorm_operands(
        many_expert_layer(), spec, 23, renorm_moe_routing_op
    )
    _, _, data2, sf2, x2, logits2, _, _, g2_2, _ = H.renorm_operands(
        many_expert_layer(), spec, 29, renorm_moe_routing_op
    )
    fc1_w, fc1_s, fc2_w, fc2_s = cute_dsl_experts
    _, sg1, s2_1 = H._scalars(spec["num_experts"], G1, g2_1)
    _, sg2, s2_2 = H._scalars(spec["num_experts"], G1, g2_2)

    s_logits = logits1.clone()
    s_data = data1.clone()
    s_sf = sf1.clone()
    s_sg = sg1.clone()
    s_s2 = s2_1.clone()
    s_gsf = torch.tensor([g2_1], dtype=torch.float32, device=DEV)
    s_out = torch.full((1, spec["hidden"]), float("nan"), dtype=torch.bfloat16, device=DEV)

    def run() -> torch.Tensor:
        return op(
            s_logits,
            s_data,
            s_sf,
            fc1_w,
            fc1_s,
            s_sg,
            fc2_w,
            fc2_s,
            s_s2,
            s_gsf,
            spec["num_experts"],
            spec["top_k"],
            memset_stream=None,
            runners=runners,
            out=s_out,
        )

    run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    s_out.fill_(float("nan"))
    graph.replay()
    out1 = s_out.clone()

    s_logits.copy_(logits2)
    s_data.copy_(data2)
    s_sf.copy_(sf2)
    s_sg.copy_(sg2)
    s_s2.copy_(s2_2)
    s_gsf.fill_(g2_2)
    graph.replay()
    out2 = s_out.clone()

    assert not torch.equal(out1, out2)
    with true_fp32_matmul():
        exp1 = op.reference(logits1, x1, spec["top_k"], ref["up"], ref["gate"], ref["down"], g2_1)
        exp2 = op.reference(logits2, x2, spec["top_k"], ref["up"], ref["gate"], ref["down"], g2_2)
    H._compare(out1, exp1.to(torch.bfloat16))
    H._compare(out2, exp2.to(torch.bfloat16))
