# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 routing and local expert references on one GPU."""

import pytest
import torch

from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.kernels import (
    step5_bf16_moe_cute as bf16_moe,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.kernels import (
    step5_lowm_mm,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.kernels import (
    step5_router_topk_cute as router,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.moe.experts import (
    bf16_experts,
    nvfp4_experts,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.moe.fused_moe import (
    fused_moe,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.moe.router import (
    route_experts,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.moe.tile8_routing import (
    tile8_routing,
)
from tensorrt_llm._torch.moe.core.trtllm_gen import nvfp4 as trtllm_gen_nvfp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 MoE requires SM10x",
)


def test_tile8_routing():
    """Compare all slots including remote picks and speculative-read padding."""
    pdl = get_env_enable_pdl()
    for cell in tile8_routing.CELLS:
        rows, offset = cell.spec["rows"], cell.spec["offset"]
        ids = torch.arange(8, dtype=torch.int32, device="cuda").repeat(rows, 1) + offset
        ids[::3, -2:] = -1
        for _ in range(2):
            tile8_routing.is_valid(ids, offset, pdl)
            tables = tile8_routing(ids, offset, pdl)
            reference = tile8_routing.reference(ids, offset, pdl)
            for actual, expected in zip(tables, reference, strict=True):
                assert torch.equal(actual[: expected.numel()], expected)
            # GEMM1 speculatively reads one slot past the padded map.
            assert tables[1].numel() > int(reference[5].item())
            assert torch.all(tables[1][reference[1].numel() :] == -1)
            ids.fill_(-1)
        ids.fill_(offset)
        with pytest.raises(AssertionError, match="duplicate"):
            tile8_routing.is_valid(ids, offset, pdl)


def test_route_experts():
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(606)
    rt = router.Step5RouterTopkRuntime.create(device=dev)
    w = torch.randn((352, 4096), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
    bias = torch.randn((352,), generator=gen, device=dev) * 0.05
    for cell in route_experts.CELLS:
        ties = cell.spec.get("ties", False)
        matrix = torch.zeros_like(w) if ties else w
        correction = torch.zeros_like(bias) if ties else bias
        for rows in cell.spec["rows"]:
            x = torch.randn((rows, 4096), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
            for bf16 in (False, True):
                args = x, matrix.t(), matrix, correction, 8, 3.0, rt, bf16
                route_experts.is_valid(*args)
                weights, ids = route_experts(*args)
                expected, picks = route_experts.reference(*args)
                assert weights.dtype == expected.dtype and ids.dtype == picks.dtype
                if ties:
                    assert torch.equal(ids, picks)
                if torch.equal(ids, picks):
                    target = expected
                else:
                    # GEMM reduction order can interchange close scores. The reported weights
                    # must still be the unbiased sigmoid normalized over the actual picks.
                    scores = (x.double() @ matrix.double().t()).sigmoid()
                    ordered = scores.float() + correction
                    torch.testing.assert_close(
                        ordered.gather(1, ids.long()),
                        ordered.gather(1, picks.long()),
                        atol=1e-5,
                        rtol=0,
                    )
                    chosen = scores.gather(1, ids.long())
                    target = (chosen * 3.0 / (chosen.sum(1, keepdim=True) + 1e-20)).to(
                        expected.dtype
                    )
                tolerance = 2e-2 if bf16 else 2e-4
                torch.testing.assert_close(weights, target, atol=tolerance, rtol=tolerance)


def test_bf16_experts():
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2026)
    local, inter, hidden, topk = 16, 256, 1024, 8
    fc1 = (
        torch.randn((local, 2 * inter, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.1
    )
    fc2 = torch.randn((local, hidden, inter), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
    w1 = bf16_moe.repack_fc1_up_gate_to_block_major_k(fc1)
    w2 = bf16_moe.repack_fc2_to_block_major_k(fc2)
    ws = bf16_moe.Step5Bf16MoeWorkspace(72, hidden, inter, topk, local, dev)
    for cell in bf16_experts.CELLS:
        start = cell.spec["offset"]
        for rows in cell.spec["rows"]:
            x = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
            scores = torch.rand((rows, 32 if start else local), generator=gen, device=dev)
            ids = scores.topk(topk).indices.int()
            ids[0, -1] = -1
            weights = torch.rand((rows, topk), generator=gen, device=dev) * 0.3
            kwargs = dict(local_start=start, swiglu_limit=7.0)
            args = x, ids, weights, w1, w2
            bf16_experts.is_valid(*args, **kwargs, workspace=ws, use_pdl=get_env_enable_pdl())
            got = bf16_experts(*args, **kwargs, workspace=ws, use_pdl=get_env_enable_pdl())
            ref = bf16_experts.reference(x, ids, weights, fc1, fc2, **kwargs)
            torch.testing.assert_close(got, ref, atol=5e-2, rtol=3e-2)
            assert (
                torch.nn.functional.cosine_similarity(
                    got.float().flatten(), ref.float().flatten(), dim=0
                )
                > 0.9995
            )


def _repack(fc1_w, fc1_s, fc2_w, fc2_s):
    e, _, half_inter = fc2_w.shape
    inter = 2 * half_inter
    tg_w1, tg_s1, tg_w2, tg_s2 = step5_lowm_mm.repack_cutlass_to_trtllm_gen_nvfp4(
        fc1_w, fc1_s, fc2_w, fc2_s, {}
    )
    # Bit-exact parity between vectorized 3D GPU repacker and reference per-expert packers.
    fc1_s_lin = step5_lowm_mm.block_scale_uninterleave(fc1_s)
    fc2_s_lin = step5_lowm_mm.block_scale_uninterleave(fc2_s)
    pc: dict = {}
    ref_w1 = torch.stack(
        [
            trtllm_gen_nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(
                fc1_w[ei, :inter], fc1_w[ei, inter:], cache=pc
            )
            for ei in range(e)
        ],
        0,
    )
    ref_s1 = torch.stack(
        [
            trtllm_gen_nvfp4.pack_trtllm_gen_nvfp4_fc1_scale(
                fc1_s_lin[ei, :inter], fc1_s_lin[ei, inter:], cache=pc
            )
            for ei in range(e)
        ],
        0,
    ).view(torch.float8_e4m3fn)
    ref_w2 = torch.stack(
        [trtllm_gen_nvfp4.pack_trtllm_gen_nvfp4_fc2_weight(fc2_w[ei], cache=pc) for ei in range(e)],
        0,
    )
    ref_s2 = torch.stack(
        [
            trtllm_gen_nvfp4.pack_trtllm_gen_nvfp4_fc2_scale(fc2_s_lin[ei], cache=pc)
            for ei in range(e)
        ],
        0,
    ).view(torch.float8_e4m3fn)
    assert torch.equal(tg_w1, ref_w1)
    assert torch.equal(tg_s1.view(torch.uint8), ref_s1.view(torch.uint8))
    assert torch.equal(tg_w2, ref_w2)
    assert torch.equal(tg_s2.view(torch.uint8), ref_s2.view(torch.uint8))

    return tg_w1, tg_s1, tg_w2, tg_s2, fc1_s_lin, fc2_s_lin


@pytest.mark.parametrize("cell", nvfp4_experts.CELLS, ids=lambda c: c.why)
def test_nvfp4_experts(cell):
    lowm = cell.spec["lowm"]
    if lowm and not (
        hasattr(torch.ops.trtllm, "sm103_lowm_moe_supported")
        and torch.ops.trtllm.sm103_lowm_moe_supported()
    ):
        pytest.skip("Requires SM103 low-M MoE kernels")
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(132 if lowm else 99)
    e, inter, hidden, rows, topk = 8, 768 if lowm else 384, 512, 4, 8 if lowm else 2
    fc1_bf16 = (
        torch.randn((e, 2 * inter, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    )
    fc2_bf16 = (
        torch.randn((e, hidden, inter), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    )
    gs_in = torch.ones((), dtype=torch.float32, device=dev)
    w1_list, s1_list, w2_list, s2_list = [], [], [], []
    for ei in range(e):
        qw1, qs1 = fp4_quantize(fc1_bf16[ei], gs_in, 16, False, True)
        qw2, qs2 = fp4_quantize(fc2_bf16[ei], gs_in, 16, False, True)
        w1_list.append(qw1)
        s1_list.append(qs1.view(torch.uint8).reshape(2 * inter, hidden // 16))
        w2_list.append(qw2)
        s2_list.append(qs2.view(torch.uint8).reshape(hidden, inter // 16))
    fc1_w = torch.stack(w1_list, 0).contiguous()
    fc1_s = torch.stack(s1_list, 0).contiguous()
    fc2_w = torch.stack(w2_list, 0).contiguous()
    fc2_s = torch.stack(s2_list, 0).contiguous()

    ones_e = torch.ones((e,), dtype=torch.float32, device=dev)
    limit = 7.0
    x = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3], [1, 5], [2, 7], [4, 6]], dtype=torch.int32, device=dev)
    wts = torch.full((rows, topk), 0.5, dtype=torch.float32, device=dev)

    offset = e if lowm else 0
    global_fc1, g2, global_fc2 = ones_e, ones_e, ones_e
    if lowm:
        # All-local, mixed, remote and partially local expert windows.
        idx = torch.arange(topk, device=dev, dtype=torch.int32)
        ids = torch.stack((idx + e, idx + 4, idx, idx + 6))
        wts = torch.linspace(0.125, 0.875, topk, device=dev).bfloat16().repeat(rows, 1)
        global_fc1 = torch.linspace(0.5, 1.0, e, device=dev)
        g2 = ones_e * 2
        global_fc2 = torch.linspace(1.5, 0.5, e, device=dev)
    scales = global_fc1 * g2, global_fc1, global_fc2, limit / global_fc1
    w1, s1, w2, s2, s1_lin, s2_lin = _repack(fc1_w, fc1_s, fc2_w, fc2_s)
    xq, xsf = fp4_quantize(x, gs_in, 16, False, False)
    runner = FP4BlockScaleMoERunner(
        e + offset, topk, None, None, inter, offset, e, None, 1, True, 0
    )
    args = xq, xsf, ids, wts, w1, s1, w2, s2, scales
    kwargs = dict(
        offset=offset,
        num_experts=e + offset,
        top_k=topk,
        local=e,
        intermediate=inter,
        runner=runner,
        decode_runner=runner if lowm else None,
        tactics={},
        fastpath=lowm,
        lowm_rows=(rows,) if lowm else (),
        use_tables=False,
        use_pdl=get_env_enable_pdl(),
        tune_max_num_tokens=16,
        out=None,
    )
    nvfp4_experts.is_valid(*args, **kwargs)
    got = nvfp4_experts(*args, **kwargs)
    ref = nvfp4_experts.reference(
        xq,
        xsf,
        ids,
        wts,
        fc1_w,
        s1_lin,
        fc2_w,
        s2_lin,
        scales,
        offset=offset,
    )
    _compare_nvfp4(got, ref)
    if lowm:
        assert torch.count_nonzero(got[2]) == 0 and torch.count_nonzero(ref[0]) > 0
        fields = [
            None,
            None,
            xq,
            xsf.reshape(-1).view(torch.float8_e4m3fn),
            w1,
            s1,
            None,
            None,
            None,
            scales[3],
            w2,
            s2,
            None,
            *scales[:3],
            wts,
            ids,
        ]
        torch.testing.assert_close(got, runner(fields, tactic=[-1, -1])[0], atol=0, rtol=0)
        return
    xq_sw, xsf_sw = fp4_quantize(x, gs_in, 16, False, True)
    ref = fused_moe(
        xq_sw,
        ids,
        wts,
        fc1_w.view(torch.int64),
        None,
        fc2_w.view(torch.int64),
        None,
        torch.bfloat16,
        quant_scales=[
            gs_in,
            fc1_s.view(torch.int32),
            ones_e,
            gs_in,
            fc2_s.view(torch.int32),
            ones_e,
        ],
        input_sf=xsf_sw,
        swizzled_input_sf=True,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        cluster_size=1,
        cluster_rank=0,
        use_fused_finalize=True,
        swiglu_limit=torch.full((e,), limit, dtype=torch.float32, device=dev),
        activation_type=5,
        swiglu_clamp_after_silu=True,
    )[0]

    _compare_nvfp4(got, ref)


def _compare_nvfp4(got, ref):
    cos = torch.nn.functional.cosine_similarity(
        got.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    rel_rms = (
        (got.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()
    ).item()
    assert cos > 0.998, f"trtllm-gen MoE cosine similarity too low: {cos}"
    assert rel_rms < 0.05, f"trtllm-gen MoE rel_rms too high: {rel_rms}"
