# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 context startup and serving must address the same cached CuTe builder."""

import functools

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    jit_prewarm as warm,
)

__extra_import_path__ = ["../ops/norm"]
from _k31_attn_res_inputs import assert_mix_close  # noqa: E402


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch_size", [3, 5, 12])
def test_qkvg_row_owner_prewarm_matches_direct_stores(monkeypatch, batch_size: int) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels import (
        kda_verify_exchange as exchange,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.gemm import (
        kda_verify_group,
    )
    from tensorrt_llm.mapping import Mapping

    @functools.cache
    def compiled(*args):
        return object()

    def module(cls):
        value = cls.__new__(cls)
        torch.nn.Module.__init__(value)
        return value

    monkeypatch.setattr(mx, "_compiled_mid_kernel", compiled)
    monkeypatch.setattr(exchange, "_compiled_projection_publication", lambda *_a: None)
    monkeypatch.setattr(exchange, "_compiled_quantized_broadcast", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(modeling, "disagg_role", lambda: "generation")
    monkeypatch.setattr(warm, "prewarm_narrow_dspark_swa", lambda *a, **kw: None)
    monkeypatch.setenv(warm.ENV_PREWARM, "1")

    target = module(modeling.ModelingV2KimiK31ProNvfp4Sm103Dep)
    worker = module(modeling.K31Nvfp4DepDSparkWorker)
    worker.spec_config = SimpleNamespace(max_draft_len=5)
    target.llm = SimpleNamespace(spec_worker=worker, draft_model=None)
    target.model_config = SimpleNamespace(
        mapping=Mapping(world_size=40, tp_size=40, gpus_per_node=4, enable_attention_dp=True),
        max_batch_size=batch_size,
        max_num_tokens=6 * batch_size,
        extra_attrs={"k31_fp32_router_pad64": object()},
    )
    layer = module(modeling.K31Nvfp4DepKDALinearAttention)
    group = object.__new__(kda_verify_group.KdaVerifyProjectionGroup)
    group.tp_size = 40
    group.max_rows = 64
    group.qkvg_owner_ptrs = object()
    group.gathered = torch.empty(0)
    group.input_handle = SimpleNamespace(multicast_ptr=1)
    layer._verify_group = group
    layer._verify_group_min_rows = 6
    panels = batch_size <= 8
    weight = torch.empty(0)
    weight._k31_weight_panels = panels
    layer.q_proj = SimpleNamespace(weight=weight)
    target.add_module("attention", layer)
    target.post_load_weights()
    rows_per_rank = range(18, min(60, 6 * batch_size) + 1, 6)
    assert compiled.cache_info().misses == len(rows_per_rank)
    for rows in rows_per_rank:
        if group.quantized_qkvg(rows, panels):
            exchange._compiled_tray_projection(
                4 * rows,
                12288,
                7168,
                1,
                kda_verify_group.QKVG_BROADCAST_TILE,
                panels,
                rows,
            )
            continue
        tactic = mx.select_lowm_tactic(4 * rows, 12288, 7168)
        if panels:
            tactic = mx.panel_tactic(tactic, 12288, 7168)
        compiled(12288, 7168, tactic, True, False, rows)
    assert compiled.cache_info().misses == len(rows_per_rank)


@pytest.mark.parametrize("m", [30, 72])
@torch.no_grad()
def test_situ_and_mul_mxfp8_zero_padding_false_poison_safe(m: int) -> None:
    """Padding scale bytes poisoned with UE8M0 NaN (0xFF) never affect live output rows < M."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
        situ_and_mul_mxfp8,
    )

    dev = torch.device("cuda", 0)
    n, k = 7168, 6144
    gen = torch.Generator(device=dev).manual_seed(404 + m)
    gu = (
        torch.randn((m, 2 * k), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    ).contiguous()
    w = (
        (torch.randn((n, k), generator=gen, dtype=torch.bfloat16, device=dev) * 0.1)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    ws = torch.full((n // 128 * (k // 128) * 512,), 127, dtype=torch.uint8, device=dev)
    mx.pack_mxfp8_weight_panels_inplace(w)

    xq_z, xs_z = situ_and_mul_mxfp8(gu, 4.0, 25.0, zero_padding=True)
    xq_nz, xs_nz = situ_and_mul_mxfp8(gu, 4.0, 25.0, zero_padding=False)
    xs_poison = xs_nz.clone()
    atom_view = xs_poison.view(k // 128, 32, 4, 4)
    for row in range(m, 128):
        atom_view[:, row % 32, row // 32, :] = 0xFF

    ref = mx.run_mxfp8_lowm_prequantized(xq_z, xs_z, w, ws, use_pdl=True)
    got = mx.run_mxfp8_lowm_prequantized(xq_nz, xs_poison, w, ws, use_pdl=True)
    assert torch.isfinite(got).all()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("m", [6, 12, 18, 24, 30])
@torch.no_grad()
def test_dep24_router_rows_narrow_batches_bit_exact(m: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.norm.router_rows import (
        dep24_router_rows,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_add_rmsnorm import (
        k31_attn_res_add_rmsnorm,
    )

    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(700 + m)
    prefix = (
        torch.randn((m, 7168), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    ).contiguous()
    addend = (
        torch.randn((m, 7168), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    ).contiguous()
    bank = (
        torch.randn((5, m, 7168), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    ).contiguous()
    rw = torch.randn((7168,), generator=gen, dtype=torch.bfloat16, device=dev).contiguous()
    nw = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    ow = torch.ones((7168,), dtype=torch.bfloat16, device=dev)

    dep24_router_rows.is_valid(prefix, addend, bank, rw, nw, ow, 1e-5, 1e-5)
    got = dep24_router_rows(prefix, addend, bank, rw, nw, ow, 1e-5, 1e-5)
    ref = dep24_router_rows.reference(prefix, addend, bank, rw, nw, ow, 1e-5, 1e-5)
    # The serving reduction and its FP32 widening must match bit for bit.
    updated, normalized = k31_attn_res_add_rmsnorm(prefix, addend, bank, rw, nw, ow, 1e-5, 1e-5)
    assert torch.equal(got.updated, updated)
    assert torch.equal(got.output, normalized)
    assert torch.equal(got.output_f32, normalized.float())
    # The independent PyTorch reference sums the normalization terms in another order.
    assert torch.equal(got.updated, ref.updated)
    assert_mix_close(got.output, ref.output, ow)
