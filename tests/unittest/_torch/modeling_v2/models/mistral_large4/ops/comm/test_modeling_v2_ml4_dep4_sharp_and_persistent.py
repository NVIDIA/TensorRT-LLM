# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-GPU GB300 collective and persistent MoE OpWrapper tests (SM103 NVSwitch)."""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _moe_scalars
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_ep_a2a_nvlink import (
    build_dep4_sharp_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_persistent_decode import (
    ML4PersistentDecodeWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    dep4_balanced_shared_op,
    dep4_sharp_combine_norm_op,
    dep4_sharp_dispatch_op,
    persistent_dep4_moe_combine_op,
    persistent_tp4_moe_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.weight_table import (
    fc1_codes,
    fc1_scales,
    fc2_codes,
    fc2_scales,
)

_WORLD = 4
_HIDDEN = 6144
_NUM_EXPERTS = 128
_TOPK = 4
_EPS = 1e-5


def _supported_devices() -> int:
    if not torch.cuda.is_available():
        return 0
    return sum(
        torch.cuda.get_device_capability(i) == (10, 3)
        for i in range(min(torch.cuda.device_count(), _WORLD))
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_nvfp4_experts(local_experts: int, inter: int, seed: int, dev: torch.device):
    g = torch.Generator(device=dev).manual_seed(seed)
    w31_raw = torch.randint(
        0, 256, (local_experts, 2 * inter, _HIDDEN // 2), dtype=torch.uint8, device=dev, generator=g
    )
    w31_s_raw = torch.randint(
        0x28,
        0x48,
        (local_experts, 2 * inter, _HIDDEN // 16),
        dtype=torch.uint8,
        device=dev,
        generator=g,
    ).view(torch.float8_e4m3fn)
    w2_raw = torch.randint(
        0, 256, (local_experts, _HIDDEN, inter // 2), dtype=torch.uint8, device=dev, generator=g
    )
    w2_s_raw = torch.randint(
        0x28,
        0x48,
        (local_experts, _HIDDEN, inter // 16),
        dtype=torch.uint8,
        device=dev,
        generator=g,
    ).view(torch.float8_e4m3fn)
    w31 = torch.stack([fc1_codes(w31_raw[e]) for e in range(local_experts)]).contiguous()
    w31_sf = torch.stack([fc1_scales(w31_s_raw[e]) for e in range(local_experts)]).contiguous()
    w2 = torch.stack([fc2_codes(w2_raw[e]) for e in range(local_experts)]).contiguous()
    w2_sf = torch.stack([fc2_scales(w2_s_raw[e]) for e in range(local_experts)]).contiguous()
    isc1 = torch.tensor([0.25], dtype=torch.float32, device=dev)
    isc2 = torch.tensor([0.25], dtype=torch.float32, device=dev)
    ws2_13 = torch.full((local_experts,), 0.01, dtype=torch.float32, device=dev)
    ws2_2 = torch.full((local_experts,), 0.01, dtype=torch.float32, device=dev)
    scales = _moe_scalars(isc1, isc2, ws2_13, ws2_2)
    return w31, w31_sf, w2, w2_sf, scales


def _run_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(_WORLD),
        LOCAL_RANK=str(rank),
        TLLM_DISABLE_MPI="1",
    )
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=_WORLD)
    dev = torch.device("cuda", rank)
    try:
        dep_ws = build_dep4_sharp_workspace(rank, _WORLD, max_total_rows=512, eps=_EPS)
        if dep_ws is None:
            return

        # 1. Dep4SharpDispatchOp CELLS
        for cell in dep4_sharp_dispatch_op.CELLS:
            counts = cell.spec["counts"]
            slot = cell.spec["slot"]
            sb = cell.seed_base()
            m_tot = sum(counts)
            row_off = sum(counts[:rank])
            m_loc = counts[rank]
            xq_s, xs_s, ids_s, w_s = [], [], [], []
            for r, cnt in enumerate(counts):
                g = torch.Generator(dev).manual_seed(sb + r)
                xq_s.append(
                    torch.randint(
                        0, 256, (cnt, _HIDDEN // 2), dtype=torch.uint8, device=dev, generator=g
                    )
                )
                xs_s.append(
                    torch.randint(
                        1, 120, (cnt, _HIDDEN // 16), dtype=torch.uint8, device=dev, generator=g
                    )
                )
                ids_s.append(
                    torch.randint(
                        0, _NUM_EXPERTS, (cnt, _TOPK), dtype=torch.int32, device=dev, generator=g
                    )
                )
                w_s.append(torch.rand((cnt, _TOPK), dtype=torch.float32, device=dev, generator=g))
            out = dep4_sharp_dispatch_op(
                xq_s[rank],
                xs_s[rank],
                ids_s[rank],
                w_s[rank],
                dep_ws,
                row_off,
                m_loc,
                m_tot,
                slot=slot,
            )
            ref = dep4_sharp_dispatch_op.reference(
                xq_s, xs_s, ids_s, w_s, dep_ws, row_off, m_loc, m_tot, slot=slot
            )
            for o_t, r_t in zip(out, ref):
                assert torch.equal(o_t, r_t)

        # 2. Dep4SharpCombineNormOp CELLS
        for cell in dep4_sharp_combine_norm_op.CELLS:
            counts = cell.spec["counts"]
            slot = cell.spec["slot"]
            sb = cell.seed_base()
            m_tot = sum(counts)
            row_off = sum(counts[:rank])
            m_loc = counts[rank]
            comb_s = [
                (
                    torch.randn(
                        (m_tot, _HIDDEN),
                        device=dev,
                        generator=torch.Generator(dev).manual_seed(sb + r),
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            dep_ws.combine_buffer(m_tot, slot=slot).copy_(comb_s[rank])
            g_loc = torch.Generator(dev).manual_seed(sb + 100 + rank)
            shared = (torch.randn((m_loc, _HIDDEN), device=dev, generator=g_loc) * 0.1).to(
                torch.bfloat16
            )
            res = (torch.randn((m_loc, _HIDDEN), device=dev, generator=g_loc) * 0.1).to(
                torch.bfloat16
            )
            wt = (
                torch.randn(
                    (_HIDDEN,), device=dev, generator=torch.Generator(dev).manual_seed(sb + 200)
                )
                * 0.1
                + 1.0
            ).to(torch.bfloat16)
            ref = dep4_sharp_combine_norm_op.reference(
                comb_s, shared, res, wt, dep_ws, row_off, m_loc, slot
            )
            out = dep4_sharp_combine_norm_op(shared, res, wt, dep_ws, row_off, m_loc, slot)
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

        # 3. Dep4BalancedSharedOp CELLS (including side-stream + main-stream reuse pressure)
        bal_side_stream = torch.cuda.Stream(device=dev)
        for cell in dep4_balanced_shared_op.CELLS:
            counts, inter = cell.spec["counts"], cell.spec["inter"]
            sb = cell.seed_base()
            m_tot = sum(counts)
            row_off = sum(counts[:rank])
            m_loc = counts[rank]
            g_w = torch.Generator(dev).manual_seed(sb)
            mlp_gu = (torch.randn((2 * inter, _HIDDEN), device=dev, generator=g_w) * 0.1).to(
                torch.float8_e4m3fn
            )
            mlp_dn = (torch.randn((_HIDDEN, inter), device=dev, generator=g_w) * 0.1).to(
                torch.float8_e4m3fn
            )
            mlp_gu_s = torch.full(
                (math.ceil(_HIDDEN / 512), 2 * inter), 0x7F7F7F7F, device=dev, dtype=torch.int32
            ).t()
            mlp_dn_s = torch.full(
                (math.ceil(inter / 512), _HIDDEN), 0x7F7F7F7F, device=dev, dtype=torch.int32
            ).t()
            x_loc = (
                torch.randn(
                    (m_loc, _HIDDEN),
                    device=dev,
                    generator=torch.Generator(dev).manual_seed(sb + 50 + rank),
                )
                * 0.2
            ).to(torch.bfloat16)
            if m_loc > 0:
                oq_l, os_l = fp8_quantize_1x128_packed_ue8m0(x_loc)
            else:
                oq_l = torch.empty((0, _HIDDEN), dtype=torch.float8_e4m3fn, device=dev)
                os_l = torch.empty((0, _HIDDEN // 512), dtype=torch.int32, device=dev)
            shared_view = dep4_balanced_shared_op(
                oq_l,
                os_l,
                mlp_gu,
                mlp_gu_s,
                mlp_dn,
                mlp_dn_s,
                dep_ws,
                row_off,
                m_loc,
                m_tot,
                side_stream=bal_side_stream,
            )
            # Exercise main-stream allocator pressure before waiting on `bal_side_stream`,
            # matching Dep4MoeDispatcher's concurrent MoE path.
            _ = torch.full((4096,), -1, dtype=torch.int32, device=dev)
            torch.cuda.current_stream(dev).wait_stream(bal_side_stream)
            dep_ws.combine_buffer(m_tot, slot=0).zero_()
            res = torch.zeros((m_loc, _HIDDEN), dtype=torch.bfloat16, device=dev)
            wt = torch.ones((_HIDDEN,), dtype=torch.bfloat16, device=dev)
            out = dep4_sharp_combine_norm_op(shared_view, res, wt, dep_ws, row_off, m_loc, 0)
            ref_shared = dep4_balanced_shared_op.reference(
                oq_l, os_l, mlp_gu, mlp_gu_s, mlp_dn, mlp_dn_s, dep_ws, row_off, m_loc, m_tot
            )
            ref = dep4_sharp_combine_norm_op.reference(
                [torch.zeros((m_tot, _HIDDEN), dtype=torch.bfloat16, device=dev)] * _WORLD,
                ref_shared,
                torch.zeros_like(res),
                wt,
                dep_ws,
                row_off,
                m_loc,
                0,
            )
            if m_loc > 0:
                torch.testing.assert_close(out, ref, rtol=1.5e-1, atol=1e-1)
                cos = torch.nn.functional.cosine_similarity(
                    out.flatten().float(), ref.flatten().float(), dim=0
                ).item()
                assert cos >= 0.999, f"cos={cos}"
            dist.barrier()

        # 4. PersistentTp4MoeOp CELLS (128 experts, inter=1536 per rank across 4 ranks)
        tp_dec_ws = ML4PersistentDecodeWorkspace.create(
            rank=rank,
            world=_WORLD,
            num_local=_NUM_EXPERTS,
            inter=1536,
            max_m=24,
            eps=_EPS,
            tp4=True,
            device=dev,
        )
        assert tp_dec_ws is not None
        tp_w31_s, tp_w31s_s, tp_w2_s, tp_w2s_s, tp_sc_s, tp_a1_s, tp_a2_s = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        gscale = None
        for r in range(_WORLD):
            w31, w31_sf, w2, w2_sf, sc = _make_nvfp4_experts(_NUM_EXPERTS, 1536, 700 + r, dev)
            tp_w31_s.append(w31)
            tp_w31s_s.append(w31_sf)
            tp_w2_s.append(w2)
            tp_w2s_s.append(w2_sf)
            tp_sc_s.append(sc.out1)
            tp_a1_s.append(sc.out1_gate)
            tp_a2_s.append(sc.out2)
            gscale = sc.gscale
        assert gscale is not None
        for cell in persistent_tp4_moe_op.CELLS:
            m = cell.spec["m"]
            sb = cell.seed_base()
            g_in = torch.Generator(dev).manual_seed(sb)
            o = (torch.randn((m, _HIDDEN), device=dev, generator=g_in) * 0.25).to(torch.bfloat16)
            router_rm = (
                torch.randn((_NUM_EXPERTS, _HIDDEN), device=dev, generator=g_in) * 0.05
            ).to(torch.bfloat16)
            router_col = router_rm.t().contiguous()
            shared_s = [
                (
                    torch.randn(
                        (m, _HIDDEN),
                        device=dev,
                        generator=torch.Generator(dev).manual_seed(sb + 10 + r),
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            res = (torch.randn((m, _HIDDEN), device=dev, generator=g_in) * 0.1).to(torch.bfloat16)
            norm_w = (torch.randn((_HIDDEN,), device=dev, generator=g_in) * 0.1 + 1.0).to(
                torch.bfloat16
            )
            out_buf = torch.empty_like(o)
            res_kernel = res.clone()
            out = persistent_tp4_moe_op(
                o,
                router_rm,
                router_col,
                gscale,
                tp_w31_s[rank],
                tp_w31s_s[rank],
                tp_w2_s[rank],
                tp_w2s_s[rank],
                tp_sc_s[rank],
                tp_a1_s[rank],
                tp_a2_s[rank],
                shared_s[rank],
                res_kernel,
                norm_w,
                out_buf,
                tp_dec_ws,
            )
            ref = persistent_tp4_moe_op.reference(
                o,
                router_rm,
                router_col,
                gscale,
                tp_w31_s,
                tp_w31s_s,
                tp_w2_s,
                tp_w2s_s,
                tp_sc_s,
                tp_a1_s,
                tp_a2_s,
                shared_s,
                res,
                norm_w,
                out_buf,
                tp_dec_ws,
            )
            torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)

        # 5. PersistentDep4MoeCombineOp CELLS (32 local experts per rank, inter=6144)
        dep_dec_ws = ML4PersistentDecodeWorkspace.create(
            rank=rank,
            world=_WORLD,
            num_local=32,
            inter=6144,
            max_m=24,
            eps=_EPS,
            tp4=False,
            device=dev,
        )
        assert dep_dec_ws is not None
        dp_w31_s, dp_w31s_s, dp_w2_s, dp_w2s_s, dp_sc_s, dp_a1_s, dp_a2_s = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for r in range(_WORLD):
            w31, w31_sf, w2, w2_sf, sc = _make_nvfp4_experts(32, 6144, 900 + r, dev)
            dp_w31_s.append(w31)
            dp_w31s_s.append(w31_sf)
            dp_w2_s.append(w2)
            dp_w2s_s.append(w2_sf)
            dp_sc_s.append(sc.out1)
            dp_a1_s.append(sc.out1_gate)
            dp_a2_s.append(sc.out2)
        for cell in persistent_dep4_moe_combine_op.CELLS:
            counts, slot = cell.spec["counts"], cell.spec["slot"]
            sb = cell.seed_base()
            m_tot = sum(counts)
            row_off = sum(counts[:rank])
            m_loc = counts[rank]
            g_all = torch.Generator(dev).manual_seed(sb)
            xq_all = torch.randint(
                0, 256, (m_tot, _HIDDEN // 2), dtype=torch.uint8, device=dev, generator=g_all
            )
            xs_all = torch.randint(
                0x28, 0x48, (m_tot, _HIDDEN // 16), dtype=torch.uint8, device=dev, generator=g_all
            )
            ids_all = torch.stack(
                [
                    torch.randperm(_NUM_EXPERTS, device=dev, generator=g_all)[:_TOPK]
                    for _ in range(m_tot)
                ]
            ).to(torch.int32)
            w_all = torch.softmax(
                torch.randn((m_tot, _TOPK), device=dev, generator=g_all), dim=-1
            ).to(torch.float32)
            g_loc = torch.Generator(dev).manual_seed(sb + 20 + rank)
            shared = (torch.randn((m_loc, _HIDDEN), device=dev, generator=g_loc) * 0.1).to(
                torch.bfloat16
            )
            res = (torch.randn((m_loc, _HIDDEN), device=dev, generator=g_loc) * 0.1).to(
                torch.bfloat16
            )
            norm_w = (
                torch.randn(
                    (_HIDDEN,), device=dev, generator=torch.Generator(dev).manual_seed(sb + 30)
                )
                * 0.1
                + 1.0
            ).to(torch.bfloat16)
            out_buf = torch.empty_like(shared)
            res_kernel = res.clone()
            out = persistent_dep4_moe_combine_op(
                xq_all,
                xs_all,
                ids_all,
                w_all,
                dp_w31_s[rank],
                dp_w31s_s[rank],
                dp_w2_s[rank],
                dp_w2s_s[rank],
                dp_sc_s[rank],
                dp_a1_s[rank],
                dp_a2_s[rank],
                shared,
                res_kernel,
                norm_w,
                out_buf,
                dep_dec_ws,
                dep_ws,
                row_off,
                m_loc,
                slot,
                local_start=rank * 32,
            )
            ref = persistent_dep4_moe_combine_op.reference(
                xq_all,
                xs_all,
                ids_all,
                w_all,
                dp_w31_s,
                dp_w31s_s,
                dp_w2_s,
                dp_w2s_s,
                dp_sc_s,
                dp_a1_s,
                dp_a2_s,
                shared,
                res,
                norm_w,
                out_buf,
                dep_dec_ws,
                dep_ws,
                row_off,
                m_loc,
                slot,
                local_start=rank * 32,
            )
            if m_loc > 0:
                torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)

        torch.cuda.synchronize(dev)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.no_xdist
def test_ml4_dep4_sharp_and_persistent_cells() -> None:
    assert len(dep4_sharp_dispatch_op.CELLS) > 0
    assert len(dep4_sharp_combine_norm_op.CELLS) > 0
    assert len(dep4_balanced_shared_op.CELLS) > 0
    assert len(persistent_tp4_moe_op.CELLS) > 0
    assert len(persistent_dep4_moe_combine_op.CELLS) > 0
    if _supported_devices() < _WORLD:
        pytest.skip(f"ml4 DEP4 SHARP and persistent MoE tests require {_WORLD} sm_103 GPUs")
    port = _free_port()
    env = os.environ.copy()
    env.pop("TLLM_DISABLE_MPI", None)
    code = (
        f"import torch.multiprocessing as mp; "
        f"from tests.unittest._torch.modeling_v2.models.mistral_large4.ops.comm."
        f"test_modeling_v2_ml4_dep4_sharp_and_persistent import _run_worker; "
        f"mp.spawn(_run_worker, args=({port},), nprocs={_WORLD}, join=True)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, timeout=240)
    assert proc.returncode == 0, f"4-rank ML4 SHARP/persistent worker exited with {proc.returncode}"
