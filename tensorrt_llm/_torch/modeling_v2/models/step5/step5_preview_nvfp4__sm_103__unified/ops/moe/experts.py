# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local Step-5 expert GEMMs, activation and route-weighted reduction."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)

from ...kernels.step5_bf16_moe_cute import (
    Step5Bf16MoeWorkspace,
    step5_bf16_moe_cute,
    step5_nvfp4_lowm_moe,
)
from .fused_moe import _requantize_nvfp4, _unpack_e2m1
from .tile8_routing import tile8_routing


def _check_routes(ids, weights, offset, local):
    assert ids.ndim == 2 and ids.dtype == torch.int32 and ids.is_contiguous()
    assert weights.shape == ids.shape and weights.is_contiguous()
    assert weights.device == ids.device and ids.is_cuda
    # Local bit-mask routing has one bit per token, so a duplicate would merge two picks.
    ordered = ids.sort(dim=1).values
    owned = (ordered[:, 1:] >= offset) & (ordered[:, 1:] < offset + local)
    assert not (owned & (ordered[:, 1:] == ordered[:, :-1])).any(), "duplicate local expert"


class Bf16Experts(OpWrapper):
    """Compute the local contribution of the BF16 expert layers with post-SiLU clamping."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("decode and general paths with a masked slot", dict(rows=(8, 72), offset=0)),
        Cell("a nonzero local window with remote experts", dict(rows=(12,), offset=8)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        local_start: int,
        swiglu_limit: float,
        workspace: Step5Bf16MoeWorkspace,
        use_pdl: bool,
    ) -> torch.Tensor:
        return step5_bf16_moe_cute(
            x,
            ids,
            weights,
            w1,
            w2,
            local_start=local_start,
            swiglu_limit=swiglu_limit,
            workspace=workspace,
            use_pdl=use_pdl,
        )

    def is_valid(self, x, ids, weights, w1, w2, *, local_start, swiglu_limit, workspace, use_pdl):
        m, hidden = x.shape
        n, inter = workspace.num_local, workspace.inter
        _check_routes(ids, weights, local_start, n)
        assert x.device == ids.device == w1.device == w2.device == workspace.h.device
        assert x.dtype == w1.dtype == w2.dtype == torch.bfloat16
        assert weights.dtype in (torch.float32, torch.bfloat16)
        assert ids.shape == (m, workspace.top_k) and workspace.top_k == 8
        assert m <= workspace.max_tokens and hidden == workspace.hidden
        assert w1.shape == (n, hidden // 64, 2 * inter, 64)
        assert w2.shape == (n, inter // 64, hidden, 64)
        assert x.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()
        assert hidden % 1024 == 0 and inter % 128 == 0
        assert all(t.data_ptr() % 128 == 0 for t in (w1, w2))

    def reference(self, x, ids, weights, fc1, fc2, *, local_start, swiglu_limit):
        """Use the original [up, gate] and down matrices before BlockMajorK packing."""
        out = torch.zeros_like(x, dtype=torch.float32)
        with true_fp32_matmul():
            for e in range(fc1.shape[0]):
                tok, slot = (ids == e + local_start).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                up, gate = (x[tok].float() @ fc1[e].float().t()).chunk(2, dim=1)
                act = F.silu(gate).clamp(max=swiglu_limit) * up.clamp(-swiglu_limit, swiglu_limit)
                y = (act.bfloat16().float() @ fc2[e].float().t()).bfloat16()
                out.index_add_(0, tok, y.float() * weights[tok, slot, None].float())
        return out.bfloat16()


class Nvfp4Experts(OpWrapper):
    """Run one chunk of pre-routed NVFP4 experts with linear activation scales."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("ordinary clamped runner on repacked checkpoint weights", dict(lowm=False)),
        Cell("native decode, mixed and remote slots on a nonzero EP window", dict(lowm=True)),
    )

    def __call__(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        offset: int,
        num_experts: int,
        top_k: int,
        intermediate: int,
        local: int,
        runner: FP4BlockScaleMoERunner | None,
        decode_runner: FP4BlockScaleMoERunner | None,
        tactics: dict[tuple[bool, int], list[int]],
        fastpath: bool,
        lowm_rows: tuple[int, ...],
        use_tables: bool,
        use_pdl: bool,
        tune_max_num_tokens: int,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        m = xq.shape[0]
        xsf = xsf.reshape(-1).view(torch.float8_e4m3fn)
        if weights.dtype != torch.bfloat16:
            weights = weights.to(torch.bfloat16)
        decode = decode_runner is not None and m <= 32
        active = decode_runner if decode else runner
        if (
            fastpath
            and active is not None
            and decode
            and m in lowm_rows
            and out is None
            and xq.is_contiguous()
            and ids.is_contiguous()
            and weights.is_contiguous()
        ):
            return step5_nvfp4_lowm_moe(
                xq, xsf, ids, weights, w1, s1, w2, s2, scales, offset, use_pdl
            )
        fc1_g2, fc1_global, fc2_global, clamp = scales
        inputs = [
            None,
            None,
            xq,
            xsf,
            w1,
            s1,
            None,
            None,
            None,
            clamp,
            w2,
            s2,
            None,
            fc1_g2,
            fc1_global,
            fc2_global,
            weights,
            ids,
        ]
        if fastpath and active is not None:
            key = (decode, m)
            tactic = tactics.get(key)
            if tactic is None:
                tactic = active.lookup_tactic(inputs)
                if tactic is not None:
                    tactics[key] = tactic
            if tactic is not None:
                if (
                    use_tables
                    and tactic[0] == 8
                    and 4 <= m <= 128
                    and out is None
                    and ids.dtype == torch.int32
                    and ids.is_contiguous()
                ):
                    tables = tile8_routing(ids, offset, use_pdl)
                    return active(inputs, tactic=tactic, prerouted=(tables, ids, weights))[0]
                result = active(inputs, tactic=tactic, output=out)[0]
                return result if out is None else out

        # Route type 1 consumes the supplied IDs and weights. Activation 0 is SwiGLU.
        launch = (
            torch.ops.trtllm.fp4_block_scale_moe_runner if decode else fp4_block_scale_moe_runner
        )
        result = launch(
            *inputs[:16],
            num_experts,
            top_k,
            None,
            None,
            intermediate,
            offset,
            local,
            None,
            1,
            True,
            0,
            topk_weights=weights,
            topk_ids=ids,
            output=out,
            tune_max_num_tokens=tune_max_num_tokens,
            **({"decode_tuning": True} if decode else {}),
        )[0]
        return result if out is None else out

    def is_valid(
        self,
        xq,
        xsf,
        ids,
        weights,
        w1,
        s1,
        w2,
        s2,
        scales,
        *,
        offset,
        num_experts,
        top_k,
        intermediate,
        local,
        runner,
        decode_runner,
        tactics,
        fastpath,
        lowm_rows,
        use_tables,
        use_pdl,
        tune_max_num_tokens,
        out,
    ):
        _check_routes(ids, weights, offset, local)
        m, packed_hidden = xq.shape
        hidden = packed_hidden * 2
        assert ids.shape == (m, top_k) and 0 <= offset <= num_experts - local
        assert xq.dtype == w1.dtype == w2.dtype == torch.uint8
        assert xsf.dtype in (torch.uint8, torch.float8_e4m3fn)
        assert s1.dtype == s2.dtype == torch.float8_e4m3fn
        assert xsf.numel() == m * hidden // 16
        assert w1.shape == (local, 2 * intermediate, packed_hidden)
        assert w2.shape == (local, hidden, intermediate // 2)
        assert s1.numel() == w1.numel() // 8 and s2.numel() == w2.numel() // 8
        assert len(scales) == 4 and all(
            t.dtype == torch.float32 and t.numel() == local for t in scales
        )
        assert all(
            t.is_contiguous() and t.device == ids.device for t in (xq, xsf, w1, w2, s1, s2, *scales)
        )
        if use_tables:
            assert local == 88 and num_experts == 352 and top_k == 8
            assert offset in (0, 88, 176, 264)
        if lowm_rows:
            assert top_k == 8 and hidden % 512 == 0 and intermediate % 128 == 0
        if out is not None:
            assert out.is_contiguous() and out.shape == (m, hidden)
            assert out.dtype == torch.bfloat16 and out.device == xq.device

    def reference(self, xq, xsf, ids, weights, w1, s1, w2, s2, scales, *, offset):
        """Use unshuffled FP4 bytes and linear scales from before TRT-Gen repacking."""
        fc1_g2, fc1_scale, fc2_scale, clamp = scales
        x = _unpack_e2m1(xq) * xsf.view(torch.float8_e4m3fn).float().view(
            xq.shape[0], -1
        ).repeat_interleave(16, dim=1)
        out = torch.zeros_like(x)
        with true_fp32_matmul():
            for e in range(w1.shape[0]):
                tok, slot = (ids == e + offset).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                fc1 = _unpack_e2m1(w1[e]) * s1[e].view(
                    torch.float8_e4m3fn
                ).float().repeat_interleave(16, dim=1)
                fc2 = _unpack_e2m1(w2[e]) * s2[e].view(
                    torch.float8_e4m3fn
                ).float().repeat_interleave(16, dim=1)
                up, gate = (x[tok] @ fc1.t()).chunk(2, dim=1)
                up = torch.minimum(torch.maximum(up, -clamp[e]), clamp[e])
                gate = torch.minimum(gate, clamp[e])
                act = F.silu(gate * fc1_scale[e]) * (up * fc1_scale[e])
                mid = _requantize_nvfp4(act, fc1_g2[e] / fc1_scale[e])
                y = (mid @ fc2.t()) * fc2_scale[e]
                out.index_add_(0, tok, y * weights[tok, slot, None].bfloat16().float())
        return out.bfloat16()


bf16_experts = Bf16Experts()
nvfp4_experts = Nvfp4Experts()
