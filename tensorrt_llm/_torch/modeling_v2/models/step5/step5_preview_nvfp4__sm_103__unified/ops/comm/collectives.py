# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Step-5 collectives. The caller owns each rank's workspace and stream ordering.

The references accept local operands in rank order so they need no communicator.
Like the kernels, the norm and add references update the FP32 residual in place.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes_up_to
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm.functional import AllReduceFusionOp

from ...kernels.nvlink5_collectives import (
    MAX_DECODE_ROWS,
    MAX_TP4_BF16_ROWS,
    Step5Nvlink5Collectives,
)
from ...kernels.step5_mnnvl_ar_cute import Step5MnnvlArRuntime
from ...kernels.step5_nvls_prefill_ar_cute import Step5NvlsPrefillRuntime
from ...kernels.step5_prefill_ipc_cute import Step5PrefillIpcRuntime

if TYPE_CHECKING:
    from ...kernels.step5_oproj_push import Step5OprojPushRuntime

_Tp = Step5MnnvlArRuntime | Step5Nvlink5Collectives
_Prefill = Step5NvlsPrefillRuntime | Step5PrefillIpcRuntime
_NormOutputs = tuple[Tensor, Tensor | None, Tensor | None]
_SUM = int(AllReduceFusionOp.NONE)


def _check(x: Tensor, dtype: torch.dtype, *shape: int) -> None:
    assert x.shape == shape and x.dtype == dtype and x.is_cuda and x.is_contiguous()


def _check_norm(residual: Tensor, weight: Tensor, rows: int, scale: Tensor | None = None) -> None:
    _check(residual, torch.float32, rows, 4096)
    _check(weight, torch.float32, 4096)
    if scale is not None:
        assert scale.is_cuda and scale.dtype == torch.float32 and scale.numel() == 1


def _sum(parts: Sequence[Tensor]) -> Tensor:
    return torch.stack([x.float() for x in parts]).sum(0)


def _norm(residual: Tensor, weight: Tensor, eps: float) -> Tensor:
    inv_rms = torch.rsqrt(residual.square().mean(-1, keepdim=True) + eps)
    return (residual * inv_rms * (1 + weight)).bfloat16()


class MnnvlSum(OpWrapper):
    """Sum BF16 TP partials across trays, splitting rows to fit the multicast workspace."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("one-shot decode", dict(rows=1, max_rows=32)),
        Cell("prefill chunk and short tail", dict(rows=35, max_rows=32)),
    )

    def __call__(
        self, x: Tensor, max_rows: int, comm_buffer: Tensor, buffer_flags: Tensor, world: int
    ) -> Tensor:
        x = x.contiguous()
        if x.shape[0] <= max_rows:
            return torch.ops.trtllm.mnnvl_fusion_allreduce(
                x, None, None, None, comm_buffer, buffer_flags, False, None, _SUM
            )[0]
        parts = [
            torch.ops.trtllm.mnnvl_fusion_allreduce(
                chunk, None, None, None, comm_buffer, buffer_flags, False, None, _SUM
            )[0]
            for chunk in torch.split(x, max_rows, 0)
        ]
        return torch.cat(parts, 0)

    def is_valid(
        self, x: Tensor, max_rows: int, comm_buffer: Tensor, buffer_flags: Tensor, world: int
    ) -> None:
        assert x.ndim == 2 and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.is_cuda
        assert x.shape[0] > 0 and max_rows > 0 and world in (4, 8, 16)
        assert comm_buffer.is_cuda and buffer_flags.is_cuda
        assert comm_buffer.ndim == 2 and comm_buffer.shape[0] == 3
        assert comm_buffer.dtype == x.dtype and comm_buffer.is_contiguous()
        assert buffer_flags.dtype == torch.uint32 and buffer_flags.numel() >= 9
        have = comm_buffer.shape[-1] * comm_buffer.element_size()
        assert have >= workspace_bytes_up_to(max_rows, 4096, world, x.dtype)

    def reference(self, parts: Sequence[Tensor]) -> Tensor:
        return _sum(parts).bfloat16()


class TpNorm(OpWrapper):
    """Sum TP partials, add to residual and apply zero-centred RMSNorm.

    The BF16 path can emit NVFP4 alongside the normalized output. A shared
    expert is a rank-local partial. NVLink decode sums it on an FP32 wire.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("decode with linear scales", dict(rows=12, backend="mnnvl", quant=True)),
        Cell("routed and shared partials", dict(rows=4, backend="mnnvl", shared=True)),
        Cell("decode BF16 wire", dict(rows=3, backend="nvlink")),
        Cell(
            "padded scale tiles over IPC", dict(rows=3, backend="nvlink", quant=True, swizzled=True)
        ),
        Cell("FP32 wire for draft tokens", dict(rows=4, backend="nvlink", fp32_wire=True)),
        Cell(
            "Lamport MoE reduction",
            dict(rows=4, backend="nvlink", shared=True, fp32_wire=True, lamport=True),
        ),
        Cell(
            "zero-copy prefill with a partial last shard", dict(rows=9, backend="nvls", quant=True)
        ),
        Cell("staged prefill with shared partials", dict(rows=7, backend="nvls", shared=True)),
        Cell("aligned prefill into a caller-owned buffer", dict(rows=8, backend="ipc")),
    )

    @staticmethod
    def for_projection(
        rows: int,
        hidden: int,
        dp_size: int,
        mnnvl: Step5MnnvlArRuntime | None,
        nvlink: Step5Nvlink5Collectives | None,
        nvls: Step5NvlsPrefillRuntime | None,
    ) -> tuple[_Tp | Step5NvlsPrefillRuntime | None, Tensor | None]:
        """Choose a reduction before GEMM so it can write directly to symmetric memory."""
        if rows < 1 or hidden != 4096:
            return None, None
        if mnnvl is not None and rows <= mnnvl.max_rows:
            return mnnvl, None
        if nvlink is not None and nvlink.mode == "tp4" and rows <= MAX_TP4_BF16_ROWS:
            return nvlink, None
        if nvls is not None and dp_size == 1:
            return nvls, nvls.get_input_buffer(rows) if rows <= nvls.zc_max_rows else None
        return None, None

    @staticmethod
    def for_moe(
        rows: int,
        hidden: int,
        mnnvl: Step5MnnvlArRuntime | None,
        nvlink: Step5Nvlink5Collectives | None,
        nvls: Step5NvlsPrefillRuntime | None,
    ) -> _Tp | Step5NvlsPrefillRuntime | None:
        """Select the wire format and workspace for routed plus shared partials."""
        if mnnvl is not None and hidden == 4096 and 1 <= rows <= mnnvl.max_rows:
            return mnnvl
        if nvlink is not None and nvlink.mode == "tp4" and 1 <= rows <= MAX_DECODE_ROWS:
            return nvlink
        if hidden == 4096 and rows > MAX_DECODE_ROWS:
            return nvls
        return None

    def __call__(
        self,
        runtime: _Tp | _Prefill,
        x: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        shared: Tensor | None = None,
        scale: Tensor | None = None,
        swizzled: bool = False,
        fp32_wire: bool = False,
        lamport: bool = False,
        algo: str = "2stage_mcst",
        out: Tensor | None = None,
    ) -> _NormOutputs:
        if isinstance(runtime, Step5MnnvlArRuntime):
            return runtime.ar_rmsnorm_fp4(
                x,
                residual,
                weight,
                eps,
                shared_bf16=shared,
                global_scale=scale,
                write_fp4=scale is not None,
                is_swizzled=swizzled,
            )
        if isinstance(runtime, Step5Nvlink5Collectives):
            if fp32_wire:
                fn = runtime.tp4_lamport_moe_ar_rmsnorm if lamport else runtime.tp4_ar_fp32_rmsnorm
                return fn(x, residual, weight, eps, shared_bf16=shared), None, None
            return runtime.tp4_bf16_ar_rmsnorm_fp4(
                x,
                residual,
                weight,
                eps,
                global_scale=scale,
                write_fp4=scale is not None,
                is_swizzled=swizzled,
            )
        if isinstance(runtime, Step5NvlsPrefillRuntime):
            norm, _, q, sf = runtime.ar_rmsnorm(
                x,
                residual,
                weight,
                eps=eps,
                shared_expert=shared,
                shared_is_partial=True,
                fp4_scale=scale,
                is_swizzled=swizzled,
            )
            assert norm is not None
            return norm, q, sf
        norm, _ = runtime.tp4_ar_rmsnorm(
            x,
            residual,
            weight,
            eps=eps,
            shared_expert=shared,
            shared_is_partial=True,
            algo=algo,
            out_norm=out,
            out_res=residual,
        )
        return norm, None, None

    def is_valid(
        self,
        runtime: _Tp | _Prefill,
        x: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        shared: Tensor | None = None,
        scale: Tensor | None = None,
        swizzled: bool = False,
        fp32_wire: bool = False,
        lamport: bool = False,
        algo: str = "2stage_mcst",
        out: Tensor | None = None,
    ) -> None:
        rows = x.shape[0]
        assert rows > 0 and eps > 0
        _check(x, torch.bfloat16, rows, 4096)
        _check_norm(residual, weight, rows, scale)
        if shared is not None:
            _check(shared, torch.bfloat16, rows, 4096)
        if out is not None:
            assert isinstance(runtime, Step5PrefillIpcRuntime)
            _check(out, torch.bfloat16, rows, 4096)
        if fp32_wire:
            assert isinstance(runtime, Step5Nvlink5Collectives) and scale is None
        if isinstance(runtime, Step5MnnvlArRuntime):
            assert rows <= runtime.max_rows
        elif isinstance(runtime, Step5Nvlink5Collectives):
            assert runtime.mode == "tp4" and (shared is None or fp32_wire)
            assert rows <= (MAX_DECODE_ROWS if fp32_wire else MAX_TP4_BF16_ROWS)
        elif isinstance(runtime, Step5PrefillIpcRuntime):
            assert runtime.mode == "tp4" and rows % 4 == 0 and scale is None
            assert algo in ("1stage_mcst", "2stage_mcst", "2stage_p2p")

    def reference(
        self,
        parts: Sequence[Tensor],
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        shared: Sequence[Tensor] | None = None,
        scale: Tensor | None = None,
        swizzled: bool = False,
        fp32_wire: bool = False,
        matrix_scales: bool = False,
    ) -> _NormOutputs:
        """NVLS prefill stores linear scales as a matrix, decode as a flat buffer."""
        if shared is not None:
            partials = [x.float() + s.float() for x, s in zip(parts, shared, strict=True)]
            parts = partials if fp32_wire else [p.bfloat16() for p in partials]
        residual.add_(_sum(parts))
        norm = _norm(residual, weight, eps)
        if scale is None:
            return norm, None, None
        q, sf = fp4_quantize.reference(norm, scale, 16, False, swizzled)
        return norm, q, sf.reshape(-1, 256) if matrix_scales and not swizzled else sf


class TpAdd(OpWrapper):
    """Sum draft MLP partials into the FP32 residual and return the rounded BF16 result."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("draft token multicast", dict(rows=1, backend="mnnvl")),
        Cell("draft token FP32 reduction", dict(rows=3, backend="nvlink")),
    )

    def __call__(self, runtime: _Tp, x: Tensor, residual: Tensor) -> Tensor:
        if isinstance(runtime, Step5MnnvlArRuntime):
            return runtime.ar_residual_add(x, residual)
        return runtime.tp4_ar_fp32_add(x, residual)

    def is_valid(self, runtime: _Tp, x: Tensor, residual: Tensor) -> None:
        rows = x.shape[0]
        _check(x, torch.bfloat16, rows, 4096)
        _check(residual, torch.float32, rows, 4096)
        if isinstance(runtime, Step5MnnvlArRuntime):
            assert 1 <= rows <= runtime.max_rows
        else:
            assert runtime.mode == "tp4" and 1 <= rows <= MAX_DECODE_ROWS

    def reference(self, parts: Sequence[Tensor], residual: Tensor) -> Tensor:
        return residual.add_(_sum(parts)).bfloat16()


class OprojPush(OpWrapper):
    """Project each rank's attention slice and multicast the partial from the GEMM epilogue."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("small decode warp GEMM", dict(rows=2)),
        Cell("tensor core projection", dict(rows=12)),
    )

    @staticmethod
    def supports(runtime: Step5OprojPushRuntime, x: Tensor) -> bool:
        return (
            x.shape[0] in runtime.compiled
            and x.shape[1] == runtime.k
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def __call__(
        self,
        runtime: Step5OprojPushRuntime,
        x: Tensor,
        w_t: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        scale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return runtime.run(x, w_t, residual, weight, eps, scale)

    def is_valid(
        self,
        runtime: Step5OprojPushRuntime,
        x: Tensor,
        w_t: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        scale: Tensor,
    ) -> None:
        rows = x.shape[0]
        assert rows in runtime.compiled
        _check(x, torch.bfloat16, rows, runtime.k)
        _check(w_t.t(), torch.bfloat16, 4096, runtime.k)
        _check_norm(residual, weight, rows, scale)

    def reference(
        self,
        xs: Sequence[Tensor],
        weights_t: Sequence[Tensor],
        residual: Tensor,
        weight: Tensor,
        eps: float,
        scale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with true_fp32_matmul():
            parts = [(x.float() @ w.float()).bfloat16() for x, w in zip(xs, weights_t, strict=True)]
        norm, q, sf = tp_norm.reference(parts, residual, weight, eps, scale=scale)
        assert q is not None and sf is not None
        return norm, q, sf


class DepNorm(OpWrapper):
    """Reduce-scatter routed experts, add local shared expert and normalize only live rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell("unequal local lengths with padding", dict(rows=4, backend=name))
        for name in ("nvlink", "nvls", "ipc")
    )

    @staticmethod
    def for_shard(
        local_rows: int,
        hidden: int,
        nvlink: Step5Nvlink5Collectives | None,
        nvls: Step5NvlsPrefillRuntime | None,
        ipc: Step5PrefillIpcRuntime | None,
    ) -> Step5Nvlink5Collectives | _Prefill | None:
        """Choose by padded shard size, which is identical on every rank."""
        if nvlink is not None and nvlink.mode == "dep4" and 1 <= local_rows <= MAX_DECODE_ROWS:
            return nvlink
        if hidden == 4096 and local_rows > MAX_DECODE_ROWS:
            if nvls is not None:
                return nvls
            if ipc is not None and ipc.mode == "dep4":
                return ipc
        return None

    def __call__(
        self,
        runtime: Step5Nvlink5Collectives | _Prefill,
        x: Tensor,
        shared: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        local_rows: int,
        valid_rows: int,
    ) -> Tensor:
        if isinstance(runtime, Step5Nvlink5Collectives):
            return runtime.dep4_rs_bf16_fp32_rmsnorm(
                x, shared, residual, weight, eps, local_rows=local_rows, valid_rows=valid_rows
            )
        fn = (
            runtime.rs_rmsnorm
            if isinstance(runtime, Step5NvlsPrefillRuntime)
            else runtime.dep4_rs_rmsnorm
        )
        norm = fn(
            x.contiguous(),
            residual,
            weight,
            shared_expert=shared,
            eps=eps,
            local_rows=local_rows,
            valid_rows=valid_rows,
        )[0]
        assert norm is not None
        return norm

    def is_valid(
        self,
        runtime: Step5Nvlink5Collectives | _Prefill,
        x: Tensor,
        shared: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        local_rows: int,
        valid_rows: int,
    ) -> None:
        assert 0 <= valid_rows <= local_rows and local_rows > 0
        if isinstance(runtime, Step5Nvlink5Collectives):
            assert runtime.mode == "dep4" and local_rows <= MAX_DECODE_ROWS
        elif isinstance(runtime, Step5PrefillIpcRuntime):
            assert runtime.mode == "dep4"
        world = runtime.world if isinstance(runtime, Step5NvlsPrefillRuntime) else 4
        _check(x, torch.bfloat16, local_rows * world, 4096)
        _check(shared, torch.bfloat16, valid_rows, 4096)
        _check_norm(residual, weight, valid_rows)

    def reference(
        self,
        parts: Sequence[Tensor],
        shared: Tensor,
        residual: Tensor,
        weight: Tensor,
        eps: float,
        *,
        local_rows: int,
        valid_rows: int,
        rank: int,
    ) -> Tensor:
        start = rank * local_rows
        residual.add_(_sum(parts)[start : start + valid_rows] + shared.float())
        return _norm(residual, weight, eps)


class DepGather(OpWrapper):
    """Quantize and gather tokens, linear scale bytes and top-eight routes in rank order."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (Cell("multiple packed tokens per rank", dict(rows=3)),)

    def __call__(
        self,
        runtime: Step5Nvlink5Collectives,
        x: Tensor,
        scale: Tensor,
        ids: Tensor,
        weights: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return runtime.dep4_quant_packed_ag(x, scale, ids, weights)

    def is_valid(
        self,
        runtime: Step5Nvlink5Collectives,
        x: Tensor,
        scale: Tensor,
        ids: Tensor,
        weights: Tensor,
    ) -> None:
        rows = x.shape[0]
        assert runtime.mode == "dep4" and 1 <= rows <= MAX_DECODE_ROWS
        assert scale.dtype == torch.float32 and scale.numel() == 1 and scale.is_cuda
        _check(x, torch.bfloat16, rows, 4096)
        _check(ids, torch.int32, rows, 8)
        _check(weights, torch.float32, rows, 8)

    def reference(
        self, xs: Sequence[Tensor], scale: Tensor, ids: Sequence[Tensor], weights: Sequence[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        q, sf = fp4_quantize.reference(torch.cat(tuple(xs)), scale, 16, False, False)
        return q, sf.reshape(-1, 256), torch.cat(tuple(ids)), torch.cat(tuple(weights))


mnnvl_sum = MnnvlSum()
tp_norm = TpNorm()
tp_add = TpAdd()
oproj_push = OprojPush()
dep_norm = DepNorm()
dep_gather = DepGather()
