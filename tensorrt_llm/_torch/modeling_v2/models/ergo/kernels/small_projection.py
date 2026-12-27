# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch plans for small SM103 attention and shared expert projections."""

from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64

if TYPE_CHECKING:
    from ..core import LayerWeights

from .shared_route import ROUTE_WARPS, ErgoSharedRouteKernel
from .small_projection_kernel import (
    EXPERTS,
    INPUT_WIDTH,
    JOINT_TILES,
    OUTPUT_WIDTH,
    QKV_WIDTH,
    RING_BYTES,
    ROWS,
    SHARED,
    SPLITS,
    TILE_M,
    ErgoSmallProjectionKernel,
)

# A ring this small lets a cooperative grid be resident beside four short-join CTAs on an SM.
FIT_RING_BYTES = 200 * 1024


def _compile(
    rows: int,
    width: int,
    enable_pdl: bool,
    qkv: bool = False,
    ring_bytes: int = RING_BYTES,
    cooperative: bool = True,
):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        ErgoSmallProjectionKernel(enable_pdl, rows, width, qkv, ring_bytes, cooperative),
        *([Int64(0)] * 7),
        stream,
    )


def _compile_route(rows: int):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(ErgoSharedRouteKernel(rows), *([Int64(0)] * 8), Float32(1.0), stream)


def _run(
    launch,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    router: torch.Tensor | None = None,
    logits: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
) -> None:
    launch(
        *(
            Int64(t.data_ptr() if t is not None else 0)
            for t in (x, weight, router, out, logits, workspace, counters)
        ),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )


class SmallProjectionPlan:
    """Compile the projection on the model device before CUDA graph capture.

    Args:
        device: CUDA device that owns both operands.
        enable_pdl: Enable programmatic dependent launch for this kernel.
    """

    def __init__(self, device: torch.device, enable_pdl: bool) -> None:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability() != (
                10,
                3,
            ):
                raise ValueError("Prepare the projection on SM103 before CUDA graph capture")
            self._device = torch.device("cuda", torch.cuda.current_device())
            self._launch = _compile(ROWS, INPUT_WIDTH, enable_pdl)

    def supports(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Check BF16 shapes, layout and alignment for both tensor maps."""
        return (
            x.device == weight.device == self._device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape == (ROWS, INPUT_WIDTH)
            and weight.shape == (INPUT_WIDTH, OUTPUT_WIDTH)
            and x.is_contiguous()
            and weight.stride() == (1, INPUT_WIDTH)
            and x.data_ptr() % 128 == 0
            and weight.data_ptr() % 128 == 0
        )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Multiply BF16 `x[9, 512]` by column-major BF16 `weight[512, 8192]`."""
        if not self.supports(x, weight):
            raise ValueError("Invalid operands for the TP16 output projection")
        out = torch.empty((ROWS, OUTPUT_WIDTH), device=x.device, dtype=x.dtype)
        _run(self._launch, x, weight, out)
        return out


class SharedProjectionPlan:
    """Prepare the TEP8 shared expert, router, QKV and attention output for the main stream.

    The plan owns one workspace for serialized steps. Each grid resets its own counters
    before a later projection or graph replay can use them.
    """

    @classmethod
    def build(
        cls,
        device: torch.device,
        layers: list["LayerWeights"],
        route_rows: range,
        qkv_rows: range = range(0),
        output_rows: range = range(0),
        fit_rows: range = range(0),
        loose_rows: range = range(0),
    ) -> "SharedProjectionPlan | None":
        """Prepare the local workspace only for supported devices and matrix layouts.

        Steps of `route_rows` rows route from the joint projection, and one launch projects
        their shared rows down. Steps of `qkv_rows` rows also project QKV, and steps of
        `output_rows` rows the attention output. The joint and QKV grids of `fit_rows` stage a
        ring of `FIT_RING_BYTES`. The joint grids of `loose_rows` launch without gang scheduling.
        """
        status, cooperative = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
            torch.cuda.current_device(),
        )
        eligible = (
            status == cuda.CUresult.CUDA_SUCCESS
            and cooperative
            and torch.cuda.get_device_properties(device).multi_processor_count == 152
            and all(
                cls._weights(device, layer.shared_up, layer.router)
                and cls._down_weight(device, layer.shared_down)
                for layer in layers
                if layer.owner is not None
            )
        )
        if not eligible:
            return None
        with torch.cuda.device(device):
            return cls(device, route_rows, qkv_rows, output_rows, fit_rows, loose_rows)

    def __init__(
        self,
        device: torch.device,
        route_rows: range,
        qkv_rows: range = range(0),
        output_rows: range = range(0),
        fit_rows: range = range(0),
        loose_rows: range = range(0),
    ) -> None:
        self.route_rows = route_rows
        self.qkv_rows = qkv_rows
        self.output_rows = output_rows
        self._loose_rows = loose_rows
        rows = sorted({*route_rows, *qkv_rows, *output_rows})

        def ring(n: int) -> int:
            return FIT_RING_BYTES if n in fit_rows else RING_BYTES

        self._up = {
            n: _compile(n, OUTPUT_WIDTH, True, ring_bytes=ring(n), cooperative=n not in loose_rows)
            for n in route_rows
        }
        self._route = {n: _compile_route(n) for n in route_rows}
        self._qkv = {
            n: _compile(n, OUTPUT_WIDTH, True, qkv=True, ring_bytes=ring(n)) for n in qkv_rows
        }
        self._down = {n: _compile(n, SHARED, True) for n in output_rows}
        self.counters = torch.zeros(2 * JOINT_TILES, device=device, dtype=torch.int32)
        # Routing CTAs that stored their routes; the balanced slot assignment that waits for them
        # resets it.
        self.ready = torch.zeros(1, device=device, dtype=torch.int32)
        self._workspace = torch.empty(
            (JOINT_TILES * SPLITS, rows[-1], TILE_M), device=device, dtype=torch.float32
        )

    @staticmethod
    def _weights(
        device: torch.device, weight: torch.Tensor | None, router: torch.Tensor | None
    ) -> bool:
        return (
            weight is not None
            and router is not None
            and weight.shape == (OUTPUT_WIDTH, SHARED)
            and router.shape == (EXPERTS, OUTPUT_WIDTH)
            and weight.dtype == router.dtype == torch.bfloat16
            and weight.device == router.device == device
            and weight.stride() == (1, OUTPUT_WIDTH)
            and router.is_contiguous()
            and weight.data_ptr() % 128 == router.data_ptr() % 128 == 0
        )

    @staticmethod
    def _down_weight(device: torch.device, weight: torch.Tensor | None) -> bool:
        return (
            weight is not None
            and weight.shape == (SHARED, OUTPUT_WIDTH)
            and weight.dtype == torch.bfloat16
            and weight.device == device
            and weight.stride() == (1, SHARED)
            and weight.data_ptr() % 128 == 0
        )

    def supports(self, x: torch.Tensor, weight: torch.Tensor, router: torch.Tensor) -> bool:
        """Check the two matrix layouts and the normalized activation."""
        return (
            x.ndim == 2
            and x.shape[0] in self.route_rows
            and x.shape[1] == OUTPUT_WIDTH
            and x.dtype == torch.bfloat16
            and x.device == self.counters.device
            and x.is_contiguous()
            and x.data_ptr() % 128 == 0
            and self._weights(x.device, weight, router)
        )

    def up_router(
        self, x: torch.Tensor, weight: torch.Tensor, router: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the BF16 shared rows as `relu(x)^2` and the FP32 router logits."""
        if not self.supports(x, weight, router):
            raise ValueError("Invalid operands for the TEP8 joint projection")
        rows = x.shape[0]
        up = x.new_empty((rows, SHARED))
        logits = x.new_empty((rows, EXPERTS), dtype=torch.float32)
        _run(
            self._up[rows],
            x,
            weight,
            up,
            router=router,
            logits=logits,
            workspace=self._workspace,
            counters=self.counters,
        )
        return up, logits

    def qkv(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        """Project normalized rows onto a TP8 rank's [8192, 1280] column-major QKV weight."""
        launch = self._qkv.get(x.shape[0])
        if (
            launch is None
            or x.shape[1] != OUTPUT_WIDTH
            or weight.shape != (OUTPUT_WIDTH, QKV_WIDTH)
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or x.device != self.counters.device
            or weight.device != x.device
            or not x.is_contiguous()
            or weight.stride() != (1, OUTPUT_WIDTH)
            or x.data_ptr() % 128
            or weight.data_ptr() % 128
        ):
            return None
        out = x.new_empty((x.shape[0], QKV_WIDTH))
        _run(launch, x, weight, out, workspace=self._workspace, counters=self.counters)
        return out

    def late_weights(
        self,
        rows: int,
        spare: int,
        weight: torch.Tensor,
        router: torch.Tensor,
        down: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Views of the weight rows whose CTAs start after the previous grid: joint tiles past its
        `spare` free SMs (all if gang-scheduled), shared-down tiles past those beside the joint."""
        joint_ctas = JOINT_TILES * SPLITS
        early = min(spare, joint_ctas) if rows in self._loose_rows else 0
        tile = early // SPLITS
        late = []
        if tile < SHARED // TILE_M:
            late.append(weight[:, tile * TILE_M :])
        late.append(router[max(0, tile - SHARED // TILE_M) * TILE_M :])
        sms = torch.cuda.get_device_properties(self.counters.device).multi_processor_count
        down_tile = max(0, sms - joint_ctas)
        if down_tile < OUTPUT_WIDTH // TILE_M:
            late.append(down[:, down_tile * TILE_M :])
        return tuple(t for t in late if t.numel())

    def route_ready(self, rows: int) -> tuple[torch.Tensor, int]:
        """The ready counter and the count that `down_route(ready=True)` of `rows` rows adds."""
        return self.ready, (rows + ROUTE_WARPS - 1) // ROUTE_WARPS

    def down_route(
        self,
        up: torch.Tensor,
        weight: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the shared-down rows, global top-8 expert IDs and route weights of a step.
        With `ready`, the routing CTAs count themselves on `route_ready(rows)`: a balanced slot
        assignment that waits for that count must follow."""
        rows = up.shape[0]
        shared = up.new_empty((rows, OUTPUT_WIDTH))
        ids = torch.empty((rows, 8), device=up.device, dtype=torch.int32)
        weights = torch.empty((rows, 8), device=up.device, dtype=torch.float32)
        self._route[rows](
            *(Int64(t.data_ptr()) for t in (up, weight, shared, logits, bias, ids, weights)),
            Int64(self.ready.data_ptr() if ready else 0),
            Float32(scale),
            cuda.CUstream(torch.cuda.current_stream(up.device).cuda_stream),
        )
        return shared, ids, weights

    def down(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        """Use one CTA per 128 output channels for up to sixteen verification blocks."""
        launch = self._down.get(x.shape[0])
        if (
            launch is None
            or x.shape != (x.shape[0], SHARED)
            or weight.shape != (SHARED, OUTPUT_WIDTH)
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or x.device != self.counters.device
            or weight.device != x.device
            or not x.is_contiguous()
            or weight.stride() != (1, SHARED)
            or x.data_ptr() % 128
            or weight.data_ptr() % 128
        ):
            return None
        out = x.new_empty((x.shape[0], OUTPUT_WIDTH))
        _run(launch, x, weight, out)
        return out
