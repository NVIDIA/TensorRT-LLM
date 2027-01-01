# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One lagged Hyper-Connections boundary in a single DeepGEMM launch (`sm100_mega_mhc_impl`): the previous
sub-layer's post update, this sub-layer's mixes and Sinkhorn, the collapse with the previous `pre`, and the RMSNorm.
Stock runs it for context-sized boundaries (`mhc_fused_hc`, from 1024 rows)."""

from __future__ import annotations

from functools import lru_cache

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (
    hc_pre_mapping,
)

MIN_ROWS = 1024  # stock's floor for this kernel: below it the split-K waves are mostly empty
MAX_ROWS = 1 << 20

# Streams on which the kernel already ran eagerly: its first launch on a stream allocates that stream's split
# barriers, which a graph capture forbids, so a capture may take it only on one of these.
_WARM_STREAMS: set = set()


# DeepGEMM compiles the kernel per split-K count (a template parameter), which it derives from the row count's
# 64-row blocks and the SM count; a count first met in a serving step compiles there (~3.5 s while the attention-DP
# peer waits). Every count a row count of 1024 .. 2^20 can take is already taken by 1024 .. 4096 rows (16 .. 64
# blocks, for 100 .. 200 SMs), so `hc_mega_boundary_prewarm` runs those once.
PREWARM_ROWS = tuple(64 * m for m in range(MIN_ROWS // 64, 65))
_prewarmed: set = set()


@lru_cache(maxsize=None)
def _kernel():
    try:
        from tensorrt_llm.deep_gemm import mega_mhc
    except ImportError:
        return None
    return mega_mhc


@lru_cache(maxsize=None)
def _sm107_kernel() -> bool:
    """SM107 with the kernel built: DeepGEMM's TMEM shifted `mega_mhc` (this build's DeepGEMM patch), which also takes
    pulled X, writes the FFN copies and may leave out the bf16 `h`."""
    return (
        _kernel() is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
    )


@lru_cache(maxsize=None)
def pulls_x() -> bool:
    """Whether the kernel on this device reads the post update's input as an EP2 pull combine's two partials
    (DeepGEMM's pulled X, `x_own` / `x_peer`): SM107's TMEM shifted kernel. Read from the compute capability."""
    return _sm107_kernel()


def takes_pulled(x_prev) -> bool:
    """Whether `hc_mega_boundary` reads `x_prev`, a `PulledRows`, without `materialize()`: token-row partials (16-byte
    aligned, row stride H) with the shared expert's output as the addend, on a kernel that pulls X (`pulls_x`)."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (
        PulledRows,
    )

    if (
        not isinstance(x_prev, PulledRows)
        or not x_prev.token_rows
        or x_prev.addend is None
        or not pulls_x()
    ):
        return False
    n, d = x_prev.shape
    return all(
        t.shape == (n, d) and t.stride() == (d, 1) and t.data_ptr() % 16 == 0
        for t in (x_prev.own, x_prev.peer, x_prev.addend)
    )


# The smallest step whose FFN copies (`nvfp4=`) leave the launch's split count, and so every boundary output, bit for
# bit the plain launch's (at 2048 rows the copies' whole-block rule changes it).
FFN_COPIES_MIN_ROWS = 16384


@lru_cache(maxsize=None)
def quantizes_ffn() -> bool:
    """Whether the kernel on this device also writes the FFN input's NVFP4 and FP8 1x128 copies (`y_nvfp4`,
    `y_fp8_1x128`, TensorRT-LLM's quantizers' arithmetic): SM107's TMEM shifted kernel."""
    return _sm107_kernel()


class HcMegaBoundary(OpWrapper):
    """`(x_prev [n, d], residual [n, hc, d], post_prev [n, hc], comb_prev [n, hc, hc], pre_mix [n, hc], ...)` ->
    `(residual_cur [n, hc, d], pre [n, hc], post [n, hc], comb [n, hc, hc], h [n, d])`.

    The same function as `hc_boundary` with a post update, in DeepGEMM's one-kernel form:

        residual_cur = hc_post_mapping(x_prev, residual, post_prev, comb_prev)
        pre, post, comb, h = hc_pre_mapping(residual_cur, pre_mix, ...)

    i.e. the previous sub-layer's output mixed into the residual, this sub-layer's own mixes, and
    `h = rmsnorm(collapse(residual_cur, pre_mix))` collapsed with the *previous* `pre`. `pre`, `post`, `comb` fp32,
    `h` and `residual_cur` bf16. `hc_fn` is the checkpoint's `[24, 4 * d]` fp32 mixer, used as is.

    `x_prev` may also be an EP2 pull combine's token-row partials (`PulledRows`, `takes_pulled`): the kernel then
    reads `bf16(bf16(own + peer) + addend)` itself (DeepGEMM's pulled X, FP32 sums: `pull_rows`' two roundings), the
    peer's rows over NVLink, and the boundary zeroes the other combine region as `pull_rows` would (`zero_region`).

    With `mxfp8` and `bf16=False` the launch writes `h` only as its MXFP8 copy (`h` comes back None): for a
    consumer that reads nothing of `h` but the q_a | kv GEMM's MXFP8 input (dep2 attention layers that neither compress
    KV nor weight the indexer). Every other output is the bf16 launch's, bit for bit: the kernel quantizes the same
    normalized registers either way and only skips the bf16 stores (DeepGEMM's `y_bf16` absent: `kStoreBF16` off).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="the smallest context boundary the target sends here (1024 rows)",
            spec=dict(n=1024, d=5120),
        ),
        Cell(
            why="dep2 decoder half of a bounded replay: 34 requests x 140 rows / 2 ranks",
            spec=dict(n=2380, d=5120),
        ),
        Cell(why="dep2 context tile: 8192 rows", spec=dict(n=8192, d=5120)),
        Cell(why="dep2 context step: 32300 rows (34 x 1900 / 2 ranks)", spec=dict(n=32300, d=5120)),
        # the FFN entry's NVFP4 + FP8 1x128 copies from the same launch (SM107), at the row counts
        # the dep2 target asks for them (from 16384 rows); the pulled cell stays last (its own test)
        Cell(
            why="dep2 FFN entry with the MoE's NVFP4 and the shared expert's FP8 1x128 copies "
            "(SM107): 16384 rows, the smallest step that takes them",
            spec=dict(n=16384, d=5120, nvfp4=True),
        ),
        Cell(
            why="dep2 FFN entry of a 48K context pass, NVFP4 + FP8 1x128 copies (SM107): 49152 rows",
            spec=dict(n=49152, d=5120, nvfp4=True),
        ),
        # the attention entry of a layer that reads only the MXFP8 copy (no bf16 h), at a 48K pass
        Cell(
            why="dep2 attention entry of a 48K pass that hands on only the MXFP8 copy (no bf16 h), pulled X "
            "(SM107): 49152 rows",
            spec=dict(n=49152, d=5120, pulled=True, mxfp8=True, bf16=False),
        ),
        Cell(
            why="dep2 attention entry after a token-row EP2 pull (SM107 pulled X): 8192 rows",
            spec=dict(n=8192, d=5120, pulled=True),
        ),
    )
    note = """
    The mixer product is TF32-class with split-K partial sums reduced in a fixed order (the split count follows the
    row count, so a row's mixes may change in the last bits with the batch size; a given size repeats bitwise).
    Sinkhorn and the RMS statistics are fp32 in-kernel. The op allocates only its outputs and syncs nothing on the
    host. The first launch on a stream allocates that stream's split barriers: `available` refuses a capture on a
    stream the kernel has not run on eagerly, and the first eager launch also runs once on `torch.cuda.graph`'s
    default capture stream, creating that stream when no graph has yet (as stock does), so captures there can take
    it. With `mxfp8` the same launch also writes `h` in MXFP8 as `mxfp8_quantize(h, True)` gives it (E4M3 values,
    swizzled UE8M0 scales; the padding rows of the last 128-row scale tile are zeroed, as stock's fused lagged
    boundary leaves them), the q_a | kv GEMM's input.
    With `nvfp4` (the routed experts' global scale; SM107 only, `quantizes_ffn`; from
    `FFN_COPIES_MIN_ROWS` rows) the same launch also writes `h` as the FFN's two quantized inputs,
    `nvfp4_fp8_quantize(h, nvfp4)`'s four outputs (NVFP4 values and row-major E4M3 scales per 16; FP8 1x128 values and
    their packed UE8M0 scales, MN-major), as stock's SM107 boundary hands them to its NVFP4 MoE (`mhc_cuda.py`): bit for
    bit the separate quantizer's (the reference composes its reference), and the boundary's own outputs bit for bit the
    plain launch's. Not with `mxfp8`.
    `bf16=False` (with `mxfp8` only) leaves out the bf16 `h` store: 2 bytes per element less written (503 MB
    of a 49152-row launch's ~6.3 GB), the other outputs bit for bit the bf16 launch's.
    """

    @staticmethod
    def available(n: int, hidden: int) -> bool:
        """Whether a call over `n` rows can be made now: this device, the row range, and inside a capture, a stream
        the kernel already ran on."""
        from tensorrt_llm._torch.autotuner import AutoTuner

        if not (MIN_ROWS <= n <= MAX_ROWS and hidden % 1024 == 0):
            return False
        if (
            torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
            or _kernel() is None
        ):
            return False
        if AutoTuner.get().is_tuning_mode:
            return False
        return (
            not torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream in _WARM_STREAMS
        )

    def __call__(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
        nvfp4: torch.Tensor = None,
        bf16: bool = True,
    ) -> tuple:
        """-> (residual_cur, pre, post, comb, h), with `mxfp8` also `(h E4M3, swizzled scales)`, with `nvfp4` also
        `(fp4 [n, d/2], scales [n, d/16], fp8 [n, d], scales [n, d/512] int32)`; `bf16=False`: `h` is None."""
        n, hc, d = residual.shape
        pulled = None if isinstance(x_prev, torch.Tensor) else x_prev
        x = x_prev if pulled is None else pulled.addend
        pulled_x = {} if pulled is None else dict(x_own=pulled.own, x_peer=pulled.peer)
        res = torch.empty_like(residual)
        pre = torch.empty(n, hc, dtype=torch.float32, device=residual.device)
        post = torch.empty(n, hc, dtype=torch.float32, device=residual.device)
        comb = torch.empty(n, hc, hc, dtype=torch.float32, device=residual.device)
        h = torch.empty_like(x) if bf16 else None
        fp8 = {} if h is None else dict(y_bf16=h)
        if mxfp8:
            values = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            scales = torch.empty(-(-n // 128) * 128 * (d // 32), dtype=torch.uint8, device=x.device)
            if n % 128:
                scales[n // 128 * 128 * (d // 32) :].zero_()
            fp8.update(y_fp8=values, y_tiled_sf=scales)
        quant = None
        if nvfp4 is not None:
            assert not mxfp8, "the NVFP4 / FP8 1x128 copies exclude the MXFP8 one"
            fp4 = torch.empty(n, d // 2, dtype=torch.uint8, device=x.device)
            fp4_sf = torch.empty(n, d // 16, dtype=torch.uint8, device=x.device)
            fp8_1x128 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            rows4 = (n + 3) // 4 * 4
            packed = torch.empty(d // 512, rows4, dtype=torch.int32, device=x.device)
            if rows4 > n:
                packed[:, n:].zero_()
            quant = (fp4, fp4_sf, fp8_1x128, packed.t()[:n])
            fp8.update(y_nvfp4=fp4, y_nvfp4_sf=fp4_sf, nvfp4_global_scale=nvfp4, y_fp8_1x128=fp8_1x128,
                       y_fp8_1x128_sf=quant[3])  # fmt: skip

        def launch():
            _kernel()(
                x=x, residual=residual, shifted_prev_mix=pre_mix.view(n, hc, 1), post_mix=post_prev.view(n, hc, 1),
                comb_res_mix=comb_prev.view(n, hc, hc), fn=hc_fn, mix_scales=hc_scale, mix_bases=hc_base,
                hc_mult=hc_mult, hc_norm_eps=rms_eps, hc_pre_eps=hc_eps, hc_post_scale=post_mult, sinkhorn_eps=hc_eps,
                num_sinkhorn_iters=sinkhorn_iters, rmsnorm_weight=norm_weight, rmsnorm_eps=norm_eps,
                rmsnorm_scale=1.0, new_residual=res, new_prev_mix=pre.view(n, hc, 1), new_post_mix=post.view(n, hc, 1),
                new_comb_res_mix=comb, **fp8, **pulled_x,
            )  # fmt: skip

        launch()
        if not torch.cuda.is_current_stream_capturing():
            _WARM_STREAMS.add(torch.cuda.current_stream().cuda_stream)
            if torch.cuda.graph.default_capture_stream is None:
                # PyTorch creates its capture stream at the first graph; create it here so the barriers are on it
                # before any capture.
                torch.cuda.graph.default_capture_stream = torch.cuda.Stream(device=residual.device)
            capture = torch.cuda.graph.default_capture_stream
            if capture.cuda_stream not in _WARM_STREAMS:
                # The same outputs again on the capture stream: its barriers are allocated outside any graph.
                capture.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(capture):
                    launch()
                torch.cuda.current_stream().wait_stream(capture)
                _WARM_STREAMS.add(capture.cuda_stream)
        if pulled is not None and pulled.zero is not None:
            from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import zero_region

            zero_region(
                pulled.zero, pulled.zeroed
            )  # what `pull_rows` would have zeroed in its launch
        return (
            (res, pre, post, comb, h)
            + (((fp8["y_fp8"], fp8["y_tiled_sf"]),) if mxfp8 else ())
            + ((quant,) if quant is not None else ())
        )

    def reference(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
        nvfp4: torch.Tensor = None,
        bf16: bool = True,
    ) -> tuple:
        """The two entries it fuses, composed: `hc_post_mapping` then `hc_pre_mapping` (both float64 references); with
        `mxfp8` / `nvfp4` also their quantizers' references; pulled X summed as `pull_rows` sums it."""
        if not isinstance(x_prev, torch.Tensor):
            x_prev = (
                (x_prev.own.float() + x_prev.peer.float()).bfloat16().float()
                + x_prev.addend.float()
            ).bfloat16()
        cur = hc_post_mapping.reference(x_prev, residual, post_prev, comb_prev)
        pre, post, comb, h = hc_pre_mapping.reference(
            cur, pre_mix, hc_fn, hc_scale, hc_base, norm_weight, hc_mult, sinkhorn_iters, rms_eps, norm_eps,
            hc_eps, post_mult,
        )  # fmt: skip
        if mxfp8:
            return (
                cur,
                pre,
                post,
                comb,
                h if bf16 else None,
                torch.ops.trtllm.mxfp8_quantize(h.bfloat16().contiguous(), True),
            )
        if nvfp4 is not None:
            from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (
                nvfp4_fp8_quantize,
            )

            return (
                cur,
                pre,
                post,
                comb,
                h,
                nvfp4_fp8_quantize.reference(h.bfloat16().contiguous(), nvfp4),
            )
        return cur, pre, post, comb, h

    def is_valid(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
        nvfp4: torch.Tensor = None,
        bf16: bool = True,
    ) -> None:
        assert bf16 or mxfp8, (
            "without the bf16 h a launch must write its MXFP8 copy (the only form of h then)"
        )
        assert residual.dim() == 3 and residual.shape[1] == hc_mult == 4, "residual is [n, 4, d]"
        if nvfp4 is not None:
            assert quantizes_ffn(), "the NVFP4 / FP8 1x128 copies: SM107's TMEM shifted kernel"
            assert not mxfp8 and nvfp4.dtype == torch.float32 and nvfp4.numel() == 1
            assert residual.shape[2] % 512 == 0, "FP8 1x128 packs four 128-column scales per int32"
            assert residual.shape[0] >= FFN_COPIES_MIN_ROWS, (
                "below FFN_COPIES_MIN_ROWS the copies change the split count: the boundary's outputs move in the last "
                "bits against the plain launch (take the plain launch and the separate quantizer there)"
            )
        n, _, d = residual.shape
        assert residual.dtype == torch.bfloat16 and residual.is_cuda
        assert d % 1024 == 0, "the kernel is instantiated for hidden sizes in 1024 steps"
        assert MIN_ROWS <= n <= MAX_ROWS, "rows outside the range the target sends here"
        parts = [x_prev]
        if not isinstance(x_prev, torch.Tensor):
            assert takes_pulled(x_prev), (
                "pulled X: token-row partials with an addend, on SM107's pulled-X kernel"
            )
            parts = [x_prev.addend, x_prev.own, x_prev.peer]
        assert all(t.shape == (n, d) and t.dtype == torch.bfloat16 for t in parts)
        assert post_prev.shape == (n, hc_mult) and post_prev.dtype == torch.float32
        assert comb_prev.shape == (n, hc_mult, hc_mult) and comb_prev.dtype == torch.float32
        assert pre_mix.shape == (n, hc_mult) and pre_mix.dtype == torch.float32
        tensors = [*parts, residual, post_prev, comb_prev, pre_mix, norm_weight, hc_fn]
        assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors), (
            "16-byte aligned, contiguous"
        )
        assert norm_weight.shape == (d,) and norm_weight.dtype == torch.bfloat16
        mix = (2 + hc_mult) * hc_mult
        assert hc_fn.shape == (mix, hc_mult * d) and hc_fn.dtype == torch.float32
        assert hc_scale.shape == (3,) and hc_scale.dtype == torch.float32
        assert hc_base.shape == (mix,) and hc_base.dtype == torch.float32
        assert sinkhorn_iters >= 1 and post_mult == 2.0, (
            "the reference entries fix the post scale at 2"
        )


hc_mega_boundary = HcMegaBoundary()


def hc_mega_boundary_prewarm(
    device: torch.device,
    hidden: int,
    hc_mult: int = 4,
    pulled: bool = False,
    ffn_copies: bool = False,
) -> tuple:
    """Compile, once per process and device, the kernel of every split-K count (a setup helper, the analogue of the
    engine's warm-up prewarms; outside any CUDA-graph capture and autotuning): one launch over zeros per row count of
    `PREWARM_ROWS`, for the bf16 output and the bf16 plus MXFP8 output, with `pulled` the pulled-X forms and with
    `ffn_copies` (SM107 dep2) the MXFP8-alone and FFN-copy forms. Returns the row counts run (empty when already done
    or unavailable)."""
    device = torch.device(device)
    key = (device.index if device.index is not None else torch.cuda.current_device(), hidden)
    if key in _prewarmed or not hc_mega_boundary.available(PREWARM_ROWS[-1], hidden):
        return ()
    if torch.cuda.is_current_stream_capturing():
        return ()
    _prewarmed.add(key)
    n, mix = PREWARM_ROWS[-1], (2 + hc_mult) * hc_mult
    f32 = dict(dtype=torch.float32, device=device)
    x = torch.zeros(n, hidden, dtype=torch.bfloat16, device=device)
    residual = torch.zeros(n, hc_mult, hidden, dtype=torch.bfloat16, device=device)
    post, comb, pre = (
        torch.zeros(n, hc_mult, **f32),
        torch.zeros(n, hc_mult, hc_mult, **f32),
        torch.zeros(n, hc_mult, **f32),
    )
    fn, scale, base = (
        torch.zeros(mix, hc_mult * hidden, **f32),
        torch.ones(3, **f32),
        torch.zeros(mix, **f32),
    )
    norm = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    inputs = [lambda r: x[:r]]
    if pulled:
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (
            PulledRows,
        )

        own, peer = torch.zeros_like(x), torch.zeros_like(x)
        inputs.append(lambda r: PulledRows(own[:r], peer[:r], None, None, 0, x[:r], r))
    # bf16 only and bf16 plus the next GEMM's MXFP8 input, each another kernel variant; SM107 dep2's attention layers
    # that read nothing else of h also take the MXFP8 input alone
    forms = ((False, True), (True, True)) + (((True, False),) if ffn_copies else ())
    for x_of, mx, b16 in ((f, m, b) for f in inputs for m, b in forms):
        for r in PREWARM_ROWS:
            hc_mega_boundary(
                x_of(r),
                residual[:r],
                post[:r],
                comb[:r],
                pre[:r],
                fn,
                scale,
                base,
                norm,
                hc_mult,
                1,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                mxfp8=mx,
                bf16=b16,
            )
    # and bf16 plus the FFN's NVFP4 / FP8 1x128 copies where it writes them, at FFN_COPIES_MIN_ROWS
    # rows (the smallest step that takes them, the entry's floor; ~2 GB of zeros for the launch, freed after)
    if ffn_copies and hidden % 512 == 0:
        del x, residual, post, comb, pre, inputs
        m = FFN_COPIES_MIN_ROWS
        hc_mega_boundary(
            torch.zeros(m, hidden, dtype=torch.bfloat16, device=device),
            torch.zeros(m, hc_mult, hidden, dtype=torch.bfloat16, device=device),
            torch.zeros(m, hc_mult, **f32),
            torch.zeros(m, hc_mult, hc_mult, **f32),
            torch.zeros(m, hc_mult, **f32),
            fn,
            scale,
            base,
            norm,
            hc_mult,
            1,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            nvfp4=torch.ones(1, **f32),
        )
    torch.cuda.synchronize(device)
    return PREWARM_ROWS
