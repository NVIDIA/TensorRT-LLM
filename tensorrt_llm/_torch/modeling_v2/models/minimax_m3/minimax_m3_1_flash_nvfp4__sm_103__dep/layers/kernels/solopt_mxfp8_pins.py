# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned CuTe DSL tactics for the decode-graph MXFP8 GEMMs of the attention-DP decode step, and the quantize and GEMM
they replace in the MXFP8 linears.

The decode-graph MXFP8 GEMMs pick a backend per token bucket with the AutoTuner, which profiles with the weight
L2-resident, while a decode step streams every weight from HBM. `TACTICS` holds, per (N, K, M bucket), the CuTe DSL
tactic measured fastest with every call streaming its weight from HBM; `HEUR` marks the buckets that keep FlashInfer's
CuTe DSL heuristic config (never the CUTLASS backend). Every entry is split_k 1 (each output keeps its full-K
accumulation in one CTA) and writes the native MXFP8 GEMM's output bit for bit. `entry_for` refines the bucket entry:
rows 129..160 of the shared gate_up (`TACTICS_B160`), per-row-range entries of the QKV projection
(`TACTICS_M_RANGES`), the O projection's 20..32 rows on its 64-row weight tile (`TACTICS_FILL_LOW_M`) and, for the
heuristic's rows 9..32, the heuristic's own tile on the weight-first kernel (`TACTICS_WEIGHT_FIRST_LOW_M`).

Weight-first kernel: the pinned (non-`HEUR`) entries of `WEIGHT_FIRST_SHAPES` (QKV, O projection, shared gate_up,
shared down) run on a copy of FlashInfer's persistent CuTe DSL GEMM (`dense_blockscaled_gemm_weight_first`) whose
CTAs L2-prefetch the weight and scale factors of the first `WEIGHT_FIRST_K_BLOCKS` K blocks of their first tile
before the grid-dependency wait: same tactic, tiles and K order, so the same output. The MoE shared expert's GEMMs,
which run beside MegaMoE on the aux stream, take at most the CTAs MegaMoE leaves free at their rows
(`shared_expert_max_ctas`).

Early-released producers: the producer of a weight-first GEMM's MXFP8 input (the fused boundary norm, the SwiGLU or the
CuTe DSL quantize) releases its dependent launch right after its own grid-dependency wait at the row counts
`EARLY_PRODUCER_RANGES` lists, notes its output (`note_early_producer`), and the GEMM then prefetches the range's K
blocks. The GEMM's griddepcontrol.wait still waits for the producer to complete, so outputs are unchanged.

Quantize: ahead of a weight-first GEMM at a `QUANT_CUTE_RANGES` row count the MXFP8 quantize runs FlashInfer's CuTe
DSL quantizer (its early-release copy, `mxfp8_quantize_early_launch`, where the GEMM takes an early producer) whatever
quantizer the AutoTuner picked for the token bucket; both quantizers write the same E4M3 bytes and swizzled UE8M0
scales for every block whose largest magnitude is at least 448 * 2^-127.

`MXFP8LowMGemm`: a decode-graph MXFP8 GEMM no pin covers runs FlashInfer's CuTe DSL GEMM with a fixed swap-AB tactic
at 33..256 rows instead of the bucket's AutoTuner choice.

`run_swiglu_mxfp8`: where `run` would launch the weight-first kernel on the 128 x 64 1-CTA tile, the shared
expert's gate_up GEMM on its interleaved weight runs the same kernel with the SwiGLU + MXFP8 epilogue, which writes the
down projection's MXFP8 input instead of the BF16 gate_up output.

`PinnedMxfp8LinearMethod` runs all of this in the MXFP8 linears' decode-graph dispatch; `decode_gemm` is the GEMM it
and the MXFP8 hand-offs (`handoff.set_gemm_override`) run on operands quantized upstream. Every GEMM here is
FlashInfer's CuTe DSL GEMM or the weight-first copy of it (`PINNED_BACKEND`): a linear whose
`mxfp8_allowed_backends` excludes that backend keeps the stock dispatch.
"""

import functools
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    _MXFP8_QUANTIZE_AUTOTUNED_OP,
    FlashInferMXFP8GemmRunner,
    MXFP8QuantizeRunner,
    _choose_mxfp8_tactic,
)
from tensorrt_llm._torch.modules.linear import (
    Linear,
    MXFP8LinearMethod,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.utils import is_torch_compiling

from ... import handoff
from ..plan import (
    HEUR,
    QUANT_CUTE_RANGES,
    SWIGLU_TILE,
    WEIGHT_FIRST_K_BLOCKS,
    WEIGHT_FIRST_SHAPES,
    Tactic,
    early_producer_k_blocks,
    entry_for,
    shared_expert_max_ctas,
    swiglu_epilogue_entry,
    weight_first_takes,
)

_WF_KERNEL_CACHE: dict = {}
_WF_SWIGLU_KERNEL_CACHE: dict = {}
# Calls of the CuTe DSL quantizer this process made outside a stream capture, by (device index, K): the quantizer is
# compiled per K and never under capture.
_QUANT_CUTE_SEEN: set = set()
# The data pointer of the last output a producer that released its dependent launch early wrote (one-shot).
_EARLY_PRODUCER: Dict[str, int] = {}
# Compiled kernels launched once outside a capture (their first launch loads their module).
_LAUNCHED: set = set()
_RUNNERS: dict = {}
# The fused-epilogue variant of the weight-first launch a caller installed (set_weight_first_epilogue).
_WF_EPILOGUE: list = []


def note_early_producer(act: torch.Tensor) -> None:
    """A producer released its dependent launch right after its wait; the next `run` on `act` prefetches deeper."""
    _EARLY_PRODUCER["ptr"] = act.data_ptr()


def _take_early_producer(act: torch.Tensor) -> bool:
    return _EARLY_PRODUCER.pop("ptr", None) == act.data_ptr()


def prequantized_early_producer(m: int, n: int, k: int, tune: bool) -> bool:
    """Whether the producer of an [m, k] x [n, k]^T call's MXFP8 input may release its dependent launch early: the
    decode-graph GEMM runs it on the pinned weight-first kernel at a row count `EARLY_PRODUCER_RANGES` lists."""
    return not tune and early_producer_k_blocks(m, n, k) is not None


#: The MXFP8 GEMM backend (`Linear.mxfp8_allowed_backends`) of every GEMM this module launches.
PINNED_BACKEND = "flashinfer_cute_dsl"


def pins_allowed(allowed_backends) -> bool:
    """Whether an MXFP8 backend allowlist admits the GEMMs this module launches."""
    return PINNED_BACKEND in allowed_backends


def decode_dispatch(method) -> bool:
    """Whether an MXFP8 linear's call runs its decode-graph AutoTuner dispatch."""
    return (
        method.use_cutlass
        and method.tune_mxfp8_backends
        and method.backend == "auto"
        and not is_torch_compiling()
        and flashinfer_mxfp8_decode_graph_capture_active()
    )


def offered_input_early_producer(linear: Linear, rows: int) -> bool:
    """Whether the producer of an MXFP8 input offered to `linear` for `rows` rows may release its dependent launch
    early: the linear's apply takes its decode-graph dispatch on the offered input and runs the pinned weight-first
    GEMM at a row count that GEMM lists."""
    method = getattr(linear, "quant_method", None)
    return (
        isinstance(method, MXFP8LinearMethod)
        and decode_dispatch(method)
        and pins_allowed(linear.mxfp8_allowed_backends)
        and prequantized_early_producer(
            rows,
            int(linear.weight.shape[0]),
            int(linear.weight.shape[1]),
            flashinfer_mxfp8_autotune_active(),
        )
    )


def quant_takes_cute(act: torch.Tensor, n: int) -> bool:
    """Whether the MXFP8 quantize of `act` ([M, K], ahead of an [N, K] weight GEMM) runs FlashInfer's CuTe DSL
    quantizer whatever the AutoTuner picked: where `run` takes the weight-first kernel at a `QUANT_CUTE_RANGES` row
    count; under stream capture only at a K this process already quantized outside one. Not for an input that does not
    start 16-byte aligned: the CuTe DSL quantizers load it in 16-byte vectors."""
    if act.dim() != 2 or act.data_ptr() % 16 != 0:
        return False
    m, k = int(act.shape[0]), int(act.shape[1])
    if not weight_first_takes(m, n, k) or not any(
        lo <= m <= hi for lo, hi in QUANT_CUTE_RANGES.get((n, k), ())
    ):
        return False
    key = (act.device.index, k)
    if torch.cuda.is_current_stream_capturing():
        return key in _QUANT_CUTE_SEEN
    _QUANT_CUTE_SEEN.add(key)
    return True


def mxfp8_quantize_for_gemm(
    input: torch.Tensor, weight: torch.Tensor, tune: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The quantize stage of the decode-graph MXFP8 GEMM: the MXFP8 form (E4M3, swizzled scales) of `input` for an
    [m, k] x [n, k]^T GEMM on `weight`, with the bucket's tuned quantizer, the CuTe DSL quantizer ahead of a
    weight-first GEMM at a `QUANT_CUTE_RANGES` row count, and its early-release copy where that GEMM takes an early
    producer."""
    runner = MXFP8QuantizeRunner(input.dtype)
    n = int(weight.shape[0])
    early_launch = input.dim() == 2 and prequantized_early_producer(
        int(input.shape[0]), n, int(input.shape[1]), tune
    )
    tactic = _choose_mxfp8_tactic(_MXFP8_QUANTIZE_AUTOTUNED_OP, runner, [input], tune)
    if not tune and quant_takes_cute(input, n):
        tactic = MXFP8QuantizeRunner.CUTE_DSL
    if tactic == MXFP8QuantizeRunner.CUTE_DSL and early_launch:
        from .mxfp8_quantize_early_launch import mxfp8_quantize_early_launch

        quantized = mxfp8_quantize_early_launch(input)
        if quantized is not None:
            note_early_producer(quantized[0])
            return quantized
    return runner([input], tactic=tactic)


def weight_first_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    tactic: Tactic,
    weight_prefetch_k_blocks: int = -1,
    max_ctas: int = 0,
) -> torch.Tensor:
    """out = act @ weight^T on the weight-first kernel at a split_k-1 CuTe DSL tactic.

    Mirrors the non-split-K branch of FlashInfer's CuteDSLMxfp8GemmRunner.forward (operand swap, scale-factor
    sizes, compile helper and launch), with its own compiled-kernel cache. `max_ctas` > 0 caps the persistent grid at
    that many CTAs (whole clusters, at least one).
    """
    import cutlass
    from flashinfer.cute_dsl.utils import torch_to_cutlass_dtype
    from flashinfer.gemm import gemm_base as _gb

    from .dense_blockscaled_gemm_weight_first import (
        Sm100BlockScaledPersistentDenseGemmWeightFirstKernel,
    )

    mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, split_k = tactic
    if split_k != 1:
        raise ValueError(f"weight-first GEMM takes split_k 1 tactics only, got {tactic}")
    m, real_k = act.shape
    n = weight.shape[0]
    if swap_ab:
        kernel_m, kernel_n = n, m
        kernel_a, kernel_b = weight, act
        kernel_a_sf, kernel_b_sf = weight_scale, act_scale
    else:
        kernel_m, kernel_n = m, n
        kernel_a, kernel_b = act, weight
        kernel_a_sf, kernel_b_sf = act_scale, weight_scale
    sf_vec_size = 32
    sf_m = (kernel_m + 127) // 128
    sf_n = (kernel_n + 127) // 128
    sf_k = (real_k // sf_vec_size + 3) // 4
    enable_pdl = True
    cache_key = (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        enable_pdl,
        out.dtype,
        1,
        "weight_first",
        weight_prefetch_k_blocks,
    )
    if max_ctas > 0:
        cache_key += (("max_ctas", max_ctas),)
    compiled_gemm, _ = _gb._compile_block_scaled_gemm(
        _WF_KERNEL_CACHE,
        cache_key,
        lambda: Sm100BlockScaledPersistentDenseGemmWeightFirstKernel(
            sf_vec_size,
            mma_tiler_mn,
            cluster_shape_mn,
            use_prefetch,
            enable_pdl,
            weight_operand="a" if swap_ab else "b",
            weight_prefetch_k_blocks=weight_prefetch_k_blocks,
            max_ctas=max_ctas,
        ),
        ab_cutlass_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_cutlass_dtype=torch_to_cutlass_dtype(out.dtype),
        ab_assumed_align=16,
        cluster_shape_mn=cluster_shape_mn,
        swap_ab=swap_ab,
        sf_m=sf_m,
        sf_n=sf_n,
        sf_k=sf_k,
        batch_size=1,
        cluster_shape_k=1,
    )
    alpha = _gb._prepare_alpha_for_launch(None, act.device)
    launch_out = out.as_strided(out.shape, (1, out.shape[0])) if swap_ab else out
    compiled_gemm(
        kernel_a,
        kernel_b,
        launch_out,
        sf_m,
        sf_n,
        sf_k,
        kernel_a_sf.data_ptr(),
        kernel_b_sf.data_ptr(),
        alpha,
    )
    return out


def weight_first_gemm_swiglu_mxfp8(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q: torch.Tensor,
    sf: torch.Tensor,
    tactic: Tactic,
    swiglu: Tuple[float, float, Optional[float]],
    weight_prefetch_k_blocks: int = -1,
    max_ctas: int = 0,
) -> None:
    """weight_first_gemm(act, act_scale, weight, weight_scale, ...) on a gate_up weight interleaved in 32-row groups,
    with the SwiGLU (`swiglu` = (alpha, beta, limit)) and MXFP8 quantize in the epilogue: `q` E4M3 [M, N / 2] and
    `sf` (flat uint8, swizzled 128x4, M padded to 128) receive h's MXFP8 form. Same kernel, tile, K order, K blocks
    and CTA cap as weight_first_gemm at `tactic`; its own compiled-kernel cache (wrapper_swiglu_mxfp8 takes q and sf
    in place of C)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters
    from flashinfer.gemm import gemm_base as _gb

    from .dense_blockscaled_gemm_weight_first import (
        Sm100BlockScaledPersistentDenseGemmWeightFirstKernel,
    )

    mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, split_k = tactic
    if swap_ab or split_k != 1 or tuple(mma_tiler_mn) != SWIGLU_TILE:
        raise ValueError(
            f"the SwiGLU + MXFP8 epilogue takes the 128 x 64 split_k-1 tile without swap, got {tactic}"
        )
    m, real_k = act.shape
    n = weight.shape[0]
    sf_vec_size = 32
    sf_m = (m + 127) // 128
    sf_n = (n + 127) // 128
    sf_k = (real_k // sf_vec_size + 3) // 4
    enable_pdl = True
    swiglu = (float(swiglu[0]), float(swiglu[1]), None if swiglu[2] is None else float(swiglu[2]))
    cache_key = (
        torch.cuda.current_device(),
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        use_prefetch,
        enable_pdl,
        weight_prefetch_k_blocks,
        max_ctas,
        swiglu,
    )
    compiled = _WF_SWIGLU_KERNEL_CACHE.get(cache_key)
    if compiled is None:
        gemm = Sm100BlockScaledPersistentDenseGemmWeightFirstKernel(
            sf_vec_size,
            mma_tiler_mn,
            cluster_shape_mn,
            use_prefetch,
            enable_pdl,
            weight_operand="b",
            weight_prefetch_k_blocks=weight_prefetch_k_blocks,
            max_ctas=max_ctas,
            swiglu_mxfp8=swiglu,
        )
        # As FlashInfer's _make_blockscaled_gemm_compile_fn, with q and sf in place of C.
        max_active_clusters = get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
        sym_m = cute.sym_int()
        sym_k = cute.sym_int()
        a_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
        )
        b_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN, (cute.sym_int(), sym_k), stride_order=(1, 0), assumed_align=16
        )
        q_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN, (sym_m, cute.sym_int()), stride_order=(1, 0), assumed_align=16
        )
        sf_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, (cute.sym_int(),), assumed_align=16
        )
        a_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
        b_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
        alpha_fake = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(
            gemm.wrapper_swiglu_mxfp8,
            a_fake,
            b_fake,
            q_fake,
            sf_fake,
            sf_m,
            sf_n,
            sf_k,
            1,
            a_sf_ptr,
            b_sf_ptr,
            alpha_fake,
            max_active_clusters,
            stream_fake,
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _WF_SWIGLU_KERNEL_CACHE[cache_key] = compiled
    alpha = _gb._prepare_alpha_for_launch(None, act.device)
    compiled(
        act, weight, q, sf, sf_m, sf_n, sf_k, act_scale.data_ptr(), weight_scale.data_ptr(), alpha
    )


def run_swiglu_mxfp8(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    swiglu: Tuple[float, float, Optional[float]],
    *,
    launched_only: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The MXFP8 form (E4M3 [M, N / 2], swizzled scales) of SwiGLU(act @ weight^T) for a gate_up weight interleaved in
    32-row groups, from one weight-first GEMM whose epilogue applies the SwiGLU, where `run` would launch that kernel
    on the 128 x 64 tile; else None (and nothing is launched). `launched_only`: also None unless this compiled
    kernel has already been launched once in this process (a stream capture then never holds its first launch, which
    loads its module)."""
    from . import m31_swiglu_mxfp8 as _swiglu_mxfp8

    m, k = act.shape
    n = weight.shape[0]
    entry = swiglu_epilogue_entry(m, n, k)
    if entry is None:
        return None
    early_producer = _EARLY_PRODUCER.get("ptr") == act.data_ptr()
    k_blocks = WEIGHT_FIRST_K_BLOCKS
    if early_producer:
        k_blocks = early_producer_k_blocks(m, n, k) or WEIGHT_FIRST_K_BLOCKS
    max_ctas = shared_expert_max_ctas(m, n, k)
    launch_key = ("swiglu", act.device.index, entry, k_blocks, max_ctas, tuple(swiglu))
    if launched_only and launch_key not in _LAUNCHED:
        return None
    width = n // 2
    q = torch.empty((m, width), dtype=torch.float8_e4m3fn, device=act.device)
    sf = torch.empty((_swiglu_mxfp8.sf_numel(m, width),), dtype=torch.uint8, device=act.device)
    weight_first_gemm_swiglu_mxfp8(
        act,
        act_scale,
        weight,
        weight_scale,
        q,
        sf,
        entry,
        swiglu,
        weight_prefetch_k_blocks=k_blocks,
        max_ctas=max_ctas,
    )
    if early_producer:
        _EARLY_PRODUCER.pop("ptr", None)
    _LAUNCHED.add(launch_key)
    return q, sf


def set_weight_first_epilogue(fn) -> None:
    """Install `fn(act, act_scale, weight, weight_scale, out_dtype, weight_prefetch_k_blocks)`: `run` calls it
    before it launches the weight-first kernel for a call without a CTA cap; a tensor it returns is the call's output
    (its own kernel ran in place of the GEMM), None launches the GEMM."""
    _WF_EPILOGUE[:] = [fn]


def _pinned_runner(out_dtype: torch.dtype, device: torch.device):
    st = _RUNNERS.get((out_dtype, device))
    if st is None:
        from flashinfer.gemm import gemm_base as _gb

        major, minor = _gb.get_compute_capability(device)
        st = _RUNNERS[(out_dtype, device)] = (
            _gb._cute_dsl_gemm_mxfp8_runner(major, minor, True, out_dtype),
            _gb._get_cache_buf("mm_mxfp8_workspace", _gb.DEFAULT_WORKSPACE_SIZE, device),
        )
    return st


def run(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """act @ weight^T at the pinned entry (the weight-first kernel for its shapes), or None when no entry covers the
    call."""
    m, k = act.shape
    n = weight.shape[0]
    entry = entry_for(m, n, k)
    if entry is None:
        return None
    if entry == HEUR:
        return FlashInferMXFP8GemmRunner(out_dtype).forward(
            [act, act_scale, weight, weight_scale], tactic=FlashInferMXFP8GemmRunner.CUTE_DSL
        )
    # A producer that released this GEMM's launch early noted its output; one-shot.
    early_producer = _take_early_producer(act)
    if (n, k) in WEIGHT_FIRST_SHAPES:
        k_blocks = WEIGHT_FIRST_K_BLOCKS
        if early_producer:
            k_blocks = early_producer_k_blocks(m, n, k) or WEIGHT_FIRST_K_BLOCKS
        max_ctas = shared_expert_max_ctas(m, n, k)
        if _WF_EPILOGUE and max_ctas == 0:
            folded = _WF_EPILOGUE[0](act, act_scale, weight, weight_scale, out_dtype, k_blocks)
            if folded is not None:
                return folded
        out = torch.empty((m, n), dtype=out_dtype, device=act.device)
        return weight_first_gemm(
            act,
            act_scale,
            weight,
            weight_scale,
            out,
            entry,
            weight_prefetch_k_blocks=k_blocks,
            max_ctas=max_ctas,
        )
    runner, workspace = _pinned_runner(out_dtype, act.device)
    out = torch.empty((m, n), dtype=out_dtype, device=act.device)
    runner(
        inputs=[act, weight.t(), act_scale, weight_scale, out_dtype, out, workspace], tactic=entry
    )
    return out


class MXFP8LowMGemm:
    """FlashInfer's CuTe DSL MXFP8 GEMM with a fixed tactic for decode-sized M.

    A decode-sized GEMM streams its weight once and is bound by the bytes its CTAs keep in flight, so its time follows
    the CTA count. FlashInfer's heuristic 128x128 tile launches one CTA per 128 output columns. Swapping A and B puts
    the weight rows on a 2-CTA 256-row MMA tile and the tokens on 64-row tiles; 128-row token tiles take over once
    64-row ones would exceed one wave. Every tactic here keeps the whole K reduction in one CTA (no split-K), so the
    output is bitwise identical to the heuristic tactic and to the CUTLASS backend.
    """

    MIN_M = 33
    MAX_M = 256
    _tactic_cache: dict = {}

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _runner(output_dtype: torch.dtype):
        from flashinfer.gemm.gemm_base import _cute_dsl_gemm_mxfp8_runner

        major, minor = torch.cuda.get_device_capability()
        return _cute_dsl_gemm_mxfp8_runner(major, minor, True, output_dtype)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _num_sms(device_index: int) -> int:
        return torch.cuda.get_device_properties(device_index).multi_processor_count

    @staticmethod
    def candidate_tactic(m: int, n: int, num_sms: int) -> Optional[tuple]:
        """The (mma tile, cluster, swap_ab, prefetch, split-K) tactic for an M x N output; None when even 128-row token
        tiles need more than one wave of CTAs."""
        weight_tiles = -(-n // 128)
        for tile_m in (64, 128):
            if weight_tiles * -(-m // tile_m) <= num_sms:
                return ((256, tile_m), (2, 1), True, False, 1)
        return None

    @staticmethod
    def _flashinfer_inputs(inputs, out: torch.Tensor) -> list:
        act, act_scale, weight, weight_scale = inputs
        return [act, weight.t(), act_scale, weight_scale, None, out, None]

    @classmethod
    def tactic(cls, inputs, output_dtype: torch.dtype) -> Optional[tuple]:
        """The fixed tactic for `[act, act_scale, weight, weight_scale]`, or None."""
        act, _, weight, _ = inputs
        m = act.shape[0]
        n, k = weight.shape
        if not cls.MIN_M <= m <= cls.MAX_M or output_dtype not in (torch.bfloat16, torch.float16):
            return None
        device_index = act.device.index
        key = (m, n, k, output_dtype, device_index)
        if key not in cls._tactic_cache:
            tactic = cls.candidate_tactic(m, n, cls._num_sms(device_index))
            if tactic is not None:
                probe_out = torch.empty((m, n), dtype=output_dtype, device="meta")
                valid = cls._runner(output_dtype).get_valid_tactics(
                    cls._flashinfer_inputs(inputs, probe_out), None
                )
                if tactic not in valid:
                    tactic = None
            cls._tactic_cache[key] = tactic
        return cls._tactic_cache[key]

    @classmethod
    def run(cls, inputs, output_dtype: torch.dtype, tactic: tuple) -> torch.Tensor:
        act, _, weight, _ = inputs
        out = act.new_empty((act.shape[0], weight.shape[0]), dtype=output_dtype)
        cls._runner(output_dtype).forward(cls._flashinfer_inputs(inputs, out), tactic=tactic)
        return out


def decode_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    tune: bool,
) -> Optional[torch.Tensor]:
    """The decode-graph GEMM of an activation already in MXFP8: the pinned entry (outside the AutoTuner's tuning
    pass), else `MXFP8LowMGemm`'s fixed tactic, else None (the AutoTuner's choice for the bucket)."""
    if not tune:
        pinned = run(act, act_scale, weight, weight_scale, out_dtype)
        if pinned is not None:
            return pinned
    gemm_inputs = [act, act_scale, weight, weight_scale]
    low_m = MXFP8LowMGemm.tactic(gemm_inputs, out_dtype)
    if low_m is not None:
        return MXFP8LowMGemm.run(gemm_inputs, out_dtype, low_m)
    return None


def handoff_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    allowed_backends: Tuple[str, ...],
) -> Optional[torch.Tensor]:
    """`handoff.set_gemm_override`'s GEMM: `decode_gemm` inside a decode-graph warmup or capture where
    `allowed_backends` admits it, else None."""
    if (
        is_torch_compiling()
        or not flashinfer_mxfp8_decode_graph_capture_active()
        or not pins_allowed(allowed_backends)
    ):
        return None
    return decode_gemm(
        act, act_scale, weight, weight_scale, out_dtype, flashinfer_mxfp8_autotune_active()
    )


class PinnedMxfp8LinearMethod(handoff.HandoffMxfp8LinearMethod):
    """The hand-off MXFP8 method whose decode-graph dispatch on an input it quantizes itself runs
    `mxfp8_quantize_for_gemm` and `decode_gemm` (the AutoTuner's GEMM where `decode_gemm` covers nothing); an
    offered input takes the hand-off's path, every other call the stock apply."""

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        if (
            getattr(module, "_mxfp8_offered_input", None) is not None
            or not decode_dispatch(self)
            or not self._autotune_dispatch()
            or not pins_allowed(module.mxfp8_allowed_backends)
        ):
            return super().apply(module, input, bias)
        from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_gemm_autotuned

        x = input.reshape(-1, input.shape[-1]).contiguous()
        tune = flashinfer_mxfp8_autotune_active()
        act, act_scale = mxfp8_quantize_for_gemm(x, module.weight, tune)
        output = decode_gemm(act, act_scale, module.weight, module.weight_scale, module.dtype, tune)
        if output is None:
            output = mxfp8_gemm_autotuned(
                act,
                act_scale,
                module.weight,
                module.weight_scale,
                module.dtype,
                module.mxfp8_allowed_backends,
            )
        if input.dim() > 2:
            output = output.reshape(*input.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


def install(linear: Optional[Linear]) -> bool:
    """Give an MXFP8 linear running the stock or the hand-off method this pinned method; returns whether it carries
    it."""
    method = getattr(linear, "quant_method", None)
    if type(method) in (MXFP8LinearMethod, handoff.HandoffMxfp8LinearMethod):
        method.__class__ = PinnedMxfp8LinearMethod
    return isinstance(method, PinnedMxfp8LinearMethod)
