# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Multi-Head Hyper-Connection (mHC) module
# Based on: "Hyper-Connections" (https://arxiv.org/abs/2409.19606)
import functools
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Union

if TYPE_CHECKING:
    from .mhc_lowm import Csa2ObPartials, MoeCombinePlane, MoeSharedAdd

import torch
import triton
import triton.language as tl
from torch import nn

from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_container
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter


@triton.jit
def _collapse_kernel(x_ptr, pre_ptr, out_ptr, hidden, MULT: tl.constexpr, BLOCK: tl.constexpr):
    """One row and ``BLOCK`` columns: ``sum_i x[i] * pre[i]`` in FP32, cast to the output type."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    acc = tl.load(x_ptr + row * MULT * hidden + cols, mask=mask).to(tl.float32) * tl.load(
        pre_ptr + row * MULT
    )
    for i in tl.static_range(1, MULT):
        x = tl.load(x_ptr + (row * MULT + i) * hidden + cols, mask=mask).to(tl.float32)
        acc += x * tl.load(pre_ptr + row * MULT + i)
    tl.store(out_ptr + row * hidden + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)


@nccl_window_tensor_container
@dataclass
class HCState:
    """Inter-layer mHC pipeline state.

    Two modes, distinguished by whether ``post_mix`` is populated:

    - **resolved** (``post_mix is None``): ``residual`` is the fully post-mapped
      activation for the next layer's ``pre_mapping``. This is what the prior
      layer returns when fused_hc is disabled (or engram mutated the residual).
      The next layer just runs ``pre_mapping(residual)``.
    - **deferred** (``post_mix is not None``): the prior layer deferred its
      ``post_mapping``; the 4 tensors carry the inputs needed for the next
      layer to absorb it via ``fused_hc``.

    Passing a state to a scoped decoder layer hands its NCCL-window tensors
    to that layer. In eager mode, tensors not returned by the layer are released
    when it exits, so callers must not read a consumed state afterwards.

    The kernel-level ``mHC.fused_hc`` still returns a 4-tuple so low-level
    callers (tests, benchmarks) stay unchanged.
    """

    residual: torch.Tensor
    post_mix: Optional[torch.Tensor] = None
    comb_mix: Optional[torch.Tensor] = None
    x_prev: Optional[Union[torch.Tensor, "MoeCombinePlane", "MoeSharedAdd"]] = None
    # V4.1 only: the *previous* sublayer's `pre` coefficients, which this
    # sublayer collapses with (`pre_mapping_lagged`). V4 leaves it None, so
    # `is_deferred` and both constructors behave exactly as before.
    pre_mix: Optional[torch.Tensor] = None
    # Consumers wait before reading coefficients produced on a side stream.
    coeff_event: Optional[torch.cuda.Event] = None
    # Set when ``x_prev`` is a tensor-parallel partial sum: the consumer either all-reduces it
    # inside its boundary kernel or calls ``reduced_x_prev`` (which runs this all-reduce).
    x_prev_allreduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    @property
    def is_deferred(self) -> bool:
        return self.post_mix is not None

    def wait_coefficients(self) -> None:
        """Make the current stream wait for side-stream coefficients (no-op without them)."""
        if self.coeff_event is not None:
            torch.cuda.current_stream().wait_event(self.coeff_event)
            self.coeff_event = None

    def reduced_x_prev(self) -> Optional[torch.Tensor]:
        """``x_prev`` summed over the tensor-parallel group (all-reduced here if still partial)."""
        from .mhc_lowm import MoeCombinePlane, MoeSharedAdd

        if isinstance(self.x_prev, (MoeSharedAdd, MoeCombinePlane)):
            self.x_prev = self.x_prev.finalize()
        if self.x_prev is not None and self.x_prev_allreduce is not None:
            self.x_prev = self.x_prev_allreduce(self.x_prev)
            self.x_prev_allreduce = None
        return self.x_prev

    @classmethod
    def resolved(cls, residual: torch.Tensor, pre_mix: Optional[torch.Tensor] = None) -> "HCState":
        return cls(residual=residual, pre_mix=pre_mix)

    @classmethod
    def deferred(
        cls,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        x_prev: Union[torch.Tensor, "MoeCombinePlane", "MoeSharedAdd"],
        pre_mix: Optional[torch.Tensor] = None,
        coeff_event: Optional[torch.cuda.Event] = None,
        x_prev_allreduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> "HCState":
        return cls(
            residual=residual,
            post_mix=post_mix,
            comb_mix=comb_mix,
            x_prev=x_prev,
            pre_mix=pre_mix,
            coeff_event=coeff_event,
            x_prev_allreduce=x_prev_allreduce,
        )


try:
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import mhc_fused_hc as mhc_fused_hc_cuda
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
        mhc_gemm_rms_fma_cuda,
        mhc_hc_head_cuda,
        mhc_post_mapping_cuda,
    )
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
        mhc_pre_mapping_fused as mhc_pre_mapping_fused_cuda,
    )

    _cuda_available = True
except Exception as _e:
    _cuda_available = False
    mhc_hc_head_cuda = None
    mhc_post_mapping_cuda = None
    mhc_pre_mapping_fused_cuda = None
    mhc_fused_hc_cuda = None
    mhc_gemm_rms_fma_cuda = None


@functools.cache
def _boundary_kernel(device: torch.device, hidden_size: int):
    """The CuTe DSL single-pass boundary module if it runs on ``device`` at ``hidden_size``."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if (
        device.type != "cuda"
        or not IS_CUTLASS_DSL_AVAILABLE
        or get_sm_version() not in (100, 103, 107)
    ):
        return None
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary

    return mhc_boundary if mhc_boundary.MhcBoundaryKernel.supports(hidden_size) else None


def _keeps_stored_mixer() -> bool:
    """Whether the mixer kernels read the stored FP32 ``fn`` (SM103, SM107), not TF32 copies."""
    return get_sm_version() in (103, 107)


# Context-sized batches whose FFN input also feeds an FP8 1x128 consumer (the shared expert's DeepGEMM).
FP8_1X128_MIN_ROWS = 1024
# From here the tcgen05 coefficient kernel holds far fewer SMs than the mma.sync one.
TC_MIN_ROWS = 512


@functools.cache
def _tc_min_rows() -> int:
    from .mhc_lowm import MMA_SYNC_MAX_TOKENS

    return TC_MIN_ROWS if is_blackwell_datacenter() else MMA_SYNC_MAX_TOKENS + 1


# Rows up to which the coefficients of a TP-replicated split boundary take one CUDA-core launch.
FMA_COEFF_MAX_ROWS = 8
# FP32 FMA beat the cluster kernel at these (rows, hidden size, Sinkhorn iterations)
# in GB300 TP8 graph replay with one request and five DSpark draft tokens.
SM103_FMA_SHAPES = frozenset({(6, 5120, 20)})


_COEFF_SCRATCH_PRE: dict = {}
_COEFF_SCRATCH_RESIDUAL: dict = {}
# Columns of the zero stand-in residual a coefficient-only bigfuse collapses.
_COEFF_STANDIN_COLUMNS = 8


def _coefficient_scratch_pre(m: int, n: int, device: torch.device) -> torch.Tensor:
    """A ``[m, n]`` FP32 ones view of a buffer that is never freed or rewritten.

    Grown only outside CUDA-graph capture (a captured fill would not run before replay); the
    warmup forwards that precede every capture allocate it. Outgrown buffers stay referenced,
    since captured graphs may still read them.
    """
    key = (device, n)
    bufs = _COEFF_SCRATCH_PRE.setdefault(key, [])
    if not bufs or bufs[-1].shape[0] < m:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mHC coefficient scratch must be allocated before graph capture")
        rows = max(m, 64 if not bufs else 2 * bufs[-1].shape[0])
        bufs.append(torch.ones((rows, n), dtype=torch.float32, device=device))
    return bufs[-1][:m]


def _coefficient_scratch_residual(m: int, n: int, device: torch.device) -> torch.Tensor:
    """A ``[m, n, 8]`` BF16 zeros stand-in residual for a coefficient-only bigfuse (the same
    lifetime rules as :func:`_coefficient_scratch_pre`)."""
    key = (device, n)
    bufs = _COEFF_SCRATCH_RESIDUAL.setdefault(key, [])
    if not bufs or bufs[-1].shape[0] < m:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mHC coefficient scratch must be allocated before graph capture")
        rows = max(m, 64 if not bufs else 2 * bufs[-1].shape[0])
        bufs.append(
            torch.zeros((rows, n, _COEFF_STANDIN_COLUMNS), dtype=torch.bfloat16, device=device)
        )
    return bufs[-1][:m]


class mHC(nn.Module):
    # Every tensor-parallel rank computes this residual stream alike (attention TP without attention
    # DP). Set by the owning layer; the fused boundaries are then deterministic, so the replicas stay
    # bit-identical.
    replicated = False

    def __init__(
        self,
        mult: int,
        hidden_size: int,
        sinkhorn_iters: int,
        dtype: Optional[torch.dtype] = None,
        eps: float = 1e-6,
        norm_eps: float = 1e-6,
        sinkhorn_eps: float = 1e-6,
        post_mult_value: float = 1.0,
        n_splits: int = 1,
        single_pass_boundary: bool = False,
    ):
        super().__init__()
        self.mult = mult
        self.hidden_size = hidden_size
        # Zero iterations give the same comb as one; the boundary kernel reserves 0 for its
        # deferred Sinkhorn.
        self.sinkhorn_iters = max(sinkhorn_iters, 1)
        self.dtype = dtype
        self.eps = eps
        self.norm_eps = norm_eps
        self.sinkhorn_eps = sinkhorn_eps
        self.post_mult_value = post_mult_value
        self.n_splits = n_splits
        self.mix_hc = (2 + self.mult) * self.mult
        self.hc_dim = self.mult * self.hidden_size

        # Parameters
        self.fn = nn.Parameter(
            torch.empty((self.mix_hc, self.hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.base = nn.Parameter(
            torch.empty((self.mix_hc,), dtype=torch.float32), requires_grad=False
        )
        self.scale = nn.Parameter(torch.empty((3,), dtype=torch.float32), requires_grad=False)
        # With single_pass_boundary, lagged boundaries of up to 4096 tokens run CuTe DSL kernels
        # with a prepared copy of `fn` that the post-load hooks build and refresh.
        self.single_pass_boundary = single_pass_boundary
        self._boundary_weight: Optional[torch.Tensor] = None
        # Arrival counters of the CuTe DSL coefficient kernels (split boundaries from 17 rows on
        # SM100/SM103, from 65 rows on SM107).
        self._coeff_counters: Optional[torch.Tensor] = None
        # The weight and arrival counters of the tcgen05 coefficient kernel (split boundaries from
        # ``_tc_min_rows()`` rows), built by ``prewarm_boundary`` or ``coefficient_kernel_ready``.
        self._tc_weight: Optional[torch.Tensor] = None
        self._tc_counters: Optional[torch.Tensor] = None
        self._tc_max_rows = 0
        # Mixer weight and arrival ticket of the CUDA-core coefficient kernel, built lazily.
        self._fma_fp32 = False
        self._fma_weight: Optional[torch.Tensor] = None
        self._fma_counter: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _prepare_fma_weight(self, fp32: bool) -> torch.Tensor:
        """Keep the stored FP32 mixer on SM103/SM107 (or for ``fp32``), aliasing contiguous weights.

        The FMA mixer on SM100 uses TF32-rounded weights to match its GEMM reference.
        """
        if fp32 or _keeps_stored_mixer():
            return self.fn.detach().contiguous()
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma

        return fma.prepare_fma_weight(self.fn)

    def _tc_weight_values(self, kernel) -> torch.Tensor:
        """The tcgen05 coefficient weight: an exact BF16 split of ``fn``, else its TF32 parts."""
        if _keeps_stored_mixer():
            return kernel.prepare_coefficient_weight_exact(self.fn)
        return kernel.prepare_coefficient_weight(self.fn)

    @torch.no_grad()
    def cache_derived_state(self) -> None:
        if self._fma_weight is not None:
            weight = self._prepare_fma_weight(self._fma_fp32)
            # SM103 and SM107 alias the parameter. If the address changes, refresh the captured
            # storage before other streams read it.
            if weight.data_ptr() != self._fma_weight.data_ptr():
                self._fma_weight.copy_(weight)
                torch.cuda.current_stream().synchronize()
        kernel = self.single_pass_boundary and _boundary_kernel(self.fn.device, self.hidden_size)
        if not kernel or self.mult != kernel.MULT:
            return
        # The kernels round the stored FP32 mixer to TF32 themselves, with the same bits.
        prepared = kernel.prepare_boundary_weight(self.fn, fp32=_keeps_stored_mixer())
        if self._coeff_counters is None and (is_blackwell_datacenter() or get_sm_version() == 107):
            self._coeff_counters = kernel.coefficient_counters(self.fn.device)
        if self._boundary_weight is None:
            self._boundary_weight = prepared
        else:
            # In place: captured CUDA graphs keep the address.
            self._boundary_weight.copy_(prepared)
        if self._tc_weight is not None:
            self._tc_weight.copy_(self._tc_weight_values(kernel))
        # The boundary kernel reads this weight, scale and base before its PDL wait, so their
        # writes must be complete before the next launch.
        torch.cuda.current_stream().synchronize()

    # A later weight reload must be able to update this storage outside inference mode.
    @torch.inference_mode(False)
    @torch.no_grad()
    def _build_tc_state(self) -> bool:
        """Build the tcgen05 coefficient kernel's weight and counters; False where it cannot run."""
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc

        if (
            self._coeff_counters is None
            or not is_blackwell_datacenter()
            or not tc.MhcCoefficientTcKernel.supports(self.hidden_size)
        ):
            return False
        kernel = _boundary_kernel(self.fn.device, self.hidden_size)
        weight = self._tc_weight_values(kernel)
        self._tc_counters = tc.coefficient_counters(self.fn.device)
        self._tc_max_rows = self._tc_counters.numel() * tc.GROUP
        # Prewarm can fail and be retried. Publish the readiness marker last.
        self._tc_weight = weight
        return True

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.cache_derived_state()

    def prewarm_boundary(self, max_tokens: int) -> int:
        """Compile boundary kernels for up to ``max_tokens`` tokens. Return the number of new compilations.

        On SM103 above 8192 tokens, also prepare the TC state and compile the coefficient kernel.
        """
        from .mhc_lowm import force_mhc_deterministic

        if self._boundary_weight is None or force_mhc_deterministic():
            return 0
        kernel = _boundary_kernel(self.fn.device, self.hidden_size)
        if kernel is None:
            return 0
        count = kernel.prewarm(
            self.hidden_size,
            self.sinkhorn_iters,
            max_tokens,
            fp32=self._boundary_weight.dtype == torch.float32,
        )
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc

        if (
            max_tokens > tc.MAX_TOKENS
            and torch.cuda.get_device_capability(self.fn.device) == (10, 3)
            and (self._tc_weight is not None or self._build_tc_state())
        ):
            exact = self._tc_weight.shape[0] == tc.N_EXACT
            count += tc.prewarm(self.hidden_size, self.sinkhorn_iters, exact=exact)
        return count

    def _single_pass_boundary(
        self,
        x_prev: Optional[torch.Tensor],
        residual: torch.Tensor,
        post_mix: Optional[torch.Tensor],
        comb_mix: Optional[torch.Tensor],
        pre_mix: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        norm_eps: float,
        mxfp8: bool = False,
        *,
        sinkhorn_stream: Optional[torch.cuda.Stream] = None,
    ) -> Optional[tuple[tuple, Optional[torch.cuda.Event]]]:
        """CuTe DSL lagged boundary for up to 1023 tokens (4096 without a post update), else None.

        Same TF32 products as the fused kernels, reduced in a fixed order (deterministic).
        ``x_prev is None`` collapses ``residual`` without a post update.
        Larger batches keep ``mhc_fused_hc`` (``mega_mhc`` from 1024 tokens) and the prefill-size
        collapse kernels. Wait for the event before consuming ``comb``.
        Returns the kernel outputs and the optional coefficient event.
        """
        if self._boundary_weight is None or norm_weight is None:
            return None
        from .mhc_lowm import force_mhc_deterministic

        # Deterministic mHC keeps every boundary size on mhc_fused_hc's pinned tactic.
        if force_mhc_deterministic():
            return None
        kernel = _boundary_kernel(residual.device, self.hidden_size)
        tokens = residual.shape[0]
        deferred = do_multi_stream()
        capturing = torch.cuda.is_current_stream_capturing()
        limit = kernel.POST_UPDATE_MAX_TOKENS if x_prev is not None else kernel.COLLAPSE_MAX_TOKENS
        if not 0 < tokens <= limit or (
            capturing
            and not kernel.compiled(
                self.hidden_size,
                x_prev is not None,
                self.sinkhorn_iters,
                tokens,
                deferred,
                mxfp8,
                self._boundary_weight.dtype == torch.float32,
            )
        ):
            return None
        inputs = [
            None if t is None else t.contiguous()
            for t in (x_prev, residual, post_mix, comb_mix, pre_mix, norm_weight)
        ]
        if any(t is not None and t.data_ptr() % 16 for t in inputs):
            return None
        x_prev, residual, post_mix, comb_mix, pre_mix, norm_weight = inputs
        outputs = kernel.mhc_boundary(
            x_prev,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            self._boundary_weight,
            self.scale,
            self.base,
            norm_weight,
            self.norm_eps,
            self.eps,
            self.sinkhorn_eps,
            self.post_mult_value,
            norm_eps,
            0 if deferred else self.sinkhorn_iters,
            mxfp8,
        )
        coeff_event = None
        if deferred:
            comb = outputs[3]
            from ...pyexecutor.breakable_cuda_graph.context import is_in_breakable_cuda_graph

            # Warmup can discard comb. In a breakable graph, its consumer can be in a later segment.
            if capturing and sinkhorn_stream is not None and not is_in_breakable_cuda_graph():
                sinkhorn_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(sinkhorn_stream):
                    kernel.mhc_sinkhorn(comb, self.sinkhorn_eps, self.sinkhorn_iters)
                    coeff_event = sinkhorn_stream.record_event()
            else:
                kernel.mhc_sinkhorn(comb, self.sinkhorn_eps, self.sinkhorn_iters)
        return outputs, coeff_event

    def pre_mapping(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [b,s,hc,d], hc_fn: [mix_hc,hc*d], hc_scale: [3], hc_base: [mix_hc], y: [b,s,hc,d]
        if not _cuda_available:
            raise RuntimeError(
                "Raw CUDA backend is unavailable. "
                "Ensure torch.utils.cpp_extension and CUDA toolkit are installed."
            )
        assert x.dtype == torch.bfloat16
        assert self.mult == x.shape[-2]
        assert self.hidden_size == x.shape[-1]
        outer_shape = x.shape[:-2]
        residual_flat = x.view(-1, self.mult, self.hidden_size)
        num_tokens = residual_flat.shape[0]

        post_mix, comb_mix, layer_input = mhc_pre_mapping_fused_cuda(
            residual_flat.view(num_tokens, self.hc_dim),
            self.fn.contiguous(),
            residual_flat,
            self.mult,
            self.scale,
            self.base,
            self.hidden_size,
            self.norm_eps,
            self.eps,
            self.sinkhorn_eps,
            self.post_mult_value,
            self.sinkhorn_iters,
        )

        post_mix = post_mix.view(*outer_shape, self.mult, 1)
        comb_mix = comb_mix.view(*outer_shape, self.mult, self.mult)
        layer_input = layer_input.view(*outer_shape, self.hidden_size)
        return post_mix, comb_mix, layer_input

    # ------------------------------------------------------------------
    # DeepSeek-V4.1: lagged-`pre` path
    # ------------------------------------------------------------------
    # V4 and V4.1 both project one mixer per sublayer into three coefficient
    # sets, but they wire `pre` differently: V4 collapses with the `pre` the
    # same sublayer just produced, V4.1 collapses with the *previous*
    # sublayer's `pre` and hands its own forward. Both run the same fused
    # kernels (GEMM + sqrsum, then bigfuse; or the all-in-one variants); the
    # wiring is a template parameter of the kernel epilogue (`kLaggedPre`),
    # exposed here as `pre_mapping_lagged` / `fused_hc_lagged` next to V4's
    # `pre_mapping` / `fused_hc`. `mixer_projection`, `split_sinkhorn` and
    # `hc_coeffs` below are the eager torch transcription the tests compare
    # those kernels against.

    def mixer_projection(self, x: torch.Tensor) -> torch.Tensor:
        """RMS-scaled mixer projection: ``[..., mult, hidden] -> [M, mix_hc]`` fp32.

        Matches the reference ``hc_mixes`` ordering exactly — the GEMM runs on
        the raw flattened stream and the per-token ``rsqrt`` is applied to the
        *result*, not to the input::

            mixes = F.linear(x.flatten(2).float(), fn) * rsqrt(mean(x ^ 2) + norm_eps)
        """
        y_acc, r_acc = self._mixer_gemm(x)
        # r_acc is the row sum of squares; the reference normalizes by the mean.
        rsqrt = torch.rsqrt(r_acc / self.hc_dim + self.norm_eps).unsqueeze(-1)
        return y_acc * rsqrt

    def _mixer_gemm(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The mixer GEMM and row sum of squares, *before* the per-token rsqrt.

        Split out of :meth:`mixer_projection` because the fused tail in
        :meth:`hc_coeffs` applies that rsqrt inside its own kernel, so it needs
        the raw accumulator. :meth:`mixer_projection` is unchanged: it is this
        plus the same rsqrt it always applied.
        """
        x_flat = x.reshape(-1, self.mult, self.hidden_size)
        m = x_flat.shape[0]
        x_2d = x_flat.reshape(m, self.hc_dim).contiguous()
        w_t = self.fn.to(torch.float32).contiguous()

        if _cuda_available and mhc_gemm_rms_fma_cuda is not None and x_2d.is_cuda:
            # w_t is [N, K] == [mix_hc, hc_dim], i.e. ``self.fn`` as stored.
            return mhc_gemm_rms_fma_cuda(x_2d, None, m, self.mix_hc, self.hc_dim, w_t=w_t)

        # One upcast feeds both outputs -- `x_2d.to(float32)` twice would double
        # the peak fp32 footprint at prefill token counts.
        x_fp32 = x_2d.to(torch.float32)
        return torch.nn.functional.linear(x_fp32, w_t), x_fp32.square().sum(-1)

    def split_sinkhorn(
        self, mixes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split ``mixes`` into ``(pre, post, comb)``; ``comb`` is Sinkhorn-normalized.

        Transcribed from the reference ``hc_split_sinkhorn`` tilelang kernel
        (``<checkpoint>/inference/kernel.py``). What is *pinned by a test* is
        agreement with an independent re-transcription of that kernel on random
        GPU inputs (``test_mhc.py::test_coeffs_match_reference_transcription``,
        rtol 1e-4 on ``pre``/``post``, 1e-3 on ``comb``); the tilelang kernel
        itself is not executed here. Two details are easy to get wrong and are
        load-bearing:

        * ``pre`` gets ``+ eps``, ``post`` does not.
        * the Sinkhorn tail runs ``sinkhorn_iters - 1`` row/column pairs after
          the initial softmax + column normalize, so it *ends on a column
          normalize* — the rows are deliberately not unit-sum.
        """
        n = self.mult
        scale = self.scale.to(torch.float32)
        base = self.base.to(torch.float32)

        pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + self.eps
        post = self.post_mult_value * torch.sigmoid(
            mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n]
        )
        comb = (mixes[..., 2 * n :] * scale[2] + base[2 * n :]).unflatten(-1, (n, n))
        comb = comb.softmax(dim=-1) + self.sinkhorn_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.sinkhorn_eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.sinkhorn_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.sinkhorn_eps)
        return pre, post, comb

    def hc_coeffs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Eager ``[..., mult, hidden] -> (pre_mix, post_mix, comb_mix)`` (torch reference).

        ``pre_mix`` / ``post_mix`` are ``[..., mult, 1]`` fp32 and ``comb_mix`` is
        ``[..., mult, mult]`` fp32 -- the layout ``pre_mapping`` returns. The serving path
        never calls this: DeepSeek-V4.1 uses :meth:`pre_mapping_lagged` /
        :meth:`fused_hc_lagged` (C++ fused kernels); this is the transcription the tests
        compare them against.
        """
        outer_shape = x.shape[:-2]
        pre, post, comb = self.split_sinkhorn(self.mixer_projection(x))
        return (
            pre.view(*outer_shape, self.mult, 1),
            post.view(*outer_shape, self.mult, 1),
            comb.view(*outer_shape, self.mult, self.mult),
        )

    @staticmethod
    def collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        """Reference ``hc_pre``: ``[..., mult, hidden] x [..., mult, 1] -> [..., hidden]``.

        Accumulated in fp32 and cast back, matching the reference. Summed one
        copy at a time rather than materializing an fp32 ``[..., mult, hidden]``
        product, which at prefill token counts is several hundred MB.
        """
        mult = x.shape[-2]
        if x.is_cuda and x.is_contiguous():
            # One launch with the same per-term rounding and summation order;
            # fp fusion is off so the products are not contracted into FMAs.
            hidden = x.shape[-1]
            out = x.new_empty((*x.shape[:-2], hidden))
            rows = out.numel() // hidden
            block = 1024
            _collapse_kernel[(rows, triton.cdiv(hidden, block))](
                x,
                pre_mix.reshape(rows, mult).to(torch.float32).contiguous(),
                out,
                hidden,
                MULT=mult,
                BLOCK=block,
                enable_fp_fusion=False,
            )
            return out
        # ``acc`` is the fresh product of the first term, so accumulate into it
        # in place: ``acc = acc + ...`` would allocate a second fp32
        # ``[..., hidden]`` result on each of the remaining ``mult - 1`` steps.
        acc = x[..., 0, :].to(torch.float32) * pre_mix[..., 0, :]
        for i in range(1, mult):
            acc.add_(x[..., i, :].to(torch.float32) * pre_mix[..., i, :])
        return acc.to(x.dtype)

    def pre_mapping_lagged(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: float = 0.0,
        *,
        sinkhorn_stream: Optional[torch.cuda.Stream] = None,
        return_coeff_event: bool = False,
    ) -> tuple:
        """V4.1 pre-mapping: collapse with an *external* ``pre_mix``, return our own.

        Args:
            x:       ``[..., mult, hidden]`` bf16 residual stream.
            pre_mix: ``[..., mult, 1]`` or ``[..., mult]`` fp32, produced by the
                     *previous* sublayer's mixer.
            sinkhorn_stream: Optional side stream used with ``return_coeff_event``.
            return_coeff_event: Append an event to wait on before reading ``comb_mix``.

        Returns ``(pre_mix_own, post_mix, comb_mix, layer_input)`` where
        ``pre_mix_own`` is this sublayer's own ``pre``, to be carried forward to
        the next sublayer, and the other three match ``pre_mapping``'s contract.

        Self-check available to callers and tests: passing ``pre_mix=pre_mix_own``
        makes this exactly equivalent to ``pre_mapping(x)`` — that is the V4
        (unlagged) wiring, and it is what
        ``tests/unittest/_torch/modules/test_mhc.py::test_lagged_reduces_to_pre_mapping`` asserts.

        Same kernels as V4's :meth:`pre_mapping` (GEMM + sqrsum, FMA or TF32 MMA by the
        autotuner, then bigfuse) instantiated with the lagged pre-mix template variant:
        bigfuse collapses with ``pre_mix`` and writes this sublayer's own ``pre``.
        ``norm_weight`` folds the next RMSNorm into ``layer_input``. Up to 4096 tokens with a
        ``norm_weight``, :meth:`_single_pass_boundary` runs CuTe DSL kernels instead.
        """
        if not _cuda_available:
            raise RuntimeError(
                "Raw CUDA backend is unavailable. "
                "Ensure torch.utils.cpp_extension and CUDA toolkit are installed."
            )
        assert x.dtype == torch.bfloat16
        assert self.mult == x.shape[-2]
        assert self.hidden_size == x.shape[-1]

        outer_shape = x.shape[:-2]
        residual_flat = x.reshape(-1, self.mult, self.hidden_size).contiguous()
        num_tokens = residual_flat.shape[0]
        pre_mix = pre_mix.reshape(num_tokens, self.mult)
        force_deterministic = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        single = (
            None
            if force_deterministic
            else self._single_pass_boundary(
                None,
                residual_flat,
                None,
                None,
                pre_mix,
                norm_weight,
                norm_eps,
                sinkhorn_stream=sinkhorn_stream if return_coeff_event else None,
            )
        )
        coeff_event = None
        if single is not None:
            outputs, coeff_event = single
            _, pre_own, post_mix, comb_mix, layer_input, _ = outputs
        else:
            post_mix, comb_mix, layer_input, pre_own = mhc_pre_mapping_fused_cuda(
                residual_flat.view(num_tokens, self.hc_dim),
                self.fn.contiguous(),
                residual_flat,
                self.mult,
                self.scale,
                self.base,
                self.hidden_size,
                self.norm_eps,
                self.eps,
                self.sinkhorn_eps,
                self.post_mult_value,
                self.sinkhorn_iters,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                pre_mix_ext=pre_mix,
            )
        outputs = (
            pre_own.view(*outer_shape, self.mult, 1),
            post_mix.view(*outer_shape, self.mult, 1),
            comb_mix.view(*outer_shape, self.mult, self.mult),
            layer_input.view(*outer_shape, self.hidden_size),
        )
        return (*outputs, coeff_event) if return_coeff_event else outputs

    def _use_tc_v2(self, num_tokens: int) -> bool:
        """Select the same pipeline for capture readiness and launch."""
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc_v2 as v2

        from .mhc_lowm import mhc_split_enabled

        return (
            not self.replicated
            and TC_MIN_ROWS <= num_tokens <= v2.TUNING_BUCKETS[-1]
            and self.fn.dtype == torch.float32
            and self.fn.is_cuda
            and self.fn.device.index == torch.cuda.current_device()
            and torch.cuda.get_device_capability() == (10, 3)
            and mhc_split_enabled(num_tokens, self.hidden_size, self.mult, mega_mhc=False)
            and v2.MhcCoefficientTcV2Kernel.supports(self.hidden_size)
        )

    def _tc_launcher(self, num_tokens: int, capturing: bool) -> Optional[Callable]:
        """Prefer V2 where eligible. During capture, select only a compiled kernel."""
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc_v2 as v2

        exact = self._tc_weight.shape[0] == tc.N_EXACT
        if self._use_tc_v2(num_tokens) and (
            not capturing
            or tc.compiled(
                self.hidden_size, self.sinkhorn_iters, v2.MhcCoefficientTcV2Kernel, exact
            )
        ):
            return v2.mhc_coefficients_tc_v2
        if not capturing or tc.compiled(self.hidden_size, self.sinkhorn_iters, exact=exact):
            return tc.mhc_coefficients_tc
        return None

    def tune_split_coefficients(self, max_tokens: int) -> None:
        """Profile grid caps if the largest decode graph (``max_tokens`` rows) can use both."""
        if self._coeff_counters is None or self.replicated:
            return
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc_v2 as v2

        rows = v2.SINGLE_GRID_ROWS + 1
        if (
            max_tokens < rows
            or not self._use_tc_v2(rows)
            or not self.coefficient_kernel_ready(rows)
        ):
            return
        # Visit every bucket even when a partially loaded cache hits on the first one.
        sample = torch.zeros(
            (v2.TUNING_BUCKETS[-1], self.mult, self.hidden_size),
            dtype=torch.bfloat16,
            device=self.fn.device,
        )
        for rows in v2.TUNING_BUCKETS:
            self.lagged_coefficients(sample[:rows])

    def coefficient_kernel_ready(self, num_tokens: int) -> bool:
        """Whether :meth:`lagged_coefficients` can run the CuTe DSL coefficient kernel of
        ``num_tokens`` rows now."""
        from .mhc_lowm import MMA_SYNC_MAX_TOKENS

        capturing = torch.cuda.is_current_stream_capturing()
        if self._sm103_coefficient_eligible(num_tokens):
            # AOT-compiled C++ SM103 kernel needs no JIT warmup before CUDA graph capture.
            return True
        if num_tokens >= _tc_min_rows():
            # Built in the warm-up that precedes capture at the same shape.
            if self._tc_weight is not None or (not capturing and self._build_tc_state()):
                if num_tokens > self._tc_max_rows:
                    return False
                return not capturing or self._tc_launcher(num_tokens, capturing) is not None
            if num_tokens > MMA_SYNC_MAX_TOKENS:
                return False
        if self._coeff_counters is None:
            return False
        kernel = _boundary_kernel(self._coeff_counters.device, self.hidden_size)
        return not capturing or kernel.coefficients_compiled(
            self.hidden_size,
            self.sinkhorn_iters,
            fp32=self._boundary_weight is not None and self._boundary_weight.dtype == torch.float32,
        )

    def _small_coefficients_ready(self, num_tokens: int) -> bool:
        """Whether :meth:`lagged_coefficients` runs ``num_tokens`` rows as one small-batch launch
        (the sizes where the pre-mapping may pick its many-CTA FMA GEMM)."""
        from .mhc_cuda import _PRE_MAPPING_DG_ONLY_MAX_M
        from .mhc_lowm import LOWM_MAX_TOKENS

        if self._coeff_counters is None or self.replicated or not is_blackwell_datacenter():
            return False
        if not _PRE_MAPPING_DG_ONLY_MAX_M < num_tokens <= LOWM_MAX_TOKENS:
            return False
        kernel = _boundary_kernel(self._coeff_counters.device, self.hidden_size)
        if not kernel.MhcSmallCoefficientKernel.supports(self.hidden_size):
            return False
        return not torch.cuda.is_current_stream_capturing() or kernel.small_coefficients_compiled(
            self.hidden_size, self.sinkhorn_iters
        )

    def tc_rows(self, num_tokens: int) -> bool:
        """Whether :meth:`lagged_coefficients` of ``num_tokens`` rows runs the tcgen05 kernel."""
        return _tc_min_rows() <= num_tokens <= self._tc_max_rows and self._tc_weight is not None

    @torch.no_grad()
    def _fma_coefficients_ready(self, num_tokens: int) -> bool:
        """Whether :meth:`lagged_coefficients` runs ``num_tokens`` rows as one CUDA-core launch."""
        if not (
            self.replicated
            and self.fn.is_cuda
            and 0 < num_tokens <= FMA_COEFF_MAX_ROWS
            and self.mult == 4
        ):
            return False
        major, minor = torch.cuda.get_device_capability(self.fn.device)
        sm = 10 * major + minor
        if not (is_blackwell_datacenter(sm) or (sm == 107 and self.hidden_size == 5120)):
            return False
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma

        if not fma.MhcCoefficientFmaKernel.supports(self.hidden_size):
            return False
        if torch.cuda.is_current_stream_capturing():
            # Built and compiled in the warm-up that precedes capture at the same shape.
            return self._fma_weight is not None and fma.compiled(
                num_tokens, self.hidden_size, self.sinkhorn_iters
            )
        if self._fma_weight is None:
            sm103_alternative = sm == 103 and self._sm103_coefficient_eligible(num_tokens)
            fp32 = sm == 107 or sm103_alternative
            weight = self._prepare_fma_weight(fp32)
            counter = fma.fma_counter(self.fn.device)
            # The SM103 cluster kernel handles the other row counts.
            if not sm103_alternative:
                fma.compile_all(self.hidden_size, self.sinkhorn_iters)
            # Publish the weight last so a failed allocation leaves the boundary ready to retry.
            self._fma_fp32 = fp32
            self._fma_counter = counter
            self._fma_weight = weight
        return True

    def _sm103_coefficient_eligible(self, num_tokens: int) -> bool:
        """Whether ``mhc_coef_sm103`` handles ``num_tokens`` rows on this module.

        Conditions:
        - SM103 GPU with compiled SM103 mHC library (``_sm103_mhc_supported()``).
        - 4-stream DeepSeek-V4.1 mHC geometry (``mult == 4``) and supported hidden width
          (``4096``, ``5120``, or ``7168``).
        - Decode-sized batch ``1 <= num_tokens <= 128`` (cluster MMA coefficient tiles).
        - Deterministic override disabled (``FORCE_DETERMINISTIC != "1"``).
        - CUDA FP32 mixer weights ``self.fn`` (split into 3 exact BF16 parts in registers).
        """
        from .mhc_lowm import _sm103_mhc_supported, force_mhc_deterministic

        return (
            _sm103_mhc_supported()
            and self.mult == 4
            and 0 < num_tokens <= 128
            and self.hidden_size in (4096, 5120, 7168)
            and not force_mhc_deterministic()
            and self.fn.is_cuda
            and self.fn.dtype == torch.float32
        )

    def _run_sm103_coefficients(
        self, residual: torch.Tensor, release_after_wait: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the AOT-compiled SM103 cluster MMA + Sinkhorn coefficient kernel."""
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        m = residual.shape[0]
        n = self.mult
        res_2d = residual.reshape(m, self.hc_dim).contiguous()
        if res_2d.data_ptr() % 32 != 0:
            # Ensure 32-byte alignment for 256-bit loads so eligible capture calls never fall back.
            res_2d = res_2d.clone()
        w_f32 = self.fn.contiguous()
        if w_f32.data_ptr() % 32 != 0:
            w_f32 = w_f32.clone()
        scale_f32 = (
            self.scale
            if self.scale.dtype == torch.float32 and self.scale.is_contiguous()
            else self.scale.to(torch.float32).contiguous()
        )
        base_f32 = (
            self.base
            if self.base.dtype == torch.float32 and self.base.is_contiguous()
            else self.base.to(torch.float32).contiguous()
        )
        pre = torch.empty((m, n), dtype=torch.float32, device=residual.device)
        post = torch.empty((m, n), dtype=torch.float32, device=residual.device)
        comb = torch.empty((m, n * n), dtype=torch.float32, device=residual.device)
        torch.ops.trtllm.mhc_coef_sm103(
            res_2d,
            w_f32,
            scale_f32,
            base_f32,
            pre,
            post,
            comb,
            int(self.sinkhorn_iters),
            float(self.norm_eps),
            float(self.eps),
            float(self.sinkhorn_eps),
            float(self.post_mult_value),
            bool(get_env_enable_pdl()),
            bool(release_after_wait),
        )
        return pre.view(m, n, 1), post.view(m, n, 1), comb.view(m, n, n)

    def lagged_coefficients(
        self, residual: torch.Tensor, release_after_wait: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(pre, post, comb)`` of this boundary from its BF16 residual ``[M, mult, hidden]``.

        The coefficient half of a split boundary (see ``split_hc_lagged``), computed from the BF16
        residual like the reference ``hc_mixes``. On SM103 for ``1 <= M <= 128`` and eligible
        geometries, the cluster kernel handles eager decode and cold graph capture.
        Replicated six-row boundaries with hidden size 5120 and 20 Sinkhorn iterations use
        FP32 FMA during multi-stream warm-up and subsequent graph capture.
        Otherwise, above ``LOWM_MAX_TOKENS`` rows it runs the
        CuTe DSL coefficient kernel (no PDL; tcgen05 from ``_tc_min_rows()`` rows), smaller batches
        may take one launch (:meth:`_small_coefficients_ready`, :meth:`_fma_coefficients_ready`),
        and fallback runs :meth:`pre_mapping_lagged` kernels.
        ``release_after_wait``: lets dependents launch from the dependency wait on (they must read
        the coefficients after their own wait).
        """
        from .mhc_lowm import LOWM_MAX_TOKENS, MMA_SYNC_MAX_TOKENS

        n = self.mult
        m = residual.shape[0]
        force_deterministic = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        if not force_deterministic:
            if (
                self._sm103_coefficient_eligible(m)
                and residual.is_cuda
                and residual.dtype == torch.bfloat16
            ):
                # Keep inline eager calls on the cluster kernel to avoid Python launch overhead.
                if not (
                    do_multi_stream()
                    and (m, self.hidden_size, self.sinkhorn_iters) in SM103_FMA_SHAPES
                    and self.scale.dtype == self.base.dtype == torch.float32
                    and self.scale.is_contiguous()
                    and self.base.is_contiguous()
                    and residual.device == self.fn.device
                    and residual.get_device() == torch.cuda.current_device()
                    and self._fma_coefficients_ready(m)
                ):
                    return self._run_sm103_coefficients(residual, release_after_wait)
                use_fma = True
            else:
                use_fma = self._fma_coefficients_ready(m)
            if use_fma:
                from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma

                pre, post, comb = fma.mhc_coefficients_fma(
                    residual.reshape(m, self.hc_dim).contiguous(),
                    self._fma_weight,
                    self.scale,
                    self.base,
                    self.norm_eps,
                    self.eps,
                    self.sinkhorn_eps,
                    self.post_mult_value,
                    self.sinkhorn_iters,
                    self._fma_counter,
                    release_after_wait=release_after_wait,
                )
                return pre.view(m, n, 1), post.view(m, n, 1), comb.view(m, n, n)
            # Without the tcgen05 weight (another architecture or hidden size) these rows take the
            # mma.sync kernel up to MMA_SYNC_MAX_TOKENS rows, else the bigfuse path below.
            launch = (
                self._tc_launcher(m, torch.cuda.is_current_stream_capturing())
                if self.tc_rows(m)
                else None
            )
            if launch is not None:
                pre, post, comb = launch(
                    residual.view(m, n, self.hidden_size),
                    self._tc_weight,
                    self.scale,
                    self.base,
                    self.norm_eps,
                    self.eps,
                    self.sinkhorn_eps,
                    self.post_mult_value,
                    self.sinkhorn_iters,
                    self._tc_counters,
                )
                return pre.view(m, n, 1), post.view(m, n, 1), comb.view(m, n, n)
            if self._small_coefficients_ready(m):
                kernel = _boundary_kernel(residual.device, self.hidden_size)
                pre, post, comb = kernel.mhc_small_coefficients(
                    residual.view(m, n, self.hidden_size),
                    self.fn,
                    self.scale,
                    self.base,
                    self.norm_eps,
                    self.eps,
                    self.sinkhorn_eps,
                    self.post_mult_value,
                    self.sinkhorn_iters,
                    self._coeff_counters,
                )
                return pre.view(m, n, 1), post.view(m, n, 1), comb.view(m, n, n)
            if LOWM_MAX_TOKENS < m <= MMA_SYNC_MAX_TOKENS and self.coefficient_kernel_ready(m):
                kernel = _boundary_kernel(residual.device, self.hidden_size)
                pre, post, comb = kernel.mhc_coefficients(
                    residual.view(m, n, self.hidden_size),
                    self._boundary_weight,
                    self.scale,
                    self.base,
                    self.norm_eps,
                    self.eps,
                    self.sinkhorn_eps,
                    self.post_mult_value,
                    self.sinkhorn_iters,
                    self._coeff_counters,
                )
                return pre.view(m, n, 1), post.view(m, n, 1), comb.view(m, n, n)
        ones = _coefficient_scratch_pre(m, n, residual.device)
        standin = _coefficient_scratch_residual(m, n, residual.device)
        post_mix, comb_mix, _, pre_own = mhc_pre_mapping_fused_cuda(
            residual.view(m, self.hc_dim),
            self.fn.contiguous(),
            residual,
            n,
            self.scale,
            self.base,
            self.hidden_size,
            self.norm_eps,
            self.eps,
            self.sinkhorn_eps,
            self.post_mult_value,
            self.sinkhorn_iters,
            pre_mix_ext=ones,
            bigfuse_residual=standin,
        )
        return pre_own.view(m, n, 1), post_mix.view(m, n, 1), comb_mix.view(m, n, n)

    def split_hc_lagged(
        self,
        x_prev: Optional[Union[torch.Tensor, "MoeCombinePlane", "MoeSharedAdd", "Csa2ObPartials"]],
        residual_prev: torch.Tensor,
        post_mix_prev: Optional[torch.Tensor],
        comb_mix_prev: Optional[torch.Tensor],
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        coeff_stream: Optional[torch.cuda.Stream] = None,
        events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None,
        allreduce=None,
        mxfp8: bool = False,
        nvfp4_scale: Optional[torch.Tensor] = None,
        residual_after_wait: bool = False,
        coefficients_release_after_wait: bool = False,
        l2_prefetch: tuple = (),
        skip_bf16: bool = False,
        allow_rms_reorder: bool = False,
    ) -> tuple:
        """Lagged boundary as a critical half and a coefficient half (decode-sized M).

        The critical half (one launch) applies the previous post update when ``x_prev`` is given,
        collapses with the previous ``pre_mix`` and applies the RMSNorm: that is all the next
        sublayer reads. This boundary's own ``pre`` / ``post`` / ``comb`` are only read by the next
        boundary, so with ``coeff_stream`` they are computed there, overlapping the sublayer, and the
        returned event must be waited on before they are read (``HCState.wait_coefficients``).

        With ``x_prev`` the critical half reads ``residual_prev`` before its programmatic-dependency
        wait. ``residual_prev`` must therefore come from an earlier boundary whose side-stream work
        the current stream has joined (a split boundary's coefficients, a fused one's deferred
        Sinkhorn): that work releases this launch only after the boundary has completed, so the
        residual is complete when this launch starts. Otherwise pass ``residual_after_wait``.
        ``coefficients_release_after_wait``: the next boundary reads the coefficients only after its
        dependency wait (a split boundary), so their launch may release it from its own wait on.

        With ``allreduce`` (a :class:`~.mhc_lowm.LamportAllReduce`), ``x_prev`` is this rank's
        tensor-parallel partial sum and the critical half all-reduces it in the same launch; it
        also reads the ``l2_prefetch`` tensors into L2 (see ``mhc_allreduce_post_collapse_norm``).
        With ``allow_rms_reorder``, plain MXFP8 inputs can use a different FP32 reduction tree.
        Replicated TP streams keep the default order so that plain and folded inputs give
        bitwise identical results.

        Returns ``(residual, pre, post, comb, layer_input, coeff_event)``; ``residual`` is
        ``residual_prev`` itself when ``x_prev`` is None. ``mxfp8`` appends ``layer_input``'s
        MXFP8 values and swizzled scales, as ``torch.ops.trtllm.mxfp8_quantize(layer_input, True)``.
        With an FP32 ``nvfp4_scale [1]``, ``layer_input`` is an unswizzled ``Fp4QuantizedTensor``
        equal to ``fp4_quantize(layer_input, nvfp4_scale)``, the BF16 values in its
        ``unquantized_hidden_states``.
        """
        from .mhc_lowm import (
            MMA_SYNC_MAX_TOKENS,
            Csa2ObPartials,
            MoeCombinePlane,
            MoeSharedAdd,
            mhc_allreduce_post_collapse_norm,
            mhc_post_collapse_norm,
        )

        n = self.mult
        res_in = residual_prev.reshape(-1, n, self.hidden_size)
        streamk_layout = None
        if isinstance(x_prev, Csa2ObPartials):
            assert allreduce is None
            streamk_layout, x_prev = x_prev.layout, x_prev.values
        if allreduce is not None and isinstance(x_prev, (MoeSharedAdd, MoeCombinePlane)):
            x_prev = x_prev.finalize()
        # A resolved residual is complete before the critical half: above MMA_SYNC_MAX_TOKENS rows
        # its coefficients start beside it.
        early = (
            x_prev is None and coeff_stream is not None and res_in.shape[0] > MMA_SYNC_MAX_TOKENS
        )
        early_coeffs = None
        if early:
            fork, done = events
            fork.record()
            with torch.cuda.stream(coeff_stream):
                fork.wait()
                pre, post, comb = self.lagged_coefficients(res_in)
                done.record()
            early_coeffs = (pre, post, comb, done)
        if allreduce is not None and x_prev is not None:
            assert not residual_after_wait, "the all-reduce boundary reads its residual early"
            residual, layer_input, *quantized = mhc_allreduce_post_collapse_norm(
                x_prev,
                res_in,
                post_mix_prev,
                comb_mix_prev,
                pre_mix,
                norm_weight,
                norm_eps,
                allreduce,
                mxfp8=mxfp8,
                nvfp4_scale=nvfp4_scale,
                l2_prefetch=l2_prefetch,
            )
        else:
            residual, layer_input, *quantized = mhc_post_collapse_norm(
                x_prev,
                res_in,
                post_mix_prev,
                comb_mix_prev,
                pre_mix,
                norm_weight,
                norm_eps,
                mxfp8=mxfp8,
                nvfp4_scale=nvfp4_scale,
                residual_after_wait=residual_after_wait,
                l2_prefetch=l2_prefetch,
                skip_bf16=skip_bf16,
                streamk_layout=streamk_layout,
                allow_rms_reorder=allow_rms_reorder and not self.replicated,
            )
        if nvfp4_scale is not None:
            (fp4, scales), quantized = quantized[0], ()
            layer_input = Fp4QuantizedTensor(
                fp4, scales, is_sf_swizzled=False, unquantized_hidden_states=layer_input
            )
        if early_coeffs is not None:
            pre, post, comb, done = early_coeffs
            return residual, pre, post, comb, layer_input, done, *quantized
        if coeff_stream is None:
            pre, post, comb = self.lagged_coefficients(residual)
            return residual, pre, post, comb, layer_input, None, *quantized
        fork, done = events
        fork.record()
        with torch.cuda.stream(coeff_stream):
            fork.wait()
            pre, post, comb = self.lagged_coefficients(
                residual, release_after_wait=coefficients_release_after_wait
            )
            done.record()
        return residual, pre, post, comb, layer_input, done, *quantized

    def fused_hc_lagged(
        self,
        x_prev: torch.Tensor,
        residual_prev: torch.Tensor,
        post_mix_prev: torch.Tensor,
        comb_mix_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: float = 0.0,
        mxfp8: bool = False,
        nvfp4_scale: Optional[torch.Tensor] = None,
        fp8_1x128: bool = False,
        skip_bf16: bool = False,
        sinkhorn_stream: Optional[torch.cuda.Stream] = None,
        return_coeff_event: bool = False,
    ) -> tuple:
        """Post update, lagged collapse and next coefficient prediction.

        V4's :meth:`fused_hc` (post update + GEMM kernel -- FMA or tcgen05 TF32 by the
        autotuner -- then bigfuse) instantiated with the lagged pre-mix template variant,
        with the optional next RMSNorm folded into ``layer_input``; ``mhc_fused_hc``
        documents when DeepGEMM's ``mega_mhc`` or, for :attr:`replicated` streams, the
        deterministic composition runs instead. Up to 1023 tokens with a ``norm_weight``,
        :meth:`_single_pass_boundary` runs CuTe DSL kernels instead.

        Consumes CUDA BF16 ``x_prev [..., hidden]`` and residual
        ``[..., 4, hidden]`` with FP32 previous ``post [..., 4, 1]`` and
        ``comb [..., 4, 4]``. The external FP32 ``pre_mix [..., 4, 1]`` belongs
        to the previous sublayer; this module's own pre is returned separately.
        Returns ``(residual_cur, pre_cur, post_cur, comb_cur, layer_input)``; ``mxfp8`` appends
        ``layer_input`` as ``torch.ops.trtllm.mxfp8_quantize(layer_input, True)`` returns it when
        the single-pass boundary or ``mega_mhc`` ran, else None. With an FP32 ``nvfp4_scale [1]``,
        ``layer_input`` comes back as an unswizzled ``Fp4QuantizedTensor`` equal to
        ``fp4_quantize(layer_input, nvfp4_scale)``, the BF16 values in its
        ``unquantized_hidden_states``, when the CuTe DSL kernels run on this device. With
        ``fp8_1x128`` as well, from ``FP8_1X128_MIN_ROWS`` rows the same pass fills its ``fp8_1x128``
        with ``fp8_quantize_1x128_packed_ue8m0(layer_input, False)``.
        With ``return_coeff_event``, ``sinkhorn_stream`` enables side-stream Sinkhorn and
        an optional event follows all outputs. Wait on the event before reading ``comb_cur``.
        """
        if not _cuda_available:
            raise RuntimeError(
                "Raw CUDA backend is unavailable. "
                "Ensure torch.utils.cpp_extension and CUDA toolkit are installed."
            )
        n = self.mult
        hidden = self.hidden_size
        outer_shape = residual_prev.shape[:-2]
        residual_prev_flat = residual_prev.reshape(-1, n, hidden).contiguous()
        B = residual_prev_flat.shape[0]
        single = self._single_pass_boundary(
            x_prev.reshape(B, hidden),
            residual_prev_flat,
            post_mix_prev.reshape(B, n),
            comb_mix_prev.reshape(B, n * n),
            pre_mix.reshape(B, n),
            norm_weight,
            norm_eps,
            mxfp8,
            sinkhorn_stream=sinkhorn_stream if return_coeff_event else None,
        )
        layer_input_mxfp8 = None
        coeff_event = None
        if single is not None:
            outputs, coeff_event = single
            residual_cur, pre_cur, post_cur, comb_cur, layer_input, layer_input_mxfp8 = outputs
        else:
            residual_cur, post_cur, comb_cur, layer_input, pre_cur, *quantized = mhc_fused_hc_cuda(
                x_prev.reshape(B, hidden).contiguous(),
                residual_prev_flat,
                post_mix_prev.reshape(B, n),
                comb_mix_prev.reshape(B, n, n),
                self.fn.contiguous(),
                self.scale,
                self.base,
                n,
                hidden,
                self.norm_eps,
                self.eps,
                self.sinkhorn_eps,
                self.post_mult_value,
                self.sinkhorn_iters,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                pre_mix_ext=pre_mix.reshape(B, n),
                deterministic=self.replicated,
                mxfp8=mxfp8,
                skip_bf16=skip_bf16,
            )
            if mxfp8:
                layer_input_mxfp8 = quantized[0]
        nvfp4 = None
        fp8 = None
        if nvfp4_scale is not None:
            kernel = _boundary_kernel(residual_prev.device, hidden)
            capturing = torch.cuda.is_current_stream_capturing()
            if (
                kernel is not None
                and fp8_1x128
                and B >= FP8_1X128_MIN_ROWS
                and hidden % 512 == 0
                and (not capturing or kernel.nvfp4_fp8_quantize_compiled(hidden))
            ):
                *nvfp4, fp8_values, fp8_scales = kernel.nvfp4_fp8_quantize(
                    layer_input.reshape(B, hidden), nvfp4_scale
                )
                fp8 = fp8_values, fp8_scales
            elif kernel is not None and (not capturing or kernel.nvfp4_quantize_compiled(hidden)):
                nvfp4 = kernel.nvfp4_quantize(layer_input.reshape(B, hidden), nvfp4_scale)
        layer_input = layer_input.view(*outer_shape, hidden)
        if nvfp4 is not None:
            layer_input = Fp4QuantizedTensor(
                *nvfp4, is_sf_swizzled=False, unquantized_hidden_states=layer_input, fp8_1x128=fp8
            )
        outputs = (
            residual_cur.view(*outer_shape, n, hidden),
            pre_cur.view(*outer_shape, n, 1),
            post_cur.view(*outer_shape, n, 1),
            comb_cur.view(*outer_shape, n, n),
            layer_input,
        )
        if return_coeff_event:
            return (*outputs, layer_input_mxfp8, coeff_event) if mxfp8 else (*outputs, coeff_event)
        return (*outputs, layer_input_mxfp8) if mxfp8 else outputs

    def fused_hc(
        self,
        x_prev: torch.Tensor,
        residual_prev: torch.Tensor,
        post_mix_prev: torch.Tensor,
        comb_mix_prev: torch.Tensor,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused post_mapping(from previous mHC) + pre_mapping(from self).

        This is the boundary op between two mHC-wrapped blocks. It consumes the
        output of the previous block (``x_prev``) plus the previous block's
        residual and mix matrices, then runs the current block's pre_mapping
        using ``self``'s parameters. Semantically identical to

            residual_cur = prev_mHC.post_mapping(x_prev, residual_prev, ...)
            post_mix, comb_mix, layer_input = self.pre_mapping(residual_cur)

        but exposed as one call so the model forward can say
        ``state = mHC_next.fused_hc(...)`` at every layer boundary.

        When ``norm_weight`` is provided, the next-layer RMSNorm is folded into
        ``layer_input_cur`` (i.e. the returned ``layer_input_cur`` is already
        ``rmsnorm(layer_input_raw, norm_weight, norm_eps)``), saving an extra
        kernel launch on the model's pre-attention norm.

        Args:
            x_prev:        [..., hidden]    bf16  (attn / MoE output of prev block)
            residual_prev: [..., mult, hidden] bf16
            post_mix_prev: [..., mult] or [..., mult, 1] fp32
            comb_mix_prev: [..., mult, mult] fp32
            norm_weight:   [hidden] bf16 / None — when set, fuse next-layer RMSNorm
                           into ``layer_input_cur`` epilogue.
            norm_eps:      RMSNorm epsilon (only consulted when ``norm_weight`` is set).

        Returns:
            residual_cur:    [..., mult, hidden] bf16 (new residual for next post_mapping)
            post_mix_cur:    [..., mult, 1] fp32
            comb_mix_cur:    [..., mult, mult] fp32
            layer_input_cur: [..., hidden] bf16 (RMSNorm-normalized when ``norm_weight`` is set)
        """
        if not _cuda_available:
            raise RuntimeError(
                "Raw CUDA backend is unavailable. "
                "Ensure torch.utils.cpp_extension and CUDA toolkit are installed."
            )
        assert x_prev.dtype == torch.bfloat16
        assert residual_prev.dtype == torch.bfloat16
        n = self.mult
        hidden = self.hidden_size
        outer_shape = residual_prev.shape[:-2]

        residual_prev_flat = residual_prev.reshape(-1, n, hidden).contiguous()
        B = residual_prev_flat.shape[0]
        x_prev_flat = x_prev.reshape(B, hidden).contiguous()
        post_mix_prev_flat = post_mix_prev.reshape(B, n)
        comb_mix_prev_flat = comb_mix_prev.reshape(B, n, n)

        residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur = mhc_fused_hc_cuda(
            x_prev_flat,
            residual_prev_flat,
            post_mix_prev_flat,
            comb_mix_prev_flat,
            self.fn.contiguous(),
            self.scale,
            self.base,
            n,
            hidden,
            self.norm_eps,
            self.eps,
            self.sinkhorn_eps,
            self.post_mult_value,
            self.sinkhorn_iters,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            deterministic=self.replicated,
        )

        residual_cur = residual_cur.view(*outer_shape, n, hidden)
        post_mix_cur = post_mix_cur.view(*outer_shape, n, 1)
        comb_mix_cur = comb_mix_cur.view(*outer_shape, n, n)
        layer_input_cur = layer_input_cur.view(*outer_shape, hidden)
        return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur

    def post_mapping(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        if not _cuda_available:
            raise RuntimeError(
                "Raw CUDA backend is unavailable. "
                "Ensure torch.utils.cpp_extension and CUDA toolkit are installed."
            )
        outer_shape = residual.shape[:-2]
        n = self.mult
        hidden = residual.shape[-1]
        residual_flat = residual.view(-1, n, hidden)
        B = residual_flat.shape[0]

        if self._coeff_counters is not None and is_blackwell_datacenter() and do_multi_stream():
            from .mhc_lowm import LOWM_MAX_TOKENS, mhc_post_update, split_max_tokens

            # Decode batches that take split boundaries above low M: one CuTe DSL launch, the same
            # bits.
            if LOWM_MAX_TOKENS < B <= split_max_tokens():
                return mhc_post_update(x, residual_flat, post_layer_mix, comb_res_mix).view(
                    *outer_shape, n, hidden
                )
        out = mhc_post_mapping_cuda(
            residual_flat,
            x.reshape(B, hidden),
            post_layer_mix.view(B, n),
            comb_res_mix.view(B, n, n),
            n,
        )
        return out.view(*outer_shape, n, hidden)


class HCHead(nn.Module):
    def __init__(
        self,
        mult: int,
        hidden_size: int,
        eps: float = 1e-6,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.mult = mult
        self.hidden_size = hidden_size
        self.eps = eps
        self.norm_eps = norm_eps
        self.fn = nn.Parameter(
            torch.empty((self.mult, self.mult * self.hidden_size), dtype=torch.float32),
            requires_grad=False,
        )
        self.base = nn.Parameter(
            torch.empty((self.mult,), dtype=torch.float32), requires_grad=False
        )
        self.scale = nn.Parameter(torch.empty((1,), dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not _cuda_available:
            raise RuntimeError("CUDA MHC kernels not available")
        dtype = x.dtype
        # The CUDA head consumes a flat ``[M, mult, hidden]`` tensor. Preserve any
        # leading dims (e.g. ``[batch, block, mult, hidden]`` from the DSpark draft
        # block) by collapsing to a single token axis and restoring afterwards;
        # the RMS-norm + weighted sum is independent per token, so this matches the
        # reference ``hc_head`` which keeps the leading dims.
        lead = x.shape[:-2]
        x_bf16 = x.reshape(-1, self.mult, self.hidden_size).to(torch.bfloat16).contiguous()
        y = mhc_hc_head_cuda(
            x_bf16,
            self.fn,
            self.scale,
            self.base,
            self.mult,
            self.hidden_size,
            norm_eps=self.norm_eps,
            eps=self.eps,
        )
        return y.reshape(*lead, self.hidden_size).to(dtype)

    def skip_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Skip HCHead computation for pipeline parallelism on non-last ranks."""
        return x
