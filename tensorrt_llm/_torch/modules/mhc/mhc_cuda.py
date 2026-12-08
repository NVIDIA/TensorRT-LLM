# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MHC CUDA kernels — torch.ops.trtllm interface.

Kernels (cpp/tensorrt_llm/kernels/mhcKernels/):
  - mhc_big_fuse:        fused RMS + sigmoid + Sinkhorn + pre_apply_mix
                         (NUM_SPLITS=1: normal, =16: with split-K reduction)
  - mhc_gemm_sqrsum_fma: FP32 FMA GEMM + sqrsum (fused, inline PTX)
  - mhc_hc_head_apply:   RMS norm + sigmoid + weighted sum
  - mhc_post_mapping:    out = post * x + comb.T @ residual
DeepGEMM wrapper:
  - gemm_rms_dg:         TF32 GEMM + sqrsum via DeepGEMM (optional split-K)

Backend selection for pre_mapping is handled by the autotuner, which profiles
all available backends (FMA, DeepGEMM split-K, DeepGEMM no-split) at warmup.
Falls back to FMA when DeepGEMM is unavailable or autotuner cache misses.
"""

import os
from functools import lru_cache, partial
from typing import Any, List

import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._utils import get_sm_version


@lru_cache(maxsize=1)
def _fused_hc_mma_supported() -> bool:
    """tcgen05 TF32 MMA paths (Path B / Path D, "fused_*_mma") require the SM100 family.

    They also require BUILD_DEEP_GEMM=ON so the C++ extension compiles the
    DeepGEMM-backed TF32 kernels. On unsupported builds or GPU generations, only
    the FMA paths (Path E / Path F, "fused_*_fma") are emitted.
    """
    try:
        sm_version = get_sm_version()
        if not (100 <= sm_version < 110):
            return False
        return bool(torch.ops.trtllm.mhc_fused_hc_mma_enabled())
    except Exception:
        return False


_DG_NUM_SPLITS = 16


# ---------------------------------------------------------------------------
# Python API — low-level (kernel-level interfaces)
# ---------------------------------------------------------------------------


def mhc_big_fuse_cuda(
    y_acc: torch.Tensor,
    r_acc: torch.Tensor,
    residual: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    M: int,
    K: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    num_splits: int = 1,
    block_size: int = 0,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    pre_mix_ext: torch.Tensor | None = None,
    pre_mix_out: torch.Tensor | None = None,
):
    torch.ops.trtllm.mhc_big_fuse(
        y_acc,
        r_acc,
        residual,
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        layer_input,
        M,
        K,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        num_splits,
        block_size,
        norm_weight,
        norm_eps,
        pre_mix_ext,
        pre_mix_out,
    )


_dg_fn_cache = None
_dg_available = None


def _get_dg_fn():
    """Import tf32_hc_prenorm_gemm (standalone deep_gemm or bundled).

    Returns the function, or None if DeepGEMM is unavailable.
    """
    global _dg_fn_cache, _dg_available
    if _dg_available is not None:
        return _dg_fn_cache
    try:
        from deep_gemm import tf32_hc_prenorm_gemm

        _dg_fn_cache = tf32_hc_prenorm_gemm
    except ImportError:
        try:
            from tensorrt_llm.deep_gemm import tf32_hc_prenorm_gemm

            _dg_fn_cache = tf32_hc_prenorm_gemm
        except ImportError:
            _dg_fn_cache = None
    _dg_available = _dg_fn_cache is not None
    return _dg_fn_cache


@lru_cache(maxsize=None)
def _get_mega_mhc():
    """Import the bundled DeepGEMM one-kernel mHC boundary, or None."""
    try:
        from tensorrt_llm.deep_gemm import mega_mhc
    except ImportError:
        return None
    return mega_mhc


# Streams on which ``mega_mhc`` already allocated its split barriers, so a capture there may take it.
_MEGA_MHC_CAPTURE_STREAMS: set[int] = set()


# ``mega_mhc`` keeps a split task's X1 in tensor memory (up to 10 K blocks of 64), which every split choice
# DeepGEMM makes meets up to this hidden size.
_MEGA_MHC_MAX_HIDDEN = 5120


def mhc_gemm_rms_dg_cuda(
    x: torch.Tensor,
    w_nk: torch.Tensor,
    M: int,
    N: int,
    K: int,
    num_splits: int = 16,
):
    """DeepGEMM TF32 GEMM + sqrsum with optional split-K.

    Args:
        x:     [M, K] bfloat16 input
        w_nk:  [N, K] float32 weight (K-major, as required by DeepGEMM)
        num_splits: 1 for no split-K, >1 for split-K

    Returns (y_acc, r_acc, num_splits):
        num_splits == 1: y_acc [M, N] fp32, r_acc [M] fp32
        num_splits > 1:  y_acc [num_splits, M, N] fp32, r_acc [num_splits, M] fp32
    """
    dg_fn = _get_dg_fn()
    assert dg_fn is not None, "DeepGEMM is not available"
    x = x.contiguous()
    w_nk = w_nk.contiguous()

    if num_splits <= 1:
        y_acc = torch.empty((M, N), dtype=torch.float32, device=x.device)
        r_acc = torch.empty((M,), dtype=torch.float32, device=x.device)
        dg_fn(x, w_nk, y_acc, r_acc)
        return y_acc, r_acc, 1
    else:
        y_acc = torch.empty((num_splits, M, N), dtype=torch.float32, device=x.device)
        r_acc = torch.empty((num_splits, M), dtype=torch.float32, device=x.device)
        dg_fn(x, w_nk, y_acc, r_acc, num_splits=num_splits)
        return y_acc, r_acc, num_splits


def mhc_gemm_rms_fma_cuda(
    x: torch.Tensor,
    w: torch.Tensor | None,
    M: int,
    N: int,
    K: int,
    w_t: torch.Tensor | None = None,
    tile_n: int = 0,
    tile_m: int = 0,
):
    """Split-N FP32 FMA fused GEMM + sqrsum on CUDA cores (no tensor cores).

    Args:
        tile_n: FMA N-tile size. 0 = auto-select.
                Valid: {1,2,3,4,6,8,12,24}.
        tile_m: FMA M-tile size. 0 = auto-select.
                Valid: {1, 2} (2 only with tile_n=8).

    Returns (y_acc [M, N] fp32, r_acc [M] fp32).
    """
    x = x.contiguous()
    if w_t is None:
        w_t = w.t().contiguous()

    y_acc = torch.empty((M, N), dtype=torch.float32, device=x.device)
    r_acc = torch.empty((M,), dtype=torch.float32, device=x.device)

    torch.ops.trtllm.mhc_gemm_sqrsum_fma(
        x,
        w_t,
        y_acc,
        r_acc,
        M,
        N,
        K,
        tile_n,
        tile_m,
    )

    return y_acc, r_acc


# ---------------------------------------------------------------------------
# Autotuner runner for pre_mapping backend selection
# ---------------------------------------------------------------------------


_MHC_FINE_GRAINED_TUNING_LIMIT = 8192
_MHC_COARSE_TUNING_STEP = 1024


def _mhc_gen_tuning_buckets(x: int, *, large_m_step: int | None = None) -> tuple[int, ...]:
    """Generate fine-grained buckets, optionally extending above 8192 with coarser steps."""
    if large_m_step is not None:
        # Cover the rounded-up runtime bucket even for non-aligned warmup sizes.
        x = _mhc_map_to_tuning_bucket(x, large_m_step=large_m_step)
    buckets = (1, 2, 4, 8, 16, 32, 64, 128)
    if x >= 128:
        fine_upper = max(1024, min(x, _MHC_FINE_GRAINED_TUNING_LIMIT))
        buckets += tuple(range(256, fine_upper + 1, 128))
    if large_m_step is not None and x > _MHC_FINE_GRAINED_TUNING_LIMIT:
        coarse_start = (_MHC_FINE_GRAINED_TUNING_LIMIT // large_m_step + 1) * large_m_step
        buckets += tuple(range(coarse_start, x + 1, large_m_step))
    return buckets


def _mhc_map_to_tuning_bucket(x: int, *, large_m_step: int | None = None) -> int:
    """Map an inference-time M to the nearest tuning bucket (round up)."""
    if x <= 128:
        v = 1
        while v < x:
            v *= 2
        return min(v, 128)
    step = large_m_step if large_m_step is not None and x > _MHC_FINE_GRAINED_TUNING_LIMIT else 128
    return ((x + step - 1) // step) * step


_FMA_TILE_N_OPTIONS = (1, 2, 3, 4, 6, 8, 12, 24)
_BIGFUSE_BLOCK_SIZE_OPTIONS = (128, 256, 512)
# Up to this many tokens only the split-K DeepGEMM pre-mapping is offered. In
# the decode graph the pre-mapping runs on a side branch next to the MoE
# router; the FMA GEMM launches a CTA per output column and token and holds
# the SMs the router's dependent kernels wait for, while the split-K
# DeepGEMM leaves them free. Isolated profiling cannot see that and prefers
# FMA.
_PRE_MAPPING_DG_ONLY_MAX_M = 16
# Its bigfuse width for lagged (V4.1) pre-mappings on SM100/SM103: widths tied in isolation do not
# tie in the decode graph; 128 wins.
_PRE_MAPPING_DG_ONLY_BIGFUSE_BS = 128


def _dg_only_bigfuse_widths(lagged: bool) -> tuple[int, ...]:
    if lagged and get_sm_version() in (100, 103):
        return (_PRE_MAPPING_DG_ONLY_BIGFUSE_BS,)
    return _BIGFUSE_BLOCK_SIZE_OPTIONS


# Tactic is a tuple: (backend, tile_n, tile_m, bigfuse_bs)
#   backend: "fma", "dg_splitk", "dg_nosplit"
#   tile_n:  FMA N-tile (only used for "fma" backend, 0 otherwise)
#   tile_m:  FMA M-tile (only used for "fma" backend, 0 otherwise)
#   bigfuse_bs: BigFuse block size {128, 256, 512}
_FALLBACK_TACTIC = ("fma", 0, 0, 0)
_PRE_MAPPING_DETERMINISTIC_BIGFUSE_BS = 256


def _force_mhc_deterministic() -> bool:
    return (
        os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        or os.getenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0") == "1"
    )


def _pre_mapping_deterministic_tactic(n_out: int) -> tuple[str, int, int, int]:
    """Fixed single-split FMA + BigFuse-256 tactic with a single reduction order."""
    tile_n = next(
        (tn for tn in reversed(_FMA_TILE_N_OPTIONS) if tn <= 6 and n_out % tn == 0),
        1,
    )
    return ("fma", tile_n, 1, _PRE_MAPPING_DETERMINISTIC_BIGFUSE_BS)


class MhcPreMappingRunner(TunableRunner):
    """Profiles the full MHC pre_mapping pipeline (GEMM+sqrsum + big_fuse).

    Tactic format: (backend, tile_n, tile_m, bigfuse_bs)
        backend:    "fma" | "dg_splitk" | "dg_nosplit"
        tile_n:     FMA N-tile size (fma backend only)
        tile_m:     FMA M-tile size (fma backend only; 2 requires tile_n=8)
        bigfuse_bs: BigFuse BLOCK_SIZE {128, 256, 512}

    Fallback tactic (-1): uses auto-select for all parameters.
    """

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=partial(
                    _mhc_gen_tuning_buckets, large_m_step=_MHC_COARSE_TUNING_STEP
                ),
                map_to_tuning_buckets=partial(
                    _mhc_map_to_tuning_bucket, large_m_step=_MHC_COARSE_TUNING_STEP
                ),
            ),
        ),
        # residual (input[2]) dim 0 = M, same as x (input[0]) dim 0
        constraint_specs=(
            ConstraintSpec(
                input_idx=2,
                dim_idx=0,
                infer_shape=lambda shapes: shapes[0][0],
            ),
        ),
        # PARALLEL fans tactics out across TP ranks (each rank times a
        # disjoint subset, then merge picks the global best).
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def __init__(
        self,
        n: int,
        hidden_size: int,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
    ):
        self.n = n
        self.hidden_size = hidden_size
        self.rms_eps = rms_eps
        self.hc_pre_eps = hc_pre_eps
        self.hc_sinkhorn_eps = hc_sinkhorn_eps
        self.hc_post_mult_value = hc_post_mult_value
        self.sinkhorn_repeat = sinkhorn_repeat

    def unique_id(self):
        # The small-M backend policy is part of the tactic space, so tactics
        # cached under another policy are not reused.
        return (self.n, self.hidden_size, _PRE_MAPPING_DG_ONLY_MAX_M)

    def get_valid_tactics(
        self, inputs: List[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> List[Any]:
        N = inputs[1].shape[0]  # w_t is [N, K]
        valid_tile_n = tuple(tn for tn in _FMA_TILE_N_OPTIONS if N % tn == 0)

        if inputs[0].shape[0] <= _PRE_MAPPING_DG_ONLY_MAX_M and _get_dg_fn() is not None:
            widths = _dg_only_bigfuse_widths(kwargs.get("pre_mix_ext") is not None)
            return [("dg_splitk", 0, 0, bs) for bs in widths]

        tactics = []
        for tn in valid_tile_n:
            for bs in _BIGFUSE_BLOCK_SIZE_OPTIONS:
                tactics.append(("fma", tn, 1, bs))
        if 8 in valid_tile_n:
            for bs in _BIGFUSE_BLOCK_SIZE_OPTIONS:
                tactics.append(("fma", 8, 2, bs))

        if _get_dg_fn() is not None:
            for bs in _BIGFUSE_BLOCK_SIZE_OPTIONS:
                tactics.append(("dg_splitk", 0, 0, bs))
                tactics.append(("dg_nosplit", 0, 0, bs))

        return tactics

    def forward(self, inputs: List[torch.Tensor], *, tactic: Any = -1, **kwargs) -> Any:
        x, w_t, residual, hc_scale, hc_base = inputs

        residual = residual.contiguous()
        hc_scale = hc_scale.to(torch.float32).contiguous()
        hc_base = hc_base.to(torch.float32).contiguous()

        M, K = x.shape
        N = w_t.shape[0]
        n = self.n
        n2 = n * n

        if tactic == -1:
            tactic = _FALLBACK_TACTIC
        backend, tile_n, tile_m, bigfuse_bs = tactic

        num_splits = 1
        if backend == "dg_splitk":
            y_acc, r_acc, num_splits = mhc_gemm_rms_dg_cuda(
                x, w_t, M, N, K, num_splits=_DG_NUM_SPLITS
            )
            # A cached tactic may carry a width these calls do not tune.
            widths = _dg_only_bigfuse_widths(kwargs.get("pre_mix_ext") is not None)
            if M <= _PRE_MAPPING_DG_ONLY_MAX_M and bigfuse_bs not in widths:
                bigfuse_bs = _PRE_MAPPING_DG_ONLY_BIGFUSE_BS
        elif backend == "dg_nosplit":
            y_acc, r_acc, num_splits = mhc_gemm_rms_dg_cuda(x, w_t, M, N, K, num_splits=1)
        else:
            y_acc, r_acc = mhc_gemm_rms_fma_cuda(
                x, None, M, N, K, w_t=w_t, tile_n=tile_n, tile_m=tile_m
            )

        # ``bigfuse_residual`` [>= M, n, h] (coefficients only): bigfuse collapses this stand-in
        # instead of the residual; post / comb / pre come from the GEMM accumulators alone.
        bigfuse_residual = kwargs.get("bigfuse_residual")
        if bigfuse_residual is not None:
            residual_3d = bigfuse_residual[:M]
        else:
            residual_3d = residual.view(M, n, self.hidden_size)
        collapsed = residual_3d.shape[-1]

        post_mix = torch.empty((M, n), dtype=torch.float32, device=x.device)
        comb_mix = torch.empty((M, n2), dtype=torch.float32, device=x.device)
        layer_input = torch.empty((M, collapsed), dtype=torch.bfloat16, device=x.device)
        # Optional fused next-layer RMSNorm and the lagged (V4.1) pre-mix: collapse with the
        # caller's pre_mix_ext and hand back this boundary's own pre-mix (pre_mix_out).
        norm_weight = kwargs.get("norm_weight")
        norm_eps = float(kwargs.get("norm_eps", 0.0))
        if norm_weight is not None:
            if bigfuse_residual is not None:
                raise ValueError("a coefficient-only bigfuse has no layer input to normalize")
            norm_weight = norm_weight.to(torch.bfloat16).contiguous()
        pre_mix_ext = kwargs.get("pre_mix_ext")
        pre_mix_out = None
        if pre_mix_ext is not None:
            if pre_mix_ext.numel() != M * n:
                # Autotuner bucket profiling: the inputs carry the bucket M while the
                # kwargs keep the caller's shape; the values are irrelevant there.
                pre_mix_ext = torch.ones((M, n), dtype=torch.float32, device=x.device)
            pre_mix_ext = pre_mix_ext.reshape(M, n).to(torch.float32).contiguous()
            pre_mix_out = torch.empty((M, n), dtype=torch.float32, device=x.device)

        mhc_big_fuse_cuda(
            y_acc.contiguous(),
            r_acc.contiguous(),
            residual_3d.contiguous(),
            hc_scale,
            hc_base,
            post_mix,
            comb_mix,
            layer_input,
            M,
            K,
            collapsed,
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
            num_splits=num_splits,
            block_size=bigfuse_bs,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix_ext,
            pre_mix_out=pre_mix_out,
        )

        if pre_mix_out is not None:
            return post_mix, comb_mix, layer_input, pre_mix_out
        return post_mix, comb_mix, layer_input


# ---------------------------------------------------------------------------
# Python API — high-level (drop-in for mhc_pre_mapping_fused)
# ---------------------------------------------------------------------------


# Process-wide pre_mapping runner cache keyed on mHC config.
_pre_mapping_runner_cache: dict = {}


def _get_pre_mapping_runner(
    n: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> "MhcPreMappingRunner":
    key = (
        n,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    runner = _pre_mapping_runner_cache.get(key)
    if runner is None:
        runner = MhcPreMappingRunner(
            n=n,
            hidden_size=hidden_size,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
        )
        _pre_mapping_runner_cache[key] = runner
    return runner


def mhc_pre_mapping_fused(
    x: torch.Tensor,
    w_t: torch.Tensor,
    residual: torch.Tensor,
    n: int,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    pre_mix_ext: torch.Tensor | None = None,
    bigfuse_residual: torch.Tensor | None = None,
):
    """Full pre-mapping pipeline: GEMM+sqrsum -> big_fuse.

    ``norm_weight``: fold the next-layer RMSNorm into ``layer_input``. ``pre_mix_ext``: lagged
    (V4.1) mode -- collapse with the caller's pre-mix and return this boundary's own pre-mix as a
    fourth output. ``bigfuse_residual`` ``[>= M, n, h]``: coefficients only -- bigfuse collapses
    this stand-in instead of ``residual`` and the returned ``layer_input`` is meaningless.

    Backend selection is handled by the autotuner at warmup.
    Falls back to FMA when DeepGEMM is unavailable or cache misses.
    With ``FORCE_DETERMINISTIC=1`` or ``FORCE_MHC_KERNEL_DETERMINISTIC=1`` the
    autotuner is bypassed and a fixed single-split FMA + BigFuse-256 tactic runs
    so the reduction order does not vary across token buckets or engine replicas.

    Args:
        w_t: [N, K] float32 weight (row-major, pre-transposed).
    """
    runner = _get_pre_mapping_runner(
        n=n,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
    )

    if _force_mhc_deterministic():
        # Fixed single-split FMA + BigFuse-256 tactic: keeps one reduction order
        # across token counts and ranks, bypassing timing-dependent autotuning.
        best_tactic = _pre_mapping_deterministic_tactic(w_t.shape[0])
    else:
        tuner = AutoTuner.get()
        _, best_tactic = tuner.choose_one(
            "trtllm::mhc_pre_mapping",
            [runner],
            MhcPreMappingRunner.tuning_config,
            [x, w_t, residual, hc_scale, hc_base],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix_ext,
        )

    return runner(
        inputs=[x, w_t, residual, hc_scale, hc_base],
        tactic=best_tactic,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        pre_mix_ext=pre_mix_ext,
        **({"bigfuse_residual": bigfuse_residual} if bigfuse_residual is not None else {}),
    )


# ---------------------------------------------------------------------------
# Python API — post_mapping
# ---------------------------------------------------------------------------


def mhc_post_mapping_cuda(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Post-mapping: out = post * x + comb.T @ residual.

    Args:
        residual: [B, n, hidden_size] bf16
        x:        [B, hidden_size]    bf16
        post_mix: [B, n]             fp32
        comb_mix: [B, n, n]          fp32
        n:        number of hyper-connection heads

    Returns: [B, n, hidden_size] bf16.
    """
    residual = residual.contiguous()
    x = x.contiguous()
    post_mix = post_mix.to(torch.float32).contiguous()
    comb_mix = comb_mix.to(torch.float32).contiguous()

    B = residual.shape[0]
    hidden_size = residual.shape[2]

    out = torch.empty((B, n, hidden_size), dtype=torch.bfloat16, device=x.device)

    torch.ops.trtllm.mhc_post_mapping(
        residual,
        x,
        post_mix,
        comb_mix,
        out,
        B,
        hidden_size,
    )

    return out


# ---------------------------------------------------------------------------
# Python API — fused_hc (post_mapping(prev) + pre_mapping(cur))
# ---------------------------------------------------------------------------


_FUSED_HC_BACKEND_CODE = {
    "fused_half_mma": 0,  # 2-kernel tf32 tcgen05 (fused pmap_gemm + bigfuse)
    "fused_half_fma": 1,  # 2-kernel fp32 FMA ksplit (fused pmap_gemm + bigfuse)
    "fused_all_mma": 2,  # 1-kernel tf32 tcgen05 all-in-one (Path D)
    "fused_all_fma": 3,  # 1-kernel fp32 FMA all-in-one    (Path F)
}
_FUSED_HC_MMA_BLOCK_M = 64

# The SM100/tcgen05 MMA fused-HC C++ kernels are statically instantiated.
# FMA fused-HC paths use runtime hidden_size, but MMA paths must be explicitly
# compiled for each supported hidden size.
_FUSED_HC_MMA_SUPPORTED_HIDDEN_SIZES = {4096, 5120, 7168}


def _fused_hc_mma_ks_supported(hidden_size: int, ks: int) -> bool:
    """Mirror C++ isSupportedFhcMmaKS<Hidden, KS>().

    Phase 4 layer_input has a scalar-vec tail (H_VEC_END logic in
    fused_tf32_pmap_gemm.cuh) so `hidden % (warps_per_tok * warp * bf16_vec)
    == 0` is no longer required; only `hidden % bf16_vec == 0` plus an even
    split remain, except for the two measured H=7168 uneven split counts.
    """
    if hidden_size not in _FUSED_HC_MMA_SUPPORTED_HIDDEN_SIZES:
        return False

    block_k = 64
    bf16_vec = 8

    if hidden_size % block_k != 0:
        return False
    h_tiles = hidden_size // block_k
    if ks > h_tiles:
        return False
    even_split = h_tiles % ks == 0
    single_wave_split = hidden_size == 7168 and ks in (53, 106)
    if not (even_split or single_wave_split):
        return False
    return hidden_size % bf16_vec == 0


# Tactics supported by the half-fused FMA path in `mhcFusedHcFmaLaunch`
# (must stay in sync with the C++ pickFhcFma() table).
_FUSED_HC_HALF_FMA_TN_KS = (
    (1, 1),
    (1, 2),
    (1, 4),
    (1, 8),
    (2, 1),
    (2, 2),
    (2, 4),
    (2, 8),
    (3, 1),
    (3, 2),
    (3, 4),
    (4, 1),
    (4, 2),
    (6, 1),
    (8, 1),
    (12, 1),
    (24, 1),
)
# Tactics for the half-fused MMA path: (num_k_splits,). Matches Path D
# (pickFhcAllInOne) so the autotuner can compare half-fused vs all-in-one at
# the same ks across the full range. Includes high-KS divisors of HIDDEN/64
# for hidden=7168 (h_tiles=112): 7, 14, 28, 56, 112. _fused_hc_mma_ks_supported
# filters per (hidden, ks) — entries that don't divide h_tiles drop out.
# KS=53/106 are uneven splits: at H=7168 they give an exact single-wave grid on
# a 212-SM device for M=256/128. _fused_hc_target_mma_ks only offers them on
# SM107; main's ladder can never select them (see its docstring).
# 5/10/20/40/80 are the even splits of hidden 5120 (80 H tiles, DeepSeek-V4.1-Flash).
_FUSED_HC_HALF_MMA_KS = (1, 2, 4, 5, 7, 8, 10, 14, 16, 20, 28, 32, 40, 53, 56, 64, 80, 106, 112)
# Tactics for Path D (all-in-one MMA): (num_k_splits,). No bigfuse_bs — the
# bigfuse runs inline inside the single kernel and uses fixed parameters.
_FUSED_HC_ALL_MMA_KS = (1, 2, 4, 5, 7, 8, 10, 14, 16, 20, 28, 32, 40, 53, 56, 64, 80, 106, 112)
# Tactics for Path F (all-in-one FMA): (tile_n, num_k_splits, tile_m).
# Must stay in sync with the C++ pickFhcFmaAllInOne() table.
_FUSED_HC_ALL_FMA_TN_KS_TM = tuple(
    (tn, ks, tm)
    for tm in (1, 2, 4)
    for tn, ks in (
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (3, 1),
        (4, 1),
        (6, 1),
        (8, 1),
        (12, 1),
        (24, 1),
    )
)
# Shared BigFuse block-size options (same as pre_mapping autotuner).
_FUSED_HC_BIGFUSE_BS = _BIGFUSE_BLOCK_SIZE_OPTIONS
# On SM103 (B300/GB300) the small-M half-fused FMA candidates share one split count and one
# BigFuse block size per token bucket: 4 splits up to 4 tokens, 2 splits up to 32, block size 512.
# Both change the floating-point summation order (the K partition and the fused-norm reduction
# width), while the tile width only assigns output columns to CTAs and computes the same sums. The
# split counts are near-ties at these sizes, so leaving them all to the autotuner lets timing noise
# pick the numerics of small decode steps. The values are the autotuner's majority pick on B300;
# other GPUs keep every split count and block size.
#
# This fixes one choice only. Each tactic is reproducible on its own, but the autotuner still picks
# among tactics that sum in different orders:
#   - fused_all_fma at ks 1 or 2 (M <= 32), and off SM103 every half-FMA split count and block size;
#   - FMA or MMA at M == 32, and fused_half_mma or fused_all_mma (M >= 64);
#   - on SM107, the MMA split count in every M >= 32 bucket;
#   - the two BigFuse block sizes offered at M == 1024 and M >= 8192;
#   - in mhc_pre_mapping, FMA, DeepGEMM split-K or DeepGEMM without split, and the BigFuse block
#     size, in every token bucket.
# Separate tuning runs can settle any of these on different numerics.
_FUSED_HC_SMALL_M_HALF_FMA_BS = 512
# The tactic filters cap the CTA count in units of B200's 148 SMs, the same on every SKU; the SM107
# MMA candidates scale with the device's own SM count instead.
_B200_NUM_SMS = 148


def _fused_hc_small_m_half_fma_ks(M: int) -> int:
    """Split count of the pinned small-M half-fused FMA candidates for token bucket ``M <= 32``."""
    return 4 if M <= 4 else 2


def _fused_hc_pins_small_m_half_fma(device: torch.device) -> bool:
    """Whether the small-M half-fused FMA candidates are pinned on ``device`` (SM103 only)."""
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor) == (10, 3)


def _fused_hc_small_m_half_fma_tactics(
    M: int, n: int, pinned: bool
) -> list[tuple[str, int, int, int, int]]:
    """Half-fused FMA candidates for token bucket ``M <= 32``.

    Pinned, every candidate uses the bucket's split count and BigFuse block size, so they differ
    only in tile width and compute the same bits. Unpinned, every split count and block size is
    offered.
    """
    pinned_ks = _fused_hc_small_m_half_fma_ks(M) if pinned else None
    block_sizes = (_FUSED_HC_SMALL_M_HALF_FMA_BS,) if pinned else _FUSED_HC_BIGFUSE_BS
    tactics = []
    for tn, ks in _FUSED_HC_HALF_FMA_TN_KS:
        if pinned_ks is not None and ks != pinned_ks:
            continue
        if ks > 1 and M * (n * (2 + n) // tn) >= _B200_NUM_SMS * 2:
            continue
        for bs in block_sizes:
            tactics.append(("fused_half_fma", tn, ks, bs, 1))
    return tactics


def _fused_hc_mma_ks_options(hidden_size: int) -> tuple[int, ...]:
    return tuple(ks for ks in _FUSED_HC_HALF_MMA_KS if _fused_hc_mma_ks_supported(hidden_size, ks))


def _fused_hc_target_mma_ks(
    hidden_size: int, M: int, sm_count: int = 128, is_sm107: bool = False
) -> int | None:
    """Pick the measured splitK ridge for the MMA fused_hc paths.

    The pre-SM107 ladder is kept verbatim. Its reachable targets are
    ``128 // m_tiles``, none of which falls in [53, 55] or [106, 111], so the
    uneven split counts stay unreachable off SM107.
    """
    valid = _fused_hc_mma_ks_options(hidden_size)
    if not valid:
        return None
    m_tiles = max(1, (M + 63) // 64)
    if not is_sm107:
        target = max(1, 128 // m_tiles)
        candidates = tuple(ks for ks in valid if ks <= target)
        return candidates[-1] if candidates else valid[0]
    # Small/mid-M targets one full device wave; large prefill has enough work
    # per CTA to want roughly five. Pick the closest compiled split count, but
    # only among splits whose grid the caller will accept -- picking the nearest
    # split unconditionally can land just above the bound and leave the shape
    # with no tactic at all.
    max_ctas = sm_count * 5
    target_ctas = sm_count * (5 if M >= 8192 else 1)
    schedulable = tuple(ks for ks in valid if m_tiles * ks <= max_ctas)
    if not schedulable:
        return valid[0]
    return min(schedulable, key=lambda ks: (abs(m_tiles * ks - target_ctas), -ks))


def _fused_hc_mma_bigfuse_bs_options(M: int) -> tuple[int, ...]:
    # Historical sweeps: 512 wins through M=256, 256 wins at 512/2048/4096,
    # and M=1024 is split between 128 and 512 depending on hidden/mode.
    if M < 512:
        return (512,)
    if M == 1024:
        return (128, 512)
    if M >= 8192:
        return (128, 256)
    return (256,)


def _fused_hc_call(
    backend_code: int,
    tile_n: int,
    num_k_splits: int,
    bigfuse_bs: int,
    tile_m: int,
    x_prev,
    residual_prev,
    post_mix_prev,
    comb_mix_prev,
    w_t_cur,
    hc_scale_cur,
    hc_base_cur,
    residual_cur,
    post_mix_cur,
    comb_mix_cur,
    layer_input_cur,
    y_acc_ws,
    r_acc_ws,
    done_counter_ws,
    B: int,
    hidden_size: int,
    n: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    pre_mix_ext: torch.Tensor | None = None,
    pre_mix_out: torch.Tensor | None = None,
):
    torch.ops.trtllm.mhc_fused_hc(
        x_prev,
        residual_prev,
        post_mix_prev,
        comb_mix_prev,
        w_t_cur,
        hc_scale_cur,
        hc_base_cur,
        residual_cur,
        post_mix_cur,
        comb_mix_cur,
        layer_input_cur,
        y_acc_ws,
        r_acc_ws,
        done_counter_ws,
        B,
        hidden_size,
        n,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        backend_code,
        tile_n,
        num_k_splits,
        bigfuse_bs,
        tile_m,
        norm_weight,
        norm_eps,
        pre_mix_ext,
        pre_mix_out,
    )


def _fused_hc_mma_k_splits(M: int, num_k_splits: int, all_in_one: bool) -> int:
    """Split count the TF32 MMA fused-HC launchers run with (C++ ``mhcFusedHcMmaKSplits``).

    ``num_k_splits <= 0`` selects the launcher's built-in heuristic. The runner resolves the
    count here once, sizes the workspaces with it and passes it to the op, so the launch never
    depends on the C++ copy of the ladder; keep the two in sync for direct callers of the op,
    whose workspace check uses the C++ one.
    """
    if num_k_splits > 0:
        return num_k_splits
    if all_in_one:
        return 1
    for max_m, ks in ((512, 16), (1024, 8), (2048, 4), (4096, 2)):
        if M <= max_m:
            return ks
    return 1


def _alloc_fused_hc_scratch(
    backend: str,
    B: int,
    n: int,
    num_k_splits: int,
    tile_m: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate backend-specific scratch for one fused-HC invocation.

    The split-K backends other than Path F keep one GEMM partial per split
    ([ks, B, shape_n] / [ks, B]) and sum the splits in a fixed order, so their
    output does not depend on how the split CTAs were scheduled.
    """
    shape_n = n * (2 + n)

    if backend in ("fused_half_mma", "fused_all_mma"):
        num_splits = _fused_hc_mma_k_splits(B, num_k_splits, backend == "fused_all_mma")
    elif backend == "fused_half_fma":
        num_splits = max(num_k_splits, 1)
    else:
        num_splits = 1
    if num_splits > 1:
        y_acc_ws = torch.empty((num_splits, B, shape_n), dtype=torch.float32, device=device)
        r_acc_ws = torch.empty((num_splits, B), dtype=torch.float32, device=device)
    else:
        y_acc_ws = torch.empty((B, shape_n), dtype=torch.float32, device=device)
        r_acc_ws = torch.empty((B,), dtype=torch.float32, device=device)

    if backend == "fused_all_mma":
        num_done_counters = (B + _FUSED_HC_MMA_BLOCK_M - 1) // _FUSED_HC_MMA_BLOCK_M
    elif backend == "fused_all_fma":
        tokens_per_cta = max(1, tile_m)
        num_done_counters = (B + tokens_per_cta - 1) // tokens_per_cta
    else:
        # The half-fused backends do not consume this argument.
        num_done_counters = 1
    done_counter_ws = torch.empty((num_done_counters,), dtype=torch.int32, device=device)
    return y_acc_ws, r_acc_ws, done_counter_ws


# Fallback tactic: backend, tile_n, num_k_splits, bigfuse_bs, tile_m.
#
# The MMA (tcgen05) default takes ks from _fused_hc_mma_k_splits (the Python copy of the C++
# mhcFusedHcMmaKSplits ladder) and bs from the C++ selectBigFuseBS.
# That backend requires SM100+, so on pre-SM100 GPUs we fall back to the
# half-fused FMA path with an explicit ks=1 tactic that is valid everywhere.
_FUSED_HC_FALLBACK_TACTIC_MMA = ("fused_half_mma", 0, 0, 0, 1)
_FUSED_HC_FALLBACK_TACTIC_FMA = ("fused_half_fma", 2, 1, 256, 1)


def _get_fused_hc_fallback_tactic(hidden_size: int | None = None, num_tokens: int = 0):
    mma_ok = _fused_hc_mma_supported()
    if hidden_size is not None:
        mma_ok = mma_ok and hidden_size in _FUSED_HC_MMA_SUPPORTED_HIDDEN_SIZES
    if mma_ok:
        return _FUSED_HC_FALLBACK_TACTIC_MMA
    # Token counts above the tuned buckets (prefill chunks past
    # _MHC_FINE_GRAINED_TUNING_LIMIT) land here; the FMA GEMM is several times
    # slower than DeepGEMM's TF32 GEMM there.
    if num_tokens > 32 and _get_dg_fn() is not None:
        return ("split_dg", 0, 1 if num_tokens >= 4096 else _DG_NUM_SPLITS, 256, 1)
    return _FUSED_HC_FALLBACK_TACTIC_FMA


class MhcFusedHcRunner(TunableRunner):
    """Profiles the full mhc_fused_hc pipeline (pmap+GEMM+bigfuse + residual out).

    Tactic format: (backend, tile_n, num_k_splits, bigfuse_bs, tile_m)
        backend:       "fused_half_mma" | "fused_half_fma" |
                       "fused_all_mma"  | "fused_all_fma"
        tile_n:        FMA N-tile size (*_fma only; 0 for *_mma)
        num_k_splits:  HIDDEN-axis split (all backends)
        bigfuse_bs:    BigFuse CTA BLOCK_SIZE {128, 256, 512} (fused_half_* only;
                       fused_all_* runs bigfuse inline so this is 0)
        tile_m:        M tokens per CTA (fused_all_fma only; 1 otherwise)

    Backend selection strategy (M-bucketed):
        M <= 32:   prefer "fused_all_fma" (Path F) — single-kernel FMA wins
                   when MMA can't saturate its pipe.
        M >= 64:   prefer "fused_all_mma" (Path D) — single-kernel TF32 MMA
                   wins once M fills at least one BLOCK_M=64 tile.
        In-between: autotuner chooses between all four backends.

    Fallback (-1): delegates to the C++ heuristic (fused_half_mma + auto ks
    + auto bs).
    """

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,  # x_prev [B, hidden]
                dim_idx=0,
                gen_tuning_buckets=_mhc_gen_tuning_buckets,
                map_to_tuning_buckets=_mhc_map_to_tuning_bucket,
            ),
        ),
        constraint_specs=(
            # residual_prev (input[1]) dim 0 = M
            ConstraintSpec(input_idx=1, dim_idx=0, infer_shape=lambda shapes: shapes[0][0]),
            # post_mix_prev (input[2]) dim 0 = M
            ConstraintSpec(input_idx=2, dim_idx=0, infer_shape=lambda shapes: shapes[0][0]),
            # comb_mix_prev (input[3]) dim 0 = M
            ConstraintSpec(input_idx=3, dim_idx=0, infer_shape=lambda shapes: shapes[0][0]),
        ),
        # TP peers consume replicated residual streams and must use the same reduction order.
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def __init__(
        self,
        n: int,
        hidden_size: int,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
    ):
        self.n = n
        self.hidden_size = hidden_size
        self.rms_eps = rms_eps
        self.hc_pre_eps = hc_pre_eps
        self.hc_sinkhorn_eps = hc_sinkhorn_eps
        self.hc_post_mult_value = hc_post_mult_value
        self.sinkhorn_repeat = sinkhorn_repeat

    def unique_id(self):
        return (self.n, self.hidden_size, self.tuning_config.distributed_tuning_strategy.value)

    def get_valid_tactics(self, inputs, profile: OptimizationProfile, **kwargs):
        M = inputs[0].shape[0]
        tactics = []
        seen = set()

        def add(tactic):
            if tactic not in seen:
                seen.add(tactic)
                tactics.append(tactic)

        # FMA variants only win at very small M. For M > 32, keep autotuning
        # to MMA-only choices and avoid spending time on FMA tactics that do
        # not win in the measured H=4096/7168 sweeps.
        # The MMA (tcgen05) paths require SM100+. On older archs only the FMA
        # paths are compilable/runnable, so we simply never emit MMA tactics.
        mma_ks = _fused_hc_mma_ks_options(self.hidden_size)
        mma_ok = _fused_hc_mma_supported() and bool(mma_ks)

        if M <= 32:
            for tn, ks, tm in _FUSED_HC_ALL_FMA_TN_KS_TM:
                # Skip grids that wildly oversubscribe SMs.
                m_batches = (M + tm - 1) // tm
                if m_batches * (self.n * (2 + self.n) // tn) * ks > _B200_NUM_SMS * 4:
                    continue
                add(("fused_all_fma", tn, ks, 0, tm))
            pinned = _fused_hc_pins_small_m_half_fma(inputs[0].device)
            for tactic in _fused_hc_small_m_half_fma_tactics(M, self.n, pinned):
                add(tactic)

        if mma_ok and M >= 32:
            props = torch.cuda.get_device_properties(inputs[0].device)
            is_sm107 = (props.major, props.minor) == (10, 7)
            ks = _fused_hc_target_mma_ks(self.hidden_size, M, props.multi_processor_count, is_sm107)
            if ks is not None:
                m_tiles = (M + 63) // 64
                max_grid_ctas = props.multi_processor_count * 5 if is_sm107 else _B200_NUM_SMS * 4
                # The wave-count heuristic goes first; on SM107 every other schedulable
                # split count follows so the autotuner measures instead of guessing (at
                # hidden 5120 the heuristic's pick is 9-12% off the best one at 1k-4k
                # tokens). Pre-SM107 keeps its measured single-candidate ladder.
                candidates = [ks]
                if is_sm107:
                    candidates += [
                        k
                        for k in _fused_hc_mma_ks_options(self.hidden_size)
                        if k != ks and m_tiles * k <= max_grid_ctas
                    ]
                for k in candidates:
                    if m_tiles * k > max_grid_ctas:
                        continue
                    for bs in _fused_hc_mma_bigfuse_bs_options(M):
                        add(("fused_half_mma", 0, k, bs, 1))
                    if M >= 64 and k in _FUSED_HC_ALL_MMA_KS:
                        add(("fused_all_mma", 0, k, 0, 1))

        if not mma_ok and M > 32:
            # Pre-SM100 fallback: keep one supported half-FMA ladder.
            bs = 512 if M < 512 else 256
            for tn, ks in _FUSED_HC_HALF_FMA_TN_KS:
                if ks == 1:
                    add(("fused_half_fma", tn, ks, bs, 1))
            # Without tcgen05, large M runs the boundary unfused: post_mapping,
            # then the DeepGEMM TF32 GEMM + sqrsum (SM90 tensor cores) and
            # big_fuse. num_k_splits carries the DeepGEMM split-K count.
            if _get_dg_fn() is not None:
                for splits in (1, _DG_NUM_SPLITS):
                    for bs in _FUSED_HC_BIGFUSE_BS:
                        add(("split_dg", 0, splits, bs, 1))

        return tactics

    def forward(self, inputs, *, tactic=-1, **kwargs):
        (
            x_prev,
            residual_prev,
            post_mix_prev,
            comb_mix_prev,
            w_t_cur,
            hc_scale_cur,
            hc_base_cur,
        ) = inputs

        x_prev = x_prev.contiguous()
        residual_prev = residual_prev.contiguous()
        post_mix_prev = post_mix_prev.to(torch.float32).contiguous()
        comb_mix_prev = comb_mix_prev.to(torch.float32).contiguous()
        w_t_cur = w_t_cur.to(torch.float32).contiguous()
        hc_scale_cur = hc_scale_cur.to(torch.float32).contiguous()
        hc_base_cur = hc_base_cur.to(torch.float32).contiguous()

        pre_mix_ext = kwargs.get("pre_mix_ext")
        if tactic == -1:
            tactic = _get_fused_hc_fallback_tactic(self.hidden_size, residual_prev.shape[0])
        backend, tile_n, num_k_splits, bigfuse_bs, tile_m = tactic

        # Fused next-layer RMSNorm on layer_input. All four backends support
        # it (Path B/E inside mhcBigFuseKernel, Path D/F inside the all-in-one
        # Phase 4 epilogue); get_valid_tactics returns all backends regardless
        # of norm_weight.
        norm_weight = kwargs.get("norm_weight")
        norm_eps = float(kwargs.get("norm_eps", 0.0))
        if norm_weight is not None and norm_weight.dtype != torch.bfloat16:
            norm_weight = norm_weight.to(torch.bfloat16)
        if norm_weight is not None and not norm_weight.is_contiguous():
            norm_weight = norm_weight.contiguous()

        if backend == "split_dg":
            return self._forward_split_dg(
                x_prev,
                residual_prev,
                post_mix_prev,
                comb_mix_prev,
                w_t_cur,
                hc_scale_cur,
                hc_base_cur,
                num_k_splits,
                bigfuse_bs,
                norm_weight,
                norm_eps,
                pre_mix_ext,
            )
        backend_code = _FUSED_HC_BACKEND_CODE[backend]

        B = residual_prev.shape[0]
        residual_cur = torch.empty_like(residual_prev)
        post_mix_cur = torch.empty((B, self.n), dtype=torch.float32, device=x_prev.device)
        comb_mix_cur = torch.empty((B, self.n * self.n), dtype=torch.float32, device=x_prev.device)
        layer_input_cur = torch.empty_like(x_prev)
        pre_mix_out = None
        if pre_mix_ext is not None:
            if pre_mix_ext.numel() != B * self.n:
                # Autotuner bucket profiling (see MhcPreMappingRunner.forward).
                pre_mix_ext = torch.ones((B, self.n), dtype=torch.float32, device=x_prev.device)
            pre_mix_ext = pre_mix_ext.reshape(B, self.n).to(torch.float32).contiguous()
            pre_mix_out = torch.empty((B, self.n), dtype=torch.float32, device=x_prev.device)
        if backend in ("fused_half_mma", "fused_all_mma"):
            # Resolve the split count once, so the scratch below and the launcher use the same one.
            num_k_splits = _fused_hc_mma_k_splits(B, num_k_splits, backend == "fused_all_mma")
        y_acc_ws, r_acc_ws, done_counter_ws = _alloc_fused_hc_scratch(
            backend=backend,
            B=B,
            n=self.n,
            num_k_splits=num_k_splits,
            tile_m=tile_m,
            device=x_prev.device,
        )

        _fused_hc_call(
            backend_code,
            tile_n,
            num_k_splits,
            bigfuse_bs,
            tile_m,
            x_prev,
            residual_prev,
            post_mix_prev,
            comb_mix_prev,
            w_t_cur,
            hc_scale_cur,
            hc_base_cur,
            residual_cur,
            post_mix_cur,
            comb_mix_cur,
            layer_input_cur,
            y_acc_ws,
            r_acc_ws,
            done_counter_ws,
            B,
            self.hidden_size,
            self.n,
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix_ext,
            pre_mix_out=pre_mix_out,
        )
        if pre_mix_out is not None:
            return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur, pre_mix_out
        return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur

    def _forward_split_dg(
        self,
        x_prev,
        residual_prev,
        post_mix_prev,
        comb_mix_prev,
        w_t_cur,
        hc_scale_cur,
        hc_base_cur,
        num_splits,
        bigfuse_bs,
        norm_weight,
        norm_eps,
        pre_mix_ext,
    ):
        """post_mapping, then pre_mapping's DeepGEMM GEMM + sqrsum and big_fuse."""
        n, hidden = self.n, self.hidden_size
        B = residual_prev.shape[0]
        pre_mix_out = None
        if pre_mix_ext is not None:
            if pre_mix_ext.numel() != B * n:
                # Autotuner bucket profiling (see MhcPreMappingRunner.forward).
                pre_mix_ext = torch.ones((B, n), dtype=torch.float32, device=x_prev.device)
            pre_mix_ext = pre_mix_ext.reshape(B, n).to(torch.float32).contiguous()
            pre_mix_out = torch.empty((B, n), dtype=torch.float32, device=x_prev.device)
        K = n * hidden
        residual_cur = mhc_post_mapping_cuda(
            residual_prev.view(B, n, hidden),
            x_prev,
            post_mix_prev.view(B, n),
            comb_mix_prev.view(B, n, n),
            n,
        )
        y_acc, r_acc, num_splits = mhc_gemm_rms_dg_cuda(
            residual_cur.view(B, K), w_t_cur, B, w_t_cur.shape[0], K, num_splits=num_splits
        )
        post_mix_cur = torch.empty((B, n), dtype=torch.float32, device=x_prev.device)
        comb_mix_cur = torch.empty((B, n * n), dtype=torch.float32, device=x_prev.device)
        layer_input_cur = torch.empty_like(x_prev)
        mhc_big_fuse_cuda(
            y_acc,
            r_acc,
            residual_cur,
            hc_scale_cur,
            hc_base_cur,
            post_mix_cur,
            comb_mix_cur,
            layer_input_cur,
            B,
            K,
            hidden,
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
            num_splits=num_splits,
            block_size=bigfuse_bs,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix_ext,
            pre_mix_out=pre_mix_out,
        )
        residual_cur = residual_cur.view(B, n, hidden)
        if pre_mix_out is not None:
            return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur, pre_mix_out
        return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur


# Process-wide runner cache keyed on the mHC configuration. Avoids recreating
# a MhcFusedHcRunner on every call.
_fused_hc_runner_cache: dict = {}


def _get_fused_hc_runner(
    n: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> "MhcFusedHcRunner":
    key = (
        n,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    runner = _fused_hc_runner_cache.get(key)
    if runner is None:
        runner = MhcFusedHcRunner(
            n=n,
            hidden_size=hidden_size,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
        )
        _fused_hc_runner_cache[key] = runner
    return runner


def mhc_fused_hc(
    x_prev: torch.Tensor,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    w_t_cur: torch.Tensor,
    hc_scale_cur: torch.Tensor,
    hc_base_cur: torch.Tensor,
    n: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    pre_mix_ext: torch.Tensor | None = None,
    deterministic: bool = False,
    mxfp8: bool = False,
    skip_bf16: bool = False,
):
    """Fuse the previous block's post_mapping with the current block's pre_mapping.

    ``pre_mix_ext`` (lagged / V4.1 mode): collapse ``residual_cur`` with this pre-mix instead of
    the one derived from ``residual_cur`` itself, and return the latter as a fifth output. Every
    backend carries it as a template variant, so the tactic space is unchanged.

    ``deterministic``: the outputs repeat bitwise from launch to launch and agree on every rank
    that computes the same boundary (tensor-parallel replicas of the residual stream). The fused
    backends below reduce their split-K GEMM with FP32 atomics, whose order varies between
    launches. Boundaries ``mega_mhc`` can take then run it at every size, which is
    deterministic; the others run :func:`mhc_post_mapping_cuda` followed by
    :func:`mhc_pre_mapping_fused`: every pre-mapping tactic is deterministic, and its tuning
    strategy gives every rank the same tactic.

    The autotuner chooses between four backends:
      * "fused_half_mma" — 2-kernel tcgen05 TF32 pmap+GEMM (per-split partials) + bigfuse.
      * "fused_half_fma" — 2-kernel pmap inline + FMA GEMM + sqrsum + bigfuse.
      * "fused_all_mma"  — 1-kernel TF32 tcgen05 all-in-one (Path D).
      * "fused_all_fma"  — 1-kernel FMA all-in-one (Path F).

    If ``norm_weight`` is provided, the next-layer RMSNorm is folded into the
    layer_input epilogue:
      layer_input_cur[t, h] = bf16(li[t,h] * rsqrt(mean(li²)+norm_eps)
                                   * norm_weight[h]).
    All four backends support the fused norm: Path B/E inside mhcBigFuseKernel
    Phase 2, Path D/F inside the all-in-one Phase 4 epilogue. The autotuner
    explores the full tactic space regardless of ``norm_weight``.

    V4.1 boundaries of at least 1024 tokens (of any size with ``deterministic``) with a folded
    RMSNorm and a hidden size of at most 5120 run DeepGEMM's ``mega_mhc`` on SM100, SM103 and SM107
    instead: one launch with the same math. Its split-K count follows the token count (DeepGEMM fits
    the split tasks to whole waves of SMs), so a token's result can change in the last bits with its
    batch size; a given size repeats bitwise. It allocates per-stream split barriers on its first
    launch, which graph capture forbids, so the first eager launch also runs once on
    ``torch.cuda.graph``'s default capture stream, creating that stream when no graph has yet. A
    capture on another stream takes it once an eager launch ran on that stream (as a pass graph's
    warm runs do), else keeps the backends above. The barriers carry the launch's grid id, so a
    captured launch re-initializes them on every replay.

    With ``FORCE_DETERMINISTIC=1`` or ``FORCE_MHC_KERNEL_DETERMINISTIC=1`` every boundary runs one
    fixed FMA tactic instead, whose result for a token does not depend on its batch.

    Returns:
        residual_cur:      [B, n, hidden] bf16 (new residual, input to the next post_mapping)
        post_mix_cur:      [B, n]         fp32
        comb_mix_cur:      [B, n*n]       fp32
        layer_input_cur:   [B, hidden]    bf16 (input to this block's attn/MoE;
                                                RMSNorm-normalized when norm_weight is given)
    ``mxfp8`` appends ``layer_input_cur`` as ``torch.ops.trtllm.mxfp8_quantize(layer_input_cur,
    True)`` returns it when ``mega_mhc`` ran and writes swizzled scales, else None.
    When ``skip_bf16`` is set (requires ``mxfp8=True``), ``mega_mhc`` omits writing the BF16
    ``layer_input_cur`` (returning ``x_prev`` as a placeholder) so callers must read only the
    quantized MXFP8 output.
    """
    if skip_bf16 and not mxfp8:
        raise ValueError("mhc_fused_hc_cuda: skip_bf16=True requires mxfp8=True")
    force_deterministic = _force_mhc_deterministic()
    if (
        not force_deterministic
        and pre_mix_ext is not None
        and norm_weight is not None
        and n == 4
        and hidden_size % 1024 == 0
        and hidden_size <= _MEGA_MHC_MAX_HIDDEN
        and (1 if deterministic else 1024) <= residual_prev.shape[0] <= 1 << 20
        and get_sm_version() in (100, 103, 107)
        and not AutoTuner.get().is_tuning_mode
        and (
            not torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream in _MEGA_MHC_CAPTURE_STREAMS
        )
        and _get_mega_mhc() is not None
    ):
        B = residual_prev.shape[0]
        dev = x_prev.device
        residual_cur = torch.empty_like(residual_prev)
        post_mix_cur = torch.empty((B, n), dtype=torch.float32, device=dev)
        comb_mix_cur = torch.empty((B, n * n), dtype=torch.float32, device=dev)
        pre_mix_out = torch.empty((B, n), dtype=torch.float32, device=dev)
        omit_bf16 = bool(skip_bf16 and mxfp8)
        layer_input_cur = x_prev if omit_bf16 else torch.empty_like(x_prev)
        layer_input_mxfp8 = None
        fp8_outputs = {}
        if mxfp8:
            sf_row_bytes = hidden_size // 32
            values = torch.empty_like(x_prev, dtype=torch.float8_e4m3fn)
            scales = torch.empty(-(-B // 128) * 128 * sf_row_bytes, dtype=torch.uint8, device=dev)
            if B % 128:
                # The kernel leaves the padding rows of the last 128-row tile; their scales are 0.
                scales[B // 128 * 128 * sf_row_bytes :].zero_()
            layer_input_mxfp8 = values, scales
            fp8_outputs = dict(y_fp8=values, y_tiled_sf=scales)

        def launch():
            _get_mega_mhc()(
                x=x_prev,
                residual=residual_prev,
                shifted_prev_mix=pre_mix_ext.contiguous().view(B, n, 1),
                post_mix=post_mix_prev.contiguous().view(B, n, 1),
                comb_res_mix=comb_mix_prev.contiguous().view(B, n, n),
                fn=w_t_cur,
                mix_scales=hc_scale_cur,
                mix_bases=hc_base_cur,
                hc_mult=n,
                hc_norm_eps=rms_eps,
                hc_pre_eps=hc_pre_eps,
                hc_post_scale=hc_post_mult_value,
                sinkhorn_eps=hc_sinkhorn_eps,
                num_sinkhorn_iters=sinkhorn_repeat,
                rmsnorm_weight=norm_weight,
                rmsnorm_eps=norm_eps,
                rmsnorm_scale=1.0,
                new_residual=residual_cur,
                new_prev_mix=pre_mix_out.view(B, n, 1),
                new_post_mix=post_mix_cur.view(B, n, 1),
                new_comb_res_mix=comb_mix_cur.view(B, n, n),
                y_bf16=None if omit_bf16 else layer_input_cur,
                **fp8_outputs,
            )

        launch()
        if not torch.cuda.is_current_stream_capturing():
            _MEGA_MHC_CAPTURE_STREAMS.add(torch.cuda.current_stream().cuda_stream)
            if torch.cuda.graph.default_capture_stream is None:
                # PyTorch creates its capture stream at the first graph; create it here so
                # the barriers are on it before any capture.
                torch.cuda.graph.default_capture_stream = torch.cuda.Stream(device=x_prev.device)
        capture_stream = torch.cuda.graph.default_capture_stream
        if (
            capture_stream is not None
            and capture_stream.cuda_stream not in _MEGA_MHC_CAPTURE_STREAMS
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Recomputing the same outputs there allocates the barriers outside any graph.
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                launch()
            torch.cuda.current_stream().wait_stream(capture_stream)
            _MEGA_MHC_CAPTURE_STREAMS.add(capture_stream.cuda_stream)
        outputs = residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur, pre_mix_out
        return (*outputs, layer_input_mxfp8) if mxfp8 else outputs

    if deterministic and not force_deterministic:
        residual_cur = mhc_post_mapping_cuda(
            residual_prev, x_prev, post_mix_prev.reshape(-1, n), comb_mix_prev.reshape(-1, n, n), n
        )
        B = residual_cur.shape[0]
        outputs = (
            residual_cur,
            *mhc_pre_mapping_fused(
                residual_cur.view(B, n * hidden_size),
                w_t_cur,
                residual_cur,
                n,
                hc_scale_cur,
                hc_base_cur,
                hidden_size,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                pre_mix_ext=pre_mix_ext,
            ),
        )
        return (*outputs, None) if mxfp8 else outputs

    runner = _get_fused_hc_runner(
        n=n,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
    )

    if force_deterministic:
        # This fixed FMA tactic has no cross-CTA floating-point atomics and
        # uses the same reduction order for context and generation shapes.
        # Bypass tuning so a cached tactic cannot change the reduction order.
        best_tactic = _FUSED_HC_FALLBACK_TACTIC_FMA
    else:
        tuner = AutoTuner.get()
        _, best_tactic = tuner.choose_one(
            "trtllm::mhc_fused_hc",
            [runner],
            MhcFusedHcRunner.tuning_config,
            [
                x_prev,
                residual_prev,
                post_mix_prev,
                comb_mix_prev,
                w_t_cur,
                hc_scale_cur,
                hc_base_cur,
            ],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix_ext,
        )

    outputs = runner(
        inputs=[
            x_prev,
            residual_prev,
            post_mix_prev,
            comb_mix_prev,
            w_t_cur,
            hc_scale_cur,
            hc_base_cur,
        ],
        tactic=best_tactic,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        pre_mix_ext=pre_mix_ext,
    )
    return (*outputs, None) if mxfp8 else outputs


# ---------------------------------------------------------------------------
# Python API — HCHead
# ---------------------------------------------------------------------------


def mhc_hc_head_cuda(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    mult: int,
    hidden_size: int,
    norm_eps: float = 1e-5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """HCHead forward: RMS-normed GEMM -> sigmoid -> weighted sum.

    Args:
        x:           [M, mult, hidden_size] bf16 input
        fn:          [mult, K] fp32 weight (K = mult * hidden_size)
        scale:       [1] fp32
        base:        [mult] fp32
        mult:        number of hyper-connection heads (typically 4)
        hidden_size: per-head dimension
        norm_eps:    RMS norm epsilon
        eps:         sigmoid offset epsilon

    Returns: [M, hidden_size] bf16
    """
    M = x.shape[0]
    K = mult * hidden_size

    x_flat = x.reshape(M, K).contiguous()
    fn_t = fn.to(torch.float32).contiguous()
    scale = scale.to(torch.float32).contiguous()
    base = base.to(torch.float32).contiguous()

    mixes, sqrsum = mhc_gemm_rms_fma_cuda(
        x_flat,
        None,
        M,
        mult,
        K,
        w_t=fn_t,
    )

    out = torch.empty((M, hidden_size), dtype=torch.bfloat16, device=x.device)

    torch.ops.trtllm.mhc_hc_head_apply(
        mixes,
        sqrsum,
        x.reshape(M, mult, hidden_size).contiguous(),
        out,
        scale,
        base,
        M,
        mult,
        hidden_size,
        K,
        float(norm_eps),
        float(eps),
    )

    return out
