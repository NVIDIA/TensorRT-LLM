# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 full-TP shared expert with BF16 activations and block-scaled E4M3 weights."""

from typing import Any

import torch

from ...autotuner import (
    AutoTuner,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)

# Match sm103LowMMoe.h and the template dispatch in sm103FastSharedFc2.cu.
_HIDDEN = 5120
_FC1_MAX_ROWS = 8
_FC2_MAX_ROWS = 48
_FC2_WIDTHS = (320, 576, 640)
_FC2_CTAS = (20, 32, 40, 80, 160)
# Match the CuTe producer's row buckets above one tile during warmup and capture.
_SHARED_FC2_BUCKETS = (1, 2, 4, 6, _FC1_MAX_ROWS, 16, 32, _FC2_MAX_ROWS)
# Reuse the autotuner's per-device flush buffer for cold-L2 decode GEMMs.
_COLD_L2_FLUSH_BYTES = 256 << 20


def _sm103_shared_inputs_supported(
    x: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor, limit: float
) -> bool:
    from ..fused_moe.trtllm_gen.decode_moe import sm103_lowm_moe_supported

    return (
        x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == _HIDDEN
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and 0 < limit < float("inf")
        and sm103_lowm_moe_supported(x.device)
        and w13.ndim == 2
        and w13.shape[1] == _HIDDEN
        and w13.shape[0] % 16 == 0
        and w13.dtype == torch.float8_e4m3fn
        and w13.is_contiguous()
        and w13.data_ptr() % 16 == 0
        and s13.dtype == torch.uint8
        and s13.is_contiguous()
        and s13.shape == (w13.shape[0], _HIDDEN // 32)
        and x.device == w13.device == s13.device
    )


def _sm103_shared_fc2_supported(
    rows: int, w13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor
) -> bool:
    k = w13.shape[0] // 2
    return (
        rows <= _FC2_MAX_ROWS
        and k in _FC2_WIDTHS
        and w2.shape == (_HIDDEN, k)
        and w2.dtype == torch.float8_e4m3fn
        and w2.is_contiguous()
        and w2.data_ptr() % 16 == 0
        and s2.shape == (_HIDDEN, k // 32)
        and s2.dtype == torch.uint8
        and s2.is_contiguous()
        and w13.device == w2.device == s2.device
        and hasattr(torch.ops.trtllm, "sm103_fast_shared_fc2_ab")
    )


def _sm103_shared_fc1(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    limit: float,
    pdl: bool,
    release_before_wait: bool,
) -> torch.Tensor:
    hidden = x.new_empty((x.shape[0], w13.shape[0] // 2))
    fc1 = torch.ops.trtllm.sm103_fast_shared_fc1_swiglu
    if release_before_wait:
        fc1(x, w13.view(torch.uint8), s13, limit, hidden, enable_pdl=pdl, release_before_wait=True)
    else:
        # FC1-only binaries expose the original schema without release_before_wait.
        fc1(x, w13.view(torch.uint8), s13, limit, hidden, enable_pdl=pdl)
    return hidden


class SharedFc2FastCtasRunner(TunableRunner):
    """Time the shared-expert pair so FC2 weight prefetch overlaps the actual FC1.

    Tactics encode (FC2 CTAs, release_before_wait). Zero CTAs select CuTe.
    A cache miss (-1) selects the native grid only for a single row tile.

    Args:
        limit: Positive SwiGLU clamp.
        native_fc1: Use the SM103 producer for up to eight rows.
        pdl: Enable programmatic dependent launch and tune both release orders.
    """

    op_name = "trtllm::dsv4_shared_fc2_fast_ctas"
    primes_cached_tactics = True
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_SHARED_FC2_BUCKETS,
                map_to_tuning_buckets=lambda m: next(b for b in _SHARED_FC2_BUCKETS if b >= m),
            ),
        ),
        use_cuda_graph=True,
        cold_l2_flush_bytes=_COLD_L2_FLUSH_BYTES,
        # Eligibility is rank-local. Callers must set RuntimeHooks.merge_tuned_tactics_across_ranks.
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )

    def __init__(self, limit: float, native_fc1: bool, pdl: bool) -> None:
        self.limit = limit
        self.native_fc1 = native_fc1
        self.pdl = pdl

    def unique_id(self) -> tuple:
        return self.limit, self.native_fc1, self.pdl

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[tuple[int, bool]]:
        x, w13, s13, w2, s2 = inputs
        if not (
            _sm103_shared_inputs_supported(x, w13, s13, self.limit)
            and _sm103_shared_fc2_supported(x.shape[0], w13, w2, s2)
        ):
            return []
        # Zero keeps the CuTe down projection in the race.
        return [
            (ctas, release_before_wait)
            for ctas in (0, *_FC2_CTAS)
            for release_before_wait in ((False, True) if self.pdl else (False,))
        ]

    def forward(self, inputs: list[torch.Tensor], *, tactic: Any = -1, **kwargs) -> torch.Tensor:
        from ...modules.low_m_gemm import mxfp8_lowm_linear

        x, w13, s13, w2, s2 = inputs
        if tactic == -1:
            # One token tile can hide the FC2 weight loads under FC1. For multiple
            # tiles keep the CuTe projection until the tuner finds a faster grid.
            ctas, release_before_wait = (
                (80, self.pdl) if x.shape[0] <= _FC1_MAX_ROWS else (0, False)
            )
        else:
            ctas, release_before_wait = tactic
        if self.native_fc1 and x.shape[0] <= _FC1_MAX_ROWS:
            hidden = _sm103_shared_fc1(x, w13, s13, self.limit, self.pdl, release_before_wait)
        else:
            hidden = mxfp8_lowm_linear(
                x, w13, s13, swiglu_out_limit=self.limit, release_after_wait=not release_before_wait
            )
            assert isinstance(hidden, torch.Tensor)
        if ctas == 0:
            out = mxfp8_lowm_linear(hidden, w2, s2)
            assert isinstance(out, torch.Tensor)
            return out
        return torch.ops.trtllm.sm103_fast_shared_fc2_ab(hidden, w2, s2, ctas, self.pdl)


def run_sm103_shared_expert(
    x: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    limit: float,
    *,
    native_fc1: bool,
    tune_fc2: bool,
) -> torch.Tensor | None:
    """Try the SM103 pair or the original FC1-only path. Return None for unsupported inputs.

    Args:
        x: BF16 token rows.
        weights: Local gate/up and down weights, each followed by its linear scales.
        limit: Positive SwiGLU clamp.
        native_fc1: Enable the native gate/up projection.
        tune_fc2: Profile the pair during autotuning and use its cached tactic during decode.
    """
    from ...flashinfer_utils import get_env_enable_pdl
    from ...modules.low_m_gemm import mxfp8_lowm_linear

    w13, s13, w2, s2 = weights
    if native_fc1 and not hasattr(torch.ops.trtllm, "sm103_fast_shared_fc1_swiglu"):
        return None
    if not _sm103_shared_inputs_supported(x, w13, s13, limit):
        return None
    pdl = get_env_enable_pdl()
    if tune_fc2 and _sm103_shared_fc2_supported(x.shape[0], w13, w2, s2):
        runner = SharedFc2FastCtasRunner(limit, native_fc1, pdl)
        inputs = [x, *weights]
        tuner = AutoTuner.get()
        # Profiling captures its own graphs. Avoid nesting that capture inside another graph.
        if tuner.is_tuning_mode and torch.cuda.is_current_stream_capturing():
            return runner.forward(inputs)
        _, tactic = tuner.choose_one(runner.op_name, [runner], runner.tuning_config, inputs)
        return runner.forward(inputs, tactic=tactic)
    if native_fc1 and x.shape[0] <= _FC1_MAX_ROWS:
        hidden = _sm103_shared_fc1(x, w13, s13, limit, pdl, release_before_wait=False)
        out = mxfp8_lowm_linear(hidden, w2, s2)
        assert isinstance(out, torch.Tensor)
        return out
    return None
