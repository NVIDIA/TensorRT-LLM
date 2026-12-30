# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared SM100/SM103/SM107 block-scaled tcgen05 helpers for Nemotron Shortcut CuTe DSL ops."""

from __future__ import annotations

import os
from typing import Tuple

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import tcgen05

from .dense.ptx_math import ENABLE_PDL as _ENABLE_PDL

try:
    import cutlass.utils.rubin_helpers as sm107_utils
    from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp

    HAS_SM107_HELPERS = True
except ImportError:
    sm107_utils = None
    CollectorOp = None
    HAS_SM107_HELPERS = False

try:
    import flashinfer as _flashinfer
except ImportError:
    _flashinfer = None

try:
    from . import rubin_die_locality as _die_loc
except ImportError:
    _die_loc = None

# Diagnostic A/B switches (defaults tuned on SM107): select NVFP4/FP8 backends, autotuning, and dual-die placement.
_RUBIN_CUDNN_EAGER = os.environ.get("TLLM_SHORTCUT_RUBIN_CUDNN_EAGER", "0") == "1"
_RUBIN_CUTE_DSL_FP4 = (
    os.environ.get("TLLM_SHORTCUT_RUBIN_CUTE_DSL_FP4", "1") == "1"
    and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
)
_RUBIN_CUTE_DSL_TACTICS = os.environ.get("TLLM_SHORTCUT_RUBIN_CUTE_DSL_TACTICS", "1") == "1"
_RUBIN_CUDNN_FP4 = os.environ.get("TLLM_SHORTCUT_RUBIN_CUDNN_FP4", "1") == "1"
_RUBIN_CUTLASS_FP4 = os.environ.get("TLLM_SHORTCUT_RUBIN_CUTLASS_FP4", "0") == "1"
_RUBIN_CUDNN_FP4_MIN_M = int(os.environ.get("TLLM_SHORTCUT_RUBIN_CUDNN_FP4_MIN_M", "24"))
_SM107_FP8_AUTOTUNE = os.environ.get("TLLM_SHORTCUT_SM107_FP8_AUTOTUNE", "1") == "1"
_SM107_NVFP4_AUTOTUNE = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_AUTOTUNE", "1") == "1"
_SM107_FI_AUTOTUNE = int(os.environ.get("TLLM_SHORTCUT_SM107_FI_AUTOTUNE", "0"))
_RUBIN_DIE_LOCAL = os.environ.get("TLLM_SHORTCUT_RUBIN_DIE_LOCAL", "1") == "1"
_SM107_LMHEAD_PAD48 = os.environ.get("TLLM_SHORTCUT_SM107_LMHEAD_PAD48", "1") == "1"
_CUTE_DSL_FP4_FAILED: set[tuple[int, int, int, torch.dtype]] = set()
_CUDNN_FP4_FAILED: set[tuple[int, int, int, torch.dtype]] = set()
_CUDNN_FP4_WARMED: set[tuple[int, int, int, int]] = set()
_CUTE_DSL_FP4_WARMED: set[tuple[int, int, int, int, int]] = set()

_DIE_MASKS: dict[int, torch.Tensor | None] = {}
_DIE_INFO: dict[int, tuple[torch.Tensor, int] | None] = {}
_SM107_PAD48_BUFS: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_SM107_FI_DIRECT_STATE: dict[int, tuple | None] = {}
_SM107_FI_SIDE_STREAMS: dict[int, set[int]] = {}
_SM107_FI_TACTIC_VALID: dict[tuple[int, int, int, int, int], bool] = {}


def register_fi_side_stream(stream: torch.cuda.Stream) -> None:
    """Register a concurrent side stream (e.g. moe_stream) so it gets a disjoint FlashInfer workspace."""
    dev = stream.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _SM107_FI_SIDE_STREAMS.setdefault(idx, set()).add(int(stream.cuda_stream))


_SM107_CUTE_DSL_TACTICS = (
    -1,
    ((128, 64), (1, 1), False, False, "sm107", (128, 64, 128, 256, 0)),
    ((128, 64), (2, 1), True, False, "sm107", (128, 64, 128, 256, 0)),
    ((128, 64), (1, 4), False, False, "sm107", (128, 64, 128, 256, 2)),
    ((256, 64), (2, 1), True, False, "sm107", (256, 64, 128, 256, 0)),
    ((256, 64), (4, 1), True, False, "sm107", (256, 64, 128, 256, 0)),
    ((256, 128), (2, 1), True, False, "sm107", (256, 128, 128, 256, 0)),
    ((256, 128), (2, 1), False, False, "sm107", (256, 128, 128, 256, 0)),
    ((256, 256), (4, 1), False, False, "sm107", (128, 256, 128, 256, 0)),
    ((256, 256), (4, 1), False, False, "sm107", (256, 256, 128, 256, 0)),
    ((256, 256), (2, 1), True, False, "sm107", (256, 256, 128, 256, 0)),
    ((256, 256), (1, 1), False, False, "sm107", (128, 256, 128, 256, 0)),
)
_SM107_MM_BUCKETS = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    1024,
    2048,
    4096,
    8192,
)
_SM107_NVFP4_BUCKETS = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    144,
    192,
    224,
    256,
    288,
    384,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
)
_SM107_FP8_TUNING: dict[torch.dtype, tuple] = {}
_SM107_NVFP4_TUNING = None


def _force_deterministic() -> bool:
    return os.environ.get("FORCE_DETERMINISTIC", "0") == "1"


def sm107_cute_dsl_fp4_enabled(device: torch.device | int | None = None) -> bool:
    return (
        _RUBIN_CUTE_DSL_FP4
        and not _force_deterministic()
        and _flashinfer is not None
        and is_sm107(device)
    )


def cublas_scaled_mm_sm107(
    packed: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """SM107 FP8 cublas_scaled_mm avoiding the 17..47-row large-N cuBLAS tactic cliff (2.3x faster)."""
    m, k = packed.shape
    n = weight.shape[0]
    if not packed.is_contiguous() or packed.data_ptr() % 16 != 0:
        packed = packed.contiguous()
        if packed.data_ptr() % 16 != 0:
            packed = packed.clone(memory_format=torch.contiguous_format)
    if _SM107_LMHEAD_PAD48 and 16 < m < 48 and n >= 32768 and is_sm107(packed.device):
        buf = torch.zeros((48, k), dtype=packed.dtype, device=packed.device)
        buf[:m].copy_(packed)
        out = torch.ops.trtllm.cublas_scaled_mm(
            buf,
            weight.t(),
            scale_a=input_scale,
            scale_b=weight_scale,
            bias=None,
            out_dtype=out_dtype,
            output_buffer_kind=0,
            group=None,
        )
        return out[:m]
    return torch.ops.trtllm.cublas_scaled_mm(
        packed,
        weight.t(),
        scale_a=input_scale,
        scale_b=weight_scale,
        bias=None,
        out_dtype=out_dtype,
        output_buffer_kind=0,
        group=None,
    )


def torch_scaled_mm_sm107(
    packed: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact PyTorch cuBLASLt FP8 scaled_mm leaf for SM107 AutoTuner dispatch."""
    return torch._scaled_mm(
        packed,
        weight.t(),
        scale_a=input_scale,
        scale_b=weight_scale,
        out_dtype=out_dtype,
        use_fast_accum=True,
    )


def _sm107_mm_bucket(rows: int) -> int:
    return next((b for b in _SM107_MM_BUCKETS if b >= rows), _SM107_MM_BUCKETS[-1])


def _sm107_nvfp4_bucket(rows: int) -> int:
    return next((b for b in _SM107_NVFP4_BUCKETS if b >= rows), _SM107_NVFP4_BUCKETS[-1])


def _get_sm107_fp8_mm_tuning(out_dtype: torch.dtype = torch.bfloat16):
    cached = _SM107_FP8_TUNING.get(out_dtype)
    if cached is not None:
        return cached
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    tag = "bf16" if out_dtype == torch.bfloat16 else "f32"

    class _Sm107Fp8CublasLeafRunner(TunableRunner):
        def unique_id(self):
            return (f"shortcut_sm107_fp8_cublas_leaf_{tag}",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            packed, weight, input_scale, weight_scale = inputs
            return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, out_dtype)

    class _Sm107Fp8TorchScaledMmRunner(TunableRunner):
        def unique_id(self):
            return (f"shortcut_sm107_fp8_torch_scaled_mm_{tag}",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            packed, weight, input_scale, weight_scale = inputs
            return torch_scaled_mm_sm107(packed, weight, input_scale, weight_scale, out_dtype)

    cfg = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_SM107_MM_BUCKETS,
                map_to_tuning_buckets=_sm107_mm_bucket,
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    entry = ([_Sm107Fp8CublasLeafRunner(), _Sm107Fp8TorchScaledMmRunner()], cfg)
    _SM107_FP8_TUNING[out_dtype] = entry
    return entry


def tuned_fp8_gemm_sm107(
    packed: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """SM107 AutoTuned bit-exact FP8 GEMM racing cublas_scaled_mm_sm107 vs torch._scaled_mm.

    Must only be called from top-level projection paths (never nested inside another TunableRunner).
    """
    if (
        not _SM107_FP8_AUTOTUNE
        or out_dtype not in (torch.bfloat16, torch.float32)
        or not is_sm107(packed.device)
        or packed.shape[0] == 0
    ):
        return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, out_dtype)
    from tensorrt_llm._torch.autotuner import AutoTuner

    runners, cfg = _get_sm107_fp8_mm_tuning(out_dtype)
    inputs = [packed, weight, input_scale, weight_scale]
    op_name = (
        "trtllm::shortcut_sm107_fp8_gemm"
        if out_dtype == torch.bfloat16
        else "trtllm::shortcut_sm107_fp8_gemm_f32"
    )
    runner, tactic = AutoTuner.get().choose_one(op_name, runners, cfg, inputs)
    return runner(inputs, tactic=tactic)


def _get_sm107_nvfp4_mm_tuning():
    global _SM107_NVFP4_TUNING
    if _SM107_NVFP4_TUNING is not None:
        return _SM107_NVFP4_TUNING
    from tensorrt_llm._torch.autotuner import (
        ConstraintSpec,
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    def _get_fi_direct_state(device: torch.device):
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if idx in _SM107_FI_DIRECT_STATE:
            return _SM107_FI_DIRECT_STATE[idx]
        if not _RUBIN_CUTE_DSL_TACTICS or torch.cuda.is_current_stream_capturing():
            return None
        try:
            import flashinfer.gemm.gemm_base as _fi_gb

            with torch.cuda.device(device):
                fi_runner = _fi_gb._cute_dsl_gemm_fp4_runner(
                    10, 7, _ENABLE_PDL, torch.bfloat16, True
                )
                empty = torch.empty((0,), dtype=torch.uint8, device=device)
            state = (fi_runner, empty)
        except Exception:
            state = None
        _SM107_FI_DIRECT_STATE[idx] = state
        return state

    class _Sm107Nvfp4FlashInferRunner(TunableRunner):
        def __init__(self, backend: str):
            super().__init__()
            self._backend = backend

        def unique_id(self):
            return ("shortcut_sm107_nvfp4_fi", self._backend)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            if self._backend == "cute-dsl":
                if not _RUBIN_CUTE_DSL_FP4 or _force_deterministic():
                    return []
                packed_u8, weight_u8, xsf_2d, wsf_2d, alpha = inputs
                m_cur = packed_u8.shape[0]
                state = _get_fi_direct_state(packed_u8.device)
                if state is None:
                    return [0]
                fi_runner, empty = state
                n_cur = weight_u8.shape[0]
                k_cur = packed_u8.shape[1] * 2
                idx = (
                    packed_u8.device.index
                    if packed_u8.device.index is not None
                    else torch.cuda.current_device()
                )
                out_probe = torch.empty(
                    (m_cur, n_cur), dtype=torch.bfloat16, device=packed_u8.device
                )
                fi_inputs = [
                    packed_u8,
                    weight_u8.T,
                    xsf_2d,
                    wsf_2d.T,
                    alpha,
                    empty,
                    out_probe,
                    empty,
                    empty,
                    empty,
                ]
                try:
                    valid_set = set(fi_runner.get_valid_tactics(fi_inputs, None))
                except Exception:
                    return [0]
                for ti in range(1, len(_SM107_CUTE_DSL_TACTICS)):
                    _SM107_FI_TACTIC_VALID[(idx, m_cur, n_cur, k_cur, ti)] = (
                        _SM107_CUTE_DSL_TACTICS[ti] in valid_set
                    )
                if m_cur <= 16:
                    cands = (0, 1, 2, 3, 4, 5)
                elif m_cur <= 64:
                    cands = (0, 2, 4, 5)
                elif m_cur <= 512:
                    cands = (0, 1, 2, 3, 4, 5, 6)
                else:
                    cands = (0, 5, 6, 7, 8, 9, 10, 11)
                return [
                    idx_t
                    for idx_t in cands
                    if idx_t == 0 or _SM107_CUTE_DSL_TACTICS[idx_t] in valid_set
                ]
            if self._backend == "cutlass":
                if not _RUBIN_CUTLASS_FP4 or inputs[0].shape[0] < 64:
                    return []
            if self._backend == "cudnn":
                if not _RUBIN_CUDNN_FP4:
                    return []
                m_cur = inputs[0].shape[0]
                if not (_RUBIN_CUDNN_FP4_MIN_M <= m_cur <= 512):
                    return []
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            packed_u8, weight_u8, xsf_2d, wsf_2d, alpha = inputs
            m_cur = packed_u8.shape[0]
            n_cur = weight_u8.shape[0]
            k_cur = packed_u8.shape[1] * 2
            dev_ord = (
                packed_u8.device.index
                if packed_u8.device.index is not None
                else torch.cuda.current_device()
            )
            shape_key = (dev_ord, m_cur, n_cur, k_cur)
            capturing = torch.cuda.is_current_stream_capturing()
            backend = self._backend
            if backend == "cute-dsl" and 0 < tactic < len(_SM107_CUTE_DSL_TACTICS):
                state = _get_fi_direct_state(packed_u8.device)
                if state is not None:
                    fi_runner, empty = state
                    idx = (
                        packed_u8.device.index
                        if packed_u8.device.index is not None
                        else torch.cuda.current_device()
                    )
                    vkey = (idx, m_cur, n_cur, k_cur, tactic)
                    is_valid = _SM107_FI_TACTIC_VALID.get(vkey)
                    if is_valid is None:
                        if capturing:
                            is_valid = False
                        else:
                            probe_out = torch.empty(
                                (m_cur, n_cur), dtype=torch.bfloat16, device=packed_u8.device
                            )
                            probe_in = [
                                packed_u8,
                                weight_u8.T,
                                xsf_2d,
                                wsf_2d.T,
                                alpha,
                                empty,
                                probe_out,
                                empty,
                                empty,
                                empty,
                            ]
                            try:
                                vset = set(fi_runner.get_valid_tactics(probe_in, None))
                                for ti in range(1, len(_SM107_CUTE_DSL_TACTICS)):
                                    _SM107_FI_TACTIC_VALID[(idx, m_cur, n_cur, k_cur, ti)] = (
                                        _SM107_CUTE_DSL_TACTICS[ti] in vset
                                    )
                                is_valid = _SM107_FI_TACTIC_VALID[vkey]
                            except Exception:
                                is_valid = False
                    if is_valid and (
                        not capturing or (idx, m_cur, n_cur, k_cur, tactic) in _CUTE_DSL_FP4_WARMED
                    ):
                        ws = empty
                        out = torch.empty(
                            (m_cur, n_cur), dtype=torch.bfloat16, device=packed_u8.device
                        )
                        fi_inputs = [
                            packed_u8,
                            weight_u8.T,
                            xsf_2d,
                            wsf_2d.T,
                            alpha,
                            empty,
                            out,
                            empty,
                            empty,
                            ws,
                        ]
                        try:
                            fi_runner.forward(
                                fi_inputs,
                                tactic=_SM107_CUTE_DSL_TACTICS[tactic],
                                do_preparation=False,
                            )
                            if not capturing:
                                _CUTE_DSL_FP4_WARMED.add((idx, m_cur, n_cur, k_cur, tactic))
                            return out
                        except Exception:
                            if capturing:
                                raise
                            _SM107_FI_TACTIC_VALID[vkey] = False
            if backend == "cudnn":
                if not capturing and not do_preparation and not _RUBIN_CUDNN_EAGER:
                    backend = "cute-dsl"
                elif capturing and shape_key not in _CUDNN_FP4_WARMED:
                    backend = "cute-dsl"
            want_fi_auto = _SM107_FI_AUTOTUNE >= 2 or (
                _SM107_FI_AUTOTUNE == 1 and (m_cur <= 16 or k_cur <= 2048)
            )
            if (
                do_preparation
                and want_fi_auto
                and backend == "cute-dsl"
                and hasattr(_flashinfer, "autotune")
                and not capturing
            ):
                with _flashinfer.autotune(True):
                    return _flashinfer.mm_fp4(
                        packed_u8,
                        weight_u8.T,
                        xsf_2d,
                        wsf_2d.T,
                        alpha,
                        torch.bfloat16,
                        block_size=16,
                        use_8x4_sf_layout=False,
                        backend=backend,
                        enable_pdl=_ENABLE_PDL,
                    )
            out = _flashinfer.mm_fp4(
                packed_u8,
                weight_u8.T,
                xsf_2d,
                wsf_2d.T,
                alpha,
                torch.bfloat16,
                block_size=16,
                use_8x4_sf_layout=False,
                backend=backend,
                enable_pdl=_ENABLE_PDL,
            )
            if backend == "cudnn" and not capturing:
                _CUDNN_FP4_WARMED.add(shape_key)
            return out

    cfg = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_SM107_NVFP4_BUCKETS,
                map_to_tuning_buckets=_sm107_nvfp4_bucket,
            ),
        ),
        constraint_specs=(
            ConstraintSpec(2, 0, lambda shapes: ((shapes[0][0] + 127) // 128) * 128),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    _SM107_NVFP4_TUNING = (
        [
            _Sm107Nvfp4FlashInferRunner("cute-dsl"),
            _Sm107Nvfp4FlashInferRunner("cutlass"),
            _Sm107Nvfp4FlashInferRunner("cudnn"),
        ],
        cfg,
    )
    return _SM107_NVFP4_TUNING


def tuned_nvfp4_gemm_sm107(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """SM107 AutoTuned bit-exact NVFP4 GEMM racing FlashInfer cute-dsl, cutlass, and cuDNN.

    Must only be called from top-level projection paths (never nested inside another TunableRunner).
    """
    if (
        _SM107_NVFP4_AUTOTUNE
        and not _force_deterministic()
        and _flashinfer is not None
        and out_dtype == torch.bfloat16
        and is_sm107(packed.device)
        and packed.shape[0] > 0
    ):
        m = packed.shape[0]
        n = weight.shape[0]
        k = packed.shape[1] * 2
        m_pad = ((m + 127) // 128) * 128
        n_pad = ((n + 127) // 128) * 128
        k_sf = ((k // 16 + 3) // 4) * 4
        if k % 64 == 0 and scales.numel() == m_pad * k_sf and block_scales.numel() == n_pad * k_sf:
            from tensorrt_llm._torch.autotuner import AutoTuner

            runners, cfg = _get_sm107_nvfp4_mm_tuning()
            inputs = [
                packed.view(torch.uint8),
                weight.view(torch.uint8),
                scales.view(torch.uint8).view(m_pad, k_sf),
                block_scales.view(torch.uint8).view(n_pad, k_sf),
                alpha,
            ]
            try:
                runner, tactic = AutoTuner.get().choose_one(
                    "trtllm::shortcut_sm107_nvfp4_dense", runners, cfg, inputs
                )
                return runner(inputs, tactic=tactic)
            except Exception:
                if torch.cuda.is_current_stream_capturing():
                    raise
    return nvfp4_gemm_fast(packed, weight, scales, block_scales, alpha, out_dtype)


def sm_die_info_tensor(device: torch.device | int | None = None) -> tuple[torch.Tensor, int] | None:
    """Cached ``(info[num_sms], num_sms)`` int32 LUT on dual-die SM107, or None.

    Entry ``s`` packs ``(die << 24) | (rank_in_die << 12) | count_in_die`` so a
    1-CTA/SM persistent grid can partition tiles per die statically with zero atomics.
    """
    if not rubin_die_locality_enabled(device):
        return None
    idx = (
        torch.cuda.current_device()
        if device is None
        else (device if isinstance(device, int) else (device.index or 0))
    )
    if idx not in _DIE_INFO:
        table = _die_loc.sm_die_table(idx)
        if table is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            _DIE_INFO[idx] = None
        else:
            counts = [0, 0]
            for d in table:
                counts[int(d)] += 1
            if counts[0] == 0 or counts[1] == 0:
                _DIE_INFO[idx] = None
            else:
                seen = [0, 0]
                packed = []
                for d in table:
                    di = int(d)
                    rk = seen[di]
                    seen[di] = rk + 1
                    packed.append((di << 24) | (rk << 12) | counts[di])
                _DIE_INFO[idx] = (
                    torch.tensor(packed, dtype=torch.int32, device=torch.device("cuda", idx)),
                    len(table),
                )
    return _DIE_INFO[idx]


SUPPORTED_TCGEN05_CAPS = ((10, 0), (10, 3), (10, 7))


def is_sm107(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = (
        torch.cuda.get_device_capability()
        if device is None
        else torch.cuda.get_device_capability(device)
    )
    return tuple(cap) == (10, 7)


def is_tcgen05_supported(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = (
        torch.cuda.get_device_capability()
        if device is None
        else torch.cuda.get_device_capability(device)
    )
    if tuple(cap) == (10, 7):
        return HAS_SM107_HELPERS
    return tuple(cap) in ((10, 0), (10, 3))


def device_sm_count(device: torch.device | int | None = None) -> int:
    if not torch.cuda.is_available():
        return 148
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def make_blockscaled_tiled_mma(
    a_dtype,
    b_dtype,
    a_major,
    b_major,
    sf_dtype,
    sf_vec_size: int,
    cta_group: tcgen05.CtaGroup,
    mma_mn: Tuple[int, int],
    *,
    sm107: bool,
) -> cute.TiledMma:
    """Build a block-scaled tcgen05 TiledMma for SM100/SM103 (K=64 FP4) or SM107 (K=128 FP4)."""
    if sm107:
        inst_k = 128 if a_dtype.width == 4 and b_dtype.width == 4 else 64
        mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            sf_dtype,
            sf_vec_size,
            cta_group,
            (mma_mn[0], mma_mn[1], inst_k),
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
        )
        mma.set(tcgen05.Field.NEGATE_A, False)
        mma.set(tcgen05.Field.NEGATE_B, False)
        return mma
    return sm100_utils.make_blockscaled_trivial_tiled_mma(
        a_dtype,
        b_dtype,
        a_major,
        b_major,
        sf_dtype,
        sf_vec_size,
        cta_group,
        mma_mn,
    )


def tmem_sf_cols(tmem_sf_layout: cute.Layout, sf_dtype) -> int:
    """Exact 32-bit TMEM column count for an SFA or SFB TMEM layout (SM100/SM103/SM107)."""
    return int(cute.cosize(cute.recast_layout(32, sf_dtype.width, tmem_sf_layout)) & 0x0000FFFF)


def tmem_alloc_cols(total_cols: int, *, sm107: bool) -> int:
    """Round required TMEM columns up to a legal tcgen05.alloc size (up to 576 on SM107)."""
    max_cols = int(cute.arch.get_max_tmem_alloc_cols("sm_107")) if sm107 else 512
    if total_cols > max_cols:
        raise ValueError(f"TMEM overflow: required {total_cols} > max {max_cols}")
    if total_cols > 512:
        return max_cols
    cols = 32
    while cols < total_cols:
        cols *= 2
    return cols


def _append_mn_broadcast_mode(smem_layout: cute.Layout) -> cute.Layout:
    mn_dim = cute.get(smem_layout, mode=[0, 0])
    mn_dim = cute.append(mn_dim, cute.make_layout((4,), stride=(0,)))
    layout = cute.append(cute.group_modes(mn_dim, 0), cute.get(smem_layout, mode=[0, 1]))
    layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[3]))
    return layout


def s2t_copy_arch(
    sSF: cute.Tensor,
    tSF: cute.Tensor,
    cta_group: tcgen05.CtaGroup,
    sf_dtype,
    *,
    sm107: bool,
) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
    """SMEM -> TMEM scale-factor copy (adds the MN broadcast mode required by SM107 UTCCP)."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), sf_dtype)
    tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
    thr_copy_s2t = tiled_copy_s2t.get_slice(0)
    if cutlass.const_expr(sm107):
        tCsSF_src = cute.make_tensor(
            tCsSF_compact.iterator, _append_mn_broadcast_mode(tCsSF_compact.layout)
        )
    else:
        tCsSF_src = tCsSF_compact
    tCsSF_s2t_ = thr_copy_s2t.partition_S(tCsSF_src)
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_s2t_)
    tCtSF_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
    return tiled_copy_s2t, tCsSF_s2t, tCtSF_s2t


def blockscaled_gemm(
    tiled_mma: cute.TiledMma,
    tCtAcc: cute.Tensor,
    tCrA_k: cute.Tensor,
    tCtSFA_k: cute.Tensor,
    tCrB_k: cute.Tensor,
    tCtSFB_k: cute.Tensor,
    *,
    sm107: bool,
) -> None:
    """Issue one block-scaled tcgen05 MMA step on SM100/SM103 or SM107."""
    if cutlass.const_expr(sm107):
        cute.gemm(tiled_mma, tCtAcc, [tCrA_k, tCtSFA_k], [tCrB_k, tCtSFB_k], tCtAcc)
    else:
        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
        tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
        cute.gemm(tiled_mma, tCtAcc, tCrA_k, tCrB_k, tCtAcc)


def _nvfp4_local_leaf(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Non-tuning local cuBLASLt NVFP4 GEMM leaf safe inside INDEPENDENT TunableRunners."""
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import CublasLtFP4GemmRunner

    return CublasLtFP4GemmRunner(0, out_dtype)(
        [packed, weight, scales, block_scales, alpha.reshape(1)], tactic=-1
    )


def nvfp4_gemm_fast(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    do_preparation: bool = False,
    allow_catalog_autotune: bool = True,
) -> torch.Tensor:
    """Dense NVFP4 GEMM: uses bit-exact FlashInfer SM107a cute-dsl (with cuDNN fallback), else trtllm."""
    from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

    if _flashinfer is not None and out_dtype == torch.bfloat16 and is_sm107(packed.device):
        m = packed.shape[0]
        n = weight.shape[0]
        k = packed.shape[1] * 2
        m_pad = ((m + 127) // 128) * 128
        n_pad = ((n + 127) // 128) * 128
        k_sf = ((k // 16 + 3) // 4) * 4
        key = (m, n, k, out_dtype)
        if k % 64 == 0 and scales.numel() == m_pad * k_sf and block_scales.numel() == n_pad * k_sf:
            xsf_2d = scales.view(torch.uint8).view(m_pad, k_sf)
            wsf_2d_t = block_scales.view(torch.uint8).view(n_pad, k_sf).T
            capturing = torch.cuda.is_current_stream_capturing()
            dev_ord = (
                packed.device.index
                if packed.device.index is not None
                else torch.cuda.current_device()
            )
            shape_key = (dev_ord, m, n, k)
            prefer_cudnn = (
                _RUBIN_CUDNN_FP4
                and m >= _RUBIN_CUDNN_FP4_MIN_M
                and m <= 512
                and (
                    (capturing and shape_key in _CUDNN_FP4_WARMED)
                    or do_preparation
                    or _RUBIN_CUDNN_EAGER
                )
            )
            backends = ("cudnn", "cute-dsl") if prefer_cudnn else ("cute-dsl", "cudnn")
            for backend in backends:
                if backend == "cute-dsl":
                    if (
                        not _RUBIN_CUTE_DSL_FP4
                        or _force_deterministic()
                        or key in _CUTE_DSL_FP4_FAILED
                        or (capturing and (dev_ord, m, n, k, 0) not in _CUTE_DSL_FP4_WARMED)
                    ):
                        continue
                    failed = _CUTE_DSL_FP4_FAILED
                else:
                    if not prefer_cudnn or key in _CUDNN_FP4_FAILED:
                        continue
                    failed = _CUDNN_FP4_FAILED
                try:
                    want_fi_auto = _SM107_FI_AUTOTUNE >= 2 or (
                        _SM107_FI_AUTOTUNE == 1 and (m <= 16 or k <= 2048)
                    )
                    if (
                        do_preparation
                        and want_fi_auto
                        and backend == "cute-dsl"
                        and hasattr(_flashinfer, "autotune")
                        and not capturing
                    ):
                        with _flashinfer.autotune(True):
                            return _flashinfer.mm_fp4(
                                packed.view(torch.uint8),
                                weight.view(torch.uint8).T,
                                xsf_2d,
                                wsf_2d_t,
                                alpha,
                                out_dtype,
                                block_size=16,
                                use_8x4_sf_layout=False,
                                backend=backend,
                                enable_pdl=_ENABLE_PDL,
                            )
                    out = _flashinfer.mm_fp4(
                        packed.view(torch.uint8),
                        weight.view(torch.uint8).T,
                        xsf_2d,
                        wsf_2d_t,
                        alpha,
                        out_dtype,
                        block_size=16,
                        use_8x4_sf_layout=False,
                        backend=backend,
                        enable_pdl=_ENABLE_PDL,
                    )
                    if not capturing:
                        if backend == "cudnn":
                            _CUDNN_FP4_WARMED.add(shape_key)
                        elif backend == "cute-dsl":
                            _CUTE_DSL_FP4_WARMED.add((dev_ord, m, n, k, 0))
                    return out
                except Exception:
                    if torch.cuda.is_current_stream_capturing():
                        raise
                    failed.add(key)
    if not allow_catalog_autotune:
        return _nvfp4_local_leaf(packed, weight, scales, block_scales, alpha, out_dtype)
    return nvfp4_gemm(packed, weight, scales, block_scales, alpha, out_dtype)


def rubin_die_locality_enabled(device: torch.device | int | None = None) -> bool:
    if not _RUBIN_DIE_LOCAL or _die_loc is None or not is_sm107(device):
        return False
    idx = (
        torch.cuda.current_device()
        if device is None
        else (device if isinstance(device, int) else (device.index or 0))
    )
    return _die_loc.locality_domain_count(idx) >= 2


def die_alternating_place(tensor: torch.Tensor) -> torch.Tensor:
    """Return a die-alternating 2 MiB-chunk copy of ``tensor`` on dual-die SM107, else ``tensor``."""
    if not tensor.is_cuda or not rubin_die_locality_enabled(tensor.device):
        return tensor
    placed = _die_loc.die_alternating_copy(tensor)
    return tensor if placed is None else placed


def is_die_alternating_tensor(tensor: torch.Tensor) -> bool:
    return _die_loc is not None and _die_loc.is_die_alternating(tensor)
