# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 (A4W4) routed experts and checkpoint expert loader for Kimi K3.1 Pro SM103 TEP.

Serves all SM103 attention-TP MoE layouts (``moe_tp`` in ``(1, 2, 4, 8, 16)``, including zero-skew
``TP8xEP1`` at ``inter=384`` and ``TP16xEP1`` at ``inter=192`` padded to ``256``) through the
TRTLLM-Gen ``fp4_block_scale_moe_runner`` with fused SiTU activation and DeepSeek-V3 routing.
"""

from __future__ import annotations

import functools
import os
import threading
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.route_capture import get_active_route_capture
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.utils.fp4_utils import (
    NVFP4_SF_VEC_SIZE,
    float4_sf_dtype,
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
    get_shuffle_matrix_sf_a_row_indices,
)

from ....kernels.moe.moe_tail_routed_output import PreroutedFC2Output, UnfinalizedRoutedOutput
from ....ops.moe.moe_prologue import separated_routing
from ....ops.moe.mxfp4_expert_pack import k31_block_scale_interleave, k31_shuffle_matrix
from ....ops.moe.routed_experts import TOP_K, K31RoutedExperts
from ....ops.moe.routing_statistic import record_expert_statistic
from ....ops.moe.w4a8_moe_runner import ACT_SITU, ROUTING_DEEPSEEK_V3
from .nvfp4_moe_gemm import EARLY_RELEASE_MAX_ROWS as CUTE_EARLY_RELEASE_MAX_ROWS
from .nvfp4_moe_gemm import FC1_SPLITK_MAX_N_TILE as CUTE_FC1_SPLITK_MAX_N_TILE
from .nvfp4_moe_gemm import FINALIZE_WS_MAX_ROWS as CUTE_FINALIZE_WS_MAX_ROWS
from .nvfp4_moe_gemm import HIDDEN as CUTE_HIDDEN
from .nvfp4_moe_gemm import LOWM_MAX_ROWS as CUTE_LOWM_MAX_ROWS
from .nvfp4_moe_gemm import MMA_M as CUTE_MMA_M
from .nvfp4_moe_gemm import SUPPORTED_N_TILES as SUPPORTED_CUTE_N_TILES
from .nvfp4_moe_gemm import (
    fc1_split_k_for,
    get_fc1_splitk_workspace,
    get_finalize_workspace,
    is_nvfp4_cute_moe_compiled,
    nvfp4_cute_decode_max_rows,
    nvfp4_cute_moe_enabled,
    nvfp4_cute_moe_max_rows,
    nvfp4_cute_moe_serves,
    nvfp4_fc1_splitk_enabled,
    nvfp4_fused_finalize_enabled,
    resolve_dense_fc2_weight,
    run_nvfp4_cute_moe,
)
from .nvfp4_moe_gemm import pick_n_tile as pick_cute_n_tile
from .nvfp4_prologue import nvfp4_route_quant
from .tep_expert_route_tables import (
    MAX_ROUTE_TABLE_ROWS,
    SUPPORTED_LOCAL_EXPERTS,
    is_route_tables_compiled,
    supports_route_tables,
    tep_expert_route_tables,
)
from .tep_expert_route_tables import NUM_EXPERTS as ROUTE_TABLE_NUM_EXPERTS

#: Values packed into one uint8 byte of FP4 E2M1 storage.
_VALUES_PER_BYTE = 2
#: Physical row/column alignment of TRTLLM-Gen NVFP4 expert weights and 128x4 block-scale tiles.
WEIGHT_ALIGNMENT = 128
#: Epilogue tile M used by the TRTLLM-Gen NVFP4 weight/scale row shuffle.
_EPILOGUE_TILE_M = 128
#: Supported MoE tensor-parallel degrees on SM103 TEP layouts.
SUPPORTED_MOE_TP_SIZES = (1, 2, 4, 8, 16)
#: Opt-out environment toggle (default enabled) for bitwise-exact FP4BlockScaleMoERunner tactic pins.
ENV_NVFP4_RUNNER_PINS = "TRTLLM_K31_NVFP4_RUNNER_PINS"
#: ``(lo, hi, tile_tokens_dim, tactic_idx)`` per ``(local_experts, inter_lean, inter_padded)``.
#: Every pinned tactic is validated against ``get_valid_configs`` and is bitwise-equal to default
#: ``[-1, -1]`` on Kimi K3.1 (hidden=3584, top_k=16, SiTU).
_NVFP4_RUNNER_PINS: Dict[Tuple[int, int, int], Tuple[Tuple[int, int, int, int], ...]] = {
    (896, 192, 256): (
        (128, 159, 8, 44),
        (160, 447, 16, 48),
        (448, 1535, 32, 40),
        (1536, 2560, 64, 0),
        (2561, 32768, 128, 4),
    ),
    (896, 384, 384): (
        (128, 159, 8, 48),
        (160, 575, 16, 50),
        (576, 1535, 32, 42),
        (1536, 3583, 64, 0),
        (3584, 32768, 128, 4),
    ),
}

#: Permute indices cached by ``(shape, kind, num_elts_per_sf, device)``.
_PERMUTE_INDICES: Dict[Tuple[torch.Size, str, int, torch.device], torch.Tensor] = {}
#: Serializes per-slot claims across expert-loader threads.
_SLOT_CLAIM_LOCK = threading.Lock()


def nvfp4_runner_pins_enabled() -> bool:
    """Return True unless ``TRTLLM_K31_NVFP4_RUNNER_PINS`` is explicitly disabled."""
    return os.environ.get(ENV_NVFP4_RUNNER_PINS, "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def pinned_nvfp4_runner_tactic(
    local_num_experts: int,
    inter_lean: int,
    inter_padded: int,
    num_rows: int,
) -> Optional[Tuple[int, int]]:
    """Return the pinned ``(tile_tokens_dim, tactic_idx)`` for this layout and row count, or None."""
    for lo, hi, tile_n, config in _NVFP4_RUNNER_PINS.get(
        (int(local_num_experts), int(inter_lean), int(inter_padded)), ()
    ):
        if lo <= num_rows <= hi:
            return tile_n, config
    return None


@functools.lru_cache(maxsize=1)
def _nvfp4_cpp_runner():
    """TRTLLM-Gen NVFP4 block-scale MoE runner with fused SiTU activation."""
    return torch.classes.trtllm.FP4BlockScaleMoERunner(ACT_SITU)


@functools.lru_cache(maxsize=1024)
def _listed_nvfp4_tactics(
    hidden: int,
    intermediate_size: int,
    local_num_experts: int,
    num_rows: int,
) -> frozenset[Tuple[int, int]]:
    """Valid ``(tile_tokens_dim, tactic_idx)`` pairs reported by the C++ NVFP4 runner."""
    return frozenset(
        (int(t[0]), int(t[1]))
        for t in _nvfp4_cpp_runner().get_valid_configs(
            TOP_K,
            int(hidden),
            int(intermediate_size),
            int(local_num_experts),
            int(num_rows),
        )
    )


def _run_fp4_block_scale_moe_pinned(
    x_fp4: torch.Tensor,
    scales: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_weight_scale: torch.Tensor,
    act_alpha: torch.Tensor,
    act_beta: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_scale: torch.Tensor,
    fc1_output_scale: torch.Tensor,
    fc1_alpha: torch.Tensor,
    fc2_alpha: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    do_finalize: bool,
    tactic: Tuple[int, int],
    weights: torch.Tensor,
    ids: torch.Tensor,
    output: Optional[torch.Tensor],
) -> List[torch.Tensor]:
    """Run ``FP4BlockScaleMoERunner`` with a validated pinned ``(tile_tokens_dim, tactic_idx)``."""
    res = _nvfp4_cpp_runner().run_moe(
        None,
        None,
        x_fp4,
        scales,
        fc1_weight,
        fc1_weight_scale,
        None,
        act_alpha,
        act_beta,
        None,
        fc2_weight,
        fc2_weight_scale,
        None,
        fc1_output_scale,
        fc1_alpha,
        fc2_alpha,
        num_experts,
        TOP_K,
        1,
        1,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        1.0,
        ROUTING_DEEPSEEK_V3,
        do_finalize,
        [int(tactic[0]), int(tactic[1])],
        weights,
        ids,
        output,
    )
    return [output] if (output is not None and do_finalize) else res


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _fp4_block_scale_moe_prerouted(*args, **kwargs) -> List[torch.Tensor]:
    return torch.ops.trtllm.fp4_block_scale_moe_runner(*args, **kwargs)


def _w3_w1_permute_indices(
    dst: torch.Tensor, num_elts_per_sf: Optional[int] = None
) -> torch.Tensor:
    key = (dst.shape, "w31", int(num_elts_per_sf or -1), dst.device)
    indices = _PERMUTE_INDICES.get(key)
    if indices is None:
        permute0 = get_reorder_rows_for_gated_act_gemm_row_indices(dst)
        if num_elts_per_sf is None:
            permute1 = get_shuffle_matrix_a_row_indices(dst, epilogue_tile_m=_EPILOGUE_TILE_M)
        else:
            permute1 = get_shuffle_matrix_sf_a_row_indices(
                dst, epilogue_tile_m=_EPILOGUE_TILE_M, num_elts_per_sf=num_elts_per_sf
            )
        indices = permute0[permute1].to(dst.device)
        _PERMUTE_INDICES[key] = indices
    return indices


def _w2_permute_indices(dst: torch.Tensor, num_elts_per_sf: Optional[int] = None) -> torch.Tensor:
    key = (dst.shape, "w2", int(num_elts_per_sf or -1), dst.device)
    indices = _PERMUTE_INDICES.get(key)
    if indices is None:
        if num_elts_per_sf is None:
            indices = get_shuffle_matrix_a_row_indices(dst, epilogue_tile_m=_EPILOGUE_TILE_M).to(
                dst.device
            )
        else:
            indices = get_shuffle_matrix_sf_a_row_indices(
                dst, epilogue_tile_m=_EPILOGUE_TILE_M, num_elts_per_sf=num_elts_per_sf
            ).to(dst.device)
        _PERMUTE_INDICES[key] = indices
    return indices


def _shuffle_rows(tensor: torch.Tensor, permute_indices: torch.Tensor) -> torch.Tensor:
    if tensor.is_cuda:
        return k31_shuffle_matrix(tensor, permute_indices)
    return k31_shuffle_matrix.reference(tensor, permute_indices)


def _interleave_scales(scales: torch.Tensor) -> torch.Tensor:
    if scales.is_cuda:
        return k31_block_scale_interleave(scales)
    return k31_block_scale_interleave.reference(scales)


def _slice_and_pad_tp_shard(
    tensor: torch.Tensor,
    dst_shape: torch.Size,
    shard_dim: int,
    values_per_storage_element: int,
    *,
    intermediate_size: int,
    moe_tp_size: int,
    moe_tp_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Slice ``moe_tp_rank``'s logical shard along ``shard_dim`` and zero-pad to ``dst_shape``."""
    if tensor.dim() != 2:
        raise ValueError(f"NVFP4 expert tensor must be 2-D, got shape {tuple(tensor.shape)}.")
    if not 0 <= moe_tp_rank < moe_tp_size:
        raise ValueError(f"tp_rank ({moe_tp_rank}) must be in [0, {moe_tp_size}).")
    if intermediate_size % moe_tp_size != 0:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) must be divisible by tp_size ({moe_tp_size})."
        )
    logical_size = intermediate_size // moe_tp_size
    if logical_size % values_per_storage_element != 0:
        raise ValueError(
            f"NVFP4 logical TP shard ({logical_size}) must be divisible by "
            f"values_per_storage_element ({values_per_storage_element})."
        )
    expected_full_storage = intermediate_size // values_per_storage_element
    if tensor.shape[shard_dim] != expected_full_storage:
        raise ValueError(
            f"NVFP4 tensor shape {tuple(tensor.shape)} has dim {shard_dim}="
            f"{tensor.shape[shard_dim]}, expected {expected_full_storage}."
        )
    storage_size = logical_size // values_per_storage_element
    start = moe_tp_rank * storage_size
    shard = tensor.narrow(shard_dim, start, storage_size).contiguous()
    if shard.shape[0] > dst_shape[0] or shard.shape[1] > dst_shape[1]:
        raise ValueError(
            f"NVFP4 logical TP shard shape {tuple(shard.shape)} exceeds "
            f"destination shape {tuple(dst_shape)}."
        )
    if shard.shape != tuple(dst_shape):
        shard = F.pad(
            shard, (0, dst_shape[1] - shard.shape[1], 0, dst_shape[0] - shard.shape[0])
        ).contiguous()
    return shard.to(device)


def _require_unit_input_scale(name: str, scale: torch.Tensor) -> None:
    if scale.numel() != 1 or float(scale.reshape(())) != 1.0:
        raise ValueError(
            f"{name}: Kimi K3.1 NVFP4 routed experts require unit input_scale (1.0), "
            f"got {scale.reshape(-1)[:4].tolist()}."
        )


def _read_byte_matrix(tensor: torch.Tensor, name: str, *, allow_e4m3: bool) -> torch.Tensor:
    valid = (torch.uint8, torch.float8_e4m3fn) if allow_e4m3 else (torch.uint8,)
    if tensor.dtype not in valid:
        raise ValueError(f"{name}: expected dtype in {valid}, got {tensor.dtype}.")
    return tensor.view(torch.uint8)


class K31TepNvfp4RoutedExperts(K31RoutedExperts):
    """One MoE TP x EP slice of Kimi K3.1 Pro NVFP4 (A4W4) SiTU routed experts for SM103 TEP.

    Holds packed FP4 E2M1 weights and 128x4-swizzled E4M3 block scales (group size 16) in the
    TRTLLM-Gen ``fp4_block_scale_moe_runner`` layout. Per-rank intermediate widths that are not
    multiples of 128 (such as ``inter=192`` under ``TP16xEP1``) are zero-padded to the next
    128-element multiple (``256``), preserving exact SiTU outputs since ``SiTU(0, 0) == 0``.
    """

    backend = "TRTLLM"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # CuTe NVFP4 MoE keeps its Stream-K/split-K/finalize workspaces per device rather than
        # per workspace_slot; run chunks sequentially so two streams cannot race on one buffer.
        self._chunk_stream = None

    def _declare_expert_weights(self) -> None:
        self.ep_size = self.mapping.moe_ep_size
        self.ep_rank = self.mapping.moe_ep_rank
        if self.tp_size not in SUPPORTED_MOE_TP_SIZES:
            raise ValueError(
                f"K31TepNvfp4RoutedExperts supports moe_tp_size in {SUPPORTED_MOE_TP_SIZES}, "
                f"got {self.tp_size}."
            )
        if self.intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) must be divisible by "
                f"moe_tp_size ({self.tp_size})."
            )
        inter_lean = self.intermediate_size // self.tp_size
        if inter_lean % NVFP4_SF_VEC_SIZE != 0:
            raise ValueError(
                f"per-rank intermediate_size ({inter_lean}) must be divisible by "
                f"{NVFP4_SF_VEC_SIZE}."
            )
        if self.hidden_size % WEIGHT_ALIGNMENT != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by {WEIGHT_ALIGNMENT}."
            )
        inter_padded = _round_up(inter_lean, WEIGHT_ALIGNMENT)
        self.intermediate_size_lean = inter_lean
        self.intermediate_size_padded = inter_padded

        local = self.expert_size_per_partition
        hidden = self.hidden_size
        for name, shape, dtype in (
            ("fc1_weight", (local, 2 * inter_padded, hidden // _VALUES_PER_BYTE), torch.uint8),
            (
                "fc1_weight_scale",
                (local, 2 * inter_padded, hidden // NVFP4_SF_VEC_SIZE),
                torch.uint8,
            ),
            ("fc2_weight", (local, hidden, inter_padded // _VALUES_PER_BYTE), torch.uint8),
            (
                "fc2_weight_scale",
                (local, hidden, inter_padded // NVFP4_SF_VEC_SIZE),
                torch.uint8,
            ),
            ("fc1_alpha", (local,), torch.float32),
            ("fc2_alpha", (local,), torch.float32),
        ):
            self.register_parameter(
                name, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            )
        self._nvfp4_loaded_slots: set[int] = set()
        self.fc1_input_scale = self.fc2_input_scale = None
        self.fc1_output_scale = None
        self.act_alpha = self.act_beta = None

    def cache_derived_state(self) -> None:
        """Populate per-expert SiTU caps and unit NVFP4 activation scales on the weight device."""
        device = self.fc1_weight.device
        self.fc1_input_scale = torch.ones(1, dtype=torch.float32, device=device)
        self.fc2_input_scale = torch.ones(1, dtype=torch.float32, device=device)
        # SiTU applies FC1 dequantization (fc1_alpha) inside tanh/sigmoid, so FC1's output
        # scaling factor carries only the FC2 input quantization scale (1.0 per expert).
        self.fc1_output_scale = self.fc2_input_scale.expand_as(self.fc1_alpha).contiguous()
        self.act_alpha = torch.full_like(self.fc1_alpha, self.caps[0])
        self.act_beta = torch.full_like(self.fc1_alpha, self.caps[1])
        if (
            device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
            and nvfp4_cute_moe_enabled()
        ):
            if nvfp4_fused_finalize_enabled():
                get_finalize_workspace(device, self.hidden_size)
            if (
                fc1_split_k_for(
                    self.intermediate_size_lean, self.hidden_size, CUTE_FC1_SPLITK_MAX_N_TILE
                )
                > 1
            ):
                get_fc1_splitk_workspace(
                    device,
                    (2 * self.intermediate_size_lean) // CUTE_MMA_M,
                    CUTE_FC1_SPLITK_MAX_N_TILE,
                )

    def route(
        self, x: torch.Tensor, router_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """DeepSeek-V3 one-group top-16 routing and NVFP4 input quantization ``[rows, H / 16]``."""
        if x.shape[0] == 0:
            ids, weights = separated_routing(
                router_logits, self._bias(), self.routed_scaling_factor, self.use_dp
            )
            x_fp4 = x.new_empty((0, self.hidden_size // _VALUES_PER_BYTE), dtype=torch.uint8)
            x_sf = x.new_empty((0, self.hidden_size // NVFP4_SF_VEC_SIZE), dtype=torch.uint8)
            return ids, weights, x_fp4, x_sf
        runner_weights = not self.use_dp and float(self.routed_scaling_factor) == 1.0
        fused = nvfp4_route_quant(
            router_logits,
            self._bias(),
            self.routed_scaling_factor,
            x,
            self.fc1_input_scale,
            runner_weights,
        )
        if fused is not None:
            return fused
        ids, weights = separated_routing(
            router_logits, self._bias(), self.routed_scaling_factor, self.use_dp
        )
        x_fp4, x_sf = fp4_quantize(
            x.contiguous(), self.fc1_input_scale, NVFP4_SF_VEC_SIZE, False, False
        )
        x_sf = x_sf.view(x.shape[0], -1)
        return ids, weights, x_fp4, x_sf

    def _can_use_prerouted(self, rows: int) -> bool:
        """Whether pre-routed tables can serve an unfinalized call of ``rows`` tokens."""
        local_experts = self.expert_size_per_partition
        return (
            not torch.compiler.is_compiling()
            and not AutoTuner.get().is_tuning_mode
            and self.fc1_output_scale is not None
            and self.num_experts == ROUTE_TABLE_NUM_EXPERTS
            and self.tp_size in SUPPORTED_MOE_TP_SIZES
            and self.mapping.moe_ep_size * local_experts == self.num_experts
            and 1 <= rows <= MAX_ROUTE_TABLE_ROWS
            and local_experts in SUPPORTED_LOCAL_EXPERTS
        )

    def lookup_prerouted_tactic_for_rows(self, rows: int) -> Optional[List[int]]:
        """Look up the cached unfinalized ``[tile, config]`` tactic for ``rows`` tokens, or None."""
        if not self._can_use_prerouted(rows):
            return None
        meta_fp4 = torch.empty((rows, self.hidden_size // _VALUES_PER_BYTE), device="meta")
        meta_sf = torch.empty((rows * (self.hidden_size // NVFP4_SF_VEC_SIZE),), device="meta")
        meta_topk = torch.empty((rows, TOP_K), device="meta")
        cached = self.lookup_tactic(meta_fp4, meta_sf, meta_topk, meta_topk, do_finalize=False)
        if cached is None or not supports_route_tables(
            rows, self.expert_size_per_partition, cached[0]
        ):
            return None
        return cached

    def lookup_front_sort_tactic(self, rows: int) -> Optional[List[int]]:
        """Look up the ``[tile, config]`` tactic for fused ``moe_front_runner_sort``.

        When the low-M CuTe DSL NVFP4 MoE path serves ``rows`` tokens, returns its optimal token
        tile (``config = -1`` when TRTLLM-Gen has no matching cached tactic) so ``moe_front`` fuses
        the runner sort directly without depending on TRTLLM-Gen's tactic cache.
        """
        if not self._can_use_prerouted(rows):
            return None
        local_experts = self.expert_size_per_partition
        if nvfp4_cute_moe_enabled():
            cute_tile = pick_cute_n_tile(rows)
            if (
                rows in (8, 12)
                and self.tp_size == 16
                and self.ep_size == 1
                and not nvfp4_fc1_splitk_enabled()
                and not nvfp4_fused_finalize_enabled()
                and resolve_dense_fc2_weight(self.fc2_weight) is not None
            ):
                cute_tile = 16
            capturing = torch.cuda.is_current_stream_capturing()
            cute_max_rows = nvfp4_cute_moe_max_rows(
                self.intermediate_size_lean,
                self.intermediate_size_padded,
                cuda_graph=capturing or is_in_breakable_cuda_graph(),
            )
            if nvfp4_cute_moe_serves(
                rows,
                self.intermediate_size_lean,
                self.intermediate_size_padded,
                self.hidden_size,
                local_experts,
                n_tile=cute_tile,
                max_rows=cute_max_rows,
            ) and supports_route_tables(rows, local_experts, cute_tile):
                use_fused = nvfp4_fused_finalize_enabled() and rows <= CUTE_FINALIZE_WS_MAX_ROWS
                if not capturing or is_nvfp4_cute_moe_compiled(
                    self.intermediate_size_lean,
                    self.intermediate_size_padded,
                    self.hidden_size,
                    cute_tile,
                    gate_cap=self.caps[0],
                    linear_cap=self.caps[1],
                    early_release=rows <= CUTE_EARLY_RELEASE_MAX_ROWS,
                    rows=None,
                    local_num_experts=local_experts,
                    finalize=use_fused,
                    fuse_finalize=use_fused,
                    device=self.fc1_weight.device,
                    finalize_rows=rows,
                ):
                    cached = self.lookup_prerouted_tactic_for_rows(rows)
                    if cached is not None and cached[0] == cute_tile:
                        return cached
                    return [cute_tile, -1]
        return self.lookup_prerouted_tactic_for_rows(rows)

    def lookup_tactic(
        self,
        x_fp4: torch.Tensor,
        x_sf_flat: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        do_finalize: bool = False,
    ) -> Optional[List[int]]:
        """Look up the tuned TRTLLM-Gen NVFP4 tactic for precomputed top-k routing."""
        runner = FP4BlockScaleMoERunner(
            self.num_experts,
            TOP_K,
            1,
            1,
            self.intermediate_size_padded,
            self.slot_start,
            self.expert_size_per_partition,
            1.0,
            ROUTING_DEEPSEEK_V3,
            do_finalize,
            ACT_SITU,
            tune_max_num_tokens=self.tune_max_num_tokens,
            use_dp=self.use_dp,
        )
        return runner.lookup_tactic(
            [
                None,
                None,
                x_fp4,
                x_sf_flat,
                self.fc1_weight,
                self.fc1_weight_scale.view(torch.float8_e4m3fn),
                None,
                self.act_alpha,
                self.act_beta,
                None,
                self.fc2_weight,
                self.fc2_weight_scale.view(torch.float8_e4m3fn),
                None,
                self.fc1_output_scale,
                self.fc1_alpha,
                self.fc2_alpha,
                weights,
                ids,
            ]
        )

    def _experts(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        ids: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        router_logits: Optional[torch.Tensor] = None,
        workspace_slot: int = 0,
    ) -> torch.Tensor:
        if output is None:
            output = x_fp4.new_empty((x_fp4.shape[0], self.hidden_size), dtype=torch.bfloat16)
        if x_fp4.shape[0]:
            self._run_experts(x_fp4, x_sf, ids, weights.to(torch.bfloat16), output)
        return output

    def run_for_tail(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        prerouted_tables: Optional[torch.Tensor] = None,
        prerouted_tactic: Optional[List[int]] = None,
        prefetch_ptr: int = 0,
        prefetch_bytes: int = 0,
    ) -> Union[torch.Tensor, UnfinalizedRoutedOutput]:
        """Run FC1 + SiTU + FC2 for ``KimiK3LatentMoETail``.

        When the CuTe DSL NVFP4 MoE path runs with fused FC2 finalize enabled, returns this rank's
        finalized ``[M, hidden]`` BF16 tensor directly (letting the tail collective run its
        single-load ``top_k=0`` path); otherwise returns permuted rows in an
        ``UnfinalizedRoutedOutput`` so the tail collective folds the top-k weighted sum.
        """
        ids = ids.to(torch.int32)
        route_capture = get_active_route_capture()
        if route_capture is not None:
            route_capture.capture(self.layer_idx, ids, 0)
        record_expert_statistic(self.layer_idx, self.num_experts, ids)
        weights = weights.to(torch.bfloat16)
        if x_fp4.shape[0] == 0:
            return UnfinalizedRoutedOutput(
                x_fp4.new_empty((0, self.hidden_size), dtype=torch.bfloat16),
                weights,
                ids.new_empty(weights.shape, dtype=torch.int32),
            )
        res = self._run_experts(
            x_fp4,
            x_sf,
            ids,
            weights,
            output=None,
            prerouted_tables=prerouted_tables,
            prerouted_tactic=prerouted_tactic,
            allow_fused_finalize=True,
            prefetch_ptr=prefetch_ptr,
            prefetch_bytes=prefetch_bytes,
        )
        if isinstance(res, PreroutedFC2Output):
            return res
        if len(res) == 1:
            return res[0]
        rows, _, slots = res
        return UnfinalizedRoutedOutput(rows, weights, slots.view_as(weights))

    def _resolve_pinned_tactic(
        self, rows: int, *, is_cuda: bool = True
    ) -> Optional[Tuple[int, int]]:
        """Return a validated pinned ``(tile_tokens_dim, tactic_idx)`` for ``rows``, or None."""
        if (
            not is_cuda
            or not nvfp4_runner_pins_enabled()
            or torch.compiler.is_compiling()
            or AutoTuner.get().is_tuning_mode
            or self.fc1_output_scale is None
            or self.num_experts != ROUTE_TABLE_NUM_EXPERTS
            or self.hidden_size != CUTE_HIDDEN
        ):
            return None
        local_experts = self.expert_size_per_partition
        tactic = pinned_nvfp4_runner_tactic(
            local_experts,
            self.intermediate_size_lean,
            self.intermediate_size_padded,
            rows,
        )
        if tactic is None:
            return None
        if tactic not in _listed_nvfp4_tactics(
            self.hidden_size,
            self.intermediate_size_padded,
            local_experts,
            rows,
        ):
            return None
        return tactic

    def _run_experts(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: Optional[torch.Tensor],
        *,
        prerouted_tables: Optional[torch.Tensor] = None,
        prerouted_tactic: Optional[List[int]] = None,
        allow_fused_finalize: bool = False,
        prefetch_ptr: int = 0,
        prefetch_bytes: int = 0,
    ) -> Union[List[torch.Tensor], PreroutedFC2Output]:
        x_fp4_c = x_fp4.contiguous()
        x_sf_c = x_sf.contiguous()
        scales = x_sf_c.view(torch.float8_e4m3fn).flatten()
        weights_c = weights.contiguous()
        ids_c = ids.contiguous()
        rows = x_fp4_c.shape[0]
        local_experts = self.expert_size_per_partition
        capturing = torch.cuda.is_current_stream_capturing()
        in_cg = capturing or is_in_breakable_cuda_graph()
        if (
            nvfp4_cute_moe_enabled()
            and not torch.compiler.is_compiling()
            and not AutoTuner.get().is_tuning_mode
            and self.fc1_output_scale is not None
            and ids_c.dtype == torch.int32
            and ids_c.data_ptr() % 16 == 0
            and (output is None or weights_c.data_ptr() % 16 == 0)
        ):
            cute_prerouted = None
            if (
                prerouted_tables is not None
                and prerouted_tactic is not None
                and prerouted_tactic[0] in SUPPORTED_CUTE_N_TILES
                and self._can_use_prerouted(rows)
                and supports_route_tables(rows, local_experts, prerouted_tactic[0])
            ):
                cute_tile = prerouted_tactic[0]
                cute_prerouted = prerouted_tables
            else:
                cute_tile = pick_cute_n_tile(rows)
            fuse_for_tail = (
                output is None
                and allow_fused_finalize
                and nvfp4_fused_finalize_enabled()
                and rows <= CUTE_FINALIZE_WS_MAX_ROWS
                and weights_c.data_ptr() % 16 == 0
            )
            do_cute_finalize = output is not None or fuse_for_tail
            use_fused_fc2 = (
                do_cute_finalize
                and nvfp4_fused_finalize_enabled()
                and rows <= CUTE_FINALIZE_WS_MAX_ROWS
                and (
                    output is None
                    or (
                        output.dtype == torch.bfloat16
                        and output.is_contiguous()
                        and output.data_ptr() % 16 == 0
                    )
                )
            )
            cute_max_rows = nvfp4_cute_moe_max_rows(
                self.intermediate_size_lean,
                self.intermediate_size_padded,
                cuda_graph=in_cg,
            )
            if nvfp4_cute_moe_serves(
                rows,
                self.intermediate_size_lean,
                self.intermediate_size_padded,
                self.hidden_size,
                local_experts,
                n_tile=cute_tile,
                max_rows=cute_max_rows,
            ) and (
                not capturing
                or is_nvfp4_cute_moe_compiled(
                    self.intermediate_size_lean,
                    self.intermediate_size_padded,
                    self.hidden_size,
                    cute_tile,
                    gate_cap=self.caps[0],
                    linear_cap=self.caps[1],
                    early_release=rows <= CUTE_EARLY_RELEASE_MAX_ROWS,
                    rows=None if cute_prerouted is not None else rows,
                    local_num_experts=local_experts,
                    finalize=do_cute_finalize,
                    fuse_finalize=use_fused_fc2,
                    device=x_fp4_c.device,
                    finalize_rows=rows,
                )
            ):
                if rows > CUTE_LOWM_MAX_ROWS and nvfp4_cute_decode_max_rows() is not None:
                    logger.info_once(
                        f"Kimi K3.1 NVFP4 TEP MoE: CuTe DSL experts above {CUTE_LOWM_MAX_ROWS} rows "
                        f"(first: {rows} rows, {'capture' if capturing else 'eager'}; "
                        "TRTLLM_K31_NV_TEP_CUTE_DECODE_MAX_ROWS)",
                        key="k31_nvfp4_cute_decode_rows",
                    )
                cute_res = run_nvfp4_cute_moe(
                    x_fp4_c,
                    x_sf_c.view(torch.uint8),
                    ids_c,
                    weights_c,
                    self.fc1_weight,
                    self.fc1_weight_scale,
                    self.fc2_weight,
                    self.fc2_weight_scale,
                    self.fc1_alpha,
                    self.fc1_output_scale,
                    self.fc2_alpha,
                    self.slot_start,
                    local_experts,
                    inter_lean=self.intermediate_size_lean,
                    n_tile=cute_tile,
                    prerouted=cute_prerouted,
                    finalize=do_cute_finalize,
                    gate_cap=self.caps[0],
                    linear_cap=self.caps[1],
                    output=output,
                    prefetch_ptr=prefetch_ptr,
                    prefetch_bytes=prefetch_bytes,
                )
                if do_cute_finalize:
                    return [cute_res]
                y_rows, out_weights, e2p = cute_res
                if (
                    capturing
                    and allow_fused_finalize
                    and isinstance(cute_prerouted, torch.Tensor)
                    and self.tp_size == 8
                    and (
                        (self.ep_size == 2 and rows == cute_tile == 8)
                        or (self.ep_size == 1 and rows in (24, 30) and cute_tile == 16)
                    )
                    and self.intermediate_size_lean == 384
                    and weights_c is weights
                    and weights.data_ptr() % 16 == e2p.data_ptr() % 16 == 0
                ):
                    # The front publishes both arrays before FC1 releases the FC2 grid.
                    # FC2 consumes the same routing table without modifying it.
                    return PreroutedFC2Output(y_rows, out_weights, e2p.view_as(ids_c))
                return [y_rows, out_weights, e2p.view_as(ids_c)]
        pinned = self._resolve_pinned_tactic(rows, is_cuda=x_fp4_c.is_cuda)
        tables = tactic = None
        if (
            output is None
            and prerouted_tables is not None
            and prerouted_tactic is not None
            and prerouted_tactic[1] >= 0
            and self._can_use_prerouted(rows)
            and supports_route_tables(rows, local_experts, prerouted_tactic[0])
        ):
            tables = prerouted_tables
            tactic = prerouted_tactic
        elif (
            output is None
            and self._can_use_prerouted(rows)
            and ids_c.dtype == torch.int32
            and ids_c.data_ptr() % 16 == 0
        ):
            chosen = (
                list(pinned)
                if pinned is not None
                else self.lookup_tactic(x_fp4_c, scales, ids_c, weights_c, do_finalize=False)
            )
            if (
                chosen is not None
                and supports_route_tables(rows, local_experts, chosen[0])
                and (not capturing or is_route_tables_compiled(rows, local_experts, chosen[0]))
            ):
                tactic = chosen
                tables = tep_expert_route_tables(ids_c, self.slot_start, local_experts, tactic[0])
        if tables is not None and tactic is not None:
            result = _fp4_block_scale_moe_prerouted(
                None,
                None,
                x_fp4_c,
                scales,
                self.fc1_weight,
                self.fc1_weight_scale.view(torch.float8_e4m3fn),
                None,
                self.act_alpha,
                self.act_beta,
                None,
                self.fc2_weight,
                self.fc2_weight_scale.view(torch.float8_e4m3fn),
                None,
                self.fc1_output_scale,
                self.fc1_alpha,
                self.fc2_alpha,
                self.num_experts,
                TOP_K,
                1,
                1,
                self.intermediate_size_padded,
                self.slot_start,
                local_experts,
                1.0,
                ROUTING_DEEPSEEK_V3,
                False,
                ACT_SITU,
                topk_weights=weights_c,
                topk_ids=ids_c,
                output=None,
                tune_max_num_tokens=self.tune_max_num_tokens,
                use_dp=self.use_dp,
                prerouted_tables=tables,
                prerouted_ids=ids_c,
                prerouted_weights=weights_c,
                prerouted_tactic=tactic,
            )
            positions = tables[: ids_c.numel()].view_as(ids_c)
            return [result[0], weights_c, positions]
        if pinned is not None:
            return _run_fp4_block_scale_moe_pinned(
                x_fp4_c,
                scales,
                self.fc1_weight,
                self.fc1_weight_scale.view(torch.float8_e4m3fn),
                self.act_alpha,
                self.act_beta,
                self.fc2_weight,
                self.fc2_weight_scale.view(torch.float8_e4m3fn),
                self.fc1_output_scale,
                self.fc1_alpha,
                self.fc2_alpha,
                self.num_experts,
                self.intermediate_size_padded,
                self.slot_start,
                local_experts,
                output is not None,
                pinned,
                weights_c,
                ids_c,
                output,
            )
        return fp4_block_scale_moe_runner(
            routing_logits=None,
            routing_bias=None,
            hidden_states=x_fp4_c,
            hidden_states_scale=scales,
            gemm1_weights=self.fc1_weight,
            gemm1_weights_scale=self.fc1_weight_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=self.act_alpha,
            gemm1_beta=self.act_beta,
            gemm1_clamp_limit=None,
            gemm2_weights=self.fc2_weight,
            gemm2_weights_scale=self.fc2_weight_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=self.fc1_output_scale,
            output1_scale_gate_scalar=self.fc1_alpha,
            output2_scale_scalar=self.fc2_alpha,
            num_experts=self.num_experts,
            top_k=TOP_K,
            n_group=1,
            topk_group=1,
            intermediate_size=self.intermediate_size_padded,
            local_expert_offset=self.slot_start,
            local_num_experts=local_experts,
            routed_scaling_factor=1.0,
            routing_method_type=ROUTING_DEEPSEEK_V3,
            do_finalize=output is not None,
            act_type=ACT_SITU,
            topk_weights=weights_c,
            topk_ids=ids_c,
            output=output,
            tune_max_num_tokens=self.tune_max_num_tokens,
            use_dp=self.use_dp,
        )


def load_tep_nvfp4_expert(
    experts: K31TepNvfp4RoutedExperts,
    base: str,
    ckpt_expert_idx: int,
    slot_expert_idx: int,
    local_slot_id: int,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
    """Load one NVFP4 checkpoint expert into ``local_slot_id`` in the TRTLLM-Gen runner layout.

    Reads ``w{1,2,3}.{weight, weight_scale, weight_scale_2, input_scale}``, validates unit
    ``input_scale`` and matching ``w1/w3`` ``weight_scale_2``, slices this rank's MoE-TP shard
    (with zero padding to 128 elements when needed), applies the TRTLLM-Gen gated-activation row
    reordering, epilogue-tile row shuffle, and 128x4 block-scale interleave, and writes
    ``fc1_alpha`` / ``fc2_alpha``.
    """
    num_slots = experts.expert_size_per_partition
    if not 0 <= local_slot_id < num_slots:
        raise IndexError(f"local_slot_id={local_slot_id} is outside [0, {num_slots}).")
    if slot_expert_idx != experts.initial_local_expert_ids[local_slot_id]:
        raise ValueError(
            f"local slot {local_slot_id} expects global expert "
            f"{experts.initial_local_expert_ids[local_slot_id]}, got {slot_expert_idx}."
        )
    if experts.tp_size not in SUPPORTED_MOE_TP_SIZES:
        raise ValueError(
            f"Unsupported moe_tp_size {experts.tp_size}; expected one of {SUPPORTED_MOE_TP_SIZES}."
        )

    prefix = f"{base}.{ckpt_expert_idx}"
    for w in ("w1", "w2", "w3"):
        _require_unit_input_scale(
            f"{prefix}.{w}.input_scale", get_tensor(f"{prefix}.{w}.input_scale")
        )

    gate_ws2_t = get_tensor(f"{prefix}.w1.weight_scale_2")
    up_ws2_t = get_tensor(f"{prefix}.w3.weight_scale_2")
    down_ws2_t = get_tensor(f"{prefix}.w2.weight_scale_2")
    for w_name, ws2_t in (("w1", gate_ws2_t), ("w3", up_ws2_t), ("w2", down_ws2_t)):
        if ws2_t.numel() != 1:
            raise ValueError(
                f"{prefix}.{w_name}.weight_scale_2: expected scalar tensor, got shape {tuple(ws2_t.shape)}."
            )
    gate_ws2 = float(gate_ws2_t.reshape(()))
    up_ws2 = float(up_ws2_t.reshape(()))
    if gate_ws2 != up_ws2:
        raise ValueError(
            f"{prefix}: gate and up weight_scale_2 differ ({gate_ws2} vs {up_ws2}); "
            "FC1 takes a single global scale."
        )
    down_ws2 = float(down_ws2_t.reshape(()))

    w1_weight = _read_byte_matrix(
        get_tensor(f"{prefix}.w1.weight"), f"{prefix}.w1.weight", allow_e4m3=False
    )
    w3_weight = _read_byte_matrix(
        get_tensor(f"{prefix}.w3.weight"), f"{prefix}.w3.weight", allow_e4m3=False
    )
    w2_weight = _read_byte_matrix(
        get_tensor(f"{prefix}.w2.weight"), f"{prefix}.w2.weight", allow_e4m3=False
    )
    w1_scale = _read_byte_matrix(
        get_tensor(f"{prefix}.w1.weight_scale"), f"{prefix}.w1.weight_scale", allow_e4m3=True
    )
    w3_scale = _read_byte_matrix(
        get_tensor(f"{prefix}.w3.weight_scale"), f"{prefix}.w3.weight_scale", allow_e4m3=True
    )
    w2_scale = _read_byte_matrix(
        get_tensor(f"{prefix}.w2.weight_scale"), f"{prefix}.w2.weight_scale", allow_e4m3=True
    )

    with _SLOT_CLAIM_LOCK:
        if local_slot_id in experts._nvfp4_loaded_slots:
            raise ValueError(f"NVFP4 expert slot {local_slot_id} was already loaded.")
        experts._nvfp4_loaded_slots.add(local_slot_id)

    try:
        device = experts.fc1_weight.device
        shard_args = dict(
            intermediate_size=experts.intermediate_size,
            moe_tp_size=experts.tp_size,
            moe_tp_rank=experts.tp_rank,
            device=device,
        )

        # FC1 weights: [w3; w1] -> gated-act reorder + epilogue-tile row shuffle.
        dst_fc1 = experts.fc1_weight.data[local_slot_id]
        dst_w3, dst_w1 = dst_fc1.chunk(2, dim=0)
        dst_w3.copy_(_slice_and_pad_tp_shard(w3_weight, dst_w3.shape, 0, 1, **shard_args))
        dst_w1.copy_(_slice_and_pad_tp_shard(w1_weight, dst_w1.shape, 0, 1, **shard_args))
        dst_fc1.copy_(
            _shuffle_rows(dst_fc1, _w3_w1_permute_indices(dst_fc1)),
            non_blocking=device.type == "cuda",
        )

        # FC2 weights: column-sharded w2 -> epilogue-tile row shuffle.
        dst_fc2 = experts.fc2_weight.data[local_slot_id]
        dst_fc2.copy_(
            _slice_and_pad_tp_shard(w2_weight, dst_fc2.shape, 1, _VALUES_PER_BYTE, **shard_args),
            non_blocking=device.type == "cuda",
        )
        dst_fc2.copy_(
            _shuffle_rows(dst_fc2, _w2_permute_indices(dst_fc2)), non_blocking=device.type == "cuda"
        )

        # FC1 block scales: [w3_sf; w1_sf] -> gated-act reorder + shuffle + 128x4 interleave.
        dst_fc1_sf = experts.fc1_weight_scale.data[local_slot_id]
        dst_w3_sf, dst_w1_sf = dst_fc1_sf.chunk(2, dim=0)
        dst_w3_sf.copy_(_slice_and_pad_tp_shard(w3_scale, dst_w3_sf.shape, 0, 1, **shard_args))
        dst_w1_sf.copy_(_slice_and_pad_tp_shard(w1_scale, dst_w1_sf.shape, 0, 1, **shard_args))
        fc1_sf_shape = dst_fc1_sf.shape
        fc1_sf_perm = _w3_w1_permute_indices(
            dst_fc1_sf.view(float4_sf_dtype), num_elts_per_sf=NVFP4_SF_VEC_SIZE
        )
        fc1_sf_shuffled = _shuffle_rows(dst_fc1_sf.view(float4_sf_dtype), fc1_sf_perm)
        fc1_sf_interleaved = _interleave_scales(fc1_sf_shuffled.reshape(fc1_sf_shape))
        dst_fc1_sf.copy_(fc1_sf_interleaved.view(torch.uint8).reshape(fc1_sf_shape))

        # FC2 block scales: column-sharded w2_sf -> shuffle + 128x4 interleave.
        dst_fc2_sf = experts.fc2_weight_scale.data[local_slot_id]
        dst_fc2_sf.copy_(
            _slice_and_pad_tp_shard(w2_scale, dst_fc2_sf.shape, 1, NVFP4_SF_VEC_SIZE, **shard_args)
        )
        fc2_sf_shape = dst_fc2_sf.shape
        fc2_sf_perm = _w2_permute_indices(
            dst_fc2_sf.view(float4_sf_dtype), num_elts_per_sf=NVFP4_SF_VEC_SIZE
        )
        fc2_sf_shuffled = _shuffle_rows(dst_fc2_sf.view(float4_sf_dtype), fc2_sf_perm)
        fc2_sf_interleaved = _interleave_scales(fc2_sf_shuffled.reshape(fc2_sf_shape))
        dst_fc2_sf.copy_(fc2_sf_interleaved.view(torch.uint8).reshape(fc2_sf_shape))

        experts.fc1_alpha.data[local_slot_id] = gate_ws2
        experts.fc2_alpha.data[local_slot_id] = down_ws2
    except Exception:
        with _SLOT_CLAIM_LOCK:
            experts._nvfp4_loaded_slots.discard(local_slot_id)
        raise
