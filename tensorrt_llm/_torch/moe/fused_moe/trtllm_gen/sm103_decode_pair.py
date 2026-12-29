# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe FC1 and FC2 for six rows of the dynamic MoE TP4 x EP2 or EP4 split of the NVFP4 runner on SM103, bit for bit
the runner's cubins. ``FP4BlockScaleMoERunner`` runs them where the model declares ``sm103_decode_pair``."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import moe_lowm_fc1
from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2_k128 import moe_lowm_fc2, num_sms
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm.logger import logger

from . import decode_moe

if TYPE_CHECKING:
    from ....custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoEInputs

# The tile-8 CTAs that the dynamic EP2 and EP4 tables bound for six rows at top-6 (``routing_max_ctas``).
_SPLIT_TILES = (18, 9)
_TILE = 8
# SMs the FC2 grid leaves to the shared expert on the other stream.
_FC2_RESERVE_SMS = 24
# The units of the nine EP4 tiles: FC1 over 1152 gated rows (one block per SM), FC2 over 5120 rows (three per SM).
_EP4_FC1_UNITS = 9 * 1152 // 128
_EP4_FC2_UNITS = 9 * 5120 // 128
_EP4_FC2_CTAS_PER_SM = 3
# (device, FC2 tile K, tiles) run once outside capture; a capture only takes compiled kernels.
_ready: set[tuple[torch.device, int, int]] = set()


@functools.lru_cache(maxsize=None)
def _ep4_reserves(device: torch.device) -> tuple[int, Optional[int]]:
    """The SMs the EP4 FC1 and FC2 grids leave free so that each block takes one unit, from the device's SM count;
    None for the FC2 where the device has too few SMs for its grid."""
    sms = num_sms(device)
    fc2_sms = _EP4_FC2_UNITS // _EP4_FC2_CTAS_PER_SM
    return sms - _EP4_FC1_UNITS, (sms - fc2_sms if sms >= fc2_sms else None)


def _fits(
    a: FP4BlockScaleMoEInputs,
    act_type: int,
    tables: torch.Tensor,
    tiles: tuple[int, ...],
    max_ctas: int,
) -> bool:
    """Whether the call is a six-row dynamic EP2 or EP4 layout the pair is built for, on the tile-8 tables."""
    if not (
        TRTLLM_ENABLE_PDL
        and act_type == ActType_TrtllmGen.SwiGlu
        and max_ctas in _SPLIT_TILES
        and decode_moe.sm103_lowm_moe_supported(a.hidden_states.device)
        and tiles in ((_TILE,), (_TILE, 16, 32))
        and tables.ndim == 3
        and tables.shape[:2] == (len(tiles), 5)
        and tables.shape[2] >= max_ctas * _TILE + 1
        and tables.shape[2] % 4 == 0
        and tables.is_contiguous()
        and tables.dtype == torch.int32
        and tables.device == a.hidden_states.device
        and tables.data_ptr() % 16 == 0
        and a.gemm1_bias is None
        and a.gemm1_alpha is None
        and a.gemm1_beta is None
        and a.gemm2_bias is None
    ):
        return False
    tensors = (
        (a.hidden_states, (6, 2560), torch.uint8, 16),
        (a.hidden_states_scale, (6 * 320,), torch.float8_e4m3fn, 16),
        (a.gemm1_weights, (384, 1152, 2560), torch.uint8, 32),
        (a.gemm1_weights_scale, (384, 1152, 320), torch.float8_e4m3fn, 16),
        (a.gemm2_weights, (384, 5120, 288), torch.uint8, 32),
        (a.gemm2_weights_scale, (384, 5120, 36), torch.float8_e4m3fn, 16),
        (a.gemm1_clamp_limit, (384,), torch.float32, 4),
        (a.output1_scale_scalar, (384,), torch.float32, 4),
        (a.output1_scale_gate_scalar, (384,), torch.float32, 4),
        (a.output2_scale_scalar, (384,), torch.float32, 4),
        (a.topk_ids, (6, 6), torch.int32, 4),
        (a.topk_weights, (6, 6), torch.bfloat16, 2),
    )
    return all(
        t is not None
        and t.shape == shape
        and t.dtype == dtype
        and t.device == tables.device
        and t.is_contiguous()
        and t.data_ptr() % align == 0
        for t, shape, dtype, align in tensors
    )


def try_sm103_decode_pair(
    args: FP4BlockScaleMoEInputs,
    act_type: int,
    tables: torch.Tensor,
    tiles: tuple[int, ...],
    max_ctas: int,
    cubin_tile_k: int,
) -> list[torch.Tensor] | None:
    """The runner's un-finalized triple from the CuTe pair on the routing tables, or None for any other call. FC2
    reproduces the zero tail of the runner's FC2 tile K."""
    if cubin_tile_k not in (256, 512) or not _fits(args, act_type, tables, tiles, max_ctas):
        return None
    device = tables.device
    key = (device, cubin_tile_k, max_ctas)
    if torch.cuda.is_current_stream_capturing() and key not in _ready:
        return None
    # The EP4 split runs one FC1 block per unit; with the 256-K FC2 cubin the FC2 also runs one block per unit, on
    # three stages and three CTAs per SM.
    ep4 = max_ctas == _SPLIT_TILES[1]
    fc1_reserve, fc2_single_reserve = _ep4_reserves(device) if ep4 else (0, None)
    single = ep4 and cubin_tile_k == 256 and fc2_single_reserve is not None
    fc2_reserve = fc2_single_reserve if single else _FC2_RESERVE_SMS
    t = tables[0]
    p2t, batch, limit, count = t[1], t[2, :max_ctas], t[3, :max_ctas], t[4, :1]
    rows = max_ctas * _TILE
    hidden = torch.empty((rows, 288), dtype=torch.uint8, device=device)
    scales = torch.empty(rows * 36, dtype=torch.uint8, device=device)
    output = torch.empty((rows, 5120), dtype=torch.bfloat16, device=device)
    moe_lowm_fc1(
        args.hidden_states,
        args.hidden_states_scale.view(torch.uint8).view(6, 320),
        p2t,
        args.gemm1_weights,
        args.gemm1_weights_scale.view(torch.uint8),
        args.output1_scale_gate_scalar,
        args.output1_scale_scalar,
        args.gemm1_clamp_limit,
        batch,
        limit,
        count,
        hidden,
        scales,
        tile_k=512,
        num_stages=5,
        ctas_per_sm=1,
        mma_k=64,
        reserve_sms=fc1_reserve,
        # FC2 launches during each CTA's first unit, once FC1 has waited for the routing
        last_wave_pdl=False,
        tmem_fences=True,
        single_unit=single,
    )
    # FC2 loads its weights before its dependency wait
    moe_lowm_fc2(
        hidden,
        scales,
        args.gemm2_weights,
        args.gemm2_weights_scale.view(torch.uint8),
        args.output2_scale_scalar,
        batch,
        limit,
        count,
        output,
        cubin_k_tile=cubin_tile_k,
        mma_k=64,
        skip_tail=True,
        batch_b_scales=True,
        wide_prefetch=-1,
        bounded_epilogue=True,
        num_stages=3 if single else 4,
        ctas_per_sm=_EP4_FC2_CTAS_PER_SM if single else None,
        reserve_sms=fc2_reserve,
        tmem_fences=True,
        single_unit=single,
    )
    # FC2 releases its dependents after its wait; the next boundary may take its early clear.
    decode_moe.record_fc2(output)
    if torch.cuda.is_current_stream_capturing():
        logger.info_once(
            f"SM103 CuTe decode pair captured for six rows with FC2 tile K={cubin_tile_k}, "
            f"first-wave release and {fc2_reserve} reserved SMs",
            key="sm103_cute_decode_pair",
        )
        if ep4:
            logger.info_once(
                "SM103 captured the nine-tile EP4 decode pair", key="sm103_ep4_decode_pair"
            )
            logger.info_once(
                f"SM103 captured {_EP4_FC1_UNITS} FC1 blocks for the nine-tile EP4 decode pair",
                key="sm103_ep4_compact_fc1",
            )
        if single:
            logger.info_once(
                "SM103 captured one unit per active EP4 FC1 block", key="sm103_ep4_fc1_unit"
            )
            logger.info_once(
                "SM103 captured one unit per active EP4 FC2 block", key="sm103_ep4_fc2_unit"
            )
    _ready.add(key)
    return [
        output,
        torch.empty_like(args.topk_weights),
        torch.empty((0, _TILE), dtype=torch.int32, device=device),
    ]
