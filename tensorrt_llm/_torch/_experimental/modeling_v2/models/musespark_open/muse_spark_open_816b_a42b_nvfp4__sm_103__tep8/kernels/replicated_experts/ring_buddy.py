# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``replicated_experts``: ring-buddy replicated experts with per-step balanced placement.

Under tep8 expert parallelism rank ``r`` owns experts ``[32r, 32r+32)``. At the
DFlash verify width the eight rows select ~30 distinct experts per layer, so
the per-rank count follows a balls-into-bins spread and every rank waits in
the finalize all-reduce for the one that streams the most expert weights.

``install`` gives every MoE layer (the 60 NVFP4 layers and the two BF16
layers the checkpoint leaves unquantized) a second copy of its ring
predecessor's processed expert tensors -- gathered from that rank once, after
the built-in loader finished, so the copy is bitwise the owner's -- stacked as
``[own block | predecessor's block]`` (64 local experts). The built-in
parameters are re-bound as views of the stack's first half, so the own block
is stored once.

Each decode step (``M <= 16`` rows), the routing method's call additionally
runs ``ops/moe/ring_buddy_assign`` on the main stream. In the built-in MoE
input schedule it overlaps the pool/quantize work of the preparation stream;
where the main stream is the longer branch instead (the router after the pool
GEMM, or a shorter pool branch), it sits on the critical path in place of the
BF16 cast of the routing weights that it makes unnecessary, which is why it is
one small program. It places every selected expert
on its owner or its successor so the busiest rank runs as few experts as the
ring allows, and rewrites the top-k ids into this rank's stacked id space. The
expert call then runs over the stacked tensors with a 64-expert local window.
Its unfinalized output feeds the built-in fused finalize all-reduce unchanged:
the placement partitions the (token, slot) pairs across ranks, so the
cross-rank sum still adds every selected expert row exactly once.

Rounding-different from the built-in path: the finalize all-reduce rounds each
rank's partial sum to BF16 before adding the ranks, and the placement changes
which expert rows share a partial. Expert selection is unchanged.

Prefill rows and any call the stacked path does not cover take the built-in
expert call, which now reads the own-block views.

This module is a load-time installer, not an op: it patches the built-in
modules once the weights are final, so it sits beside ``modeling.py`` and is
imported only when ``replicated_experts`` is planned. Its one kernel is the
``ops/moe/ring_buddy_assign`` entry; with ``persistent_experts`` the NVFP4 layers' stacked
call is the ``ops/moe/persistent_experts`` entry instead of TRTLLM-gen's
runner, which hands the finalize the per-slot row map of
``expert_rows.py``; with ``bf16_routed_experts`` the BF16 layers' stacked call is the
``ops/moe/bf16_routed_experts`` entry, the same FlashInfer op on unpacked
routing.

``three_window_placement`` (``windows=3``, with ``persistent_experts`` and ``moe_prologue``)
gives every NVFP4 layer
whose stacked call is the persistent kernel a third window: the stack becomes
``[own | predecessor | second predecessor]`` (96 local experts), and on the
decode steps the prologue's routed pool kernel places (at most 8 rows) it places
over the three windows (``ring_windows.py``, ``PLACE_BALANCE3``) and records
the 96-expert window with the placement; the experts then run over the whole
stack. Every other call keeps the two-window placement over the stack's
first 64 experts, which are the two-window stack byte for byte. The two BF16
layers keep two windows.

``half_window_experts`` (``half=True`` with ``windows=1``, ``persistent``, tep4 only)
gives every NVFP4 layer the persistent kernel serves the half window: its stack is
``[own block | the predecessor's experts 32..63]`` (96 local experts, about +48 GiB
per rank over the own blocks of 60 layers), and on the decode steps the prologue's
routed kernel places (at most 8 rows) it places with the half-window flow
(``ring_windows.place_half``, ``PLACE_HALF``) and records the 96-expert window. The
other decode calls of those layers, up to ``HALF_MAX_ROWS`` rows (the 16..32-row steps
of two to four requests), take the same flow from ``ring_buddy_assign(half=True)`` and
run the whole stack too: the persistent kernel up to its row limit, TRTLLM-gen's
pre-routed call over the 96 local experts above it. Every call of the other layers
keeps the owner-only window over the own block.

Ring sizes (``ring_size``): tep8 (8 ranks, 32-expert blocks, the description
above), tep4 (4 ranks on one tray, 64-expert blocks, ``ring_buddy_assign``
with ``ranks=4``) and tep16 (16 ranks over four trays, 16-expert blocks,
``ranks=16``). Any other mapping keeps the built-in path on every layer.

tep16 (``windows=4``, the ``three_window_placement`` analogue there): every NVFP4 layer
the persistent kernel serves stacks four ring windows ``[own | b-1 | b-2 | b-3]`` (64
local experts, the persistent kernel's 64-expert build), placed by the prologue's
routed pool kernel (``ring_windows.place`` with four windows, ``PLACE_BALANCE4``) on
the decode steps of at most 8 rows; every other call places two windows over the
stack's first 32 experts (``ring_buddy_assign`` with ``ranks=16``). The BF16 layers
keep two windows. ``windows=3`` is the same at tep16 with a 48-expert stack, which no
persistent build serves: refused there.

``windows=1`` is the owner-only window: no replication, the "stack" is the
rank's own parameters themselves (nothing is allocated or gathered), and the
placement keeps every expert on its owner (``balance=False``), so the stacked
call over ``BLOCK`` local experts reproduces plain expert parallelism. It is how
``persistent_experts`` and ``bf16_routed_experts`` are served without
``replicated_experts``, e.g. at tep4, where a second window costs about
113 GiB per rank (a 64-expert block of 62 layers). The prologue's routed kernel
reads such a layer as ``PLACE_OWNER`` (balance off, ``static_from`` the block
size), and ``early_expert_ids`` reads its stacks like any other. A third window
is refused at tep4 (it would not fit next to the KV cache), and two windows
there have no persistent-kernel build (128 experts): their NVFP4 stacked
call stays TRTLLM-gen's.
"""

from __future__ import annotations

import functools
import types
from typing import Dict, List, Optional

import torch

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ... import dispatch as _tp_agreement
from ...ops.moe import prerouted_experts as _prerouted
from ...ops.moe.ring_buddy_assign import (
    BLOCK,
    EXPERTS,
    HALF_SPAN,
    RANKS,
    TOP_K,
    block_of,
    ring_buddy_assign,
)
from ...sm107_defaults import env as _sm107_env

#: Decode rows the stacked path serves; larger calls keep the built-in path.
MAX_ROWS = 16

#: Decode rows the stacked path serves on a half-window layer (``half_window_experts``):
#: up to four requests' verify steps, the slots of one ``ring_buddy_assign`` program.
HALF_MAX_ROWS = 32

#: The static placement: local experts from this index up run on the successor at
#: every step (4 of 32 per block, about the share the balanced placement
#: moves in a verify step).
STATIC_FROM = 28

#: Opt-in (the TEP8 counterpart of the TEP4
#: prerouted path): with ``MUSESPARK_OPEN_TEP8_PREROUTED=1`` the NVFP4 layers' 9..64-row decode calls on the tep8
#: two-window stack (64 experts) take their routing tables from ``ring_buddy_assign`` (``meta_tile``, the
#: same one-program kernel that places the step) and run FC1 / FC2 through TRT-LLM's
#: ``fp4_block_scale_moe_prerouted`` op (the MoE runner without its routing kernel), at the tactic the
#: stock call would run (the decode table's, else the autotuner's cached choice) when that tactic has
#: 8-token tiles. Every expert row is bitwise the stock call's; only the order of an expert's rows in the
#: permuted space differs (the routing kernel orders them by arrival, the tables by token). Calls the op
#: does not serve keep the stock call. Unset: today's path. The call is ``ops/moe/prerouted_experts``'
#: backend; on a build without the op, ring_buddy_assign writes no tables
#: (``prerouted_experts.available``) and every call is the stock call.
_TEP8_PREROUTED = _sm107_env("MUSESPARK_OPEN_TEP8_PREROUTED", "") == "1"
_PREROUTED_TILE = 8
#: ``MUSESPARK_OPEN_TEP8_PREROUTED_MAX_ROWS=128`` (default 64; with ``MUSESPARK_OPEN_TEP8_RING_BUDDY_MAX_ROWS=128``,
#: which balances the 65..128-row steps on the two-window stack too) also takes the 65..128-row two-window calls
#: (9..16 requests at K = 7) prerouted. Their tables are written for the tile the stock call runs there (the op's
#: fallback config: tile nextPowerOfTwo(rows * top_k / 64) = 16, ``_prerouted_tile``), so every expert row stays
#: bitwise the stock two-window call's; a call whose stock tactic has another tile keeps the stock call.
_TEP8_PREROUTED_MAX_ROWS = int(_sm107_env("MUSESPARK_OPEN_TEP8_PREROUTED_MAX_ROWS", "") or 64)
if _TEP8_PREROUTED_MAX_ROWS not in (64, 128):
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_PREROUTED_MAX_ROWS={_TEP8_PREROUTED_MAX_ROWS}: 64 or 128"
    )
_TEP8_PREROUTED_ROWS = range(9, _TEP8_PREROUTED_MAX_ROWS + 1)
#: ``MUSESPARK_OPEN_TEP8_PREROUTED_TILE_MISS=1``: a cached stock tactic at another tile than the tables' is treated as a
#: cache miss (the default config at the tables' tile) instead of sending the call back to the stock call and its
#: routing kernel, as the sm107 target does. GB300's autotuner cache holds 16- / 32-token tiles at 9..64 rows, so
#: without it no call is prerouted. Unset: unchanged.
_TEP8_PREROUTED_TILE_MISS = _sm107_env("MUSESPARK_OPEN_TEP8_PREROUTED_TILE_MISS", "") == "1"
#: Windows other than the two-window stack whose calls also run prerouted: ``online_replicas`` adds its
#: ``32 + R`` window when it installs (opt-in); empty otherwise.
_EXTRA_PREROUTED_WINDOWS: set = set()


#: ``MUSESPARK_OPEN_TEP8_WIDE_BALANCE_ROWS=<129..256>`` (default unset = off; the wide balance
#: program) raises the NVFP4 layers' ring-buddy cap to that many rows: above
#: 128 rows each step's balanced placement runs on ring_buddy_assign's per-expert wide program and the stacked
#: two-window call keeps the runner's routed default (no prerouted tables). The BF16 layers keep their cap. Not
#: bitwise vs the owner-only path (the finalize partials round per rank), like every balanced placement.
_TEP8_WIDE_BALANCE_ROWS = int(_sm107_env("MUSESPARK_OPEN_TEP8_WIDE_BALANCE_ROWS", "") or 0)
if _TEP8_WIDE_BALANCE_ROWS and not 129 <= _TEP8_WIDE_BALANCE_ROWS <= 256:
    raise ValueError(f"MUSESPARK_OPEN_TEP8_WIDE_BALANCE_ROWS={_TEP8_WIDE_BALANCE_ROWS}: 129..256")

#: ``MUSESPARK_OPEN_TEP8_ROUTE_TAIL`` (default unset = off; ``ops/moe/route_tail``, imported only when set): the
#: NVFP4 layers' balanced two-window decode calls take a shorter chain from the router logits to FC1, bit for bit.
#: ``wide`` (129..256 rows, with ``MUSESPARK_OPEN_TEP8_WIDE_BALANCE_ROWS``): the router GEMM hook
#: (``kernels/router_gemm/router.py``) routes and places the call and writes its prerouted tables at the stock expert
#: call's tile, so the expert call runs prerouted (no runner routing kernel). ``narrow`` (97..128 rows): a call the
#: routing memo does not hold (no router-push step A) is routed by a PDL launch of ``_full_routing_kernel``'s body.
#: ``push128`` is read by ``ops/moe/router_push``. ``1`` = narrow,wide, or a comma list.
_ROUTE_TAIL_ENV = "MUSESPARK_OPEN_TEP8_ROUTE_TAIL"
#: ``wide_cuda``: one control block per installed layer (``ops/moe/route_tail_cuda``)
_ROUTE_TAIL_SLOTS: List[int] = []
_route_tail = None
if (_sm107_env(_ROUTE_TAIL_ENV, "") or "").strip().lower() not in ("", "0", "off"):
    from ...ops.moe import route_tail as _route_tail


def _prerouted_tile(rows: int) -> int:
    """The token tile of the prerouted tables of a ``rows``-row two-window call: 8 up to 64 rows, 16 above
    (the fallback tile of the 64-expert window at 65..128 rows)."""
    return _PREROUTED_TILE if rows <= 64 else 2 * _PREROUTED_TILE


#: ``MUSESPARK_OPEN_TEP8_PREROUTED_STOCK_TILE=1``: the tables of a prerouted call are written for the token tile of the
#: stock call's tactic (the autotuner's cached choice, learned at the row count's first eager call), so the call is
#: prerouted at the stock tactic. GB300's caches hold 16- / 32-token tiles at 9..64 rows and 64 at 65..128, so the
#: ``_prerouted_tile`` tables never match. Tile placement still costs ``_prerouted_tile`` tiles (``cost_tile``): the
#: placement and every expert row are unchanged. Unset: unchanged. ``..._TILE_MISS=1`` takes precedence (its tactic is
#: the 8-token default config).
_STOCK_TILE = _sm107_env("MUSESPARK_OPEN_TEP8_PREROUTED_STOCK_TILE", "") == "1"
#: ``(device index, rows) -> token tile`` of the stock call, learned by ``_tep8_prerouted_call``.
_stock_tiles: Dict[tuple, int] = {}


def _meta_tile(device_index: int, rows: int) -> int:
    """The token tile of the tables ``ring_buddy_assign`` writes for a ``rows``-row two-window call."""
    if _STOCK_TILE and rows in _TEP8_PREROUTED_ROWS:
        return _stock_tiles.get((device_index, rows), _prerouted_tile(rows))
    return _prerouted_tile(rows)


def _stock_tactic(
    x,
    x_sf,
    stacks,
    local_ids,
    weights_bf16,
    intermediate,
    window,
    routing_method_type,
    act_type,
    tune_max_num_tokens,
    any_tile: bool = False,
):
    """The ``(tile_n, config)`` the stock ``fp4_block_scale_moe_runner`` call runs on these inputs: the
    autotuner's cached choice, looked up as that op looks it up, else (cache miss) the op's fallback, the
    runner's default config. None while tuning, or when that fallback's tile is not ``_prerouted_tile``'s
    (``any_tile``: whatever its tile, the route-tail tables are written for it)."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        FP4BlockScaleMoERunner,
        prepare_dummy_topk_and_hook,
    )

    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None
    key = (
        x.fp4_tensor.device.index,
        window,
        x.fp4_tensor.shape[0],
        intermediate,
        act_type,
        routing_method_type,
    )
    cached = _prerouted_state.get(("tactic", key))
    if cached is not None:
        return cached
    runner = FP4BlockScaleMoERunner(
        EXPERTS,
        TOP_K,
        None,
        None,
        intermediate,
        0,
        window,
        None,
        routing_method_type,
        False,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=False,
    )
    logits, weights, ids, config = prepare_dummy_topk_and_hook(
        routing_method_type=routing_method_type,
        topk_weights=weights_bf16,
        topk_ids=local_ids,
        hidden_states=x.fp4_tensor,
        routing_logits=None,
        base_tuning_config=runner.tuning_config,
        top_k=TOP_K,
        num_experts=EXPERTS,
        local_num_experts=window,
        n_group=None,
        topk_group=None,
        routed_scaling_factor=None,
        hidden_states_index=2,
        local_expert_offset=0,
        use_dp=False,
    )
    inputs = [
        logits,
        None,
        x.fp4_tensor,
        x_sf,
        stacks["w3_w1_weight"],
        stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
        None,
        None,
        None,
        None,
        stacks["w2_weight"],
        stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
        None,
        stacks["fc31_scale_c"],
        stacks["fc31_alpha"],
        stacks["fc2_alpha"],
        weights,
        ids,
    ]
    _, tactic = tuner.choose_one("trtllm::fp4_block_scale_moe_runner", [runner], config, inputs)
    rows = x.fp4_tensor.shape[0]
    missed = tactic is None or isinstance(tactic, int) or -1 in tuple(tactic)
    cached_tile = None if missed else int(tactic[0])
    if missed or (_TEP8_PREROUTED_TILE_MISS and cached_tile != _prerouted_tile(rows)):
        # No tuned entry (e.g. an engine whose autotuner never sees these stacked shapes): the op then
        # runs its fallback, the runner's default config at tile nextPowerOfTwo(rows * top_k / window),
        # clamped to its smallest tile (8).
        avg = -(-rows * TOP_K // window)
        tile = max(8, 1 << max(avg - 1, 0).bit_length())
        if (
            tile != _prerouted_tile(rows)
            and not any_tile
            and window not in _EXTRA_PREROUTED_WINDOWS
        ):
            return None
        hidden = 2 * x.fp4_tensor.shape[1]
        ext = _prerouted_ext("moe3")
        if ext is None:
            return None
        tactic = (
            tile,
            int(ext.default_config(tile, TOP_K, hidden, intermediate, window, rows, act_type)),
        )
        if cached_tile is not None:
            logger.info_once(
                f"[musespark_open] tep8 prerouted experts: the {window}-expert stacked-window tactic cached at "
                f"tile {cached_tile} is not used; FC1 / FC2 run the default config at tile {tile} "
                "(MUSESPARK_OPEN_TEP8_PREROUTED_TILE_MISS=1)",
                key=f"musespark_open.tep8_prerouted.cached_tile_{window}_{cached_tile}_{tile}",
            )
    else:
        tactic = (int(tactic[0]), int(tactic[1]))
    _prerouted_state[("tactic", key)] = tactic
    return tactic


def _tep8_prerouted_call(
    stacks,
    x,
    x_sf,
    local_ids,
    weights_bf16,
    meta,
    intermediate,
    window,
    act_type,
    routing_method_type,
    tune_max_num_tokens,
    tactic=None,
):
    """FC1 / FC2 of a two-window call on ``ring_buddy_assign``'s tables, or None (the stock call)."""
    rows = x.fp4_tensor.shape[0]
    # route-tail wide calls (129..256 rows) carry tables at the stock tactic's tile (``_route_tail_tile``)
    wide = _route_tail is not None and _route_tail.wide_takes(rows)
    if (
        (rows not in _TEP8_PREROUTED_ROWS and not wide)
        or meta.get("rows") != rows
        or (window != 2 * BLOCK and window not in _EXTRA_PREROUTED_WINDOWS)
        or (
            window == 2 * BLOCK
            and meta.get("tile") != _meta_tile(x.fp4_tensor.device.index, rows)
            and not wide
        )
    ):
        return None
    if tactic is None:
        tactic = _stock_tactic(
            x,
            x_sf,
            stacks,
            local_ids,
            weights_bf16,
            intermediate,
            window,
            routing_method_type,
            act_type,
            tune_max_num_tokens,
            any_tile=wide,
        )
    if tactic is None or tactic[0] != meta.get("tile"):
        if _STOCK_TILE and tactic is not None and tactic[0] in (8, 16, 32, 64):
            key = (x.fp4_tensor.device.index, rows)
            if key not in _stock_tiles:
                logger.info_once(
                    f"[musespark_open] tep8 prerouted experts: {rows}-row calls write {tactic[0]}-token tables "
                    "(the stock tactic's tile) from the next call (MUSESPARK_OPEN_TEP8_PREROUTED_STOCK_TILE=1)",
                    key=f"musespark_open.prerouted_stock_tile_{rows}",
                )
            _stock_tiles[key] = tactic[0]
        return None
    ext = _prerouted_ext("moe3")
    if ext is None:
        return None
    device = x.fp4_tensor.device
    dummy = _prerouted_state.get(("tep8_indexes", device))
    if dummy is None:
        most = _TEP8_PREROUTED_ROWS[-1]
        if _route_tail is not None and _route_tail.wide_enabled():
            most = max(most, _route_tail.WIDE_ROWS[-1])
        dummy = torch.zeros(most * TOP_K, dtype=torch.int32, device=device)
        _prerouted_state[("tep8_indexes", device)] = dummy
    return ext.moe(
        x.fp4_tensor,
        x_sf,
        stacks["w3_w1_weight"],
        stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
        stacks["w2_weight"],
        stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
        stacks["fc31_scale_c"],
        stacks["fc31_alpha"],
        stacks["fc2_alpha"],
        local_ids,
        weights_bf16,
        meta["e2p"],
        meta["p2t"],
        meta["c2b"],
        meta["c2m"],
        meta["nnc"],
        meta["tnp"],
        dummy,
        EXPERTS,
        TOP_K,
        intermediate,
        0,
        window,
        tactic[0],
        tactic[1],
        act_type,
        False,
    )


#: Per-expert tensors the expert call reads, per expert format, in the order
#: the stack is built. Every one is indexed by local expert first. ``nvfp4`` is
#: the native TRTLLM-gen NVFP4 leaf (60 layers); ``bf16`` the FlashInfer
#: TRTLLM-gen BF16 leaf of the two quantization-excluded layers (0 and 61).
STACKED = {
    "nvfp4": (
        "w3_w1_weight",
        "w3_w1_weight_scale",
        "w2_weight",
        "w2_weight_scale",
        "fc31_scale_c",
        "fc31_alpha",
        "fc2_alpha",
    ),
    "bf16": ("w3_w1_weight", "w2_weight"),
}

#: Experts gathered per collective while replicating; bounds the transient
#: buffer to RANKS * this many experts of the largest tensor.
_GATHER_CHUNK = 4


def _version(tensor: torch.Tensor) -> Optional[int]:
    """``tensor._version``, or None for an inference tensor, which has no counter.

    Serving runs the forward under ``torch.inference_mode()``, where reading
    ``_version`` raises.
    """
    return None if tensor.is_inference() else tensor._version


def _backend(moe):
    return getattr(moe.experts, "backend", moe.experts)


def expert_format(moe) -> Optional[str]:
    """``nvfp4`` or ``bf16`` for the two expert leaves this feature drives, else None."""
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.flashinfer_bf16 import (
        FlashinferTrtllmGenBf16Impl,
    )

    backend = _backend(moe)
    if getattr(backend, "has_nvfp4", False) and isinstance(
        getattr(backend, "op_backend", None), TRTLLMOpBackend
    ):
        return "nvfp4"
    if type(backend) is FlashinferTrtllmGenBf16Impl:
        return "bf16"
    return None


def ring_size(mapping) -> Optional[int]:
    """The expert-parallel ring ``mapping`` gives this feature: 8 ranks (tep8), 4 (tep4), 16 (tep16), else None."""
    tp = getattr(mapping, "tp_size", None)
    if tp == 8:
        return 8
    elif tp == 4:
        return 4
    elif tp == 16:
        return 16
    return None


#: The ring windows ``three_window_placement`` stacks per ring size: three at tep8 (96 experts), four at
#: tep16 (64 experts: the persistent kernel's 64-expert build). tep4 has none (it does not fit).
MULTI_WINDOWS = {8: 3, 16: 4}


_WINDOW_WORDS = {3: "three", 4: "four"}


def multi_windows(mapping) -> Optional[int]:
    """The windows ``three_window_placement`` installs on ``mapping``'s ring (``MULTI_WINDOWS``), or None."""
    return MULTI_WINDOWS.get(ring_size(mapping))


def eligible(moe, mapping: Mapping) -> Optional[str]:
    """Why this MoE layer cannot take the stacked path, or None if it can."""
    backend = _backend(moe)
    if getattr(moe.experts, "comm", None) is not None:
        return "the layer has an external MoE communication strategy"
    kind = expert_format(moe)
    if kind is None:
        return "the experts are neither the native NVFP4 nor the FlashInfer BF16 TRTLLM-gen leaf"
    ranks = ring_size(mapping)
    if ranks is None or mapping.moe_ep_size != ranks or mapping.moe_tp_size != 1:
        return "the mapping is neither tp8/ep8, tp4/ep4 nor tp16/ep16"
    if mapping.moe_ep_rank != mapping.tp_rank:
        return "the expert-parallel rank differs from the tensor-parallel rank"
    block = block_of(ranks)
    if (
        getattr(backend, "num_slots", None) != EXPERTS
        or getattr(backend, "expert_size_per_partition", None) != block
        or getattr(backend, "slot_start", None) != block * mapping.moe_ep_rank
    ):
        return f"the local expert window is not this rank's contiguous {block}-expert block"
    if getattr(backend, "bias", False):
        return "the experts carry biases"
    for name in ("act_alpha", "act_beta", "act_clamp", "fc31_act_scale"):
        if getattr(backend, name, None) is not None:
            return f"the experts carry {name}"
    for name in STACKED[kind]:
        tensor = getattr(backend, name, None)
        if not isinstance(tensor, torch.Tensor) or tensor.shape[0] != block:
            return f"{name} is not a [{block}, ...] per-expert tensor"
    return None


def _predecessor_block(local: torch.Tensor, mapping: Mapping) -> torch.Tensor:
    """The ring predecessor's copy of ``local`` ([BLOCK, ...]), gathered over the TP group."""
    return _ring_block(local, mapping, 1)


def _window_block(local: torch.Tensor, mapping: Mapping, back: int) -> torch.Tensor:
    """The block of stack window ``back``: the predecessor's, or (three or four windows) one before it."""
    if back == 1:
        return _predecessor_block(local, mapping)
    return _ring_block(local, mapping, back)


def _ring_block(local: torch.Tensor, mapping: Mapping, back: int) -> torch.Tensor:
    """The copy of ``local`` ([BLOCK, ...]) held by the rank ``back`` places back on the ring."""
    source = local.detach().contiguous()
    flat = source.reshape(source.shape[0], -1).view(torch.uint8)
    out = torch.empty_like(flat)
    predecessor = (mapping.tp_rank - back) % mapping.tp_size
    for begin in range(0, flat.shape[0], _GATHER_CHUNK):
        part = flat[begin : begin + _GATHER_CHUNK].contiguous()
        rows = part.shape[0]
        gathered = allgather(part, mapping, dim=0)
        out[begin : begin + rows].copy_(gathered[predecessor * rows : (predecessor + 1) * rows])
        del gathered
    return out.view(source.dtype).reshape(source.shape)


class _State:
    """What one layer's stacked path holds: the stacks, the rank, the step's placement."""

    def __init__(
        self,
        kind: str,
        stacks: Dict[str, torch.Tensor],
        rank: int,
        balance: bool,
        static_from: Optional[int] = None,
        windows: int = 2,
        ranks: int = RANKS,
        half: bool = False,
    ):
        self.kind = kind
        self.stacks = stacks
        self.rank = rank
        # The ring (8 ranks of 32-expert blocks, or 4 of 64) and its block size.
        self.ranks = ranks
        self.block = block_of(ranks)
        # Ring windows the stacks hold (1: the owner-only window, 2, or 3 (tep8) / 4
        # (tep16) with three_window_placement). The stacked call reads the stack prefix
        # of the placement's window: one or two blocks (``default_window``), or the whole
        # stack for the routed kernel's multi-window placement.
        self.windows = windows
        self.default_window = min(windows, 2) * self.block
        self.by_window = {
            window * self.block: {
                name: stack[: window * self.block] for name, stack in stacks.items()
            }
            for window in range(2, windows)
        }
        self.by_window[windows * self.block] = stacks
        # The half window (``half_window_experts``): the owner-only placement over the
        # stack's own block, and the prologue's half-window placement over all of it.
        self.half = half
        self.max_rows = HALF_MAX_ROWS if half else MAX_ROWS
        if not half and self.block == 32:
            # tep8 (32-expert blocks): serve 17..32-row steps (3-4 requests) on the balanced
            # stack too; ring_buddy_assign covers M <= 32 (MAX_SLOTS). Default keeps the image's 16.
            self.max_rows = int(_sm107_env("MUSESPARK_OPEN_TEP8_RING_BUDDY_MAX_ROWS", MAX_ROWS))
            if _TEP8_WIDE_BALANCE_ROWS and kind == "nvfp4" and windows >= 2 and balance:
                # The NVFP4 layers' balanced two-window placement also serves the 129.._ROWS-row decode steps
                # (17..32 requests at K = 7), placed by ring_buddy_assign's wide program (no prerouted tables there).
                self.max_rows = max(self.max_rows, _TEP8_WIDE_BALANCE_ROWS)
        if half:
            self.default_window = self.block
            self.by_window = {
                self.block: {name: stack[: self.block] for name, stack in stacks.items()},
                stacks["w3_w1_weight"].shape[0]: stacks,
            }
        self.active = True
        self.balance = balance
        # With balance off: local experts static_from.. of every block run on
        # the successor at every step (the static placement); the block size = none.
        self.static_from = self.block if static_from is None else static_from
        # (router_logits, its version, local_ids, weights_bf16, stats) of the
        # current layer call, plus its window (local experts) when it is not
        # the two-window 64 (the three-window placement in the prologue's routed kernel).
        self.placement = None
        # The per-rank loads (before, after) of the last placement; kept across
        # memo clears for the shadow validation mode.
        self.last_stats = None

    def current(self, router_logits: torch.Tensor):
        """The placement computed from ``router_logits`` as it is now, or None."""
        placement = self.placement
        if (
            placement is None
            or placement[0] is not router_logits
            or placement[1] != _version(router_logits)
        ):
            return None
        return placement


def _replicate(
    moe, kind: str, mapping: Mapping, windows: int = 2, half: bool = False
) -> Dict[str, torch.Tensor]:
    """The layer's stacks of ``windows`` ring windows; ``windows=1`` is the parameters themselves.

    ``half``: the half window, ``[own block | the predecessor's upper half]``.
    """
    backend = _backend(moe)
    # The built-in loader finalizes the leaf's layout eagerly; finishing any
    # transform still pending here keeps the copies in the layout the kernels
    # read and stops a later transform from re-binding the parameters away
    # from the stack. Idempotent for both leaves.
    backend.quant_method.transform_weights(backend)
    stacks = {}
    for name in STACKED[kind]:
        param = getattr(backend, name)
        own = param.data
        if windows == 1 and not half:
            # The owner-only window: the stacked call reads the parameter itself.
            stacks[name] = own
            continue
        block = own.shape[0]
        if half:
            upper = block // 2
            stack = torch.empty((block + upper, *own.shape[1:]), dtype=own.dtype, device=own.device)
            stack[:block].copy_(own)
            predecessor = _predecessor_block(own[upper:], mapping)
            stack[block:].copy_(predecessor)
            del predecessor
            param.data = stack[:block]
            stacks[name] = stack
            continue
        stack = torch.empty((windows * block, *own.shape[1:]), dtype=own.dtype, device=own.device)
        stack[:block].copy_(own)
        for back in range(1, windows):
            predecessor = _window_block(own, mapping, back)
            stack[back * block : (back + 1) * block].copy_(predecessor)
            del predecessor
        # The built-in path keeps reading the parameter; make it the stack's
        # first half so the own block is stored once.
        param.data = stack[:block]
        stacks[name] = stack
    return stacks


def _refresh(moe, state: _State, mapping: Mapping) -> None:
    """Bring an installed layer's stacks up to date with its parameters, in place.

    A later weight load writes the built-in parameters, which are views of
    the stacks' first halves -- or, if the loader replaced a parameter's
    storage, a new tensor. Either way the own half is made the parameter's
    current bytes again and the predecessor half is gathered anew into the
    existing storage; the hooks are already in place and stay as they are.
    """
    backend = _backend(moe)
    backend.quant_method.transform_weights(backend)
    block = state.block
    for name, stack in state.stacks.items():
        param = getattr(backend, name)
        own = stack[:block]
        if param.data.shape != own.shape or param.data.dtype != own.dtype:
            raise RuntimeError(
                f"replicated_experts: {name} is now {tuple(param.data.shape)} {param.data.dtype}, "
                f"its stack half {tuple(own.shape)} {own.dtype}; cannot refresh in place"
            )
        if param.data.data_ptr() != own.data_ptr():
            own.copy_(param.data)
            param.data = own
        if state.half:
            stack[block:].copy_(_predecessor_block(own[block // 2 :], mapping))
            continue
        for back in range(1, state.windows):
            stack[back * block : (back + 1) * block].copy_(_window_block(own, mapping, back))
    state.placement = None


def _route_tail_layer(state: _State) -> bool:
    """Whether the layer's placement is the balanced tep8 two-window one the route-tail kernels reproduce."""
    return (
        state.active
        and state.kind == "nvfp4"
        and not state.half
        and state.block == 32
        and state.ranks == 8
        and state.windows >= 2
        and state.balance
        and state.static_from == state.block
        and _TEP8_PREROUTED
        and _prerouted.available()
    )


def _route_tail_routing(routing, rows: int) -> bool:
    """``route_tail.routing_eligible`` (the built-in routing method's own conditions)."""
    return _route_tail.routing_eligible(routing, rows)


def _route_tail_logged(kind: str, rows: int, state: _State) -> None:
    key = ("route_tail_logged", kind, rows)
    if key in _prerouted_state:
        return
    _prerouted_state[key] = True
    logger.info(
        f"[musespark_open] route tail ({_ROUTE_TAIL_ENV}): a {rows}-row decode call runs the {kind} kernel "
        f"(rank {state.rank}; routing, placement and prerouted tables in one kernel; logged once per row count)"
    )


def _route_tail_route(routing, state: _State, router_logits: torch.Tensor):
    """``narrow``: ``(selected, weights)`` of a 97..128-row call the routing memo does not hold, from
    ``route_tail.route`` (``_full_routing_kernel``'s body as a PDL dependent of the logits' producer, releasing the
    placement kernel at once), memoized as ``routing.apply`` memoizes it; None: the built-in ``apply``."""
    rows = router_logits.shape[0] if router_logits.ndim == 2 else 0
    if (
        not _route_tail.narrow_takes(rows)
        or rows > state.max_rows
        or rows not in _TEP8_PREROUTED_ROWS
        or not _route_tail_layer(state)
        or state.current(router_logits) is not None
        or not router_logits.is_cuda
        or router_logits.dtype != torch.float32
        or not router_logits.is_contiguous()
        or router_logits.shape[1] != EXPERTS
        or torch.compiler.is_compiling()
        or not _route_tail_routing(routing, rows)
    ):
        return None
    version = _version(router_logits)
    memo = routing._routing_memo
    if memo is not None and memo[0] is router_logits and memo[1] == version:
        # the router push's step A routed this call
        return None
    selected, weights = _route_tail.route(
        router_logits, routing.e_score_correction_bias, float(routing.renorm_eps), False, pdl=True
    )
    routing._routing_memo = (router_logits, version, selected, weights)
    _route_tail_logged("narrow", rows, state)
    return selected, weights


def _route_tail_tile(moe, stacks, window: int, rows: int) -> Optional[int]:
    """The tile of the stock expert call's tactic for a ``rows``-row call over ``window`` local experts
    (``_stock_tactic`` on stand-in tensors of the call's shapes: only the shapes key the lookup), or None while
    tuning. The same rule for every placement mode (``route_tail.Placement.tile``)."""
    backend = _backend(moe)
    w1 = stacks["w3_w1_weight"]
    x = types.SimpleNamespace(
        fp4_tensor=torch.empty((rows, w1.shape[-1]), dtype=torch.uint8, device=w1.device)
    )
    x_sf = torch.empty(rows * w1.shape[-1] * 2 // 16, dtype=torch.float8_e4m3fn, device=w1.device)
    ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=w1.device)
    wbf = torch.empty((rows, TOP_K), dtype=torch.bfloat16, device=w1.device)
    tactic = _stock_tactic(
        x,
        x_sf,
        stacks,
        ids,
        wbf,
        backend.w3_w1_weight.shape[-2] // 2,
        window,
        moe.experts.routing_method.routing_method_type,
        _act_type(backend),
        backend.max_num_tokens,
        any_tile=True,
    )
    return None if tactic is None else int(tactic[0])


class _RingPlacement:
    """``route_tail.Placement`` of a ring-buddy layer: owner or successor, window 64 (``ring_buddy_assign``)."""

    kind = "ring"

    def __init__(self, moe, state: _State):
        self.moe = moe
        self.state = state
        self.window = state.default_window
        self.rank = state.rank
        self._tiles: Dict[int, int] = {}

    def tile(self, rows: int) -> Optional[int]:
        if rows not in self._tiles:
            tile = _route_tail_tile(self.moe, self.state.by_window[self.window], self.window, rows)
            if tile is None:
                return None
            self._tiles[rows] = tile
        return self._tiles[rows]

    def place(self, selected: torch.Tensor, weights: torch.Tensor, tile: int):
        return _route_tail.place_wide(selected, weights, self.rank, tile)

    def cuda_args(self):
        return 0, 0, ()

    def commit(self, logits, version, local_ids, weights_bf16, stats, meta) -> None:
        self.state.placement = (logits, version, local_ids, weights_bf16, stats, self.window, meta)
        self.state.last_stats = stats
        _route_tail_logged(
            "wide_cuda" if _route_tail.wide_cuda() else "wide", logits.shape[0], self.state
        )


def _route_tail_wide(
    placement: _RingPlacement, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
):
    """``wide``: the router GEMM hook's call (``kernels/router_gemm/router.py``) for a ring-buddy layer: the FP32 router
    logits of a 129..256-row call from ``route_tail.wide_logits`` with this layer's ring placement, or None."""
    state = placement.state
    if hidden_states.shape[0] > state.max_rows or not _route_tail_layer(state):
        return None
    return _route_tail.wide_logits(
        placement.moe.experts.routing_method,
        placement,
        hidden_states,
        weight,
        scale,
        state.route_tail_slot,
    )


def _patch_routing(moe, state: _State) -> None:
    routing = moe.experts.routing_method
    builtin_apply = routing.apply
    builtin_clear = routing.clear_routing_memo
    if _route_tail is not None:
        state.route_tail_slot = len(_ROUTE_TAIL_SLOTS)
        _ROUTE_TAIL_SLOTS.append(state.route_tail_slot)
        if _route_tail.wide_cuda():
            from ...ops.moe import route_tail_cuda as _route_tail_cuda

            # the layer's control block, zero, created before any capture
            _route_tail_cuda.control(state.stacks["w3_w1_weight"].device, state.route_tail_slot)
        if _route_tail.wide_enabled() and _route_tail_layer(state):
            # the router GEMM hook (kernels/router_gemm/router.py) finds the layer's wide route tail here; another
            # placement mode (the online replicas) installs its own ``route_tail.Placement`` the same way
            routing._route_tail_wide = functools.partial(
                _route_tail_wide, _RingPlacement(moe, state)
            )

    def apply(self, router_logits, input_ids=None):
        routed = None
        if _route_tail is not None and _route_tail.narrow_enabled():
            routed = _route_tail_route(self, state, router_logits)
        if routed is not None:
            selected, weights = routed
        else:
            selected, weights = builtin_apply(router_logits, input_ids)
        if (
            state.active
            and state.current(router_logits) is None
            and router_logits.is_cuda
            and 0 < router_logits.shape[0] <= state.max_rows
            and selected.dtype == torch.int32
            and weights.dtype == torch.float32
            and selected.is_contiguous()
            and weights.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            meta = None
            if (
                _TEP8_PREROUTED
                and state.kind == "nvfp4"
                and not state.half
                and state.block == 32
                and router_logits.shape[0] in _TEP8_PREROUTED_ROWS
                and _prerouted.available()
            ):
                local_ids, weights_bf16, stats, meta = ring_buddy_assign(
                    selected,
                    weights,
                    state.rank,
                    state.balance,
                    state.static_from,
                    ranks=state.ranks,
                    half=state.half,
                    meta_tile=_meta_tile(router_logits.device.index, router_logits.shape[0]),
                    cost_tile=_prerouted_tile(router_logits.shape[0]),
                )
            else:
                local_ids, weights_bf16, stats = ring_buddy_assign(
                    selected,
                    weights,
                    state.rank,
                    state.balance,
                    state.static_from,
                    ranks=state.ranks,
                    half=state.half,
                    **({"wide": True} if router_logits.shape[0] > 128 else {}),
                )
            state.placement = (
                router_logits,
                _version(router_logits),
                local_ids,
                weights_bf16,
                stats,
            )
            if state.half:
                state.placement += (HALF_SPAN,)
            elif meta is not None:
                state.placement += (state.default_window, meta)
            state.last_stats = stats
        return selected, weights

    def clear_routing_memo(self):
        state.placement = None
        builtin_clear()

    routing.apply = types.MethodType(apply, routing)
    routing.clear_routing_memo = types.MethodType(clear_routing_memo, routing)


def _nvfp4_call(
    backend,
    routing,
    persistent: bool = False,
    stacks=None,
    persistent_rows=8,
    persistent_batch: bool = False,
):
    """The stacked call for the native NVFP4 leaf, as its ``run_moe`` makes the built-in one.

    ``persistent`` (``persistent_experts``): calls of up to ``persistent_experts``'s
    row limit go to the persistent expert kernel instead, which returns the
    same unfinalized triple with the per-slot row map of
    ``expert_rows.py``. Only for the SwiGLU expert of the kernel's
    shapes and of the windows it is compiled for (``persistent_experts.WINDOWS``:
    a tep8 rank's 32-expert own block, the 64-expert two-window stack and the
    96-expert three-window one; a tep4 rank's 64-expert own block); any other
    leaf or window keeps TRTLLM-gen's call. The kernel is compiled and its
    workspace created here, from ``stacks``, so no graph capture ever does
    either.

    The call's window is the leading dim of the stacks it is given; the
    ``local_expert_offset=0`` TRTLLM-gen call runs over exactly that window.

    ``persistent_rows`` (``wide_persistent_experts``: ``persistent_experts.WIDE_MAX_ROWS``):
    calls of up to that many rows on a window of at most 64 experts go to the persistent
    kernel's wide build.

    ``persistent_batch`` (``MUSESPARK_OPEN_TEP8_PERSISTENT_EXPERTS_MAX_ROWS``): those
    9..``persistent_rows``-row calls go to the persistent kernel's batch builds
    (``persistent_experts.BATCH_NTOKS``) instead of the wide build. They are served there
    ahead of the prerouted TRTLLM-gen call (``MUSESPARK_OPEN_TEP8_PREROUTED``), whose tables
    such a call then leaves unread.
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (  # noqa: E501
        fp4_block_scale_moe_runner,
    )
    from tensorrt_llm._torch.autotuner import AutoTuner

    from ...ops.moe import decode_expert_tactics as _decode_tactics

    intermediate = backend.w3_w1_weight.shape[-2] // 2
    tune_max_num_tokens = backend.max_num_tokens
    act_type = _act_type(backend)
    # Past two blocks only the multi-window stack, which only the persistent kernel serves.
    two_windows = 2 * backend.expert_size_per_partition
    persistent_op = None
    persistent_windows = frozenset()
    if persistent:
        from ...ops.moe import persistent_experts as _persistent

        if persistent_eligible(backend):
            persistent_op = _persistent
            persistent_windows = frozenset(
                window
                for window in (stacks or {})
                if window in _persistent.WINDOWS or window in _persistent.EXTRA_WINDOWS
            )
            # One compiled kernel per window the layer's placements address.
            for window in sorted(persistent_windows):
                window_stacks = stacks[window]
                widen = {}
                if persistent_rows > _persistent.MAX_ROWS and window <= 64:
                    if persistent_batch:
                        widen = {"batch_rows": persistent_rows}
                    else:
                        widen = {"wide": True}
                _persistent.persistent_experts.prepare(
                    window_stacks["w3_w1_weight"],
                    window_stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
                    window_stacks["w2_weight"],
                    window_stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
                    **widen,
                )

    def call(stacks, x, local_ids, weights_bf16, meta=None):
        if not isinstance(x, Fp4QuantizedTensor) or x.is_sf_swizzled:
            return None
        x_sf = x.scaling_factor.reshape(-1).view(torch.float8_e4m3fn)
        window = stacks["w3_w1_weight"].shape[0]
        served = (
            persistent_op is not None
            and window in persistent_windows
            and x.fp4_tensor.shape[0]
            <= (persistent_rows if window <= 64 else persistent_op.MAX_ROWS)
        )
        if meta is not None and _PREROUTED and not served:
            outputs = _prerouted_call(
                stacks, x, x_sf, local_ids, weights_bf16, meta, intermediate, window, act_type
            )
            if outputs is not None:
                return outputs
        if window > two_windows and not served:
            # The multi-window placement runs only where the persistent kernel serves the
            # call (the prologue's steps of at most 8 rows); every rank shares this shape.
            raise RuntimeError(
                f"three_window_placement: a {window}-expert placement reached a call "
                f"of {x.fp4_tensor.shape[0]} rows the persistent expert kernel does not serve"
            )
        if served:
            batch = {}
            if persistent_batch and x.fp4_tensor.shape[0] > persistent_op.MAX_ROWS:
                batch = {"batch": True}
                _log_batch_once(x.fp4_tensor.shape[0], window)
            return persistent_op.persistent_experts(
                x.fp4_tensor,
                x_sf,
                local_ids,
                weights_bf16,
                stacks["w3_w1_weight"],
                stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
                stacks["w2_weight"],
                stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
                stacks["fc31_scale_c"],
                stacks["fc31_alpha"],
                stacks["fc2_alpha"],
                **batch,
            )
        tactic = None
        if not AutoTuner.get().is_tuning_mode:
            tactic = _decode_tactics.fixed_tactic(
                x.fp4_tensor.device,
                act_type,
                TOP_K,
                2 * x.fp4_tensor.shape[1],
                intermediate,
                window,
                x.fp4_tensor.shape[0],
            )
        if meta is not None and _TEP8_PREROUTED and not AutoTuner.get().is_tuning_mode:
            outputs = _tep8_prerouted_call(
                stacks,
                x,
                x_sf,
                local_ids,
                weights_bf16,
                meta,
                intermediate,
                window,
                act_type,
                routing.routing_method_type,
                tune_max_num_tokens,
                tactic,
            )
            if outputs is not None:
                return outputs
        if tactic is not None:
            return _decode_tactics.run_fixed(
                tactic,
                [
                    None,
                    None,
                    x.fp4_tensor,
                    x_sf,
                    stacks["w3_w1_weight"],
                    stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
                    None,
                    None,
                    None,
                    None,
                    stacks["w2_weight"],
                    stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
                    None,
                    stacks["fc31_scale_c"],
                    stacks["fc31_alpha"],
                    stacks["fc2_alpha"],
                    weights_bf16,
                    local_ids,
                ],
                EXPERTS,
                TOP_K,
                intermediate,
                window,
                routing.routing_method_type,
                act_type,
                tune_max_num_tokens,
            )
        return fp4_block_scale_moe_runner(
            None,
            None,
            x.fp4_tensor,
            x_sf,
            stacks["w3_w1_weight"],
            stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
            None,
            None,
            None,
            None,
            stacks["w2_weight"],
            stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
            None,
            stacks["fc31_scale_c"],
            stacks["fc31_alpha"],
            stacks["fc2_alpha"],
            EXPERTS,
            TOP_K,
            # n_group, topk_group, routed_scaling_factor: inert for pre-routed
            # calls; the built-in backend passes None for this routing method.
            None,
            None,
            intermediate,
            0,
            window,
            None,
            routing.routing_method_type,
            False,
            act_type,
            topk_weights=weights_bf16,
            topk_ids=local_ids,
            output=None,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=False,
        )

    return call


_BATCH_LOGGED: List[bool] = []


def _log_batch_once(rows: int, window: int) -> None:
    """One INFO line per process: the first stacked call a persistent batch build serves.

    Python runs at eager warmup and graph capture only, so this marks the graphs captured
    on the batch path.
    """
    if _BATCH_LOGGED:
        return
    _BATCH_LOGGED.append(True)
    logger.info(
        f"[musespark_open] persistent_experts batch ENGAGED: a {rows}-row stacked NVFP4 call on "
        f"the {window}-expert window runs the persistent kernel's batch build "
        "(MUSESPARK_OPEN_TEP8_PERSISTENT_EXPERTS_MAX_ROWS; logged once per process)"
    )


def _bf16_call(backend, routing, unpacked: bool = False):
    """The stacked call for the FlashInfer BF16 leaf, as its ``run_moe`` makes the built-in one.

    ``unpacked`` (``bf16_routed_experts``): the same FlashInfer op on the ids and the
    BF16 weights as two tensors (``ops/moe/bf16_routed_experts``) instead of
    the leaf's packed ``(id << 16) | weight`` word, which takes three
    elementwise launches per call; every routed row is bitwise the packed
    call's.

    The call's window is the leading dim of the stacks it is given (one block for
    the owner-only window, two for the ring-buddy stack).
    """
    op_backend = backend.op_backend
    intermediate = backend.intermediate_size_per_partition
    act_type = _act_type(backend)
    use_shuffled_weight = getattr(backend.quant_method, "use_shuffled_weight", False)
    weight_layout = getattr(backend.quant_method, "weight_layout", 0)

    if unpacked:
        from ...ops.moe.bf16_routed_experts import bf16_routed_experts

        routing_method_type = int(op_backend.cvt_routing_method_type(routing.routing_method_type))
        activation_type = int(op_backend.cvt_activation_type(act_type))

        def call_unpacked(stacks, x, local_ids, weights_bf16):
            if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
                return None
            return bf16_routed_experts(
                x,
                stacks["w3_w1_weight"],
                stacks["w2_weight"],
                local_ids,
                weights_bf16,
                intermediate,
                0,
                stacks["w3_w1_weight"].shape[0],
                routing_method_type,
                activation_type,
                use_shuffled_weight,
                weight_layout,
                EXPERTS,
                TOP_K,
            )

        return call_unpacked

    def call(stacks, x, local_ids, weights_bf16):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            return None
        return op_backend.run_bf16_moe(
            router_logits=None,
            routing_bias=None,
            hidden_states=x,
            gemm1_weights=stacks["w3_w1_weight"],
            gemm2_weights=stacks["w2_weight"],
            num_experts=EXPERTS,
            top_k=TOP_K,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate,
            local_expert_offset=0,
            local_num_experts=stacks["w3_w1_weight"].shape[0],
            routed_scaling_factor=None,
            routing_method_type=routing.routing_method_type,
            topk_weights=weights_bf16,
            topk_ids=local_ids,
            gated_act_type=act_type,
            output=None,
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=weight_layout,
            do_finalize=False,
        )

    return call


def _patch_experts(
    moe,
    state: _State,
    persistent: bool = False,
    bf16_unpacked: bool = False,
    persistent_rows: int = 8,
    persistent_batch: bool = False,
) -> None:
    experts = moe.experts
    backend = _backend(moe)
    builtin_forward = experts.forward
    routing = experts.routing_method
    if state.kind == "nvfp4" and persistent:
        stacked_call = _nvfp4_call(
            backend,
            routing,
            persistent=True,
            stacks=state.by_window,
            persistent_rows=persistent_rows,
            persistent_batch=persistent_batch,
        )
    elif state.kind == "nvfp4":
        stacked_call = _nvfp4_call(backend, routing)
    elif bf16_unpacked:
        stacked_call = _bf16_call(backend, routing, unpacked=True)
    else:
        stacked_call = _bf16_call(backend, routing)
    by_window = state.by_window
    default_window = state.default_window

    def forward(self, x, router_logits, *args, do_finalize=True, **kwargs):
        if not state.active or do_finalize or args or not 0 < x.shape[0] <= state.max_rows:
            return builtin_forward(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        routing.apply(router_logits)
        placement = state.current(router_logits)
        if placement is None:
            return builtin_forward(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        local_ids, weights_bf16 = placement[2], placement[3]
        window = placement[5] if len(placement) > 5 else default_window
        meta = placement[6] if len(placement) > 6 else None
        if meta is not None and state.kind == "nvfp4":
            outputs = stacked_call(by_window[window], x, local_ids, weights_bf16, meta=meta)
        else:
            outputs = stacked_call(by_window[window], x, local_ids, weights_bf16)
        if outputs is None:
            return builtin_forward(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        return outputs

    experts.forward = types.MethodType(forward, experts)


def _act_type(backend) -> int:
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.kernel_inputs import to_trtllm_gen_act_type

    return int(to_trtllm_gen_act_type(backend.activation_type))


def persistent_eligible(backend) -> bool:
    """Whether the persistent expert kernel computes this NVFP4 leaf's experts (its shapes, SwiGLU)."""
    from ...ops.moe import persistent_experts as _persistent

    return (
        _is_plain_swiglu(backend)
        and backend.w3_w1_weight.shape[-2] // 2 == _persistent.INTER
        and backend.w3_w1_weight.shape[-1] * 2 == _persistent.HIDDEN
    )


def _layer_windows(moe, kind: str, windows: int, persistent: bool) -> int:
    """The ring windows ``install`` stacks on this layer: one on every layer for the
    owner-only window; else ``windows`` on an NVFP4 layer the persistent kernel
    serves, and two elsewhere (the BF16 layers, and any NVFP4 leaf the persistent
    kernel does not compute)."""
    if windows == 1:
        return 1
    if kind == "nvfp4" and persistent and persistent_eligible(_backend(moe)):
        return windows
    return 2


#: Opt-in: with
#: ``MUSESPARK_OPEN_BF16_HALF_WINDOW=1`` the two BF16 layers (0 and 61) get the half window
#: too, as the NVFP4 layers have it: ``[own 64 | the predecessor's experts 32..63]``
#: (+32 BF16 experts, 3.2 GB per layer and rank) and ``ring_buddy_assign``'s half flow on
#: every decode call of up to 32 rows, so their 16..32-row calls leave the built-in path
#: (router, packing launches) for the stacked call. Unset: today's owner-only window.
#: Rounding-different from the owner-only window like every balanced placement (the
#: finalize rounds each rank's partial to BF16); each expert's rows are bitwise its owner's.
_BF16_HALF_WINDOW = _sm107_env("MUSESPARK_OPEN_BF16_HALF_WINDOW", "") == "1"

#: Opt-in: with
#: ``MUSESPARK_OPEN_PREROUTED_META=1`` (which also makes ``pool_direct_route``'s wide half-window
#: kernel write the expert op's routing metadata), an NVFP4 stacked call whose placement carries that
#: metadata runs FC1 / FC2 through TRT-LLM's ``fp4_block_scale_moe_prerouted`` op (the MoE runner
#: without its routing kernel), at the tactic the stock call deploys for these calls (tile 8, config
#: 152; checked against the runner's valid configs). Every expert row is bitwise the stock call's; only
#: the order of an expert's rows in the permuted space may differ (the routing kernel's own order is
#: atomic-arrival order). Unset: today's call. The call goes through ``ops/moe/prerouted_experts``'
#: backend; on a build without the op, ``pool_direct_route`` writes no metadata and every call is the
#: stock call.
_PREROUTED = _sm107_env("MUSESPARK_OPEN_PREROUTED_META", "") == "1"
_PREROUTED_TACTIC = (8, 152)
_PREROUTED_ROWS = range(9, 33)
_prerouted_state: Dict[object, object] = {}


def _prerouted_ext(tag: str = "moe2"):
    """The prerouted backend (``ops/moe/prerouted_experts.backend``: TRT-LLM's op), chosen and logged
    once; None: the stock call."""
    return _prerouted.backend(tag)


def _prerouted_call(stacks, x, x_sf, local_ids, weights_bf16, meta, intermediate, window, act_type):
    """FC1 / FC2 of a wide half-window call on the routed kernel's metadata, or None (the stock call)."""
    from ...ops.moe import decode_expert_tactics as _decode_tactics

    rows = x.fp4_tensor.shape[0]
    if window != HALF_SPAN or rows not in _PREROUTED_ROWS or meta.get("rows") != rows:
        return None
    hidden = 2 * x.fp4_tensor.shape[1]
    if _PREROUTED_TACTIC not in _decode_tactics._valid(
        act_type, TOP_K, hidden, intermediate, window, rows
    ):
        return None
    ext = _prerouted_ext()
    if ext is None:
        return None
    device = x.fp4_tensor.device
    dummy = _prerouted_state.get(("indexes", device))
    if dummy is None:
        dummy = torch.zeros(32 * TOP_K, dtype=torch.int32, device=device)
        _prerouted_state[("indexes", device)] = dummy
    return ext.moe(
        x.fp4_tensor,
        x_sf,
        stacks["w3_w1_weight"],
        stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
        stacks["w2_weight"],
        stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
        stacks["fc31_scale_c"],
        stacks["fc31_alpha"],
        stacks["fc2_alpha"],
        local_ids,
        weights_bf16,
        meta["e2p"],
        meta["p2t"],
        meta["c2b"],
        meta["c2m"],
        meta["nnc"],
        meta["tnp"],
        dummy,
        EXPERTS,
        TOP_K,
        intermediate,
        0,
        window,
        _PREROUTED_TACTIC[0],
        _PREROUTED_TACTIC[1],
        act_type,
        False,
    )


def _layer_half(moe, kind: str, half: bool, persistent: bool) -> bool:
    """Whether ``install`` gives this layer the half window: an NVFP4 layer the persistent
    kernel serves, when the install asks for it (and, under
    ``MUSESPARK_OPEN_BF16_HALF_WINDOW=1``, a BF16 layer)."""
    if half and persistent and kind == "bf16" and _BF16_HALF_WINDOW:
        return True
    return half and kind == "nvfp4" and persistent and persistent_eligible(_backend(moe))


def _is_plain_swiglu(backend) -> bool:
    """SwiGLU without per-expert bias or clamp constants (what the persistent kernel computes)."""
    from tensorrt_llm._torch.utils import ActivationType

    return int(backend.activation_type) == int(ActivationType.Swiglu)


def install(
    text_model,
    mapping: Mapping,
    balance: bool = True,
    static_from: Optional[int] = None,
    persistent: bool = False,
    bf16_unpacked: bool = False,
    persistent_rows: int = 8,
    windows: int = 2,
    half: bool = False,
    persistent_batch: bool = False,
) -> List[int]:
    """Replicate and patch every eligible MoE layer of ``text_model``; returns their indices.

    Collective over the TP group (one all-gather sequence per layer), so every
    rank must call it at the same point, after the weights are final and
    before any CUDA graph is captured. The ring is the mapping's (``ring_size``:
    tep8 with 32-expert blocks, tep4 with 64-expert blocks; any other mapping
    skips every layer). ``balance=False`` keeps every expert on
    its owner: the stacked path then reproduces the built-in partials bitwise;
    with it, ``static_from`` below the block size instead runs local experts
    ``static_from..`` of every block on the successor at every step (a
    routing-independent regrouping with the same kind of rounding difference as
    ``balance``). ``static_from`` defaults to the block size and is the block
    size whenever ``balance`` is on.
    ``windows=1`` is the owner-only window (needs ``balance=False`` and no static
    move): nothing is replicated or gathered, the stacked calls run over the
    rank's own block with owner-only ids; it is how ``persistent`` and
    ``bf16_unpacked`` are served without replication.
    ``persistent=True``
    (``persistent_experts``) serves the NVFP4 layers' stacked calls of up to 8 rows with the
    persistent expert kernel (``ops/moe/persistent_experts.py``);
    ``persistent_rows`` above 8 also its calls of up to that many rows on a window of at
    most 64 experts, on the wide build or, with ``persistent_batch``, on the batch builds.
    ``bf16_unpacked=True`` (``bf16_routed_experts``) gives the two BF16 layers'
    stacked calls unpacked routing (``ops/moe/bf16_routed_experts.py``):
    bitwise the packed call, without its three packing launches.
    ``windows=3`` (``three_window_placement``; needs ``persistent`` and ``balance``, tep8
    only) stacks a third window on every NVFP4 layer the persistent kernel serves;
    the prologue's routed pool kernel then places over three windows (see the module
    docstring). The other layers keep two.
    ``half=True`` (``half_window_experts``; needs ``windows=1``, ``persistent`` and the
    owner-only placement, tep4 only) stacks the predecessor's upper half on every NVFP4
    layer the persistent kernel serves (see the module docstring); the other layers
    keep the owner-only window.

    A layer installed by an earlier call is refreshed in place (``_refresh``):
    its stacks follow the newly loaded parameters, its hooks are not wrapped
    again (so it keeps the expert kernel it was installed with) and no second
    stack is allocated. Every rank takes the same branch,
    since the installed set is a function of the model and the mapping.

    The rank-local refusals are agreed over the TP group (``tp_agreement``):
    the arguments, a refresh that would change a layer's window count and, with
    ``bf16_unpacked``, the FlashInfer op it calls, before the first all-gather;
    the expert kernels' compiles (the persistent kernel, one per window) between
    the all-gathers are held, every later layer still takes its all-gather, and
    the outcome is agreed after the last one. A refusal one rank sees therefore
    raises on every rank instead of leaving its peers in a collective.

    Raises:
        ValueError: on every rank alike, for any of those refusals on some rank.
    """
    ranks = ring_size(mapping)
    refusal = _install_refusal(
        text_model, windows, persistent, balance, bf16_unpacked, ranks, static_from, half
    )
    refusal = _tp_agreement.agreed_refusal(mapping, refusal)
    if refusal is not None:
        raise ValueError(refusal)
    # A mapping outside the served rings skips every layer (``eligible``); the
    # block only names the static placement in the log line then.
    block = block_of(ranks) if ranks is not None else BLOCK
    if static_from is None or balance:
        static_from = block
    failed: Optional[str] = None
    installed, refreshed = [], []
    widened = []
    halved = []
    skipped = {}
    kinds: Dict[str, int] = {}
    added = 0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info()[0]
    reserved_before = torch.cuda.memory_reserved()
    allocated_before = torch.cuda.memory_allocated()
    for index, layer in enumerate(text_model.layers):
        moe = layer.feed_forward
        state = getattr(moe, "_replicated_experts", None)
        if state is not None:
            _refresh(moe, state, mapping)
            state.balance = balance
            state.static_from = static_from
            refreshed.append(index)
            continue
        reason = eligible(moe, mapping)
        if reason is not None:
            skipped[index] = reason
            continue
        kind = expert_format(moe)
        kinds[kind] = kinds.get(kind, 0) + 1
        layer_windows = _layer_windows(moe, kind, windows, persistent)
        layer_half = _layer_half(moe, kind, half, persistent)
        if layer_windows >= 3:
            widened.append(index)
        if layer_half:
            halved.append(index)
        stacks = _replicate(moe, kind, mapping, layer_windows, layer_half)
        added += sum(t[block:].numel() * t.element_size() for t in stacks.values())
        state = _State(
            kind, stacks, mapping.tp_rank, balance, static_from, layer_windows, ranks, layer_half
        )
        moe._replicated_experts = state
        if failed is None:
            _patch_routing(moe, state)
            try:
                _patch_experts(
                    moe, state, persistent, bf16_unpacked, persistent_rows, persistent_batch
                )
            except Exception as error:  # noqa: BLE001 - every failure must reach the agreement
                failed = f"layer {index}: {error!r}"
        installed.append(index)
    failed = _tp_agreement.agreed_refusal(
        mapping,
        None
        if failed is None
        else f"[musespark_open] replicated_experts could not install: {failed}",
    )
    if failed is not None:
        raise ValueError(failed)
    torch.cuda.synchronize()
    # The all-gather's transient chunks are freed but still cached; hand them
    # back so the numbers below (and the KV-cache sizing that follows) see
    # what this fast path keeps.
    torch.cuda.empty_cache()
    device_added = free_before - torch.cuda.mem_get_info()[0]
    allocated_added = torch.cuda.memory_allocated() - allocated_before
    outside_torch = device_added - (torch.cuda.memory_reserved() - reserved_before)
    if balance:
        placement = "balanced"
    elif static_from < block:
        placement = f"static (local experts {static_from}..{block - 1} on the successor)"
    else:
        placement = "owner-only"
    if windows == 1 and half:
        what = (
            f"owner-only {block}-expert window with the predecessor's upper half on "
            f"{len(halved)} layers (half_window_experts)"
        )
    elif windows == 1:
        what = f"owner-only {block}-expert window (no replication)"
    else:
        what = "ring-buddy experts"
    bf16_halved = [i for i in halved if expert_format(text_model.layers[i].feed_forward) == "bf16"]
    if _BF16_HALF_WINDOW:
        logger.info(
            f"[musespark_open] bf16 half window (MUSESPARK_OPEN_BF16_HALF_WINDOW=1): BF16 layers "
            f"{bf16_halved} hold [own {block} | predecessor's {block // 2}..{block - 1}] and place "
            f"decode calls of up to {HALF_MAX_ROWS} rows with the half flow"
        )
    logger.info(
        f"[musespark_open] replicated_experts: tep{ranks} {what} on {len(installed)} MoE layers "
        f"{'(persistent NVFP4 expert kernel) ' if persistent else ''}"
        f"{'(unpacked BF16 routing) ' if bf16_unpacked else ''}"
        f"{f'({_WINDOW_WORDS.get(windows)} ring windows on {len(widened)} layers) ' if windows >= 3 else ''}"
        f"({placement} placement, "
        f"{dict(sorted(kinds.items()))}), refreshed in place on {len(refreshed)}; "
        f"per rank: replicated experts +{added / 2**30:.2f} GiB, torch allocated "
        f"+{allocated_added / 2**30:.2f} GiB, device +{device_added / 2**30:.2f} GiB, of "
        f"which +{outside_torch / 2**30:.2f} GiB outside torch (the all-gather's "
        f"communicator buffers); built-in path kept for layers {sorted(skipped)}: "
        f"{sorted(set(skipped.values()))}"
    )
    if _TEP8_PREROUTED and ranks == 8 and windows >= 2 and balance and _prerouted.available():
        logger.info(
            f"[musespark_open] tep8 prerouted experts (MUSESPARK_OPEN_TEP8_PREROUTED=1): ring_buddy_assign "
            f"writes the expert op's routing tables ({2 * block}-expert two-window stack, {_PREROUTED_TILE}-token "
            f"tiles) for the NVFP4 layers' {_TEP8_PREROUTED_ROWS[0]}..{_TEP8_PREROUTED_ROWS[-1]}-row decode calls, "
            "which "
            f"run FC1 / FC2 on them through the prerouted expert op "
            f"({_prerouted.describe()}) at the stock call's tactic, without the "
            f"routing kernel"
        )
    elif _TEP8_PREROUTED and ranks == 8 and windows >= 2 and balance:
        logger.warning(
            "[musespark_open] tep8 prerouted experts (MUSESPARK_OPEN_TEP8_PREROUTED=1) off: no prerouted "
            f"backend (this build registers no trtllm::{_prerouted.OP_NAME}); the 9..64-row "
            "NVFP4 calls keep the stock expert call"
        )
    return sorted(installed + refreshed)


def _install_refusal(
    text_model,
    windows: int,
    persistent: bool,
    balance: bool,
    bf16_unpacked: bool,
    ranks: Optional[int] = RANKS,
    static_from: Optional[int] = None,
    half: bool = False,
) -> Optional[str]:
    """``install``'s refusals known before its first all-gather, or None."""
    if windows not in (1, 2, 3, 4):
        return (
            "the ring-buddy stacks hold the owner-only window, two ring windows, or three (tep8) / four "
            f"(tep16) with three_window_placement; got {windows}"
        )
    if windows == 1 and (
        balance or (static_from is not None and ranks is not None and static_from < block_of(ranks))
    ):
        return (
            "the owner-only window holds no copy of another rank's experts: it needs balance=False "
            "and no static move"
        )
    if windows >= 3 and not (persistent and balance):
        return (
            "the third ring window is placed by the prologue's routed kernel for the persistent expert "
            "kernel: it needs persistent=True (persistent_experts) and the balanced placement"
        )
    if windows == 3 and ranks == 4:
        return (
            "three_window_placement at tep4 would hold three 64-expert blocks per rank (about +226 GiB "
            "per rank over the own block), which does not fit next to the KV cache on a GB300"
        )
    if windows >= 3 and ranks is not None and MULTI_WINDOWS.get(ranks) != windows:
        return (
            f"three_window_placement stacks {MULTI_WINDOWS.get(ranks)} ring windows on a ring of {ranks} "
            f"ranks (the windows the persistent expert kernel and the routed kernel serve there), not {windows}"
        )
    if half and not (windows == 1 and persistent and ranks == 4):
        return (
            "half_window_experts stacks the predecessor's upper half for the persistent expert kernel at "
            "tep4: it needs windows=1 (the owner-only placement elsewhere), persistent=True "
            f"(persistent_experts) and a tp4/ep4 mapping; got windows={windows}, "
            f"persistent={persistent}, ring {ranks}"
        )
    for index, layer in enumerate(text_model.layers):
        moe = layer.feed_forward
        state = getattr(moe, "_replicated_experts", None)
        if state is None:
            continue
        if state.half != _layer_half(moe, state.kind, half, persistent):
            return (
                f"half_window_experts: layer {index} {'holds' if state.half else 'lacks'} the half "
                "window and this install would change that; a refresh cannot"
            )
        want = _layer_windows(moe, state.kind, windows, persistent)
        if state.windows != want:
            return (
                f"three_window_placement: layer {index} holds {state.windows} ring windows and this install "
                f"stacks {want} on it; a refresh cannot add one or drop one"
            )
    if bf16_unpacked:
        try:
            from flashinfer.fused_moe import trtllm_bf16_routed_moe  # noqa: F401
        except ImportError as error:
            return f"bf16_routed_experts calls flashinfer.fused_moe.trtllm_bf16_routed_moe: {error}"
    return None
