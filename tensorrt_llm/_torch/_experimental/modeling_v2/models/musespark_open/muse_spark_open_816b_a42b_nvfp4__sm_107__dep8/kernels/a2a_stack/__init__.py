# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of ``a2a_stack``: the composed decode MoE round as one more protocol of the communication object.

``StackProtocol`` is a round protocol of ``comm.Dep8NVLinkOneSided`` (ahead of ``a2a_decode``'s ``V2Protocol`` in
``_d8_protocols``) on the 60 NVFP4 layers. A round it takes runs four kernels instead of the v2 protocol's chain
(v2 dispatch -> TRTLLM-Gen routing kernel -> FC1 -> FC2 -> finalize into the workspace -> v2 pull combine):

* ``ops/comm/a2a_stack_dispatch``: one hop, the rows straight into this rank's expert input (LX region), and the
  experts' routing metadata written while the rows arrive (no routing kernel);
* ``ops/moe/prerouted_experts``: TRTLLM-Gen FC1 + FC2 on that metadata, one persistent buffer set for all layers;
* ``ops/moe/finalize_push``: the finalize (the sparse finalize's arithmetic, bitwise) pushing each finalized row
  into its source's combine-in buffer, then resetting the consumed dispatch chunks;
* ``ops/comm/a2a_stack_combine``: poll + reduce of this rank's tokens' contributions (the stock tree).

The round's choice is the communication object's (``Dep8NVLinkOneSided._d8_round_protocol``), from agreed facts only:
``dispatch_refusal`` reads the round's ``runtime_max_tokens_per_rank``, the payload widths (the layer's construction),
the keyword arguments of the layer's path, the expert tactic of the round's bucket (one table on every rank) and whether
the flat chain issued the round (comm._d8_flat_chain_round: the chain declines a step on agreed facts, and only the
chain runs the stack's experts and finalize). Refused rounds go to the next protocol (v2, then the stock kernels). The
flat chain runs the experts and the finalize through ``experts_and_finalize`` of the round's protocol when it has one
(``moe.Dep8MoE._d8_chain``); the combine is the protocol's as for every protocol.

Numerics (value-exact class): the dispatch delivers a payload word equal to its sentinel ``0x80000000`` as 0, so the
expert input can differ from the sent rows in the sign of a zero (NVFP4 element 8i+7 = -0 beside seven +0); the
experts, the finalize (accumulated from +0) and the combine are bitwise the v2 chain's on the same input.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ... import gen_levers as _gen_levers
from ...dispatch import TAG
from . import transport

#: The finalize band the stack's finalize reproduces: the built-in's sparse kernels (``finalize_bf16`` ``sparse`` /
#: ``hoisted``) serve 160 and more dispatched rows when the module's large-finalize switch is on.
SPARSE_MIN_ROWS = 160


#: a2a_dispatch_tok's engagement line is logged once per process, at the first token-grid dispatch (eager or capture).
_TOKEN_GRID_SEEN = []
#: a2a_dispatch_lean's engagement line: once per process, at the first lean dispatch (eager or capture).
_LEAN_SEEN = []
#: Sources per receive group of the lean dispatch (``AS_LEAN_RX_BATCH`` of the library build, as_kernels.cuh).
LEAN_RX_BATCH = 4


def token_grid_instantiation(ep: int) -> Tuple[int, int]:
    """The ``<MAX_SRC, MAX_LOC>`` instantiation of ``lxm_dispatch_tok_kernel`` the library launches for ``ep`` ranks
    (stack16): ``<8, 32>`` (the pre-stack16 kernel) up to 8 ranks, ``<16, 16>`` for 9..16; (stack32, DEP32) ``<32, 8>``
    for 17..32."""
    return (8, 32) if ep <= 8 else ((16, 16) if ep <= 16 else (32, 8))


def _note_token_grid(ep: int, rmax: int) -> None:
    from tensorrt_llm.logger import logger

    _TOKEN_GRID_SEEN.append((ep, rmax))
    src, loc = token_grid_instantiation(ep)
    logger.info(
        f"{TAG} dep8 a2a_dispatch_tok: first token-grid dispatch (lxm_dispatch_tok_kernel, "
        f"ep {ep}, rmax {rmax})"
        f" -- instantiation <{src}, {loc}>"
    )


def _note_lean(ep: int, rmax: int) -> None:
    from tensorrt_llm.logger import logger

    _LEAN_SEEN.append((ep, rmax))
    src, loc = token_grid_instantiation(ep)
    logger.info(
        f"{TAG} dep8 a2a_dispatch_lean: first lean token-grid dispatch (lxm_dispatch_tok_kernel LEAN, ep {ep}, "
        f"rmax {rmax}, receive groups of {LEAN_RX_BATCH} sources) -- instantiation <{src}, {loc}>"
    )


def min_tokens(ep_size: int) -> int:
    """The smallest round the stack takes: its dispatched rows (``ep_size x`` tokens per rank) in the sparse band."""
    return max(1, math.ceil(SPARSE_MIN_ROWS / ep_size))


class StackProtocol:
    """The stack round protocol of one NVFP4 layer (its MoE module, its tactic table, the shared regions)."""

    name = "a2a_stack"
    #: The dispatch writes -1 ids into the rows it does not fill; nothing downstream reads ids (the experts read
    #: the routing metadata), so no sanitize kernel runs.
    sanitizes = True

    def __init__(
        self, moe: Any, state: transport.StackState, timeout_cycles: int, pdl: bool
    ) -> None:
        self.moe = moe
        self.state = state
        self.timeout_cycles = int(timeout_cycles)
        self.pdl = bool(pdl)
        #: The dispatch on the token grid (``lxm_dispatch_tok_kernel``, the same writes); off
        #: by default, set by tests or by a gen lever.
        self.token_grid = False
        #: Tests only: an int64 ``rmax x 32`` tensor the token-grid dispatch's STAMP
        #: instantiation writes per-CTA phase clocks into; None (every served round) launches the served kernel.
        self.stamps = None
        #: Gen lever a2a_dispatch_lean: the token-grid dispatch's LEAN instantiation -- the same writes and
        #: values, the receive / histogram polls issued per group of sources (needs ``token_grid``).
        self.lean = False
        #: Gen lever cute_fc1: this layer's ``cute_fc1.CuteFc1Call``; a round it takes runs the CuTe FC1
        #: + TRTLLM-Gen FC2 on the same metadata. None: the served experts on every round.
        self.cute_fc1 = None
        self.min_tokens = min_tokens(state.ep)
        self.max_tokens = transport.MAX_TOKENS
        #: The refusal of a round outside the stack's band (expected: not logged).
        self.EXPECTED = f"rounds outside {self.min_tokens}..{self.max_tokens} tokens per rank"

    def limit(self, max_tokens: int) -> "StackProtocol":
        """Narrow the band's top to ``max_tokens`` tokens per rank (the install's gen-lever envelope); returns self."""
        self.max_tokens = min(self.max_tokens, int(max_tokens))
        self.EXPECTED = f"rounds outside {self.min_tokens}..{self.max_tokens} tokens per rank"
        return self

    # ------------------------------------------------------------------ choice

    def dispatch_refusal(
        self,
        comm: Any,
        runtime_max_tokens_per_rank: int,
        payloads: Sequence[torch.Tensor],
        token_selected_slots: torch.Tensor,
        expert_id_payload_index: int,
        kwargs: dict,
    ) -> Optional[str]:
        """Why the stack does not take the round, or None. Agreed facts only: the round's maximum, the payloads'
        widths and dtypes (the layer's construction), the keyword arguments of the layer's code path, and the
        tactic the layer's one table names for the round's bucket."""
        rmax = int(runtime_max_tokens_per_rank)
        if not self.min_tokens <= rmax <= self.max_tokens:
            return self.EXPECTED
        if not getattr(comm, "_d8_flat_chain_round", False):
            # The built-in scheduler's round (the chain declined the step): it would run its own experts and finalize
            # on these rows and never push, so the stack's combine would wait for rows that never come.
            return "a round of the built-in MoE forward (the flat chain declined the step)"
        if kwargs.get("eplb_local_stats") is not None or kwargs.get("active_rank_mask") is not None:
            return "EPLB statistics or a rank mask"
        if (
            len(payloads) != 4
            or expert_id_payload_index != 2
            or payloads[2] is not token_selected_slots
            or token_selected_slots.dtype != torch.int32
            or token_selected_slots.dim() != 2
            or token_selected_slots.shape[1] != 8
            or payloads[3].dtype != torch.bfloat16
            or any(
                p.dim() != 2 or p.shape[1] * p.element_size() != w
                for p, w in zip(payloads, (2048, 256, 32, 16))
            )
        ):
            return "the payloads are not the NVFP4 rows (2,048 + 256 B), the top-8 int32 ids and the BF16 scales"
        if comm.ep_size > 8 and not self.token_grid:
            # stack16: only the token-grid dispatch has the <16, 16> instantiation; the rmax x ep grid serves <= 8
            # ranks.
            return f"EP {comm.ep_size} needs the token-grid dispatch (gen lever a2a_dispatch_tok)"
        tile, _config = self.tactic(comm.ep_size * rmax)
        if tile not in transport.TILES:
            return f"the expert tactic of {comm.ep_size * rmax} rows has tile {tile}, not one of {transport.TILES}"
        return None

    def tactic(self, rows: int) -> Tuple[int, int]:
        """The (tile, config) the layer's expert-tactics table names for ``rows`` dispatched rows."""
        return tactic_of(self.moe, rows)

    # ------------------------------------------------------------------ round

    def dispatch(
        self,
        comm: Any,
        token_selected_slots: torch.Tensor,
        payloads: List[torch.Tensor],
        runtime_max_tokens_per_rank: int,
        expert_id_payload_index: int,
    ) -> Tuple[List[torch.Tensor], int]:
        """Launch the dispatch into the round's LX copy; the receive views (``[ep, rmax, row]`` of that copy, in the
        payloads' dtypes) and the end of the workspace's dispatch region (the layout the communication reserved)."""
        from tensorrt_llm.math_utils import pad_up

        from ...ops.comm.a2a_stack_dispatch import a2a_stack_dispatch

        state = self.state
        ep, rmax = comm.ep_size, int(runtime_max_tokens_per_rank)
        tile, _config = self.tactic(ep * rmax)
        par = state.next_parity()
        meta = state.buffers
        if self.token_grid and not _TOKEN_GRID_SEEN:
            _note_token_grid(ep, rmax)
        if self.lean and self.token_grid and not _LEAN_SEEN:
            _note_lean(ep, rmax)
        a2a_stack_dispatch(
            token_selected_slots,
            payloads,
            state.lx,
            comm.workspace,
            state.hy,
            *_topk_offsets(comm),
            (
                meta["e2p"],
                meta["p2t"],
                meta["cta_batch"],
                meta["cta_mnlim"],
                meta["num_nonexit"],
                meta["perm_size"],
            ),
            comm.ep_rank,
            ep,
            comm.num_experts,
            rmax,
            par,
            tile,
            self.timeout_cycles,
            trigger_late=bool(transport.DISPATCH_TRIGGER_LATE),
            pdl=self.pdl,
            token_grid=self.token_grid,
            stamps=self.stamps,
            lean=self.lean and self.token_grid,
        )
        comm._dispatch_state["d8_stack_round"] = (par, rmax)
        views = state.lx_views(par, ep * rmax)
        recv = []
        for payload, key in zip(payloads, ("x", "sf", "ids", "sc")):
            recv.append(views[key].view(payload.dtype).view(ep, rmax, payload.shape[1]))
        cur = int(comm.moe_a2a_metainfo[comm.PAYLOAD_DATA_OFFSET_INDEX])
        for payload in payloads:
            cur = pad_up(cur + ep * rmax * payload.shape[1] * payload.element_size(), 128)
        return recv, pad_up(cur, 128)

    def experts_and_finalize(self, comm: Any, moe: Any, x_fp4, x_sf, ids, scales) -> torch.Tensor:
        """The round's experts on the dispatch's routing metadata and the finalize pushing into the sources'
        combine-in buffers. Returns the round's combine payload placeholder (the combine reads the pushed rows)."""
        from ...ops.moe._prerouted import library
        from ...ops.moe.finalize_push import finalize_push
        from ...ops.moe.prerouted_experts import prerouted_experts
        from ..flat_moe import expert_arguments

        state = self.state
        par, rmax = comm._dispatch_state["d8_stack_round"]
        rows = comm.ep_size * rmax
        tile, config = self.tactic(rows)
        arguments = expert_arguments(moe.experts.backend)
        sizes = library.library().sizes(
            tile,
            int(arguments["act_type"]),
            rows,
            8,
            x_fp4.shape[1] * 2,
            int(arguments["intermediate_size"]),
            int(arguments["num_experts"]),
            int(arguments["local_expert_offset"]),
            int(arguments["local_num_experts"]),
            config,
        )
        meta = state.buffers
        metadata = (
            meta["e2p"],
            meta["p2t"],
            meta["cta_batch"],
            meta["cta_mnlim"],
            meta["num_nonexit"],
            meta["perm_size"],
        )
        cute = getattr(self, "cute_fc1", None)
        if cute is not None and cute.takes(tile, rows):
            gemm2 = cute.experts(
                x_fp4, x_sf, ids, scales, metadata, arguments, tile, config, meta, sizes
            )
        else:
            gemm2 = prerouted_experts(
                x_fp4,
                x_sf.reshape(-1),
                ids,
                scales,
                metadata,
                arguments,
                tile,
                config,
                meta,
                max(sizes[1], sizes[2]),
                sizes[2],
            )
        finalize_push(
            gemm2,
            sizes[2],
            meta["e2p"],
            scales,
            moe.post_expert_norm_weight,
            moe.post_expert_norm_eps,
            None,
            state.lx,
            state.hy,
            comm.ep_rank,
            comm.ep_size,
            rmax,
            par,
            True,
            pdl=self.pdl,
        )
        return comm.get_combine_payload_tensor_in_workspace(
            rmax, moe.expert_hidden_size, torch.bfloat16
        ).view(rows, moe.expert_hidden_size)

    def combine(
        self,
        comm: Any,
        final_hidden_states: torch.Tensor,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        combine_payload_offset: int,
    ) -> torch.Tensor:
        """The round's combine: this rank's tokens reduced from its combine-in buffer (the payload argument is the
        placeholder ``experts_and_finalize`` returned; the rows were pushed)."""
        from ...ops.comm.a2a_stack_combine import a2a_stack_combine

        hidden = final_hidden_states.shape[-1]
        out = torch.empty(
            (local_num_tokens, hidden), dtype=torch.bfloat16, device=final_hidden_states.device
        )
        a2a_stack_combine(
            comm.workspace,
            self.state.hy,
            *_topk_offsets(comm),
            out,
            comm.ep_rank,
            comm.ep_size,
            local_num_tokens,
            runtime_max_tokens_per_rank,
            hidden,
            transport.COMBINE_SPLIT,
            self.timeout_cycles,
            pdl=self.pdl,
        )
        return out

    def abandon(self, comm: Any) -> None:
        """A stack dispatch without its combine (``reset_state``, every rank): the transport's abandon."""
        self.state.abandon()


def tactic_of(moe: Any, rows: int) -> Tuple[int, int]:
    """The (tile, config) ``moe``'s expert-tactics table names for ``rows`` dispatched rows."""
    tile, config = moe._d8_tactics.tactic(int(rows))
    return int(tile), int(config)


def _topk_offsets(comm: Any) -> Tuple[int, int]:
    from tensorrt_llm.bindings import internal as _tllm_internal

    thop = _tllm_internal.thop
    meta = comm.moe_a2a_metainfo
    return (
        int(meta[int(thop.MOE_A2A_TOPK_TARGET_RANKS_OFFSET_INDEX)]),
        int(meta[int(thop.MOE_A2A_TOPK_SEND_INDICES_OFFSET_INDEX)]),
    )


# ---------------------------------------------------------------------------------------------- install


def layer_refusal(moe: Any, comm: Any) -> Optional[str]:
    """Why an NVFP4 layer's round cannot carry the stack, or None. Construction facts only."""
    from ...comm import Dep8NVLinkOneSided
    from ...moe import Dep8MoE
    from ..a2a_decode import V2Protocol

    reasons = []
    if not isinstance(moe, Dep8MoE):
        reasons.append(f"MoE {type(moe).__name__}, not the flat chain")
    if not isinstance(comm, Dep8NVLinkOneSided) or not any(
        isinstance(p, V2Protocol) for p in comm._d8_protocols
    ):
        reasons.append("the communication is not re-classed with the v2 protocol (a2a_decode)")
    if getattr(moe, "_d8_tactics", None) is None:
        reasons.append("no expert tactics table (expert_tactics)")
    if not getattr(moe, "_large_finalize_sparse", False):
        reasons.append(
            "the built-in large-finalize switch is off (MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE): the finalize "
            "of 160 and more rows is then the tile kernel, which the stack's finalize does not reproduce"
        )
    ep = getattr(comm, "ep_size", 0)
    experts = getattr(comm, "num_experts", 0)
    local = experts // max(ep, 1)
    if (
        not 1 <= ep <= 32
        or experts % max(ep, 1)
        or local > (32 if ep <= 8 else (16 if ep <= 16 else 8))
    ):
        reasons.append(
            f"{experts} experts over {ep} ranks: the routing metadata takes at most 32 local experts over "
            "<= 8 ranks, 16 over 9..16 ranks (stack16) or 8 over 17..32 ranks (stack32), evenly"
        )
    if getattr(comm, "top_k", 0) != 8:
        reasons.append(f"top_k {getattr(comm, 'top_k', None)}")
    if getattr(moe, "expert_hidden_size", 0) != 4096:
        reasons.append(f"expert hidden {getattr(moe, 'expert_hidden_size', None)}, not 4,096")
    backend = getattr(getattr(moe, "experts", None), "backend", None)
    if getattr(backend, "bias", False):
        reasons.append("the experts carry biases")
    return "; ".join(reasons) or None


def install(shell: Any, plan: Any) -> None:
    """``a2a_stack``: every NVFP4 layer's communication takes the stack ahead of the v2 protocol.

    Collective, in this order on every rank: the refusal, agreed; the two libraries' build and load, agreed; the
    fine-grained-sync check (the engine's own function); the regions and the persistent buffer set of each shared
    workspace (allocation is collective); the protocol on every NVFP4 layer. Idempotent.

    Raises:
        ValueError: if a layer cannot carry it (agreed over the TP group).
        RuntimeError: if a library fails to load on a rank (agreed).
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm.logger import logger

    from ... import dispatch as _dispatch
    from ...comm import moe_comms
    from ...moe import Dep8MoE
    from ...ops.comm._a2a import library as a2a_library
    from ...ops.moe._prerouted import library as moe_library

    text_model = shell.llm.model
    comms = moe_comms(text_model)
    layers = [
        (index, layer.feed_forward, comm)
        for (index, comm), layer in zip(comms, text_model.layers)
        if isinstance(getattr(layer, "feed_forward", None), Dep8MoE)
    ]
    if layers and all(
        any(isinstance(p, StackProtocol) for p in comm._d8_protocols) for _, _, comm in layers
    ):
        return
    mapping = getattr(getattr(shell, "model_config", None), "mapping", None)
    local = None if layers else "the model has no flat-chain (NVFP4) MoE layer"
    if local is None:
        bad = [
            f"layer {index}: {why}"
            for index, moe, comm in layers
            if (why := layer_refusal(moe, comm)) is not None
        ]
        if len(layers) % 2:
            bad.append(
                f"{len(layers)} flat-chain layers: a CUDA graph of one step would hold an odd number of stack "
                "rounds and leave the next step at the other LX parity"
            )
        local = "; ".join(bad) or None
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{TAG} dep8 a2a_stack cannot serve: {refused}")
    stack_lib = a2a_library.load_agreed(mapping, "a2a_stack")
    moe_lib = moe_library.load_agreed(mapping)
    fine = _dispatch.agreed_refusal(
        mapping,
        "the engine's fine-grained sync is on (TLLM_USE_FINE_GRAINED_SYNC): the MoE op would run another "
        "runner"
        if moe_lib.fine_grained()
        else None,
    )
    if fine is not None:
        raise ValueError(f"{TAG} dep8 a2a_stack cannot serve: {fine}")

    # The persistent buffer set: every call shape of the stack's band at the tactic each bucket names.
    _, moe0, comm0 = layers[0]
    ep = comm0.ep_size
    need, configs, _outside = band_tactics(moe0, ep, moe_lib)

    regions = {}
    for _, moe, comm in layers:
        state = comm._workspace_state.get(transport.STATE_KEY)
        if state is None:
            buffers = _buffers(ep, need)
            state = comm._workspace_state[transport.STATE_KEY] = transport.StackState(
                comm, stack_lib, buffers
            )
        regions[id(state)] = state
    pdl = bool(get_env_enable_pdl())
    timeout = transport.timeout_cycles()
    # The kernels and buffers hold 256 tokens per rank; the rounds taken stop at 128 unless the gen
    # lever a2a_verify_256 is named (gen_levers).
    round_max = _gen_levers.a2a_round_max(transport.MAX_TOKENS)
    for _, moe, comm in layers:
        protocol = StackProtocol(
            moe, comm._workspace_state[transport.STATE_KEY], timeout, pdl
        ).limit(round_max)
        comm._d8_protocols = (protocol,) + tuple(
            p for p in comm._d8_protocols if not isinstance(p, StackProtocol)
        )
    state = next(iter(regions.values()))
    buffer_mib = sum(t.numel() * t.element_size() for t in state.buffers.values()) / 2**20
    logger.info(
        f"{TAG} dep8 a2a_stack installed: the MoE rounds of the {len(layers)} flat-chain layers with "
        f"{min_tokens(ep)}..{round_max} tokens per rank (kernels built for {transport.MAX_TOKENS}) "
        f"run the composed stack (library "
        f"{stack_lib.digest}, moe glue {moe_lib.digest}): one-hop dispatch into the expert input with the routing "
        f"metadata, the TRTLLM-Gen experts on it (tactics {sorted(set(configs.values()))}), the finalize pushing "
        f"into the sources' combine-in buffers, the polling "
        f"combine; {len(regions)} region set(s) of {state.lx_bytes / 2**20:.2f} + {state.hy_bytes / 2**20:.2f} MiB and "
        f"{buffer_mib:.1f} MiB of expert buffers per rank; other rounds on a2a_v2 / the stock kernels"
    )


def band_tactics(
    moe0: Any, ep: int, moe_lib: Any
) -> Tuple[List[int], Dict[int, Tuple[int, int]], List[int]]:
    """``(need, configs, outside)`` of the stack's band under ``moe0``'s CURRENT expert tactics (its table and any
    ``expert_tactic_rows`` spans): the runner's ``sizes`` maxima over every round the stack takes (``_buffers``),
    ``dispatched rows -> (tile, config)`` of those rounds, and the dispatched rows of the band whose tile is not a
    stack tile (those rounds run the v2 protocol).

    Raises:
        ValueError: a tactic of the band that the runner does not list as valid at its rows.
    """
    from ..flat_moe import expert_arguments

    arguments = expert_arguments(moe0.experts.backend)
    need = [0] * 10
    configs: Dict[int, Tuple[int, int]] = {}
    outside: List[int] = []
    for rmax in range(min_tokens(ep), transport.MAX_TOKENS + 1):
        rows = ep * rmax
        tile, config = tactic_of(moe0, rows)
        if tile not in transport.TILES:
            outside.append(rows)
            continue
        ok, _default = moe_lib.valid(
            tile,
            int(arguments["act_type"]),
            rows,
            8,
            4096,
            int(arguments["intermediate_size"]),
            int(arguments["local_num_experts"]),
            config,
        )
        if not ok:
            raise ValueError(
                f"{TAG} dep8 a2a_stack cannot serve: the tactic [{tile}, {config}] of "
                f"{rows} rows is not a "
                "valid config of the runner"
            )
        configs[rows] = (tile, config)
        sizes = moe_lib.sizes(
            tile,
            int(arguments["act_type"]),
            rows,
            8,
            4096,
            int(arguments["intermediate_size"]),
            int(arguments["num_experts"]),
            int(arguments["local_expert_offset"]),
            int(arguments["local_num_experts"]),
            config,
        )
        need = [max(a, b) for a, b in zip(need, sizes)]
    return need, configs, outside


def _buffers(ep: int, need: Sequence[int]) -> Dict[str, torch.Tensor]:
    """The persistent set: routing metadata (int32) and the runner's buffers, sized for the band's largest call."""
    rows = ep * transport.MAX_TOKENS
    dev = torch.device("cuda")

    def i32(n: int) -> torch.Tensor:
        return torch.zeros(max(int(n), 1), dtype=torch.int32, device=dev)

    def u8(n: int) -> torch.Tensor:
        return torch.zeros(max(int(n), 16), dtype=torch.uint8, device=dev)

    return dict(
        e2p=i32(rows * 8),
        p2t=i32(need[3]),
        cta_batch=i32(need[4]),
        cta_mnlim=i32(need[4]),
        num_nonexit=i32(1),
        perm_size=i32(1),
        gemm1_output=u8(need[5]),
        gemm1_output_scale=u8(need[6]),
        gemm2_output=u8(need[7]),
        bmm1_workspace=u8(need[8]),
        bmm2_workspace=u8(need[9]),
    )
