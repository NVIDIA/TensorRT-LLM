# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A sequence-parallel layer's output projection on the row shard, after a head all-to-all on the copy engines.

Opt-in: ``MUSESPARK_OPEN_SP_OPROJ_ALL_TO_ALL=1`` (default off).

What it replaces. On a sequence-parallel context step every rank holds the attention
output of every row for its own heads (``[rows, 2048]`` BF16 at TP4), projects it with
its K slice of the output projection into ``[rows, 8192]`` partial sums, and an NCCL ring
reduce-scatter leaves it the summed ``[shard, 8192]`` rows it owns. The reduce-scatter
moves ``3/4 * rows * 8192`` BF16 elements out of every rank (about 201 MB at 16384 rows)
and runs on SMs between the projection and the residual join, exposed.

What runs instead, on steps of ``MIN_ROWS`` rows or more. The heads are exchanged
instead of the partial sums: rank ``r`` copies, on the copy engines (one 2-D copy per
peer on a second stream), rows ``[p * shard, (p + 1) * shard)`` of its attention output
into columns ``[r * 2048, (r + 1) * 2048)`` of peer ``p``'s receive buffer, then sets the
flag word ``p`` keeps for source ``r`` (``cuStreamWriteValue32``, fenced), as
``ce_gather`` does for the attention input; its own rows go into its own buffer with a
local 2-D copy. After waiting for its three flags (and resetting them) the rank holds
``[shard, 8192]``: every head of its own rows, and runs the whole output projection on
them with the full-K weight (gathered once at load). A quarter of the bytes cross
NVLink (``3/4 * rows * 2048`` elements per rank) and no SM runs a collective; the
projection does the same FLOPs as before (a quarter of the rows, four times the K).

The full-K weight: at load (``load``, collective) every layer's ``o_proj`` K slices are
all-gathered into the ``[8192, 8192]`` BF16 weight and the GEMM is ``torch.matmul``. The decode paths keep reading the
module's own K slice.

Ownership and progress (cuFlow), as ``ce_gather``:

* One writer per region and layer: rank ``s``'s copy writes columns ``[s * 2048, ...)`` of
  ``recv_p[:shard]``; one reader: rank ``p``'s projection.
* Publication: the copy completes, then the fenced flag write on the same stream;
  acquire: the stream-side wait (``ce_gather._wait_value``, with
  ``CU_STREAM_WAIT_VALUE_FLUSH`` where the device reports it), then the GEMM.
* Reuse: rank ``s`` writes ``recv_p`` again for layer ``L + 1`` only after its layer
  ``L`` passed the MoE all-gather and reduce-scatter (NCCL or the exchange), which need
  rank ``p``'s contributions, issued after ``p``'s layer ``L`` projection and flag resets
  (the exchange's receive polls ``p``'s slots until ``p``'s contribution lands).
* Progress: the copy engines take no SM and the waits hold none. A peer that never
  copies leaves the stream waiting; ``ce_gather``'s watch (armed on the same steps:
  same ``MIN_ROWS``) aborts a forward that never ends.

Numerics: not bitwise against the reduce-scatter. Each output element is one GEMM
accumulation over all 8192 K elements, rounded once to BF16, instead of four BF16-rounded
K-slice partials summed by the ring (each hop rounded to BF16). Outputs can change: run
the accuracy gate.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

import torch
from cuda.bindings import runtime as _cudart

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm.logger import logger

from . import ce_gather as _ce

#: The log name of this path.
NAME = "oproj_all_to_all"
ENV = "MUSESPARK_OPEN_SP_OPROJ_ALL_TO_ALL"
#: The fewest rows of a step that exchanges its heads: ``ce_gather``'s, so the watch covers it
#: and every shard has at least 1024 rows.
MIN_ROWS = _ce.MIN_ROWS


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def projection_refusal(o_proj, world: int) -> Optional[str]:
    """Why ``o_proj`` (a layer's ``self_attn.o_proj``) cannot run on the row shard here, or None.

    The module's LoRA layer (every attention builds one) applies only with ``lora_params``,
    and a step with ``lora_params`` never runs sequence-parallel
    (``ContextSequenceParallel.takes``).
    """
    from tensorrt_llm._torch.modules.linear import (
        Linear,
        TensorParallelMode,
        UnquantizedLinearMethod,
    )

    if not isinstance(o_proj, Linear):
        return "the output projection is not a Linear"
    if not isinstance(getattr(o_proj, "quant_method", None), UnquantizedLinearMethod):
        return "the output projection is quantized"
    weight = getattr(o_proj, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return "the output projection's weight is not a 2-D BF16 matrix"
    if getattr(o_proj, "bias", None) is not None:
        return "the output projection has a bias"
    if getattr(o_proj, "tp_mode", None) != TensorParallelMode.ROW or o_proj.tp_size != world:
        return "the output projection is not row-parallel over the TP group"
    return None


def _memcpy_2d(dst: int, dpitch: int, src: int, spitch: int, width: int, height: int) -> None:
    """``cudaMemcpy2DAsync`` (unified addressing) on the current stream."""
    (err,) = _cudart.cudaMemcpy2DAsync(
        dst,
        dpitch,
        src,
        spitch,
        width,
        height,
        _cudart.cudaMemcpyKind.cudaMemcpyDefault,
        torch.cuda.current_stream().cuda_stream,
    )
    if err != _cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"[musespark_open] {NAME}: cudaMemcpy2DAsync failed: {err}")


class OutputProjectionExchange:
    """The head all-to-all and row-shard output projection of every sequence-parallel layer of one model.

    The full-K weights are gathered at load (``load``) and the buffers built on the first
    eager prefill step (``build``), both collective over the TP group; until both are done,
    and on steps it does not take, the layer reduce-scatters as built.
    """

    def __init__(self, mapping, max_rows: int, width: int, out_features: int) -> None:
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        #: The attention-output columns per rank (the module's K slice).
        self.width = int(width)
        self.out_features = int(out_features)
        self.max_shard = -(-int(max_rows) // self.world)
        self.max_rows = self.max_shard * self.world
        #: ``layer_idx -> full-K weight`` (a BF16 ``[N, world * width]`` tensor).
        self.weights: Dict[int, object] = {}
        self.loaded = False
        self.built = False
        self.refused: Optional[str] = None
        self.exchanges = 0

    # ----------------------------------------------------------------- load

    def load(self, layers) -> None:
        """Gather every layer's full-K output projection (collective; every rank alike)."""
        from ... import dispatch as _tp_agreement

        if self.loaded:
            return
        weights: Dict[int, object] = {}
        failure: Optional[BaseException] = None
        # One layer at a time (gather, then its copy), so only one BF16 full-K weight is
        # transient. Every rank runs every gather, failed or not, so the collectives stay
        # aligned; the outcome is agreed after the last one.
        for layer in layers:
            o_proj = layer.self_attn.o_proj
            full = allgather(o_proj.weight.data, self.mapping, dim=1)
            if failure is not None:
                continue
            try:
                if tuple(full.shape) != (self.out_features, self.world * self.width):
                    raise ValueError(
                        f"layer {layer.layer_idx} gathered a {tuple(full.shape)} output projection"
                    )
                weights[layer.layer_idx] = full.contiguous()
            except Exception as error:  # noqa: BLE001 - the failure must reach the agreement
                failure = error
            del full

        def outcome() -> None:
            if failure is not None:
                raise RuntimeError(
                    f"[musespark_open] {NAME}: could not build the full-K output projections: "
                    f"{failure!r}"
                )

        try:
            torch.cuda.synchronize()
            _tp_agreement.agreed_install(self.mapping, outcome, (RuntimeError,))
        except ValueError as error:
            self.refused = str(error)
            weights.clear()
            torch.cuda.empty_cache()
            logger.warning(f"[musespark_open] {NAME}: not armed: {error}")
            return
        self.weights = weights
        torch.cuda.empty_cache()
        self.loaded = True

    def build(self) -> None:
        """Allocate the receive buffers and flags on every rank (collective); refuse alike on failure."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )

        if self.built:
            return
        self.built = True
        comm = _get_mnnvl_workspace_comm(self.mapping)
        refusal = self.refused
        if refusal is None and not self.loaded:
            refusal = "the full-K output projections were not loaded"
        if refusal is None and torch.cuda.is_current_stream_capturing():
            refusal = "the first prefill step is captured"
        if not _mnnvl_workspace_all_succeeded(comm, refusal is None):
            self.refused = refusal or "another rank refused"
            logger.warning(f"[musespark_open] {NAME}: not armed: {self.refused}")
            return
        error: Optional[BaseException] = None
        total = 0
        try:
            columns = self.world * self.width
            recv_bytes = -(-self.max_shard * columns * 2 // _ce._ALIGN) * _ce._ALIGN
            flag_words = self.world * _ce.FLAG_STRIDE
            total = recv_bytes + flag_words * 4
            self._handle = _make_mnnvl_mcast_buffer(
                comm, total, self.mapping, self.mapping.is_multi_node()
            )
            self.recv: List[torch.Tensor] = [
                self._handle.get_uc_buffer(p, (self.max_shard, columns), torch.bfloat16, 0)
                for p in range(self.world)
            ]
            self._recv_base = [t.data_ptr() for t in self.recv]
            self.flags = self._handle.get_uc_buffer(
                self.rank, (flag_words,), torch.int32, recv_bytes // 4
            )
            self._flag_base = [
                self._handle.get_uc_buffer(
                    p, (flag_words,), torch.int32, recv_bytes // 4
                ).data_ptr()
                for p in range(self.world)
            ]
            self.flags.zero_()
            self.copy_stream = torch.cuda.Stream()
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            self.refused = f"the buffers could not be allocated: {error!r}"
            logger.warning(f"[musespark_open] {NAME}: not armed: {self.refused}")
            return

    @property
    def armed(self) -> bool:
        return self.loaded and self.built and self.refused is None

    def takes(self, rows: int) -> bool:
        """Whether a step of ``rows`` rows exchanges here (host facts, alike on every rank)."""
        return self.armed and MIN_ROWS <= rows <= self.max_rows

    def hook(
        self, layer_idx: int
    ) -> Callable[[int], Optional[Callable[[torch.Tensor], torch.Tensor]]]:
        """The layer's ``_sp_output_projection``: ``rows -> output_projection`` or None."""

        def output_projection(rows: int):
            if not self.takes(rows) or layer_idx not in self.weights:
                return None
            return lambda attn_output: self.project(layer_idx, attn_output, rows)

        return output_projection

    # ------------------------------------------------------------- protocol

    def _flag_address(self, owner: int, source: int) -> int:
        return self._flag_base[owner] + 4 * source * _ce.FLAG_STRIDE

    def arrival_order(self) -> List[int]:
        return [(self.rank - k) % self.world for k in range(1, self.world)]

    def project(self, layer_idx: int, attn_output: torch.Tensor, rows: int) -> torch.Tensor:
        """This rank's ``[shard, out_features]`` rows of the step's output projection, summed."""
        x = attn_output.reshape(-1, attn_output.shape[-1])
        if (
            x.shape[0] != rows
            or x.shape[1] != self.width
            or x.dtype != torch.bfloat16
            or x.stride(1) != 1
        ):
            raise ValueError(
                f"[musespark_open] {NAME}: needs a [{rows}, {self.width}] BF16 attention output "
                f"with unit column stride, got {x.dtype} {tuple(x.shape)} strides {x.stride()}"
            )
        world, rank, width = self.world, self.rank, self.width
        shard = -(-rows // world)
        elem = x.element_size()
        dpitch = world * width * elem
        spitch = x.stride(0) * elem
        base = x.data_ptr()

        def valid(owner: int) -> int:
            return max(0, min(shard, rows - owner * shard))

        main = torch.cuda.current_stream()
        self.copy_stream.wait_stream(main)
        with torch.cuda.stream(self.copy_stream):
            for k in range(1, world):
                peer = (rank + k) % world
                n = valid(peer)
                if n:
                    _memcpy_2d(
                        self._recv_base[peer] + rank * width * elem,
                        dpitch,
                        base + peer * shard * spitch,
                        spitch,
                        width * elem,
                        n,
                    )
                _ce._write_value(self._flag_address(peer, rank), 1)
        mine = valid(rank)
        if mine:
            _memcpy_2d(
                self._recv_base[rank] + rank * width * elem,
                dpitch,
                base + rank * shard * spitch,
                spitch,
                width * elem,
                mine,
            )
        order = self.arrival_order()
        for source in order:
            _ce._wait_value(self._flag_address(rank, source), 1)
        for source in order:
            _ce._write_value(self._flag_address(rank, source), 0)
        out = torch.empty((shard, self.out_features), dtype=x.dtype, device=x.device)
        if mine:
            heads = self.recv[rank][:mine]
            torch.matmul(heads, self.weights[layer_idx].t(), out=out[:mine])
        if mine < shard:
            out[mine:].zero_()
        main.wait_stream(self.copy_stream)
        self.exchanges += 1
        return out


def install(model) -> Optional[OutputProjectionExchange]:
    """Hook every layer's sequence-parallel output projection and return the exchange, or None.

    Changes nothing and returns None when a layer's output projection cannot run on the
    row shard (logged).
    The weights are gathered later (``load``) and the buffers built on the first prefill step
    (``OutputProjectionExchange.build``).

    """
    layers = list(model.layers)
    mapping = model._sp_mapping
    reasons = {
        layer.layer_idx: projection_refusal(layer.self_attn.o_proj, mapping.tp_size)
        for layer in layers
    }
    refused = {idx: why for idx, why in reasons.items() if why is not None}
    shapes = {tuple(layer.self_attn.o_proj.weight.shape) for layer in layers}
    if not refused and len(shapes) != 1:
        refused = {-1: f"the output projections differ in shape: {sorted(shapes)}"}
    if refused:
        logger.warning(
            f"[musespark_open] {NAME}: not armed: {sorted(set(refused.values()))} "
            f"(layers {sorted(refused)}); the output projection is reduce-scattered by NCCL"
        )
        return None
    ((out_features, width),) = shapes
    exchange = OutputProjectionExchange(
        mapping, model.model_config.max_num_tokens, width, out_features
    )
    for layer in layers:
        layer._sp_output_projection = exchange.hook(layer.layer_idx)
    model._sp_oproj_exchange = exchange
    return exchange


def load(model) -> None:
    """Gather the full-K weights of the model's exchange, if ``install`` made one (collective)."""
    exchange = getattr(model, "_sp_oproj_exchange", None)
    if exchange is None:
        logger.warning(
            f"[musespark_open] {NAME}: {ENV}=1 but no sequence-parallel output projection is "
            "installed (context_sequence_parallel off or refused); nothing to load"
        )
        return
    exchange.load(list(model.layers))
