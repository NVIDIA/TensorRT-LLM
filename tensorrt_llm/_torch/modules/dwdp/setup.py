# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DWDP setup orchestration: Transport -> WeightBuffer -> WeightManager -> backend patching.

This module provides ``setup_dwdp()``, the single entry point that runs ONCE
after model weight loading and BEFORE any inference forward pass.  It:

1. Collects MoE expert weight parameters from the model layers specified by
   ``layer_indices`` (the Single Source of Truth coming from
   ``DwdpManager._registered_layers``).
2. Builds per-layer WeightSpecs from the collected parameter shapes.
3. Computes each rank's local expert range.
4. Allocates MNNVL fabric handles via ``DWDPTransport.create()``, copying
   local weights into fabric memory and freeing the originals.  Handles
   are exchanged via the DWDP MPI communicator.
5. Constructs a WeightBuffer with composite VA layout (zero-copy local
   + page-pool-backed remote double buffer).
6. Fills page-alignment edge bytes at MNNVL region boundaries.
7. Creates a DWDPWeightManager for runtime P2P prefetch scheduling.
8. Patches each MoE backend so it sees all ``num_experts`` (ep_size=1) and
   allgathers small EP-sharded parameters (e.g. e_score_correction_bias,
   fc31_alpha, fc2_alpha) via MPI.  Large scale params
   (w3_w1_weight_scale, w2_weight_scale) go through Transport (MNNVL + P2P).

The function is idempotent: calling it a second time on the same model is a
no-op (returns the existing manager stored on the model).
"""

from __future__ import annotations

import itertools
import math
import os
import traceback
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from tensorrt_llm.logger import logger

from .specs import LayerWeightSpecs, PeerRanges, WeightSpec, lookup_owner
from .split_moe import SplitBf16OpBackend, split_large_enabled
from .transport import DWDPTransport, _export_handle, _import_handle
from .vmm import (
    VARegion,
    align_up,
    create_fabric_handle,
    get_allocation_granularity,
    peer_handle_type,
    release_handle,
    tensor_from_ptr,
)
from .weight_buffer import WeightBuffer
from .weight_manager import (
    DWDPWeightManager,
    ct_memcpy_batch,
    interleave_peers,
    pull_ctypes_enabled,
    pull_slice_bytes,
)

# Sentinel attribute to mark idempotent setup completion.
# Must match the attribute name read in DeepseekV3Model.forward().
_DWDP_SETUP_DONE = "dwdp_weight_manager"

# Weight parameter names handled by the full DWDP pipeline:
#   Transport (MNNVL handles) → WeightBuffer (composite VA) → WeightManager (P2P prefetch)
# Includes the main expert weights AND their large EP-sharded scale params.
_EXPERT_WEIGHT_NAMES = (
    "w3_w1_weight",
    "w2_weight",
    "w3_w1_weight_scale",
    "w2_weight_scale",
)


def _release_during_rollback(resource, what: str) -> None:
    """Release a partially built resource without masking the in-flight error.

    Rollback runs while an exception is propagating. A raise from ``release()``
    would replace that exception, so the caller would see the cleanup failure
    instead of the reason setup failed.
    """
    try:
        resource.release()
    except BaseException:  # noqa: BLE001 - cleanup must never mask the original
        logger.error(
            f"[DWDP Setup] {what} release failed during rollback\n"
            f"{traceback.format_exc()}"
        )


def setup_dwdp(
    model: nn.Module,
    mapping,
    device_id: int,
    comm,
    layer_indices: List[int],
    num_experts_per_worker: int,
    num_prefetch_experts: int,
    contention_opt: bool = False,
    num_prefetch_slots: int = 2,
    num_copy_streams: int = 1,
    num_dense_slots: int = 0,
) -> Optional[DWDPWeightManager]:
    """Set up DWDP for a model after weight loading.

    This is the single orchestration entry point.  It must be called exactly
    once, after all model weights are loaded and before any forward pass.

    Args:
        model: The top-level causal-LM model (e.g. DeepseekV3ForCausalLM).
        mapping: ``tensorrt_llm.mapping.Mapping`` instance with DWDP fields.
        device_id: CUDA device ordinal for this rank.
        comm: mpi4py communicator scoped to the DWDP group (owned by
            DwdpManager; lifetime exceeds setup_dwdp).
        layer_indices: MoE layer indices collected by
            ``DwdpManager._registered_layers`` (SSOT).  Each index must
            correspond to an MoE layer in the model.
        num_experts_per_worker: Range size — number of experts each rank
            owns (``DwdpConfig.num_experts_per_worker``).  Used as the local
            expert range length: ``[start, start + num_experts_per_worker)``.
            This is also the *uniform storage chunk size* installed on every
            fused MoE backend by ``_init_dwdp_expert_layout``; the tail
            rank may have a few padding slots past ``num_experts``.
        num_prefetch_experts: Stride between consecutive ranks
            (``DwdpConfig.num_prefetch_experts``).  Used as the rank-to-rank
            offset: rank ``r`` owns ``[r * num_prefetch_experts, ...)``.
            For uniform integer-division partitioning these two values are
            equal (e.g. dwdp=4: 64/64, dwdp=8: 32/32).  Setting
            ``num_prefetch_experts < num_experts_per_worker`` enables
            redundancy: adjacent ranks' ranges overlap by
            ``num_experts_per_worker - num_prefetch_experts`` experts and
            ``lookup_owner`` resolves the lowest-rank owner.
        contention_opt: Use the batched, peer-interleaved prefetch.
        num_prefetch_slots: Expert prefetch buffer slots (``DwdpConfig``).
        num_copy_streams: Copy streams the expert prefetches rotate over.
        num_dense_slots: If positive, also shard the dense weights (``DenseDWDP``).

    Returns:
        A ready-to-use DWDPWeightManager if DWDP is enabled, ``None`` otherwise.
        The manager is also stored on ``model.dwdp_weight_manager`` so that
        a second call returns the cached instance (idempotent).
    """
    # --- Guard: DWDP not enabled ---
    if not mapping.dwdp_enabled:
        return None

    # --- Guard: already set up? ---
    # Check the inner decoder model (where DeepseekV3Model.forward() reads
    # self.dwdp_weight_manager).
    decoder_model = _get_decoder_model(model)
    if hasattr(decoder_model, _DWDP_SETUP_DONE) and getattr(decoder_model, _DWDP_SETUP_DONE) is not None:
        logger.info("[DWDP Setup] Already initialized; returning cached manager.")
        return getattr(decoder_model, _DWDP_SETUP_DONE)

    # Log GPU memory at the start of DWDP setup
    free_mem, total_mem = torch.cuda.mem_get_info(device_id)
    logger.info(
        f"[DWDP Setup] GPU {device_id} memory before setup: "
        f"free={free_mem/(1024**3):.2f}GB / total={total_mem/(1024**3):.2f}GB "
        f"(used={((total_mem-free_mem)/(1024**3)):.2f}GB)"
    )
    logger.info(
        f"[DWDP Setup] Starting DWDP setup: dwdp_rank={mapping.dwdp_rank}, "
        f"dwdp_size={mapping.dwdp_size}, device_id={device_id}, "
        f"layer_indices={layer_indices}"
    )

    if not layer_indices:
        raise ValueError(
            "[DWDP Setup] layer_indices is empty. DwdpManager must register "
            "MoE layers via add_layer() before setup_dwdp() is called."
        )

    # 1. Collect MoE params (SSOT: iterate passed layer_indices only)
    local_params, weight_names = collect_moe_params(model, layer_indices)
    logger.info(
        f"[DWDP Setup] Collected params from {len(layer_indices)} MoE layers, "
        f"weight_names={weight_names}"
    )

    # Query the model's *actual* gate-side num_experts from the first MoE
    # layer.  This is the routing-side expert count (e.g., 72 for DSv3-Lite,
    # 256 for DeepSeek-V3 / R1).  It is distinct from the per-rank storage
    # extent (``num_experts_per_worker * dwdp_size``) which may be larger
    # under non-uniform / redundancy Mode B partitioning.  All Phase 1+2
    # plumbing — composite VA size, peer_ranges cap, validation — uses
    # this gate-side count, not storage extent.
    num_experts_total = _get_model_num_experts(model, layer_indices)

    # 2. Build weight specs (full_shape uses the gate-side num_experts)
    layer_weight_specs = build_weight_specs(
        local_params, weight_names, mapping, num_experts_total
    )
    logger.info(
        f"[DWDP Setup] Built weight specs for {len(layer_weight_specs)} layers, "
        f"num_experts={num_experts_total}"
    )

    # 3. Validate partition config against the gate-side expert count.
    first_spec = _get_first_spec(layer_weight_specs)
    _validate_partition_config(
        num_experts_per_worker=num_experts_per_worker,
        num_prefetch_experts=num_prefetch_experts,
        num_experts_total=num_experts_total,
        dwdp_size=mapping.dwdp_size,
        loaded_local_experts=first_spec.local_experts,
    )
    local_start = mapping.dwdp_rank * num_prefetch_experts
    local_end = local_start + num_experts_per_worker
    logger.info(
        f"[DWDP Setup] Expert range: local=[{local_start}, {local_end}), "
        f"total={num_experts_total}, "
        f"size={num_experts_per_worker}, stride={num_prefetch_experts}"
    )

    # 4. Transport: MNNVL alloc -> copy -> free originals -> exchange handles
    logger.info("[DWDP Setup] Creating transport (MNNVL handle exchange)...")
    transport = DWDPTransport.create(
        layer_weight_specs=layer_weight_specs,
        local_params=local_params,
        comm=comm,
        dwdp_rank=mapping.dwdp_rank,
        dwdp_size=mapping.dwdp_size,
        device_id=device_id,
        local_start=local_start,
        local_end=local_end,
        num_experts_per_worker=num_experts_per_worker,
        num_prefetch_experts=num_prefetch_experts,
    )
    logger.info("[DWDP Setup] Transport created successfully.")
    free_mem, total_mem = torch.cuda.mem_get_info(device_id)
    logger.info(
        f"[DWDP Setup] GPU {device_id} memory after transport: "
        f"free={free_mem/(1024**3):.2f}GB / total={total_mem/(1024**3):.2f}GB "
        f"(used={((total_mem-free_mem)/(1024**3)):.2f}GB)"
    )

    # 5. WeightBuffer: composite VA layout
    logger.info("[DWDP Setup] Creating weight buffer (composite VA layout)...")
    # RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1): the layers whose MoE can run in expert windows.
    split_layers = _split_capable_layers(model, layer_indices) if split_large_enabled() else None
    try:
        weight_buffer = WeightBuffer.create(
            layer_weight_specs=layer_weight_specs,
            handles=transport.get_handle_set(),
            local_start=local_start,
            local_end=local_end,
            dwdp_size=mapping.dwdp_size,
            device_id=device_id,
            num_slots=num_prefetch_slots,
            peer_ranges=transport.get_peer_ranges() if split_layers is not None else None,
            split_layers=split_layers,
        )
    except BaseException:
        _release_during_rollback(transport, "transport")
        raise
    logger.info("[DWDP Setup] Weight buffer created successfully.")

    # 6. Fill edge bytes
    logger.info("[DWDP Setup] Filling page-alignment edge bytes...")
    peer_ranges = transport.get_peer_ranges()
    try:
        fill_edge_bytes(
            weight_buffer=weight_buffer,
            peer_views=transport.get_peer_views(),
            local_start=local_start,
            local_end=local_end,
            peer_ranges=peer_ranges,
        )
    except BaseException:
        _release_during_rollback(weight_buffer, "weight buffer")
        _release_during_rollback(transport, "transport")
        raise
    logger.info("[DWDP Setup] Edge bytes filled.")

    # 7. WeightManager
    logger.info("[DWDP Setup] Creating weight manager...")
    try:
        weight_manager = DWDPWeightManager(
            weight_buffer=weight_buffer,
            peer_views=transport.get_peer_views(),
            peer_ranges=peer_ranges,
            moe_layer_indices=layer_indices,
            weight_names=list(weight_names),
            dwdp_rank=mapping.dwdp_rank,
            dwdp_size=mapping.dwdp_size,
            contention_opt=contention_opt,
            num_copy_streams=num_copy_streams,
        )
    except BaseException:
        _release_during_rollback(weight_buffer, "weight buffer")
        _release_during_rollback(transport, "transport")
        raise
    # Transfer resource ownership before backend fixup so every later failure
    # can be rolled back through one idempotent manager release.
    weight_manager._transport = transport
    logger.info("[DWDP Setup] Weight manager created.")

    # 8. Patch MoE backends
    logger.info("[DWDP Setup] Patching MoE backends...")
    try:
        fixup_moe_backends(
            model,
            layer_indices,
            num_experts_total,
            comm,
            mapping.dwdp_rank,
            mapping.dwdp_size,
            num_experts_per_worker=num_experts_per_worker,
            peer_ranges=peer_ranges,
        )
        if num_dense_slots > 0:
            decoder_model.dwdp_dense = DenseDWDP(
                model, comm, mapping.dwdp_rank, device_id, num_dense_slots
            )
        for layer_idx in layer_indices:
            if weight_buffer.is_split_layer(layer_idx):
                _, leaf = _get_moe_and_experts(decoder_model.layers[layer_idx])
                leaf.op_backend = SplitBf16OpBackend(leaf.op_backend, weight_manager, layer_idx)
    except BaseException:
        _release_during_rollback(weight_manager, "weight manager")
        raise
    logger.info("[DWDP Setup] MoE backends patched.")

    # Store on both the top-level model (for idempotent retrieval) and the
    # inner decoder model (where DeepseekV3Model.forward() reads it).
    setattr(model, _DWDP_SETUP_DONE, weight_manager)
    decoder_model.dwdp_weight_manager = weight_manager

    logger.info("[DWDP Setup] Setup complete.")
    return weight_manager


def _split_capable_layers(model: nn.Module, layer_indices: List[int]) -> List[int]:
    """RING-SPLIT: the MoE layers whose leaf is FlashInfer's TRTLLM-Gen BF16 MoE (``run_moe`` ->
    ``op_backend.run_bf16_moe``, routing separated): those can run in expert windows."""
    layers = _get_decoder_model(model).layers
    out = []
    for layer_idx in layer_indices:
        _, leaf = _get_moe_and_experts(layers[layer_idx])
        if (leaf is not None and type(leaf).__name__ == "FlashinferTrtllmGenBf16Impl"
                and hasattr(getattr(leaf, "op_backend", None), "run_bf16_moe")):
            out.append(layer_idx)
    logger.info(f"[DWDP Setup] RING-SPLIT: layers that can run in expert windows: {out}")
    return out


def teardown_dwdp(
    model: nn.Module,
    expected_manager: Optional[DWDPWeightManager] = None,
) -> None:
    """Detach and release a model's DWDP runtime state.

    Both the top-level model and its decoder hold the same manager so forward
    can reach it without a global lookup. Clear those references before
    unmapping the composite VA, then release the manager exactly once.
    """
    decoder_model = _get_decoder_model(model)
    if getattr(decoder_model, "dwdp_dense", None) is not None:
        decoder_model.dwdp_dense.release()
        decoder_model.dwdp_dense = None
    managers = []
    for owner in (model, decoder_model):
        manager = getattr(owner, _DWDP_SETUP_DONE, None)
        if manager is not None and (
            expected_manager is None or manager is expected_manager
        ) and all(manager is not item for item in managers):
            managers.append(manager)
        if hasattr(owner, _DWDP_SETUP_DONE) and (
            expected_manager is None or manager is expected_manager
        ):
            setattr(owner, _DWDP_SETUP_DONE, None)

    if expected_manager is not None and all(
        expected_manager is not item for item in managers
    ):
        managers.append(expected_manager)

    first_error = None
    for manager in managers:
        try:
            manager.release()
        except BaseException as exc:  # noqa: BLE001 - every manager must be tried
            logger.error(
                f"[DWDP Teardown] Manager release failed\n{traceback.format_exc()}"
            )
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def dense_layout(
    weights: List[List[torch.Tensor]], num_ranks: int, granularity: int
) -> Tuple[List[List[int]], int]:
    """Byte offsets of each layer's tensors in its blob, and the aligned per-rank part of a blob."""
    offsets, blob = [], 0
    for layer_weights in weights:
        ends = list(itertools.accumulate(align_up(w.nbytes, 256) for w in layer_weights))
        offsets.append([0] + ends[:-1])
        blob = max(blob, ends[-1] if ends else 0)
    return offsets, align_up(-(-blob // num_ranks), granularity)


def pack_dense_rows(
    weights: List[List[torch.Tensor]],
    offsets: List[List[int]],
    row: int,
    rank: int,
    out: torch.Tensor,
) -> None:
    """Copy ``rank``'s row of every layer's blob into ``out`` (uint8, ``len(weights) * row``)."""
    lo = rank * row
    for i, (layer_weights, layer_offsets) in enumerate(zip(weights, offsets)):
        for w, o in zip(layer_weights, layer_offsets):
            start, end = max(o, lo), min(o + w.nbytes, lo + row)
            if start < end:
                src = w.reshape(-1).view(torch.uint8)[start - o : end - o]
                out[i * row + start - lo : i * row + end - lo].copy_(src)


class DenseDWDP:
    """DWDP for dense weights: each rank keeps 1/G of them and reads or pulls the rest.

    The Linear weights of a decoder layer form one blob. Every rank keeps one row (1/G) of every
    layer's blob in one fabric handle. Layer ``i``'s Linear weights are views of slot ``i % num_slots``.
    When a layer is done with its slot, a side stream copies the G rows of the slot's next layer
    into it (the last layers prefetch the next forward's first ones). The embedding and LM head
    need few rows per step, so they are read in place: all ranks' rows mapped side by side.
    """

    def __init__(self, model: nn.Module, comm, rank: int, device_id: int, num_slots: int):
        from ..linear import Linear

        decoder = _get_decoder_model(model)
        size, gran = comm.Get_size(), get_allocation_granularity(device_id)
        self._mapped: List[Tuple[VARegion, List[int]]] = []
        self._weights = [
            [m.weight for m in layer.modules() if isinstance(m, Linear)] for layer in decoder.layers
        ]
        offsets, self._row = dense_layout(self._weights, size, gran)
        rows = torch.empty(len(self._weights) * self._row, dtype=torch.uint8, device=device_id)
        pack_dense_rows(self._weights, offsets, self._row, rank, rows)
        self._store = self._share(rows, comm, rank, device_id)
        self._num_slots = num_slots
        self._slots = torch.empty(num_slots, size * self._row, dtype=torch.uint8, device=device_id)
        for i, (layer_weights, layer_offsets) in enumerate(zip(self._weights, offsets)):
            for w, o in zip(layer_weights, layer_offsets):
                w.data = self._slots[i % self._num_slots, o : o + w.nbytes].view(w.dtype).view(w.shape)
        lm_head = getattr(model, "llm", model).lm_head
        for w in dict.fromkeys((decoder.embed_tokens.weight, lm_head.weight)):
            n = align_up(-(-len(w) // size), gran // math.gcd(gran, w[0].nbytes))
            local = w.new_zeros(n, *w.shape[1:])
            src = w[rank * n : (rank + 1) * n]
            local[: len(src)] = src
            shared = self._share(local.view(-1).view(torch.uint8), comm, rank, device_id)
            w.data = shared.view(w.dtype).view(-1, *w.shape[1:])[: len(w)]
            w._capsule_wrapper = shared._capsule_wrapper
        self._stream = torch.cuda.Stream(device_id)
        # One cudaMemcpyBatchAsync per layer with the peers' rows interleaved in pull_slice_bytes() pieces (as the
        # MoE prefetch) instead of one whole-row copy per peer, which reads a single peer at a time
        # (TRTLLM_DWDP_DENSE_BATCH=0: the per-peer copies). Same bytes, same destinations.
        self._rank, self._size = rank, size
        self._batch = os.environ.get("TRTLLM_DWDP_DENSE_BATCH", "1") != "0"
        self._slice = pull_slice_bytes(size)
        self._plans: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
        self._ctl = os.environ.get("TRTLLM_DWDP_PULL_SLICE_CTL") or None
        self._ctl_mtime = None
        self._ct = pull_ctypes_enabled()
        self._ct_plans: Dict[int, tuple] = {}
        self._ready = [torch.cuda.Event() for _ in range(self._num_slots)]
        self._consumed = [torch.cuda.Event() for _ in range(self._num_slots)]
        self._holders = [-1] * self._num_slots
        for event in self._consumed:
            event.record()
        self._hooks = [decoder.register_forward_pre_hook(self._prime)]
        for i, layer in enumerate(decoder.layers):
            self._hooks.append(layer.register_forward_pre_hook(lambda *_, i=i: self._wait(i)))
            self._hooks.append(layer.register_forward_hook(lambda *_, i=i: self._done(i)))

    def _share(self, local: torch.Tensor, comm, rank: int, device_id: int) -> torch.Tensor:
        """Put ``local`` (uint8) in a fabric handle; return all ranks' side by side as [G, n]."""
        n, handle_type = local.numel(), peer_handle_type()
        own = create_fabric_handle(n, device_id)
        payloads = comm.allgather(_export_handle(own, handle_type))
        handles = [
            own if p == rank else _import_handle(x, handle_type) for p, x in enumerate(payloads)
        ]
        region = VARegion(len(handles) * n, device_id)
        self._mapped.append((region, handles))
        for p, handle in enumerate(handles):
            region.map(p * n, n, handle)
        shared = tensor_from_ptr(region.va, (len(handles), n), torch.uint8, device_id)
        shared[rank].copy_(local)
        torch.cuda.synchronize(device_id)
        comm.Barrier()
        return shared

    def _poll_ctl(self) -> None:
        # Measurement only: the ctl file holds '<slice bytes> [dense batch 0|1]'.
        try:
            mt = os.stat(self._ctl).st_mtime_ns
        except OSError:
            return
        if mt == self._ctl_mtime:
            return
        self._ctl_mtime = mt
        try:
            v = open(self._ctl).read().split()
            self._slice = int(v[0])
            if len(v) > 1:
                self._batch = v[1] != "0"
            if len(v) > 2:
                self._ct = v[2] != "inline"
        except (OSError, ValueError, IndexError):
            return
        self._plans.clear()
        self._ct_plans.clear()

    def _plan(self, i: int, slot: int) -> Tuple[List[int], List[int], List[int]]:
        n = self._row
        per = {}
        for p, rows in enumerate(self._store):
            if p == self._rank:
                continue
            d0 = self._slots[slot, p * n : (p + 1) * n].data_ptr()
            s0 = rows[i * n : (i + 1) * n].data_ptr()
            per[p] = [(d0 + o, s0 + o, min(self._slice, n - o)) for o in range(0, n, self._slice)]
        if not per:
            return [], [], []
        return interleave_peers(per)

    def _fetch(self, i: int) -> None:
        slot, n = i % self._num_slots, self._row
        self._holders[slot] = i
        if self._ctl is not None:
            self._poll_ctl()
        with torch.cuda.stream(self._stream):
            self._stream.wait_event(self._consumed[slot])
            if self._batch:
                key = i * self._num_slots + slot
                plan = self._plans.get(key)
                if plan is None:
                    plan = self._plans[key] = self._plan(i, slot)
                own = self._slots[slot, self._rank * n : (self._rank + 1) * n]
                own.copy_(self._store[self._rank][i * n : (i + 1) * n], non_blocking=True)
                if plan[0] and self._ct:
                    arrs = self._ct_plans.get(key)
                    if arrs is None or arrs[3] is not plan:
                        import numpy as np

                        arrs = self._ct_plans[key] = (np.array(plan[0], dtype=np.uint64),
                                                      np.array(plan[1], dtype=np.uint64),
                                                      np.array(plan[2], dtype=np.uint64), plan)
                    err = ct_memcpy_batch(arrs[0], arrs[1], arrs[2], self._stream.cuda_stream)
                    if err != 0:
                        raise RuntimeError(f"cuMemcpyBatchAsync failed for DenseDWDP layer {i}: {err}")
                elif plan[0]:
                    from cuda.bindings import runtime as cudart

                    attr = cudart.cudaMemcpyAttributes()
                    attr.srcAccessOrder = cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
                    (err,) = cudart.cudaMemcpyBatchAsync(
                        plan[0], plan[1], plan[2], len(plan[0]), [attr], [0], 1, self._stream.cuda_stream
                    )
                    if err != cudart.cudaError_t.cudaSuccess:
                        raise RuntimeError(f"cudaMemcpyBatchAsync failed for DenseDWDP layer {i}: {err}")
            else:
                for p, rows in enumerate(self._store):
                    dst = self._slots[slot, p * n : (p + 1) * n]
                    dst.copy_(rows[i * n : (i + 1) * n], non_blocking=True)
            self._ready[slot].record()

    def _prime(self, *_) -> None:
        # The previous forward primed them, unless there was none or it stopped early.
        for i in range(min(self._num_slots, len(self._weights))):
            if self._holders[i] != i:
                self._fetch(i)

    def _wait(self, i: int) -> None:
        torch.cuda.current_stream().wait_event(self._ready[i % self._num_slots])

    def _done(self, i: int) -> None:
        self._consumed[i % self._num_slots].record()
        nxt = i + self._num_slots
        self._fetch(nxt if nxt < len(self._weights) else i % self._num_slots)

    def release(self) -> None:
        """Remove the hooks and unmap everything; the dense weights are unusable afterwards."""
        torch.cuda.synchronize()
        for hook in self._hooks:
            hook.remove()
        for region, handles in self._mapped:
            region.release()
            for handle in handles:
                release_handle(handle)
        self._mapped.clear()


# ---------------------------------------------------------------------------
# Helper: collect MoE params (SSOT: layer_indices is input, not discovered)
# ---------------------------------------------------------------------------


def collect_moe_params(
    model: nn.Module,
    layer_indices: List[int],
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], List[str]]:
    """Extract MoE expert weight/scale tensors from the specified layers.

    Iterates the passed ``layer_indices`` (the authoritative list from
    ``DwdpManager._registered_layers``) and pulls expert parameters off
    each layer's MoE module.  Layer discovery is NOT done here — that is
    the DwdpManager's job via ``add_layer()``.

    Args:
        model: Top-level CausalLM model (e.g. DeepseekV3ForCausalLM).
        layer_indices: Sorted list of MoE decoder layer indices, registered
            by ConfigurableMoE.__init__() → DwdpManager.add_layer().

    Returns:
        Tuple of:
            - local_params: Dict mapping ``(layer_idx, weight_name)`` to the
              parameter tensor (still on device, will be consumed by Transport).
            - weight_names: List of weight parameter names collected (subset of
              ``_EXPERT_WEIGHT_NAMES`` that actually exist on the backend).

    Raises:
        RuntimeError: If any layer in ``layer_indices`` does not have an
            MoE experts module with the expected weight parameters.
    """
    local_params: Dict[Tuple[int, str], torch.Tensor] = {}
    weight_names_set: List[str] = []

    decoder_model = _get_decoder_model(model)
    layers = decoder_model.layers

    for layer_idx in layer_indices:
        layer = layers[layer_idx]
        _moe_module, experts_module = _get_moe_and_experts(layer)
        if experts_module is None:
            raise RuntimeError(
                f"[DWDP Setup] Layer {layer_idx} is registered as an MoE layer "
                f"but no experts module was found. Check DwdpManager.add_layer() "
                f"call sites."
            )

        found_names = []
        for wname in _EXPERT_WEIGHT_NAMES:
            param = getattr(experts_module, wname, None)
            if param is not None and isinstance(param, (torch.Tensor, nn.Parameter)):
                found_names.append(wname)
                local_params[(layer_idx, wname)] = (
                    param.data if isinstance(param, nn.Parameter) else param
                )

        if not found_names:
            raise RuntimeError(
                f"[DWDP Setup] Layer {layer_idx} MoE experts module has none of "
                f"the expected weight parameters {_EXPERT_WEIGHT_NAMES}."
            )

        weight_names_set += [name for name in found_names if name not in weight_names_set]
        logger.debug(
            f"[DWDP Setup] Layer {layer_idx}: collected {found_names}, "
            f"shapes={[local_params[(layer_idx, n)].shape for n in found_names]}"
        )

    return local_params, weight_names_set


# ---------------------------------------------------------------------------
# Helper: build weight specs
# ---------------------------------------------------------------------------


def build_weight_specs(
    local_params: Dict[Tuple[int, str], torch.Tensor],
    weight_names: List[str],
    mapping,
    num_experts_total: int,
) -> LayerWeightSpecs:
    """Convert collected parameters to ``LayerWeightSpecs``.

    Each local parameter has shape ``(experts_per_rank, ...)`` where
    ``experts_per_rank`` is the per-rank storage size
    (``num_experts_per_worker`` from ``DwdpConfig`` after
    ``_init_dwdp_expert_layout`` runs).  The composite VA's ``full_shape``
    uses ``num_experts_total`` (gate-side, e.g. 72 for DSv3-Lite) so
    every expert id in ``[0, num_experts_total)`` is addressable — and
    *only* those.  Under Mode B redundancy ``experts_per_rank *
    dwdp_size`` may exceed ``num_experts_total`` (overlap duplicates),
    but those duplicates live within each peer's MNNVL handle, not in
    the composite VA.

    Args:
        local_params: Dict from ``collect_moe_params``.
        weight_names: Weight names list.
        mapping: Mapping with dwdp_size.
        num_experts_total: Gate-side expert count read from the model
            (``MoE.num_experts``), used as ``WeightSpec.num_experts`` /
            ``full_shape[0]``.

    Returns:
        LayerWeightSpecs: ``Dict[layer_idx, Dict[weight_name, WeightSpec]]``.
    """
    layer_weight_specs: LayerWeightSpecs = {}

    # Group params by layer
    layers_seen: Dict[int, List[str]] = {}
    for (layer_idx, wname) in local_params:
        if layer_idx not in layers_seen:
            layers_seen[layer_idx] = []
        layers_seen[layer_idx].append(wname)

    for layer_idx in sorted(layers_seen.keys()):
        specs: Dict[str, WeightSpec] = {}
        for wname in weight_names:
            key = (layer_idx, wname)
            if key not in local_params:
                continue
            param = local_params[key]
            chunk_shape = tuple(param.shape)
            full_shape = (num_experts_total,) + chunk_shape[1:]
            specs[wname] = WeightSpec(
                num_experts=num_experts_total,
                chunk_shape=chunk_shape,
                full_shape=full_shape,
                dtype=param.dtype,
            )
        layer_weight_specs[layer_idx] = specs

    return layer_weight_specs


def _get_model_num_experts(model: nn.Module, layer_indices: List[int]) -> int:
    """Read the gate-side ``num_experts`` from the first MoE layer.

    The fused MoE backend stores the routing-side expert count
    (``MoE.num_experts`` from the model config, e.g.
    ``n_routed_experts``) on each ``experts_module``.  All MoE layers in
    a given model share the same value, so reading the first one is
    sufficient.

    Args:
        model: Top-level CausalLM model.
        layer_indices: Non-empty list of MoE layer indices.

    Returns:
        Gate-side expert count (positive integer).

    Raises:
        RuntimeError: If the first MoE layer's experts module cannot be
            found or does not expose ``num_experts``.
    """
    decoder_model = _get_decoder_model(model)
    layers = decoder_model.layers
    first_layer_idx = sorted(layer_indices)[0]
    _, experts_module = _get_moe_and_experts(layers[first_layer_idx])
    if experts_module is None:
        raise RuntimeError(
            f"[DWDP Setup] Cannot read num_experts: layer {first_layer_idx} "
            f"has no experts module."
        )
    n = getattr(experts_module, "num_experts", None)
    if not isinstance(n, int) or n <= 0:
        raise RuntimeError(
            f"[DWDP Setup] Layer {first_layer_idx} experts module has "
            f"invalid num_experts={n!r}."
        )
    return n


# ---------------------------------------------------------------------------
# Helper: fill edge bytes
# ---------------------------------------------------------------------------


def fill_edge_bytes(
    weight_buffer: WeightBuffer,
    peer_views: Dict[Tuple[int, int, str], torch.Tensor],
    local_start: int,
    local_end: int,
    peer_ranges: PeerRanges,
) -> None:
    """Fill page-alignment edge bytes at MNNVL region boundaries.

    When local expert data does not align to page boundaries, the MNNVL pages
    contain edge regions that must be filled with the correct peer data.  This
    happens at most twice per (layer, weight): a *leading edge* before
    ``local_start`` and a *trailing edge* after ``local_end``.

    The data is read from peer MNNVL tensor views and written into the local
    MNNVL handle's mapped VA.  This is a one-time setup operation.

    Args:
        weight_buffer: WeightBuffer with composite VA layout.
        peer_views: ``{(peer_rank, layer_idx, name): tensor}`` from Transport.
        local_start: First local expert index (inclusive).
        local_end: Last local expert index (exclusive).
        peer_ranges: Per-peer ``(local_start, local_end_capped)`` tuples.
            ``lookup_owner`` resolves the owner of ``prev_expert`` /
            ``next_expert`` here, so non-uniform / redundancy partitions
            pick the right peer.
    """
    if local_start >= local_end:
        return

    for layer_idx in weight_buffer.layer_indices:
        for name in weight_buffer.weight_names(layer_idx):
            edge_info = weight_buffer.get_edge_info(layer_idx, name)

            if edge_info.leading_edge == 0 and edge_info.trailing_edge == 0:
                logger.debug(
                    f"[DWDP Setup] Layer {layer_idx}/{name}: no edge bytes to fill"
                )
                continue

            # Get the full tensor view (composite VA)
            full_tensor = weight_buffer.get_full_tensor(layer_idx, name)

            # Leading edge: bytes in [page_start, local_start_bytes).
            # These belong to experts just before local_start.
            if edge_info.leading_edge > 0 and local_start > 0:
                # The leading edge is within the expert just before
                # local_start.  Use lookup_owner so non-uniform / redundant
                # partitions pick the lowest-rank peer that owns
                # ``prev_expert``.
                prev_expert = local_start - 1
                peer_rank = lookup_owner(prev_expert, peer_ranges)
                peer_chunk_start, _ = peer_ranges[peer_rank]
                peer_local_offset = prev_expert - peer_chunk_start

                peer_key = (peer_rank, layer_idx, name)
                if peer_key in peer_views:
                    src = peer_views[peer_key]
                    # The edge bytes correspond to the tail portion of
                    # prev_expert's data that spills into our MNNVL page.
                    # Copy the full expert slice (the composite VA's
                    # expert dimension is page-aligned).
                    full_tensor[prev_expert].copy_(src[peer_local_offset])
                    logger.debug(
                        f"[DWDP Setup] Layer {layer_idx}/{name}: filled leading edge "
                        f"from peer {peer_rank}, expert {prev_expert}"
                    )

            # Trailing edge: bytes in [local_end_bytes, page_end).
            # These belong to experts just after local_end.
            if edge_info.trailing_edge > 0 and local_end < full_tensor.shape[0]:
                next_expert = local_end
                peer_rank = lookup_owner(next_expert, peer_ranges)
                peer_chunk_start, _ = peer_ranges[peer_rank]
                peer_local_offset = next_expert - peer_chunk_start

                peer_key = (peer_rank, layer_idx, name)
                if peer_key in peer_views:
                    src = peer_views[peer_key]
                    full_tensor[next_expert].copy_(src[peer_local_offset])
                    logger.debug(
                        f"[DWDP Setup] Layer {layer_idx}/{name}: filled trailing edge "
                        f"from peer {peer_rank}, expert {next_expert}"
                    )

    torch.cuda.synchronize(weight_buffer.device_id)


# ---------------------------------------------------------------------------
# Helper: fixup MoE backends
# ---------------------------------------------------------------------------


def fixup_moe_backends(
    model: nn.Module,
    moe_layer_indices: List[int],
    num_experts_total: int,
    comm,
    dwdp_rank: int,
    dwdp_size: int,
    *,
    num_experts_per_worker: int,
    peer_ranges: PeerRanges,
) -> None:
    """Patch each MoE backend to see all experts (ep_size=1) after DWDP setup.

    After DWDP setup, each rank conceptually owns *all* experts (the weight
    buffer has a full [num_experts, ...] tensor via composite VA).  The MoE
    backend must therefore be reconfigured:

    - ``ep_size = 1``, ``ep_rank = 0``: no more EP sharding from the backend's
      perspective; DWDP handles the distribution.
    - ``num_experts``: unchanged (already the global count).
    - ``expert_size_per_partition = num_experts``: all experts are "local".
    - ``slot_start = 0``, ``slot_end = num_experts``.
    - ``initial_local_expert_ids = list(range(num_experts))``.
    - ``initial_global_assignments = list(range(num_experts))``.
    - ``num_slots = num_experts``.

    Additionally, small EP-sharded scale parameters
    (``fc31_alpha`` / ``fc2_alpha``) are allgathered to full size.  The
    gate's ``e_score_correction_bias`` is checked too, but on the
    Phase-1 ``moe_ep_size = 1`` setup it is already loaded full and the
    helper short-circuits.

    Args:
        model: Top-level CausalLM model.
        moe_layer_indices: MoE layer indices to patch.
        num_experts_total: Total number of experts across all ranks.
        comm: DWDP MPI communicator used for small tensor allgathers.
        dwdp_rank: This rank's DWDP rank.
        dwdp_size: Total DWDP ranks.
        num_experts_per_worker: Storage chunk size — uniform across ranks.
            Used as the EP shard size for scale-param detection (the scale
            params loaded by the fused MoE backend match
            ``self.expert_size_per_partition`` set by
            ``_init_dwdp_expert_layout``).
        peer_ranges: Per-peer ``(local_start, local_end_capped)`` tuples;
            used to scatter each peer's allgathered shard back into the
            correct slice of the reconstructed full-size tensor (handles
            tail-rank padding and redundant overlap).
    """
    decoder_model = _get_decoder_model(model)
    layers = decoder_model.layers

    for layer_idx in moe_layer_indices:
        layer = layers[layer_idx]
        moe_module, experts_module = _get_moe_and_experts(layer)
        if experts_module is None:
            logger.warning(
                f"[DWDP Setup] Layer {layer_idx}: could not find experts module "
                f"for backend patching (skipped)"
            )
            continue

        # --- Patch expert-parallel attributes on both the ConfigurableMoE ---
        # --- wrapper (if present) AND the backend. ---
        # ConfigurableMoE has its own ep_size, slot_start, etc. that are used
        # in its forward path.  The backend is the inner module that holds
        # weight parameters.
        # ``moe_module`` is what _get_moe_and_experts() just resolved, so this
        # is model-agnostic: on DeepSeek it is layer.mlp and this stays exactly
        # equivalent to the old getattr(layer.mlp, "experts", None); on K3 it
        # is layer.block_sparse_moe, which has no ``.mlp`` at all.
        configurable_moe = _get_configurable_moe(moe_module)
        targets = [experts_module]
        if configurable_moe is not None and configurable_moe is not experts_module:
            targets.insert(0, configurable_moe)

        old_ep_size = getattr(experts_module, "ep_size", None)
        old_ep_rank = getattr(experts_module, "ep_rank", None)
        old_slot_start = getattr(experts_module, "slot_start", None)
        old_slot_end = getattr(experts_module, "slot_end", None)

        for target in targets:
            target.ep_size = 1
            target.ep_rank = 0
            target.expert_size_per_partition = num_experts_total
            target.slot_start = 0
            target.slot_end = num_experts_total
            target.num_slots = num_experts_total
            target.initial_local_expert_ids = list(range(num_experts_total))
            target.initial_global_assignments = list(range(num_experts_total))

        # ``expert_size_per_partition`` just changed, and it sizes every
        # PER_EXPERT_TENSOR activation constant. This function is the layout's
        # last writer, so re-materialize them here. Backend only: the wrapper
        # declares no ``activation_support`` of its own. Imported locally because
        # ``fused_moe`` reads the DWDP manager, so a module-scope import here
        # would close that cycle. Spelled absolute rather than relative: this
        # module sits one level deeper than ``modules/``, so the relative form
        # needs three dots, and getting that wrong resolves to a package that
        # does not exist without any static check noticing.
        from tensorrt_llm._torch.moe.fused_moe.activation import install_activation_params

        if getattr(experts_module, "activation", None) is not None:
            install_activation_params(experts_module)

        logger.debug(
            f"[DWDP Setup] Layer {layer_idx}: patched "
            f"{'ConfigurableMoE + ' if len(targets) > 1 else ''}backend "
            f"ep_size={old_ep_size}->{1}, ep_rank={old_ep_rank}->{0}, "
            f"slots=[{old_slot_start},{old_slot_end})->[0,{num_experts_total})"
        )

        # --- Allgather e_score_correction_bias ---
        gate_module = _get_gate_module(moe_module)
        if gate_module is not None:
            _allgather_e_score_correction_bias(
                gate_module, layer_idx, dwdp_rank, dwdp_size,
                num_experts_total, comm,
                num_experts_per_worker=num_experts_per_worker,
                peer_ranges=peer_ranges,
            )

        # --- Allgather small expert scale/dequant parameters via MPI ---
        # Large scale params (w3_w1_weight_scale, w2_weight_scale) are already
        # handled by Transport (MNNVL + P2P) — they are in _EXPERT_WEIGHT_NAMES.
        # Small params (fc31_alpha, fc2_alpha) are allgathered here.
        # ``num_experts_per_worker`` (uniform storage chunk size across ranks)
        # is the right shape match for these EP-sharded scale params under the
        # Phase-1 layout, even when the partition is non-uniform or has
        # redundancy.
        _allgather_expert_scales(
            experts_module, layer_idx, dwdp_rank, dwdp_size, comm,
            experts_per_rank=num_experts_per_worker,
            num_experts_total=num_experts_total,
            peer_ranges=peer_ranges,
        )
        _rebuild_quant_scales(experts_module, layer_idx)


def _allgather_e_score_correction_bias(
    gate_module: nn.Module,
    layer_idx: int,
    dwdp_rank: int,
    dwdp_size: int,
    num_experts_total: int,
    comm,
    *,
    num_experts_per_worker: Optional[int] = None,
    peer_ranges: Optional[PeerRanges] = None,
) -> None:
    """Allgather the EP-sharded e_score_correction_bias to get the full vector.

    Each rank has a shard of size ``num_experts_per_worker`` (the uniform
    storage chunk set by ``_init_dwdp_expert_layout``).  After allgather
    each rank holds the full ``(num_experts,)`` bias vector reconstructed
    via ``peer_ranges`` (so non-uniform tail padding and redundant
    overlapping ranges are placed at the correct global expert indices).

    If the bias is already full-sized (not EP-sharded), this is a no-op.
    The gate's e_score_correction_bias covers ALL experts for routing and
    is typically loaded full when ``moe_ep_size = 1``.

    Args:
        gate_module: The DeepseekV3Gate (or compatible) module with
            ``e_score_correction_bias`` parameter.
        layer_idx: Layer index (for log messages only).
        dwdp_rank: This rank's DWDP rank.
        dwdp_size: Total DWDP ranks.
        num_experts_total: Total number of experts across all ranks.
        comm: DWDP MPI communicator.
        num_experts_per_worker: Uniform storage shard size used to detect
            EP-sharded bias.  Defaults to ``num_experts_total // dwdp_size``
            (the uniform-partition shard size).
        peer_ranges: ``(local_start, local_end_capped)`` per peer; used
            to scatter shards back to the right global expert indices.
            When ``None`` the function falls back to ``torch.cat`` and
            truncates to ``num_experts_total`` (uniform / non-divisible
            tail-padding case).  Required for redundancy.
    """
    bias_param = getattr(gate_module, "e_score_correction_bias", None)
    if bias_param is None:
        logger.debug(
            f"[DWDP Setup] Layer {layer_idx}: no e_score_correction_bias found"
        )
        return

    bias_data = bias_param.data if isinstance(bias_param, nn.Parameter) else bias_param
    bias_size = bias_data.shape[0]
    expected_shard_size = (
        num_experts_per_worker if num_experts_per_worker is not None
        else num_experts_total // dwdp_size
    )

    logger.info(
        f"[DWDP Setup] Layer {layer_idx}: e_score_correction_bias "
        f"type={type(bias_param).__name__}, shape={bias_data.shape}, "
        f"device={bias_data.device}, "
        f"num_experts_total={num_experts_total}, "
        f"expected_shard={expected_shard_size}"
    )

    # The gate's e_score_correction_bias covers ALL experts for routing.
    # It may or may not be EP-sharded depending on the model.
    # Only allgather if the bias is actually sharded (size matches shard).
    if bias_size == num_experts_total:
        logger.info(
            f"[DWDP Setup] Layer {layer_idx}: e_score_correction_bias "
            f"already full-sized ({bias_size}), skipping allgather"
        )
        return
    if bias_size != expected_shard_size:
        logger.warning(
            f"[DWDP Setup] Layer {layer_idx}: e_score_correction_bias "
            f"size={bias_size} doesn't match expected shard size "
            f"({expected_shard_size}) or full size ({num_experts_total}), "
            f"skipping allgather"
        )
        return

    # Allgather local shards via MPI.  Move to CPU first so the allgather
    # doesn't require CUDA-aware MPI.
    local_shard = bias_data.cpu().contiguous()
    all_shards = comm.allgather(local_shard)
    if peer_ranges is not None:
        full_bias = _scatter_shards_to_full(
            shards=all_shards,
            peer_ranges=peer_ranges,
            num_experts_total=num_experts_total,
            ref=bias_data,
        )
    else:
        # Legacy uniform path: cat then truncate to handle non-divisible
        # tail padding.  Sufficient for the no-redundancy uniform case.
        full_bias = torch.cat(all_shards, dim=0).to(bias_data.device)
        if full_bias.shape[0] > num_experts_total:
            full_bias = full_bias[:num_experts_total].contiguous()

    if isinstance(bias_param, nn.Parameter):
        # Re-create parameter with the full size
        gate_module.e_score_correction_bias = nn.Parameter(
            full_bias, requires_grad=False
        )
    else:
        bias_param.data = full_bias

    logger.info(
        f"[DWDP Setup] Layer {layer_idx}: allgathered e_score_correction_bias "
        f"({expected_shard_size} -> {full_bias.shape[0]})"
    )


def _allgather_expert_scales(
    experts_module: nn.Module,
    layer_idx: int,
    dwdp_rank: int,
    dwdp_size: int,
    comm,
    experts_per_rank: Optional[int] = None,
    *,
    num_experts_total: Optional[int] = None,
    peer_ranges: Optional[PeerRanges] = None,
) -> None:
    """Allgather small EP-sharded quantization scale/dequant parameters via MPI.

    Only handles SMALL scale params (e.g. ``fc31_alpha``, ``fc2_alpha``)
    that are NOT in ``_EXPERT_WEIGHT_NAMES``.  Large scale params
    (``w3_w1_weight_scale``, ``w2_weight_scale``) are handled by DWDP
    Transport (MNNVL + P2P).

    Heuristic: any ``nn.Parameter`` on ``experts_module`` whose name contains
    ``"scale"``, ``"scaling_factor"``, ``"dequant"``, or ``"alpha"``, whose
    ``shape[0] == experts_per_rank``, and which is NOT in
    ``_EXPERT_WEIGHT_NAMES``, is treated as a small EP-sharded tensor.

    When ``peer_ranges`` is provided each shard is scattered into the
    correct global expert slice — this is required for non-uniform /
    redundant partitions, where naive ``torch.cat`` would mis-place
    overlapping ranges or include tail-rank padding.  When ``peer_ranges``
    is ``None`` the function falls back to the simple uniform-partition
    concat (legacy behavior).

    Args:
        experts_module: The MoE backend module (e.g. CutlassFusedMoE).
        layer_idx: Layer index (for log messages only).
        dwdp_rank: This rank's DWDP rank.
        dwdp_size: Total DWDP ranks.
        comm: DWDP MPI communicator.
        experts_per_rank: Number of experts per DWDP rank — i.e., the
            uniform storage chunk size.  If None, inferred from
            ``w3_w1_weight.shape[0]`` (only valid before DWDP weight
            buffer replaces the original tensor).
        num_experts_total: Global expert count.  Required when
            ``peer_ranges`` is provided (for the destination tensor size).
        peer_ranges: Per-peer ``(local_start, local_end_capped)``; when
            provided enables scatter-based reconstruction that handles
            non-uniform / redundant partitions.
    """
    _SCALE_KEYWORDS = ("scale", "scaling_factor", "dequant", "alpha")

    # Discover EP-sharded scale parameters.
    if experts_per_rank is None:
        # Fallback: infer from main weight (only valid before DWDP buffer swap).
        ref_param = getattr(experts_module, "w3_w1_weight", None)
        if ref_param is None:
            return
        ref_data = ref_param.data if isinstance(ref_param, nn.Parameter) else ref_param
        experts_per_rank = ref_data.shape[0]
    if experts_per_rank == 0:
        return

    for pname, param in list(experts_module.named_parameters()):
        # Only look at direct parameters (no '.' in name — skip sub-modules).
        if "." in pname:
            continue
        if not any(kw in pname for kw in _SCALE_KEYWORDS):
            continue
        # Large scale params in _EXPERT_WEIGHT_NAMES are handled by Transport
        # (MNNVL + P2P), not MPI allgather.
        if pname in _EXPERT_WEIGHT_NAMES:
            continue

        pdata = param.data
        if pdata.ndim == 0 or pdata.shape[0] != experts_per_rank:
            # Scalar or non-EP-sharded — skip.
            continue

        local_shard = pdata.cpu().contiguous()
        logger.info(
            f"[DWDP Setup] Layer {layer_idx}: allgathering {pname} "
            f"shape={local_shard.shape} dtype={local_shard.dtype} via MPI"
        )

        all_shards = comm.allgather(local_shard)
        if peer_ranges is not None:
            assert num_experts_total is not None, (
                "num_experts_total must be provided alongside peer_ranges"
            )
            full_tensor = _scatter_shards_to_full(
                shards=all_shards,
                peer_ranges=peer_ranges,
                num_experts_total=num_experts_total,
                ref=pdata,
            )
        else:
            full_tensor = torch.cat(all_shards, dim=0).to(pdata.device)

        # Replace parameter with full-sized version.
        setattr(
            experts_module,
            pname,
            nn.Parameter(full_tensor, requires_grad=False),
        )

        logger.info(
            f"[DWDP Setup] Layer {layer_idx}: allgathered {pname} "
            f"({experts_per_rank} -> {full_tensor.shape[0]})"
        )


def _scatter_shards_to_full(
    *,
    shards: List[torch.Tensor],
    peer_ranges: PeerRanges,
    num_experts_total: int,
    ref: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct a full ``(num_experts_total, *trailing)`` tensor from
    per-peer shards using ``peer_ranges`` as the index map.

    Each peer's shard has shape ``(num_experts_per_worker, *trailing)``
    (uniform across ranks).  The valid prefix
    ``shard[:end_capped - start]`` is placed at ``full[start:end_capped]``.
    For redundancy (overlapping ranges) writes overwrite — values agree
    across peers so the result is deterministic.

    Args:
        shards: Per-peer tensors as returned by ``comm.allgather``.
        peer_ranges: Per-peer ``(local_start, local_end_capped)``.
        num_experts_total: Global expert count (= full tensor's first dim).
        ref: Reference tensor for dtype + device.
    """
    if not shards:
        raise ValueError("shards must be non-empty")
    trailing_shape = tuple(shards[0].shape[1:])
    full = torch.zeros(
        (num_experts_total, *trailing_shape),
        dtype=ref.dtype,
        device=ref.device,
    )
    for peer_rank, (start, end) in enumerate(peer_ranges):
        valid = end - start
        if valid <= 0:
            continue
        full[start:end] = shards[peer_rank][:valid].to(ref.device)
    return full


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _rebuild_quant_scales(experts_module: nn.Module, layer_idx: int) -> None:
    """Rebuild the ``quant_scales`` NamedTuple to reference the current Parameters.

    After setup, the quant_scales NamedTuple may hold stale references:
      - w3_w1_weight_scale / w2_weight_scale: handled by DWDP Transport. Their
        original storage is freed (resized to 0), but the Parameter objects
        still exist. At runtime, wait_and_bind() does param.data = composite_VA,
        which swaps in the full tensor. The NamedTuple references the same
        Parameter, so it sees the updated data.
      - fc31_alpha / fc2_alpha: allgathered via MPI. _allgather_expert_scales
        replaces these with new full-sized Parameter objects via setattr(), so the
        old NamedTuple references are stale and must be rebuilt.

    This function reconstructs the NamedTuple from the module's current
    Parameter state so all fields point to the live objects.

    Args:
        experts_module: The MoE backend module whose ``quant_scales`` to rebuild.
        layer_idx: Layer index (for log messages only).
    """
    qs = getattr(experts_module, "quant_scales", None)
    if qs is None:
        return

    # Detect FusedMoEQuantScalesNVFP4 by its field names.
    qs_type = type(qs)
    field_names = getattr(qs_type, "_fields", ())
    if "fc1_weight_block" in field_names and "fc2_weight_block" in field_names:
        # FusedMoEQuantScalesNVFP4:
        #   fc1_act_global   = module.fc31_input_scale   (scalar, not EP-sharded)
        #   fc1_weight_block = module.w3_w1_weight_scale (Transport: empty now, filled at runtime)
        #   fc1_global       = module.fc31_alpha         (MPI allgathered: full-sized)
        #   fc2_act_global   = module.fc2_input_scale    (scalar, not EP-sharded)
        #   fc2_weight_block = module.w2_weight_scale    (Transport: empty now, filled at runtime)
        #   fc2_global       = module.fc2_alpha          (MPI allgathered: full-sized)
        new_qs = qs_type(
            fc1_act_global=experts_module.fc31_input_scale,
            fc1_weight_block=experts_module.w3_w1_weight_scale,
            fc1_global=experts_module.fc31_alpha,
            fc2_act_global=experts_module.fc2_input_scale,
            fc2_weight_block=experts_module.w2_weight_scale,
            fc2_global=experts_module.fc2_alpha,
        )
        experts_module.quant_scales = new_qs
        logger.info(
            f"[DWDP Setup] Layer {layer_idx}: rebuilt FusedMoEQuantScalesNVFP4 "
            f"(weight_scale params via Transport, alpha params via MPI allgather)"
        )
    else:
        logger.debug(
            f"[DWDP Setup] Layer {layer_idx}: quant_scales type {qs_type.__name__} "
            f"not handled by _rebuild_quant_scales (fields={field_names}); skipping."
        )


def _get_decoder_model(model: nn.Module) -> nn.Module:
    """Navigate from top-level CausalLM to the decoder model with .layers.

    Handles DeepseekV3ForCausalLM -> .model (DeepseekV3Model).
    Falls back to searching common attribute names.

    Args:
        model: Top-level model.

    Returns:
        The decoder model that has a ``.layers`` ModuleList.

    Raises:
        RuntimeError: If the decoder model cannot be found.
    """
    model = getattr(model, "llm", model)
    # Direct attribute: model.model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model

    # Maybe the model itself has layers
    if hasattr(model, "layers"):
        return model

    # Search for common patterns
    for attr_name in ("transformer", "decoder", "backbone"):
        child = getattr(model, attr_name, None)
        if child is not None and hasattr(child, "layers"):
            return child

    raise RuntimeError(
        "[DWDP Setup] Cannot find decoder model with .layers attribute. "
        f"Model type: {type(model).__name__}"
    )


def _get_configurable_moe(moe_module: Optional[nn.Module]) -> Optional[nn.Module]:
    """The ConfigurableMoE wrapper of an MoE module, if the model uses one.

    DeepSeek calls it ``experts``; Kimi K3's ``KimiK3MoERuntime`` calls the
    same thing ``routed_experts``.  Returns None when the module has neither.
    """
    if moe_module is None:
        return None
    experts = getattr(moe_module, "experts", None)
    if experts is None:
        experts = getattr(moe_module, "routed_experts", None)
    return experts


def _get_moe_and_experts(
    layer: nn.Module,
) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """From a decoder layer, find the MoE wrapper and its experts backend.

    The standard path for DeepSeek is:
        layer.mlp (Deepseekv3MoE) -> .experts (MoE backend)

    Kimi K3 spells the same shape differently:
        layer.block_sparse_moe (KimiK3MoERuntime) -> .routed_experts (MoE backend)

    Returns:
        Tuple of (moe_module, experts_module) where moe_module is the wrapper
        (e.g. Deepseekv3MoE) and experts_module is the backend (e.g.
        CutlassFusedMoE, ConfigurableMoE, etc.). Both may be None if the
        layer is not an MoE layer.
    """
    # K3's *dense* layers do carry an ``mlp``, but this function is only ever
    # reached for layer indices that registered themselves from
    # ConfigurableMoE.__init__, so a dense layer never gets here and the
    # ``mlp``-first order stays safe.
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        mlp = getattr(layer, "block_sparse_moe", None)
    if mlp is None:
        mlp = getattr(layer, "feed_forward", None)
    if mlp is None:
        return None, None

    # Check if mlp itself is an MoE backend (has w3_w1_weight)
    if hasattr(mlp, "w3_w1_weight"):
        return mlp, mlp

    # Standard path: mlp.experts (K3: block_sparse_moe.routed_experts)
    experts = _get_configurable_moe(mlp)
    if experts is not None:
        # Prefer the inner backend (ConfigurableMoE wraps it)
        backend = getattr(experts, "backend", None)
        if backend is not None and hasattr(backend, "w3_w1_weight"):
            return mlp, backend
        # Fallback: direct backend without ConfigurableMoE wrapper
        if hasattr(experts, "w3_w1_weight"):
            return mlp, experts

    return None, None


def _get_gate_module(moe_module: nn.Module) -> Optional[nn.Module]:
    """Get the gate module from an MoE wrapper.

    Args:
        moe_module: The MoE wrapper (e.g. Deepseekv3MoE).

    Returns:
        Gate module with e_score_correction_bias, or None.
    """
    gate = getattr(moe_module, "gate", None)
    if gate is not None and hasattr(gate, "e_score_correction_bias"):
        return gate
    return None


def _get_first_spec(layer_weight_specs: LayerWeightSpecs) -> WeightSpec:
    """Get the first WeightSpec from layer_weight_specs.

    Args:
        layer_weight_specs: The weight specs dict.

    Returns:
        First WeightSpec found.

    Raises:
        ValueError: If specs are empty.
    """
    for layer_idx, weight_specs in layer_weight_specs.items():
        for name, spec in weight_specs.items():
            return spec
    raise ValueError("layer_weight_specs is empty")


def _validate_partition_config(
    *,
    num_experts_per_worker: int,
    num_prefetch_experts: int,
    num_experts_total: int,
    dwdp_size: int,
    loaded_local_experts: int,
) -> None:
    """Validate that the DwdpConfig partition is internally consistent.

    Checks (in order, each independent):

    1. Both ``num_experts_per_worker`` and ``num_prefetch_experts`` are
       positive integers.
    2. ``num_prefetch_experts <= num_experts_per_worker`` — stride must
       not exceed range size, otherwise consecutive ranks leave a gap
       (some experts owned by no one).  Equality is the no-redundancy
       case; ``stride < size`` is intentional redundancy where adjacent
       ranks' ranges overlap by ``size - stride`` experts.
    3. Strict equality ``(dwdp_size - 1) * stride + size == num_experts``.
       The last rank's storage must end exactly at ``num_experts``:

       * ``< num_experts``: insufficient coverage — some experts owned
         by no rank.
       * ``> num_experts``: tail padding — last rank's storage extends
         past the final expert, which the GB200 cuMemMap-with-fabric-
         handle ABI cannot map into a ``num_experts``-sized composite
         VA (partial mapping returns ``CUDA_ERROR_NOT_SUPPORTED``).
         Pick a (size, stride) pair satisfying equality instead, e.g.
         dwdp=3 + 256 experts → ``size=86, stride=85``;
         dwdp=5 + 256 → ``52, 51``;
         dwdp=7 + 256 → ``40, 36`` (or any other ``a*stride + b*size``
         summing to ``num_experts``).
    4. ``loaded_local_experts == num_experts_per_worker`` — the chunk
       shape produced by the fused MoE weight loader must match what
       DwdpConfig declares, so DWDP does not redirect prefetch to a
       tensor of the wrong size.  ``_init_dwdp_expert_layout`` arranges
       this by overriding ``expert_size_per_partition`` to
       ``num_experts_per_worker`` before ``create_weights`` runs.

    Together these guarantee that every expert in
    ``[0, num_experts_total)`` is owned by at least one rank, that the
    runtime range computation matches the stored weights, and that
    every storage slot maps to a valid (in-range) expert id.
    """
    if num_experts_per_worker <= 0:
        raise ValueError(
            f"[DWDP Setup] num_experts_per_worker must be positive, "
            f"got {num_experts_per_worker}"
        )
    if num_prefetch_experts <= 0:
        raise ValueError(
            f"[DWDP Setup] num_prefetch_experts must be positive, "
            f"got {num_prefetch_experts}"
        )
    if num_prefetch_experts > num_experts_per_worker:
        raise ValueError(
            f"[DWDP Setup] num_prefetch_experts ({num_prefetch_experts}) "
            f"must be <= num_experts_per_worker ({num_experts_per_worker}); "
            f"a stride larger than the range size leaves expert gaps "
            f"between consecutive ranks."
        )
    coverage = (dwdp_size - 1) * num_prefetch_experts + num_experts_per_worker
    if coverage < num_experts_total:
        raise ValueError(
            f"[DWDP Setup] DWDP partition does not cover all experts: "
            f"(dwdp_size - 1) * num_prefetch_experts + num_experts_per_worker "
            f"= ({dwdp_size} - 1) * {num_prefetch_experts} + "
            f"{num_experts_per_worker} = {coverage} < num_experts_total "
            f"= {num_experts_total}. Increase num_prefetch_experts or "
            f"num_experts_per_worker so coverage >= num_experts."
        )
    if coverage > num_experts_total:
        raise ValueError(
            f"[DWDP Setup] DWDP partition exceeds num_experts: "
            f"(dwdp_size - 1) * num_prefetch_experts + num_experts_per_worker "
            f"= ({dwdp_size} - 1) * {num_prefetch_experts} + "
            f"{num_experts_per_worker} = {coverage} > num_experts_total "
            f"= {num_experts_total}. The last rank's storage extends "
            f"past the final expert; GB200 fabric handles cannot be "
            f"partially mapped into the composite VA, so tail padding "
            f"is unsupported. Pick a (size, stride) pair with "
            f"(dwdp_size - 1) * stride + size == num_experts (Mode B "
            f"overlap), e.g. dwdp=3 + 256 -> size=86 stride=85; "
            f"dwdp=5 + 256 -> 52 / 51; dwdp=7 + 256 -> 40 / 36."
        )
    if loaded_local_experts != num_experts_per_worker:
        raise ValueError(
            f"[DWDP Setup] DwdpConfig.num_experts_per_worker="
            f"{num_experts_per_worker} does not match the fused MoE chunk "
            f"shape ({loaded_local_experts}). _init_dwdp_expert_layout is "
            f"expected to set expert_size_per_partition = "
            f"num_experts_per_worker before create_weights() runs; check "
            f"that get_global_dwdp_manager() is set during model "
            f"construction (it is set by py_executor_creator before "
            f"model loading)."
        )
