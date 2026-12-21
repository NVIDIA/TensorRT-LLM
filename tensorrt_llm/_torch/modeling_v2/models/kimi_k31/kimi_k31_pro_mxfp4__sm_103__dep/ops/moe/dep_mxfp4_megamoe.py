# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 MXFP4 / W4A8 MegaMoE CuteDSL module and checkpoint weight loader for SM103 attention DP."""

from __future__ import annotations

import os
import threading
from typing import Callable, List, Optional, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.route_capture import get_active_route_capture
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ....ops.moe.routing_statistic import record_expert_statistic
from ...kernels.moe.dep_mxfp4_megamoe import (
    Mxfp4MegaMoeWorkspace,
    build_mxfp4_megamoe_workspace,
    precompile_workspace,
    run_bucket,
    select_bucket,
)
from ...kernels.moe.dep_mxfp4_stage import stage_route_and_mxfp8, store_routed_slots

#: ``extra_attrs`` key for this step's real routed-MoE row count: an int32 CUDA tensor whose word 0
#: the staging kernel reads at run time (eager, capture, or graph replay); rows at or past it get
#: top-k id -1 and are neither dispatched nor computed. Absent means every row is real.
REAL_ROWS_KEY = "kimi_k31_moe_real_rows"
_REAL_ROWS_ALL = 2**31 - 1
_REAL_ROWS_PADDED_LOGGED = 0


def real_rows_buffer(attrs: dict) -> torch.Tensor:
    """Return the shared real-row word ``attrs[REAL_ROWS_KEY]``, creating it on first use."""
    real_rows = attrs.get(REAL_ROWS_KEY)
    if real_rows is None:
        real_rows = torch.full((4,), _REAL_ROWS_ALL, dtype=torch.int32, device="cuda")
        attrs[REAL_ROWS_KEY] = real_rows
    return real_rows


def publish_dspark_real_rows(attrs: dict, attn_metadata, spec_metadata) -> int:
    """Write this step's real row count before its forward (eager, capture, or replay) and return it.

    CUDA-graph padding requests of a DSpark step (both padding-dummy variants, ids in
    ``[CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (max_draft_len + 1) + 1, CUDA_GRAPH_DUMMY_REQUEST_ID]``)
    are appended at the tail of the generation requests, each with the step's uniform rows per
    generation request; rows before them are real. Ragged-verify steps and non-uniform generation
    layouts keep every row real. Under capture nothing is written; the captured staging kernel
    reads the device word at replay.
    """
    if torch.cuda.is_current_stream_capturing():
        return -1
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

    real_rows = real_rows_buffer(attrs)
    num_tokens = int(attn_metadata.num_tokens)
    num_generations = int(attn_metadata.num_generations)
    num_ctx_tokens = int(attn_metadata.num_ctx_tokens)
    rows = num_tokens
    pad = 0
    if (
        spec_metadata is not None
        and num_generations > 0
        and not getattr(spec_metadata, "is_ragged_verify", False)
    ):
        dummy_id_floor = (
            CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (int(spec_metadata.max_draft_len) + 1) + 1
        )
        for request_id in reversed(spec_metadata.request_ids or ()):
            if request_id < dummy_id_floor:
                break
            pad += 1
        pad = min(pad, num_generations)
        gen_tokens = num_tokens - num_ctx_tokens
        if pad and gen_tokens >= 0 and gen_tokens % num_generations == 0:
            rows = num_tokens - pad * (gen_tokens // num_generations)
        else:
            pad = 0
    rows = max(0, rows)
    real_rows[0].fill_(rows)
    global _REAL_ROWS_PADDED_LOGGED
    if pad and _REAL_ROWS_PADDED_LOGGED < 16:
        _REAL_ROWS_PADDED_LOGGED += 1
        logger.info(
            f"Kimi K3.1 MXFP4 MegaMoE (DSpark real rows): step of {num_tokens} rows, {rows} real "
            f"({pad} CUDA-graph padding requests skipped)"
        )
    return rows


def _megamoe_ep_group(mapping: Mapping):
    import torch.distributed as dist

    from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed

    ensure_cutedsl_torch_distributed(mapping.moe_ep_size)
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("MegaMoE needs torch.distributed initialized for multi-rank execution")
    if dist.get_world_size() != mapping.moe_ep_size:
        raise ValueError(
            f"MegaMoE needs pure EP over WORLD: world={dist.get_world_size()}, EP={mapping.moe_ep_size}"
        )
    try:
        return mapping.moe_ep_group_pg
    except (NotImplementedError, AttributeError):
        return dist.group.WORLD


_SF_VEC = 32
_GATE_UP_INTERLEAVE = 16
_SLOT_LOCK = threading.Lock()


def _pad_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def resolve_mxfp4_megamoe_quant_kind(model_config: ModelConfig, mapping: Mapping) -> Optional[str]:
    """Select lossless MXFP4 x MXFP8 on a pure-EP SM103 deployment."""
    if not (
        mapping.enable_attention_dp
        and mapping.moe_tp_size == 1
        and mapping.moe_ep_size == mapping.tp_size == mapping.world_size
        and mapping.moe_ep_size in (16, 20, 24, 28, 32)
        and mapping.pp_size == 1
        and mapping.cp_size == 1
    ):
        return None
    config = model_config.moe_load_balancer
    backend = str(getattr(model_config.moe_backend, "value", model_config.moe_backend)).upper()
    if mapping.moe_ep_size in (20, 24, 28) and backend != "MEGAMOE_CUTEDSL":
        return None
    if mapping.moe_ep_size == 28 and config is not None:
        return None
    if config is not None and (
        config.mode != "standard"
        or config.layer_updates_per_iter <= 0
        or config.initial_global_assignments is not None
    ):
        return None
    env = os.environ.get("TRTLLM_K31_MEGAMOE", "").strip().lower()
    if env in ("0", "off", "false", "no"):
        return None
    if env in ("w4a4", "mxfp4"):
        return None
    if env in ("1", "w4a8", "mxfp4_mxfp8", "on", "true"):
        return "mxfp4_mxfp8"
    if backend == "MEGAMOE_CUTEDSL":
        return "mxfp4_mxfp8"
    return None


def _interleave_gate_up_2d(gate: torch.Tensor, up: torch.Tensor, intermediate: int) -> torch.Tensor:
    n_pairs = intermediate // _GATE_UP_INTERLEAVE
    g_v = gate.reshape(n_pairs, _GATE_UP_INTERLEAVE, gate.shape[-1])
    u_v = up.reshape(n_pairs, _GATE_UP_INTERLEAVE, up.shape[-1])
    return torch.stack([g_v, u_v], dim=1).reshape(2 * intermediate, gate.shape[-1])


def _blocked_sf_2d(sf: torch.Tensor, flat_size: int) -> torch.Tensor:
    rows, cols = sf.shape
    padded = F.pad(sf, (0, -cols % 4, 0, -rows % 128))
    blocked = padded.view((rows + 127) // 128, 4, 32, (cols + 3) // 4, 4)
    out = blocked.permute(0, 3, 2, 1, 4).reshape(-1)
    if out.numel() != flat_size:
        out = F.pad(out, (0, flat_size - out.numel()))
    return out.contiguous()


def _expert_bytes(
    get_tensor: Callable[[str], torch.Tensor], key: str, device: torch.device
) -> torch.Tensor:
    tensor = get_tensor(key)
    if tensor.dtype not in (torch.uint8, torch.int32, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2):
        raise ValueError(f"{key}: expected packed MXFP4 or UE8M0 bytes, got {tensor.dtype}")
    return tensor.view(torch.uint8).to(device=device, non_blocking=True)


def _expert_scales(
    prefix: str,
    get_tensor: Callable[[str], torch.Tensor],
    device: torch.device,
    inter: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up, down = (
        _expert_bytes(get_tensor, f"{prefix}.{proj}.weight_scale", device)
        for proj in ("w1", "w3", "w2")
    )
    fc1 = _blocked_sf_2d(
        _interleave_gate_up_2d(gate, up, inter),
        _pad_up(2 * inter, 128) * _pad_up(hidden // _SF_VEC, 4),
    )
    fc2 = _blocked_sf_2d(down, _pad_up(hidden, 128) * _pad_up(inter // _SF_VEC, 4))
    return fc1, fc2


def load_mega_mxfp4_expert(
    experts: "K31DepMxfp4MegaMoeExperts",
    base: str,
    expert_idx: int,
    _local_expert_id: int,
    local_slot_id: int,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
    """Pack one checkpoint expert directly into ``experts`` MegaMoE weight & scale tensors."""
    if experts._padded_ep_size and (
        not 0 <= local_slot_id < len(experts.initial_local_expert_ids)
        or experts.initial_local_expert_ids[local_slot_id] != expert_idx
    ):
        raise ValueError(f"Checkpoint expert {expert_idx} does not own local slot {local_slot_id}")
    prefix = f"{base}.{expert_idx}"
    device = experts.mega_fc1_weight.device
    inter = experts.intermediate_size
    w1, w3, w2 = (
        _expert_bytes(get_tensor, f"{prefix}.{proj}.weight_packed", device)
        for proj in ("w1", "w3", "w2")
    )
    fc1_slot = _interleave_gate_up_2d(w1, w3, inter)
    fc1_sf_slot, fc2_sf_slot = _expert_scales(
        prefix, get_tensor, device, inter, experts.hidden_size
    )

    with _SLOT_LOCK:
        if local_slot_id in experts._mega_mxfp4_loaded_slots:
            raise ValueError(f"MegaMoE MXFP4 slot {local_slot_id} loaded twice")
        experts._mega_mxfp4_loaded_slots.add(local_slot_id)

    experts.mega_fc1_weight.data[local_slot_id].copy_(fc1_slot)
    experts.mega_fc1_weight_sf.data[local_slot_id].copy_(fc1_sf_slot)
    experts.mega_fc2_weight.data[local_slot_id].copy_(w2)
    experts.mega_fc2_weight_sf.data[local_slot_id].copy_(fc2_sf_slot)


class K31DepMxfp4MegaMoeExperts(nn.Module):
    """Drop-in routed experts module using Blackwell MegaMoE CuteDSL (MXFP4 weights and MXFP8 activations)."""

    def __init__(
        self,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        gate_cap: float,
        linear_cap: float,
        layer_idx: int,
        e_score_correction_bias: Callable[[], torch.Tensor],
        routed_scaling_factor: float,
        quant_kind: str = "mxfp4_mxfp8",
    ) -> None:
        super().__init__()
        self.mapping = mapping
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.caps = (float(gate_cap), float(linear_cap))
        self.layer_idx = layer_idx
        self._bias = e_score_correction_bias
        self.routed_scaling_factor = float(routed_scaling_factor)
        if quant_kind != "mxfp4_mxfp8":
            raise ValueError("Kimi MXFP4 DEP requires W4A8 (mxfp4_mxfp8)")
        self.quant_kind = quant_kind
        self._model_attrs = model_config.extra_attrs
        self._max_num_tokens = int(model_config.max_num_tokens)

        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.tp_size = 1
        self.tp_rank = 0
        self.layer_load_balancer = None
        self._decode_eplb = None
        self._padded_ep_size = 0
        config = getattr(model_config, "moe_load_balancer", None)
        if config is None:
            per_rank, remainder = divmod(num_experts, self.ep_size)
            if remainder and (num_experts != 896 or self.ep_size not in (20, 24)):
                raise ValueError(
                    f"Unsupported padded W4A8 partition: {num_experts} experts over EP{self.ep_size}"
                )
            self.expert_size_per_partition = per_rank + bool(remainder)
            self.slot_start = self.ep_rank * self.expert_size_per_partition
            first = self.ep_rank * per_rank + min(self.ep_rank, remainder)
            count = per_rank + (self.ep_rank < remainder)
            self.initial_local_expert_ids = list(range(first, first + count))
            if remainder:
                self._padded_ep_size = self.ep_size
        else:
            from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, EplbSlots

            from ....ops.moe.fabric_host_weights import FabricHostWeights

            if (
                config.mode != "standard"
                or config.layer_updates_per_iter <= 0
                or config.num_slots is None
                or config.num_slots < num_experts
                or config.initial_global_assignments is not None
                or self.ep_size <= 1
                or self.ep_size != mapping.world_size
                or not mapping.enable_attention_dp
                or mapping.moe_tp_size != 1
            ):
                raise ValueError(
                    "MXFP4 MegaMoE online EPLB requires W4A8, pure EP and default initial slots"
                )
            slots = EplbSlots.from_config(
                config, layer_idx, num_experts, self.ep_size, self.ep_rank
            )
            from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
                MoeLoadBalancer,
                get_moe_load_balancer,
            )

            manager = get_moe_load_balancer()
            if not isinstance(manager, MoeLoadBalancer):
                raise RuntimeError(
                    "MXFP4 MegaMoE online EPLB requires the standard native load balancer"
                )
            manager.set_use_gpu_memcpy(True)
            self.layer_load_balancer = EplbLayer.register(slots, top_k).balancer_layer
            self.layer_load_balancer.host_tensor_sharer = FabricHostWeights(
                self.layer_load_balancer.host_tensor_sharer
            )
            self.expert_size_per_partition = slots.local_slots
            self.slot_start = slots.slot_offset
            self.initial_local_expert_ids = list(slots.slot_experts)
            self.layer_load_balancer.add_register_weight_fn(self._register_weight_slots, ())
        self._mega_mxfp4_loaded_slots: Set[int] = set()
        self._context_pipeline = None
        self.comm = None
        self._workspace: Optional[Mxfp4MegaMoeWorkspace] = None
        self._weight_cache: dict = {}

        e_loc = self.expert_size_per_partition
        fc1_sf_flat = _pad_up(2 * intermediate_size, 128) * _pad_up(hidden_size // _SF_VEC, 4)
        fc2_sf_flat = _pad_up(hidden_size, 128) * _pad_up(intermediate_size // _SF_VEC, 4)
        self.mega_fc1_weight = nn.Parameter(
            torch.empty((e_loc, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc1_weight_sf = nn.Parameter(
            torch.empty((e_loc, fc1_sf_flat), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc2_weight = nn.Parameter(
            torch.empty((e_loc, hidden_size, intermediate_size // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc2_weight_sf = nn.Parameter(
            torch.empty((e_loc, fc2_sf_flat), dtype=torch.uint8),
            requires_grad=False,
        )

    def _register_weight_slots(self) -> None:
        from ....kernels.moe.eplb_counts import ExpertCountAllReduce
        from ....ops.moe.online_eplb import ENV_ASYNC_RELEASE, DecodeEplb, async_release_enabled
        from ...kernels.moe.dep_mxfp4_stage import store_routed_slots

        device = self.mega_fc1_weight.device
        key = "k31_mxfp4_eplb_workspace"
        if key not in self._model_attrs:
            reducer = ExpertCountAllReduce.try_create(
                _megamoe_ep_group(self.mapping), self.num_experts, device
            )
            capture = None
            if reducer is None:
                from tensorrt_llm._torch.distributed import AllReduce
                from tensorrt_llm.functional import AllReduceStrategy

                reducer = AllReduce(mapping=self.mapping, strategy=AllReduceStrategy.NCCL)
            else:
                capture = (torch.cuda.Stream(device=device), torch.cuda.graph_pool_handle())
            ids = torch.full(
                (max(self._max_num_tokens, 512), self.top_k), -1, dtype=torch.int32, device=device
            )
            self._model_attrs[key] = reducer, ids, capture
        self.statistic_allreduce, self._logical_ids, capture = self._model_attrs[key]
        self.layer_load_balancer.local_statistic_tensor = torch.empty(
            self.num_experts, dtype=torch.int32, device=device
        )
        if capture is not None:
            chain = None
            if async_release_enabled():
                chain = self._model_attrs.setdefault("k31_mxfp4_eplb_chain", [None])
                logger.info_once(
                    "Kimi K3.1 MXFP4 EPLB decode: CPU signal joined by the next layer "
                    f"({ENV_ASYNC_RELEASE})",
                    key="k31_mxfp4_eplb_async_release",
                )
            self._decode_eplb = DecodeEplb(
                self.layer_load_balancer,
                self._logical_ids,
                self.ep_size * self.expert_size_per_partition,
                *capture,
                chain=chain,
                order=self.layer_idx,
                store_routed_slots=store_routed_slots,
            )
        for name, parameter in self.named_parameters(recurse=False):
            for slot, plane in enumerate(parameter.detach().unbind()):
                self.layer_load_balancer.register_weight_slot(slot, name, plane)
        self._weight_cache.clear()

    def share_expert_weights(self) -> None:
        """Publish the four packed W4A8 planes of each primary expert in Grace DRAM."""
        from tensorrt_llm._utils import mpi_comm

        comm = mpi_comm()
        if comm.Get_size() != self.ep_size:
            from tensorrt_llm._torch.distributed.mnnvl_memory import ProcessGroupComm

            comm = ProcessGroupComm(_megamoe_ep_group(self.mapping))
        primary = range(
            self.ep_rank * self.num_experts // self.ep_size,
            (self.ep_rank + 1) * self.num_experts // self.ep_size,
        )
        planes = {name: param.detach() for name, param in self.named_parameters(recurse=False)}
        self.layer_load_balancer.host_tensor_sharer.publish(comm, primary, planes)

    def cache_derived_state(self) -> None:
        key = f"k31_mxfp4_megamoe_ws_{self.quant_kind}"
        if self.layer_load_balancer is not None:
            key += f"_slots{self.expert_size_per_partition}"
        if key not in self._model_attrs:
            pg = _megamoe_ep_group(self.mapping) if self.ep_size > 1 else None
            self._model_attrs[key] = build_mxfp4_megamoe_workspace(
                pg,
                self.ep_rank,
                self.ep_size,
                self.expert_size_per_partition,
                self.hidden_size,
                self.intermediate_size,
                self.top_k,
                self._max_num_tokens,
                self.mega_fc1_weight.device,
                quant_kind=self.quant_kind,
                situ=self.caps,
                online_experts=self.num_experts if self.layer_load_balancer is not None else None,
            )
        self._workspace = self._model_attrs[key]
        precompile_workspace(
            self._workspace,
            self.mega_fc1_weight,
            self.mega_fc1_weight_sf,
            self.mega_fc2_weight,
            self.mega_fc2_weight_sf,
        )

    def _run_chunk(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        chunk_max_rows: int,
        real_rows: Optional[torch.Tensor] = None,
        *,
        first: bool = True,
        last: bool = True,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._workspace is None:
            self.cache_derived_state()
        ws = self._workspace
        bucket = select_bucket(ws, chunk_max_rows)
        rows = x.shape[0]
        balancer = self.layer_load_balancer
        decode = self._decode_eplb if first and last and chunk_max_rows <= 512 else None
        stage_bucket = bucket
        if balancer is not None:
            if decode is not None:
                enabled = decode.start()
            elif first:
                balancer.start_wait_gpu_stage()
            stage_bucket = bucket._replace(topk_idx=self._logical_ids[: bucket.max_tokens])
        stage_route_and_mxfp8(
            router_logits,
            self._bias(),
            self.routed_scaling_factor,
            x,
            stage_bucket,
            real_rows=real_rows,
            use_pdl=True,
            padded_ep_size=self._padded_ep_size,
        )
        ids = stage_bucket.topk_idx[:rows]
        if rows > 0:
            capture = get_active_route_capture()
            if self._padded_ep_size and (capture is not None or ExpertStatistic.should_record()):
                # Diagnostics consume logical IDs. Each preceding short shard adds one hole.
                owner = ids // self.expert_size_per_partition
                ids = ids - (owner - self.num_experts % self.ep_size).clamp_min(0)
            if capture is not None:
                capture.capture(self.layer_idx, ids.to(torch.int32), 0)
            record_expert_statistic(self.layer_idx, self.num_experts, ids)
        if decode is not None:
            decode.route(ids, bucket.topk_idx, enabled, self.statistic_allreduce)
        elif balancer is not None:
            if first:
                balancer.done_wait_gpu_stage()
            balancer.update_statistic_with_local_ids(ids, first, last, self.statistic_allreduce)
            slots = balancer.route(ids, offset_by_ep_rank=True)
            store_routed_slots(
                slots, bucket.topk_idx, self.ep_size * self.expert_size_per_partition
            )
        result = run_bucket(
            ws,
            bucket,
            self.mega_fc1_weight,
            self.mega_fc1_weight_sf,
            self.mega_fc2_weight,
            self.mega_fc2_weight_sf,
            self._weight_cache,
            rows,
            output,
        )
        if decode is not None:
            decode.release()
        elif balancer is not None:
            if last:
                balancer.start_set_cpu_stage()
                balancer.done_set_cpu_stage()
            else:
                # The next chunk stages into the same logical-ID buffer while the histogram
                # for this chunk can still be reading it on the auxiliary stream.
                balancer.get_local_statistic_tensor()
        return result

    def forward(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if self._workspace is None:
            self.cache_derived_state()
        ws = self._workspace
        x = x.contiguous()
        router_logits = router_logits.contiguous()
        rows = x.shape[0]
        max_rows = max(all_rank_num_tokens) if all_rank_num_tokens is not None else rows
        if max_rows <= ws.chunk_tokens:
            real_rows = self._model_attrs.get(REAL_ROWS_KEY) if max_rows <= 512 else None
            return self._run_chunk(x, router_logits, max_rows, real_rows=real_rows)
        if 8160 <= max_rows <= 8192 and ws.buckets[-1].max_tokens == 8192:
            # The ring writes every bucket row. Give the caller an independent
            # output even when this rank contributed fewer rows than its peers.
            out = x.new_empty((8192, x.shape[1]))
            self._run_chunk(x, router_logits, max_rows, output=out)
            return out[:rows]

        # Prefill chunking: split steps above chunk_tokens (4096) into lockstep chunks across all EP ranks.
        out = torch.empty_like(x)
        chunk = ws.chunk_tokens
        for start in range(0, max_rows, chunk):
            end = min(start + chunk, max_rows)
            my_start = min(start, rows)
            my_end = min(end, rows)
            chunk_max = end - start
            # The ring's local reduction writes the whole bucket, including padding rows.
            direct = my_end - my_start == chunk and ws.buckets[-1].tactic.ring_token_blocks > 0
            y = self._run_chunk(
                x[my_start:my_end],
                router_logits[my_start:my_end],
                chunk_max,
                first=start == 0,
                last=end == max_rows,
                output=out[my_start:my_end] if direct else None,
            )
            if my_end > my_start and not direct:
                out[my_start:my_end].copy_(y)
        return out
