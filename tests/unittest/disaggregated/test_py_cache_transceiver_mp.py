# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-process test for KvCacheTransceiverV2 (V2 backend).

This test uses torch.multiprocessing to spawn multiple processes simulating
ctx and gen instances with different TP/PP configurations.
"""

import gc
import os
import signal
import sys
import time
import uuid
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Force a deterministic UCX/NIXL config regardless of what the cluster/CI
# injects; see test_kv_transfer.py for the full rationale.
os.environ["UCX_TLS"] = "^ib,gdr_copy"
os.environ["TRTLLM_NIXL_NUM_THREADS"] = "1"

from kv_cache_manager_v2_test_utils import allocate_request, initialize_cache, request_block_data

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm import DisaggregatedParams, SamplingParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm.bindings import DataType, LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.mapping import MpiTopology as Mapping


class _GlooQuotaSync:
    def __init__(self, group: dist.ProcessGroup) -> None:
        self.group = group

    def allreduce(self, value: float, op: object) -> float:
        del op
        tensor = torch.tensor(value, dtype=torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=self.group)
        return tensor.item()


def _create_cache_manager(group: dist.ProcessGroup, *args, **kwargs) -> KVCacheManagerV2:
    """Synchronize the V2 constructor's capacity within this instance's Gloo group."""
    with patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=_GlooQuotaSync(group),
    ):
        return KVCacheManagerV2(*args, **kwargs)


def _instance_mapping(**kwargs) -> Mapping:
    """Use explicit instance-local ranks for the ctx/gen Gloo process groups."""
    mapping = object.__new__(Mapping)
    Mapping.__init__(mapping, **kwargs)
    return mapping


def broadcast_string(s: str | None, src: int, group: dist.ProcessGroup | None = None) -> str:
    """Broadcast a string from src rank to all other ranks in the group."""
    encoded = None
    if dist.get_rank(group) == src:
        encoded = s.encode("utf-8")
        length = torch.tensor([len(encoded)], dtype=torch.long)
    else:
        length = torch.tensor([0], dtype=torch.long)

    dist.broadcast(length, src=src, group=group)

    if dist.get_rank(group) == src:
        data = torch.tensor(list(encoded), dtype=torch.uint8)
    else:
        data = torch.empty(length.item(), dtype=torch.uint8)

    dist.broadcast(data, src=src, group=group)

    return bytes(data.tolist()).decode("utf-8")


def allgather_strings(s: str, group: dist.ProcessGroup | None = None) -> list[str]:
    """Allgather strings from all ranks in the group."""
    world_size = dist.get_world_size(group)

    encoded = s.encode("utf-8")
    local_length = torch.tensor([len(encoded)], dtype=torch.long)
    all_lengths = [torch.zeros(1, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_lengths, local_length, group=group)

    max_length = max(length.item() for length in all_lengths)
    local_data = torch.zeros(max_length, dtype=torch.uint8)
    local_data[: len(encoded)] = torch.tensor(list(encoded), dtype=torch.uint8)

    all_data = [torch.zeros(max_length, dtype=torch.uint8) for _ in range(world_size)]
    dist.all_gather(all_data, local_data, group=group)

    results = []
    for data, length in zip(all_data, all_lengths):
        results.append(bytes(data[: length.item()].tolist()).decode("utf-8"))

    return results


def allgather_int(value: int, group: dist.ProcessGroup | None = None) -> list[int]:
    """Allgather integers from all ranks in the group."""
    world_size = dist.get_world_size(group)
    local_tensor = torch.tensor([value], dtype=torch.long)
    all_tensors = [torch.zeros(1, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_tensors, local_tensor, group=group)
    return [t.item() for t in all_tensors]


def broadcast_int(value: int | None, src: int, group: dist.ProcessGroup | None = None) -> int:
    """Broadcast an int64 from src rank to all other ranks in the group."""
    if dist.get_rank(group) == src:
        data = torch.tensor([value], dtype=torch.long)
    else:
        data = torch.zeros(1, dtype=torch.long)

    dist.broadcast(data, src=src, group=group)
    return data.item()


def find_free_port():
    """Find a free port on localhost."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


class TorchDistributedWrapper:
    """A wrapper that provides the Distributed interface using torch.distributed.

    This is used to create a compatible Distributed object for KvCacheTransceiverV2
    in multi-process tests.
    """

    def __init__(
        self,
        mapping: Mapping,
        instance_group,
        instance_ranks: list[int],
        tp_group,
        tp_ranks: list[int],
        pp_group,
        pp_ranks: list[int],
    ):
        """Wrapper for torch.distributed to implement Distributed interface.

        Args:
            mapping: The Mapping object for this instance (ctx or gen).
            instance_group: Process group containing all ranks of this instance.
            instance_ranks: List of global ranks in instance_group (sorted).
            tp_group: Process group for TP communication.
            tp_ranks: List of global ranks in tp_group (sorted).
            pp_group: Process group for PP communication.
            pp_ranks: List of global ranks in pp_group (sorted).
        """
        self.mapping = mapping
        self._instance_group = instance_group
        self._instance_ranks = instance_ranks
        self._tp_group = tp_group
        self._tp_ranks = tp_ranks
        self._pp_group = pp_group
        self._pp_ranks = pp_ranks

    @property
    def rank(self):
        return self.mapping.rank

    @property
    def world_size(self):
        return self.mapping.world_size

    @property
    def tp_size(self):
        return self.mapping.tp_size

    @property
    def pp_size(self):
        return self.mapping.pp_size

    def broadcast(self, obj, root=0):
        ret = [obj]
        # root is local rank, convert to global rank
        global_src = self._instance_ranks[root]
        dist.broadcast_object_list(
            ret, src=global_src, group=self._instance_group, device=torch.device("cpu")
        )
        return ret[0]

    def allgather(self, obj):
        output_list = [None] * self.world_size
        dist.all_gather_object(output_list, obj, group=self._instance_group)
        return output_list

    def tp_allgather(self, obj):
        output_list = [None] * self.tp_size
        dist.all_gather_object(output_list, obj, group=self._tp_group)
        return output_list

    def tp_broadcast(self, obj, root=0, **kwargs):
        ret = [obj]
        # root is local rank within TP group, convert to global rank
        global_src = self._tp_ranks[root]
        dist.broadcast_object_list(
            ret, src=global_src, group=self._tp_group, device=torch.device("cpu")
        )
        return ret[0]

    def pp_allgather(self, obj):
        output_list = [None] * self.pp_size
        dist.all_gather_object(output_list, obj, group=self._pp_group)
        return output_list

    def pp_broadcast(self, obj, root=0):
        ret = [obj]
        # root is local rank within PP group, convert to global rank
        global_src = self._pp_ranks[root]
        dist.broadcast_object_list(
            ret, src=global_src, group=self._pp_group, device=torch.device("cpu")
        )
        return ret[0]


# How the two instances order a transfer (see the _run_*_transfer functions):
#   ctx_first       ctx sends, then gen receives asynchronously
#   ctx_first_sync  ctx sends, then gen receives with request_and_receive_sync
#   gen_first1      ctx prepares (prepare_context_requests), then gen receives and ctx sends
#   gen_first2      gen posts its receives first, then ctx prepares and sends
WORKFLOWS = ("ctx_first", "ctx_first_sync", "gen_first1", "gen_first2")


def worker_fn(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    ctx_tp: int,
    ctx_pp: int,
    gen_tp: int,
    gen_pp: int,
    ctx_enable_dp: bool = False,
    gen_enable_dp: bool = False,
    is_mla: bool = False,
    workflows: tuple[str, ...] = WORKFLOWS,
) -> None:
    """Join the Gloo world, then run each workflow in ``workflows`` in turn.

    Each workflow builds its own cache manager and transceiver, so its NIXL
    agents and connections start cold; the process, its CUDA context and the
    Gloo world are shared.
    """

    # Signal handler for graceful termination
    def signal_handler(signum, frame):
        print(f"[Rank {rank}] Received signal {signum}, exiting...", flush=True)
        # Try to cleanup distributed
        if dist.is_initialized():
            dist.destroy_process_group()
        sys.exit(1)

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    # Set environment variables for distributed
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    # Initialize distributed (use gloo for single GPU compatibility)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    tensorrt_llm.logger.set_level("info")

    mismatched_workflows = []
    for workflow in workflows:
        try:
            verified = _run_workflow(
                rank=rank,
                ctx_tp=ctx_tp,
                ctx_pp=ctx_pp,
                gen_tp=gen_tp,
                gen_pp=gen_pp,
                ctx_enable_dp=ctx_enable_dp,
                gen_enable_dp=gen_enable_dp,
                is_mla=is_mla,
                ctx_gen_workflow=workflow,
            )
        except Exception as e:
            earlier = (
                f" (KV mismatch earlier in {mismatched_workflows})" if mismatched_workflows else ""
            )
            raise RuntimeError(f"[Rank {rank}] workflow {workflow} failed{earlier}") from e
        if not verified:
            mismatched_workflows.append(workflow)
        # transceiver.shutdown() released this workflow's agents; collect objects still held in
        # reference cycles and wait for every rank before any rank creates the next workflow's.
        gc.collect()
        dist.barrier()

    dist.destroy_process_group()
    # Rank 0 broadcasts each workflow's verdict, so every rank fails together here.
    assert not mismatched_workflows, f"KV mismatch in workflows {mismatched_workflows}"


def _run_workflow(
    rank: int,
    ctx_tp: int,
    ctx_pp: int,
    gen_tp: int,
    gen_pp: int,
    ctx_enable_dp: bool,
    gen_enable_dp: bool,
    is_mla: bool,
    ctx_gen_workflow: str,
) -> bool:
    """Transfer a batch of requests under one workflow; return whether the received KV matched.

    Context-first workflows: the context instance sends KV cache data first,
    then the generation instance receives it.

    Generation-first workflows: the generation instance sends a REQUEST_DATA
    message first. The context side uses prepare_context_requests() to create a
    TxSession eagerly and waits for peer request info, then sends KV cache +
    auxiliary (first-gen / draft) tokens.
    """
    ctx_instance_num = ctx_tp * ctx_pp
    gen_instance_num = gen_tp * gen_pp

    # Determine if this process is ctx or gen
    is_ctx = rank < ctx_instance_num
    local_rank = rank if is_ctx else rank - ctx_instance_num

    # Set GPU device
    device_id = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_id)

    # Create process groups
    ctx_ranks = list(range(ctx_instance_num))
    gen_ranks = list(range(ctx_instance_num, ctx_instance_num + gen_instance_num))

    ctx_group = dist.new_group(ranks=ctx_ranks)
    gen_group = dist.new_group(ranks=gen_ranks)
    # Group for broadcasting ctx_info_endpoint from ctx rank 0 to all gen ranks
    ctx_to_gen_group = dist.new_group(ranks=[0] + gen_ranks)

    # Common parameters
    num_layers = 4
    head_dim = 128
    # MLA uses num_kv_heads = 1
    num_kv_heads = 1 if is_mla else 4
    tokens_per_block = 8
    max_seq_len = 256
    max_batch_size = 4
    dtype = DataType.FLOAT

    is_gen_first = ctx_gen_workflow.startswith("gen_first")

    # Cache type: SELFKONLY for MLA, SELF otherwise
    cache_type = (
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY
        if is_mla
        else tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
    )

    # Import KvCacheTransceiverV2
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    # ===== Create all TP/PP groups in the same order for all ranks =====
    # dist.new_group is a collective operation - ALL ranks must call it in the same order!
    # First, create all ctx TP/PP groups (all ranks participate)
    ctx_tp_groups = {}  # pp_rank -> tp_group
    ctx_pp_groups = {}  # tp_rank -> pp_group
    for ctx_pp_rank in range(ctx_pp):
        for ctx_tp_rank in range(ctx_tp):
            # TP group for this pp_rank
            tp_ranks = [ctx_pp_rank * ctx_tp + i for i in range(ctx_tp)]
            if ctx_tp_rank == 0:  # Only create once per pp_rank
                ctx_tp_groups[ctx_pp_rank] = dist.new_group(ranks=tp_ranks)
            # PP group for this tp_rank
            pp_ranks = [i * ctx_tp + ctx_tp_rank for i in range(ctx_pp)]
            if ctx_pp_rank == 0:  # Only create once per tp_rank
                ctx_pp_groups[ctx_tp_rank] = dist.new_group(ranks=pp_ranks)

    # Then, create all gen TP/PP groups (all ranks participate)
    gen_tp_groups = {}  # pp_rank -> tp_group
    gen_pp_groups = {}  # tp_rank -> pp_group
    for gen_pp_rank in range(gen_pp):
        for gen_tp_rank in range(gen_tp):
            # TP group for this pp_rank (using global ranks)
            tp_ranks = [ctx_instance_num + gen_pp_rank * gen_tp + i for i in range(gen_tp)]
            if gen_tp_rank == 0:  # Only create once per pp_rank
                gen_tp_groups[gen_pp_rank] = dist.new_group(ranks=tp_ranks)
            # PP group for this tp_rank (using global ranks)
            pp_ranks = [ctx_instance_num + i * gen_tp + gen_tp_rank for i in range(gen_pp)]
            if gen_pp_rank == 0:  # Only create once per tp_rank
                gen_pp_groups[gen_tp_rank] = dist.new_group(ranks=pp_ranks)

    mode_str = ctx_gen_workflow
    print(f"[Rank {rank}] All TP/PP groups created ({mode_str})", flush=True)

    # ===== Now create instance-specific resources =====
    # Initialize variables that will be used in nested functions
    ctx_tp_group = ctx_pp_group = None
    ctx_tp_ranks_local = ctx_pp_ranks_local = []
    gen_tp_group = gen_pp_group = None
    gen_tp_ranks_local = gen_pp_ranks_local = []

    if is_ctx:
        # Create ctx mapping
        pp_rank = local_rank // ctx_tp
        tp_rank = local_rank % ctx_tp
        mapping = _instance_mapping(
            world_size=ctx_instance_num,
            rank=local_rank,
            tp_size=ctx_tp,
            pp_size=ctx_pp,
            enable_attention_dp=ctx_enable_dp,
        )

        # Get the TP/PP groups for this rank
        ctx_tp_group = ctx_tp_groups[pp_rank]
        ctx_pp_group = ctx_pp_groups[tp_rank]
        ctx_tp_ranks_local = [pp_rank * ctx_tp + i for i in range(ctx_tp)]
        ctx_pp_ranks_local = [i * ctx_tp + tp_rank for i in range(ctx_pp)]

        # Create KVCacheManager
        kv_cache_manager = _create_cache_manager(
            ctx_group if is_ctx else gen_group,
            KvCacheConfig(max_tokens=2048, enable_block_reuse=False, host_cache_size=0),
            cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=dtype,
            vocab_size=32000,
        )

        # Initialize with random data
        # For MLA without DP, all TP ranks within ctx/gen must have the same data (use fixed seed)
        initialize_cache(kv_cache_manager, seed=42 if is_mla and not ctx_enable_dp else None)

        # Create Distributed wrapper (ctx_group contains all ctx ranks)
        dist_wrapper = TorchDistributedWrapper(
            mapping,
            ctx_group,
            ctx_ranks,
            ctx_tp_group,
            ctx_tp_ranks_local,
            ctx_pp_group,
            ctx_pp_ranks_local,
        )

        # Create cache transceiver config
        cache_transceiver_config = CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        )

        # Create KvCacheTransceiverV2
        print(f"[Rank {rank}] CTX: Creating transceiver...", flush=True)
        transceiver = KvCacheTransceiverV2(
            mapping=mapping,
            dist=dist_wrapper,
            kv_cache_manager=kv_cache_manager,
            cache_transceiver_config=cache_transceiver_config,
        )
        print(f"[Rank {rank}] CTX: Transceiver created", flush=True)
        endpoints = transceiver.get_disaggregated_params().get("ctx_info_endpoint") or []
        ctx_info_endpoint = endpoints[0] if (local_rank == 0 and endpoints) else None

    else:  # gen process
        # Create gen mapping
        pp_rank = local_rank // gen_tp
        tp_rank = local_rank % gen_tp
        mapping = _instance_mapping(
            world_size=gen_instance_num,
            rank=local_rank,
            tp_size=gen_tp,
            pp_size=gen_pp,
            enable_attention_dp=gen_enable_dp,
        )

        # Get the TP/PP groups for this rank
        gen_tp_group = gen_tp_groups[pp_rank]
        gen_pp_group = gen_pp_groups[tp_rank]
        gen_tp_ranks_local = [ctx_instance_num + pp_rank * gen_tp + i for i in range(gen_tp)]
        gen_pp_ranks_local = [ctx_instance_num + i * gen_tp + tp_rank for i in range(gen_pp)]

        # Create KVCacheManager
        kv_cache_manager = _create_cache_manager(
            ctx_group if is_ctx else gen_group,
            KvCacheConfig(max_tokens=2048, enable_block_reuse=False, host_cache_size=0),
            cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=dtype,
            vocab_size=32000,
        )

        # Initialize gen with random data (to verify transfer overwrites it)
        initialize_cache(kv_cache_manager)

        # Create Distributed wrapper (gen_group contains all gen ranks)
        dist_wrapper = TorchDistributedWrapper(
            mapping,
            gen_group,
            gen_ranks,
            gen_tp_group,
            gen_tp_ranks_local,
            gen_pp_group,
            gen_pp_ranks_local,
        )

        # Create cache transceiver config
        cache_transceiver_config = CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        )

        # Create KvCacheTransceiverV2
        print(f"[Rank {rank}] GEN: Creating transceiver...", flush=True)
        transceiver = KvCacheTransceiverV2(
            mapping=mapping,
            dist=dist_wrapper,
            kv_cache_manager=kv_cache_manager,
            cache_transceiver_config=cache_transceiver_config,
        )
        print(f"[Rank {rank}] GEN: Transceiver created", flush=True)
        ctx_info_endpoint = None

    # Broadcast ctx_info_endpoint from ctx rank 0 to gen ranks
    if rank in [0] + gen_ranks:
        ctx_info_endpoint = broadcast_string(ctx_info_endpoint, src=0, group=ctx_to_gen_group)

    # Synchronize all processes
    dist.barrier()

    # ===== Batch process multiple requests (like C++ cacheTransceiverTest) =====
    # Reference: C++ test uses lenList = {30, 10, 60, 80}
    request_lengths = [30, 10, 60, 80]

    # Filter out lengths that are too short
    request_lengths = [length for length in request_lengths if length > 0]

    schedule_style = DisaggScheduleStyle.GENERATION_FIRST if is_gen_first else None

    # Helper: create request with given parameters
    def create_request(
        request_idx: int, ctx_request_id: int, gen_request_id: int, req_len: int, unique_rid: int
    ) -> LlmRequest:
        """Create LlmRequest for ctx or gen."""
        sampling_params = SamplingParams()

        # Determine ctx_dp_rank for this request (when DP is enabled)
        # Use request_idx (not ctx_request_id) to match DP round-robin assignment
        if ctx_enable_dp:
            actual_ctx_dp_rank = request_idx % ctx_tp
        else:
            actual_ctx_dp_rank = 0

        if is_ctx:
            request = LlmRequest(
                request_id=ctx_request_id,
                max_new_tokens=1,
                input_tokens=list(range(req_len)),
                sampling_config=tensorrt_llm.bindings.SamplingConfig(
                    sampling_params._get_sampling_config()
                ),
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
            )
            request.py_disaggregated_params = DisaggregatedParams(
                disagg_request_id=unique_rid,
                schedule_style=schedule_style,
            )
        else:
            request = LlmRequest(
                request_id=gen_request_id,
                max_new_tokens=1,
                input_tokens=list(range(req_len)),
                sampling_config=tensorrt_llm.bindings.SamplingConfig(
                    sampling_params._get_sampling_config()
                ),
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
            )
            request.py_disaggregated_params = DisaggregatedParams(
                ctx_request_id=ctx_request_id,
                ctx_dp_rank=actual_ctx_dp_rank,
                ctx_info_endpoint=ctx_info_endpoint,
                disagg_request_id=unique_rid,
                schedule_style=schedule_style,
            )
        return request

    # Helper: merge block data from all ranks for verification
    def merge_block_data(
        block_datas: list[torch.Tensor],
        tp_size: int,
        pp_size: int,
        layer_num_per_pp: list[int],
        enable_dp: bool,
        request_idx: int,
    ) -> torch.Tensor:
        """Merge block data from all TP/PP ranks into a single tensor.

        When DP is enabled, only ranks with tp_rank == request_idx % tp_size have valid data.
        block_datas is ordered by local_rank: [pp0_tp0, pp0_tp1, ..., pp1_tp0, pp1_tp1, ...]
        i.e., local_rank = pp_rank * tp_size + tp_rank
        """
        # When DP is enabled or MLA, only one TP rank has valid data
        valid_tp = 1 if enable_dp else tp_size
        if is_mla:
            valid_tp = 1

        # Determine which tp_rank has valid data when DP is enabled
        valid_tp_rank = request_idx % tp_size if enable_dp else 0

        # MLA only has K cache (dim=1), non-MLA has K+V cache (dim=2)
        kv_dim = 1 if is_mla else 2
        merged = torch.zeros(
            size=(
                block_datas[0].shape[0],
                num_layers,
                kv_dim,
                block_datas[0].shape[3] * valid_tp,
            ),
            device="cuda",
        )
        for pp_idx in range(pp_size):
            for tp_offset in range(valid_tp):
                layer_start_idx = sum(layer_num_per_pp[:pp_idx])
                layer_end_idx = layer_start_idx + layer_num_per_pp[pp_idx]
                head_dim_per_rank = num_kv_heads // valid_tp * head_dim * tokens_per_block
                start_head_offset = tp_offset * head_dim_per_rank
                end_head_offset = start_head_offset + head_dim_per_rank

                # Calculate actual tp_rank to use
                actual_tp_rank = valid_tp_rank + tp_offset if enable_dp else tp_offset
                # local_rank = pp_rank * tp_size + tp_rank
                rank_idx = pp_idx * tp_size + actual_tp_rank

                merged[:, layer_start_idx:layer_end_idx, :, start_head_offset:end_head_offset] = (
                    block_datas[rank_idx]
                )
        return merged

    # Helper: gather and verify a single request's data
    def gather_and_verify_request(
        request: LlmRequest, ctx_request_id: int, request_idx: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Gather block data from all ranks to local_rank 0, then verify on world rank 0.

        All ranks have all requests' block data (via V2 allocation), so gather is simple.
        In DP mode, merge_block_data knows which ranks have valid (transferred) data.
        """
        block_data = request_block_data(kv_cache_manager, request)
        block_data_cpu = block_data.cpu()

        ctx_block_datas = None
        gen_block_datas = None

        # All ranks gather to local_rank 0 within their instance group
        if is_ctx:
            if local_rank == 0:
                ctx_block_datas_cpu = [
                    torch.zeros_like(block_data_cpu) for _ in range(ctx_instance_num)
                ]
            else:
                ctx_block_datas_cpu = None
            dist.gather(block_data_cpu, ctx_block_datas_cpu, dst=0, group=ctx_group)
            if local_rank == 0:
                ctx_block_datas = [d.cuda() for d in ctx_block_datas_cpu]
        else:
            gen_dst = gen_ranks[0]  # First global rank in gen_group
            if local_rank == 0:
                gen_block_datas_cpu = [
                    torch.zeros_like(block_data_cpu) for _ in range(gen_instance_num)
                ]
            else:
                gen_block_datas_cpu = None
            dist.gather(block_data_cpu, gen_block_datas_cpu, dst=gen_dst, group=gen_group)
            if local_rank == 0:
                gen_block_datas = [d.cuda() for d in gen_block_datas_cpu]

        dist.barrier()

        # Send gen_block_datas from gen local_rank 0 to world rank 0
        gen_rank_0 = ctx_instance_num
        if rank == gen_rank_0 and local_rank == 0:
            shape_tensor = torch.tensor(list(block_data.shape), dtype=torch.long)
            dist.send(shape_tensor, dst=0)
            for data in gen_block_datas:
                dist.send(data.cpu().contiguous(), dst=0)
        elif rank == 0:
            shape_tensor = torch.zeros(4, dtype=torch.long)
            dist.recv(shape_tensor, src=gen_rank_0)
            gen_shape = tuple(shape_tensor.tolist())
            gen_block_datas = []
            for _ in range(gen_instance_num):
                data_cpu = torch.zeros(gen_shape, dtype=block_data.dtype)
                dist.recv(data_cpu, src=gen_rank_0)
                gen_block_datas.append(data_cpu.cuda())

        dist.barrier()

        # Merge and compare on world rank 0
        if rank == 0:
            ctx_layer_num_per_pp = [num_layers // ctx_pp] * ctx_pp
            gen_layer_num_per_pp = [num_layers // gen_pp] * gen_pp

            ctx_merged = merge_block_data(
                ctx_block_datas, ctx_tp, ctx_pp, ctx_layer_num_per_pp, ctx_enable_dp, request_idx
            )
            gen_merged = merge_block_data(
                gen_block_datas, gen_tp, gen_pp, gen_layer_num_per_pp, gen_enable_dp, request_idx
            )
            return ctx_merged, gen_merged
        return None, None

    # ===== Phase 1: Create all requests and broadcast unique_rids =====
    # When DP is enabled, only specific tp_rank handles specific requests (round-robin)
    all_requests = []  # All requests for consistent indexing
    my_requests = []  # Only requests this rank should handle
    unique_rids = []

    for i, req_len in enumerate(request_lengths):
        unique_rid = broadcast_int(
            uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF if rank == 0 else None, src=0
        )
        unique_rids.append(unique_rid)

        ctx_request_id = i * 2
        gen_request_id = i * 2 + 1
        request = create_request(i, ctx_request_id, gen_request_id, req_len, unique_rid)
        all_requests.append(request)

        # Determine if this rank should handle this request (DP round-robin)
        should_handle = True
        if is_ctx and ctx_enable_dp:
            # Context DP: only handle if request_index % ctx_tp == tp_rank
            should_handle = i % ctx_tp == tp_rank
        elif not is_ctx and gen_enable_dp:
            # Generation DP: only handle if request_index % gen_tp == tp_rank
            should_handle = i % gen_tp == tp_rank

        # All ranks allocate KV pages so they have block data for verification
        # But only ranks that should_handle will submit to transceiver
        allocate_request(kv_cache_manager, request)

        if should_handle:
            my_requests.append((i, request))  # Store index and request for transfer

    print(
        f"[Rank {rank}] Created {len(all_requests)} requests ({mode_str}), "
        f"handling {len(my_requests)}, {'CTX' if is_ctx else 'GEN'} mode, tp_rank={tp_rank}",
        flush=True,
    )

    # ===== Phase 2: Transfer  =====
    if ctx_gen_workflow == "gen_first1":
        _run_gen_first1_transfer(rank, is_ctx, transceiver, my_requests)
    elif ctx_gen_workflow == "gen_first2":
        _run_gen_first2_transfer(rank, is_ctx, transceiver, my_requests)
    elif ctx_gen_workflow == "ctx_first_sync":
        _run_ctx_first_sync_transfer(
            rank, is_ctx, transceiver, my_requests, ctx_enable_dp, gen_enable_dp
        )
    elif ctx_gen_workflow == "ctx_first":
        _run_ctx_first_transfer(
            rank, is_ctx, transceiver, my_requests, ctx_enable_dp, gen_enable_dp
        )
    else:
        raise ValueError(f"unknown workflow {ctx_gen_workflow!r}")

    # ===== Phase 3: Wait for remaining transfers to complete =====
    # Synchronize before checking completion

    dist.barrier()

    if is_ctx and my_requests:
        transceiver.check_context_transfer_status(None)
        print(f"[Rank {rank}] CTX: All transfers completed ({mode_str})", flush=True)

    elif not is_ctx and my_requests:
        transceiver.check_gen_transfer_status(None)
        print(f"[Rank {rank}] GEN: All transfers completed ({mode_str})", flush=True)

        if is_gen_first:
            # verify the aux data is unpacked correctly
            for req_idx, request in my_requests:
                disagg_params = request.context_phase_params
                assert disagg_params is not None, (
                    f"Request {req_idx}: py_disaggregated_params is None after gen-first transfer"
                )
                assert disagg_params.first_gen_tokens is not None, (
                    f"Request {req_idx}: py_first_gen_tokens is None after gen-first transfer"
                )
                print(
                    f"[Rank {rank}] GEN: Request {req_idx} aux tokens: "
                    f"first_gen={disagg_params.first_gen_tokens}, "
                    f"draft={disagg_params.draft_tokens}",
                    flush=True,
                )

    # Synchronize before verification

    dist.barrier()

    # ===== Phase 4: Batch verify all requests =====
    # All ranks must participate in gather (collective op), so iterate all_requests.
    # Verification happens on rank 0.
    print(f"[Rank {rank}] Starting batch verification ({mode_str})...", flush=True)

    all_passed = True
    verification_results = []

    for req_idx, request in enumerate(all_requests):
        ctx_request_id = req_idx * 2
        ctx_merged, gen_merged = gather_and_verify_request(request, ctx_request_id, req_idx)

        # Only rank 0 has the merged data for verification
        if rank == 0:
            req_len = request_lengths[req_idx]
            assert isinstance(ctx_merged, torch.Tensor) and isinstance(gen_merged, torch.Tensor)
            if ctx_merged.equal(gen_merged):
                verification_results.append((ctx_request_id, req_len, True, None))
            else:
                # Find first mismatch for debugging
                diff = (ctx_merged != gen_merged).nonzero()
                first_diff = diff[0].tolist() if len(diff) > 0 else None
                ctx_val = ctx_merged[tuple(diff[0])].item() if first_diff else None
                gen_val = gen_merged[tuple(diff[0])].item() if first_diff else None
                verification_results.append(
                    (ctx_request_id, req_len, False, (first_diff, ctx_val, gen_val))
                )

    # Print results and assert on rank 0
    if rank == 0:
        print(f"\n[Rank {rank}] ===== Verification Results ({mode_str}) =====", flush=True)
        for ctx_request_id, req_len, passed, debug_info in verification_results:
            if passed:
                print(f"  Request {ctx_request_id} (len={req_len}): PASSED", flush=True)
            else:
                print(f"  Request {ctx_request_id} (len={req_len}): FAILED!", flush=True)
                if debug_info:
                    first_diff, ctx_val, gen_val = debug_info
                    print(f"    First mismatch at {first_diff}", flush=True)
                    print(f"    CTX value: {ctx_val}", flush=True)
                    print(f"    GEN value: {gen_val}", flush=True)
                all_passed = False

        if all_passed:
            print(
                f"\n[Rank {rank}] All {len(all_requests)} requests verified successfully!",
                flush=True,
            )
        else:
            print(f"\n[Rank {rank}] Some requests FAILED verification!", flush=True)

    # Broadcast pass/fail so every rank returns the same verdict
    pass_tensor = torch.tensor([1 if all_passed else 0], dtype=torch.int)
    dist.broadcast(pass_tensor, src=0)
    verified = pass_tensor.item() == 1

    dist.barrier()

    # ===== Phase 5: Cleanup requests =====
    # All ranks added all requests, so all need to remove them
    for request in all_requests:
        kv_cache_manager.free_resources(request)

    if rank == 0:
        print(f"[Rank {rank}] Cleanup completed ({mode_str})")

    # Cleanup
    transceiver.shutdown()
    kv_cache_manager.shutdown()
    return verified


def _run_ctx_first_transfer(rank, is_ctx, transceiver, my_requests, ctx_enable_dp, gen_enable_dp):
    """Context-first transfer: ctx sends first, then gen receives."""
    # ===== Phase 2a: Warmup (only when DP is disabled) =====
    do_warmup = not ctx_enable_dp and not gen_enable_dp and len(my_requests) > 0
    if do_warmup:
        warmup_idx, warmup_request = my_requests[0]
        remaining_requests = my_requests[1:]

        if is_ctx:
            print(f"[Rank {rank}] CTX: Submitting warmup request {warmup_idx}...", flush=True)
            transceiver.respond_and_send_async(warmup_request)

        # Barrier to ensure ctx has submitted warmup before gen starts
        print(f"[Rank {rank}] Before warmup barrier", flush=True)
        dist.barrier()
        print(f"[Rank {rank}] After warmup barrier", flush=True)

        if not is_ctx:
            print(f"[Rank {rank}] GEN: Submitting warmup request {warmup_idx}...", flush=True)
            transceiver.request_and_receive_async(warmup_request)

        # Wait for warmup to complete
        print(f"[Rank {rank}] Waiting for warmup to complete...", flush=True)
        if is_ctx:
            transceiver.check_context_transfer_status(None)
            print(f"[Rank {rank}] CTX: Warmup completed", flush=True)
        else:
            transceiver.check_gen_transfer_status(None)
            print(f"[Rank {rank}] GEN: Warmup completed", flush=True)

        # Barrier after warmup
        print(f"[Rank {rank}] Before post-warmup barrier", flush=True)
        dist.barrier()
        print(f"[Rank {rank}] After post-warmup barrier", flush=True)
    else:
        remaining_requests = my_requests

    # ===== Phase 2b: Batch send/receive remaining requests =====
    if is_ctx:
        for req_idx, request in remaining_requests:
            print(f"[Rank {rank}] CTX: Submitting request {req_idx}...", flush=True)
            transceiver.respond_and_send_async(request)
        print(f"[Rank {rank}] CTX: Submitted {len(remaining_requests)} send requests", flush=True)

    # Barrier to ensure ctx has submitted all requests before gen starts receiving
    print(f"[Rank {rank}] Before phase2 barrier", flush=True)
    dist.barrier()
    print(f"[Rank {rank}] After phase2 barrier", flush=True)

    if not is_ctx:
        for req_idx, request in remaining_requests:
            print(f"[Rank {rank}] GEN: Submitting request {req_idx}...", flush=True)
            transceiver.request_and_receive_async(request)
        print(
            f"[Rank {rank}] GEN: Submitted {len(remaining_requests)} receive requests", flush=True
        )


def _wait_ctx_request_ready(transceiver, my_requests):
    max_wait_s = 65
    poll_interval_s = 0.05
    elapsed = 0.0
    while elapsed < max_wait_s:
        not_ready = [req for req in my_requests if req.state != LlmRequestState.CONTEXT_INIT]
        if not_ready:
            transceiver.prepare_context_requests(not_ready)
        all_ready = all(req.state == LlmRequestState.CONTEXT_INIT for req in my_requests)
        if all_ready:
            break
        time.sleep(poll_interval_s)
        elapsed += poll_interval_s
    if not all_ready:
        raise TimeoutError("Timeout waiting for context requests to be ready")
    return all_ready


def _run_ctx_first_sync_transfer(
    rank, is_ctx, transceiver, my_requests, ctx_enable_dp, gen_enable_dp
):
    """Context-first transfer using synchronous receive (request_and_receive_sync)."""
    do_warmup = not ctx_enable_dp and not gen_enable_dp and len(my_requests) > 0
    if do_warmup:
        warmup_idx, warmup_request = my_requests[0]
        remaining_requests = my_requests[1:]

        if is_ctx:
            print(f"[Rank {rank}] CTX: Submitting warmup request {warmup_idx}...", flush=True)
            transceiver.respond_and_send_async(warmup_request)

        print(f"[Rank {rank}] Before warmup barrier", flush=True)
        dist.barrier()
        print(f"[Rank {rank}] After warmup barrier", flush=True)

        if not is_ctx:
            print(f"[Rank {rank}] GEN: Sync-receiving warmup request {warmup_idx}...", flush=True)
            transceiver.request_and_receive_sync(warmup_request)
            print(f"[Rank {rank}] GEN: Warmup completed (sync)", flush=True)

        if is_ctx:
            transceiver.check_context_transfer_status(None)
            print(f"[Rank {rank}] CTX: Warmup completed", flush=True)

        print(f"[Rank {rank}] Before post-warmup barrier", flush=True)
        dist.barrier()
        print(f"[Rank {rank}] After post-warmup barrier", flush=True)
    else:
        remaining_requests = my_requests

    if is_ctx:
        for req_idx, request in remaining_requests:
            print(f"[Rank {rank}] CTX: Submitting request {req_idx}...", flush=True)
            transceiver.respond_and_send_async(request)
        print(f"[Rank {rank}] CTX: Submitted {len(remaining_requests)} send requests", flush=True)

    print(f"[Rank {rank}] Before phase2 barrier", flush=True)
    dist.barrier()
    print(f"[Rank {rank}] After phase2 barrier", flush=True)

    if not is_ctx:
        for req_idx, request in remaining_requests:
            print(f"[Rank {rank}] GEN: Sync-receiving request {req_idx}...", flush=True)
            transceiver.request_and_receive_sync(request)
        print(f"[Rank {rank}] GEN: Sync-received {len(remaining_requests)} requests", flush=True)


def _run_gen_first1_transfer(rank, is_ctx, transceiver, my_requests):
    """Generation-first transfer: ctx prepares first, then gen receives and ctx sends."""
    # Step 1: Context side calls prepare_context_requests, no kvcache request is sent, thus no request
    # can reach CONTEXT_INIT state.
    ctx_my_requests = [req for _, req in my_requests] if is_ctx else []
    if is_ctx:
        transceiver.prepare_context_requests(ctx_my_requests)
        print(f"[Rank {rank}] CTX: Called prepare_context_requests", flush=True)

        for req in ctx_my_requests:
            assert req.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
        print(f"[Rank {rank}] CTX: All requests are waiting for being scheduled", flush=True)

    dist.barrier()

    # Step 2: Generation side submits receive requests
    if not is_ctx:
        for req_idx, request in my_requests:
            print(
                f"[Rank {rank}] GEN: Submitting gen-first receive for request {req_idx}...",
                flush=True,
            )
            transceiver.request_and_receive_async(request)
        print(
            f"[Rank {rank}] GEN: Submitted {len(my_requests)} gen-first receive requests",
            flush=True,
        )
    dist.barrier()

    if is_ctx:
        # Poll until all requests reach CONTEXT_INIT (peer info arrived)
        transceiver.prepare_context_requests(ctx_my_requests)
        _wait_ctx_request_ready(transceiver, ctx_my_requests)

        for req_idx, request in my_requests:
            print(
                f"[Rank {rank}] CTX: Sending gen-first data for request {req_idx}...",
                flush=True,
            )
            transceiver.respond_and_send_async(request)
        print(f"[Rank {rank}] CTX: Submitted {len(my_requests)} send requests", flush=True)


def _run_gen_first2_transfer(rank, is_ctx, transceiver, my_requests):
    """Generation-first transfer: gen receives first, then ctx prepares and sends."""
    # Step 1: Generation side submits receive requests, now context side doesn't know the requests
    # but gets kvcache requests first
    if not is_ctx:
        for req_idx, request in my_requests:
            print(
                f"[Rank {rank}] GEN: Submitting gen-first receive for request {req_idx}...",
                flush=True,
            )
            transceiver.request_and_receive_async(request)
        print(
            f"[Rank {rank}] GEN: Submitted {len(my_requests)} gen-first receive requests",
            flush=True,
        )
    dist.barrier()
    time.sleep(3)  # wait for the receive requests to be submitted
    # Step 2: Context side calls prepare_context_requests, now context side knows the requests
    # all requests can reach CONTEXT_INIT state directly.
    if is_ctx:
        ctx_my_requests = [req for _, req in my_requests]

        transceiver.prepare_context_requests(ctx_my_requests)
        print(f"[Rank {rank}] CTX: Called prepare_context_requests", flush=True)
        _wait_ctx_request_ready(transceiver, ctx_my_requests)

    dist.barrier()
    # Step 3: Context side sends the data
    if is_ctx:
        for req_idx, request in my_requests:
            print(
                f"[Rank {rank}] CTX: Sending gen-first data for request {req_idx}...",
                flush=True,
            )
            transceiver.respond_and_send_async(request)
        print(f"[Rank {rank}] CTX: Submitted {len(my_requests)} send requests", flush=True)


# ===== Launchers and test configs =====


def _is_port_conflict_error(exc: Exception) -> bool:
    """Check if an exception is caused by a port conflict (EADDRINUSE)."""
    msg = str(exc).lower()
    return "eaddrinuse" in msg or "address already in use" in msg


def run_v2_transceiver_mp(
    ctx_tp: int,
    ctx_pp: int,
    gen_tp: int,
    gen_pp: int,
    ctx_enable_dp: bool = False,
    gen_enable_dp: bool = False,
    is_mla: bool = False,
    workflows: tuple[str, ...] = WORKFLOWS,
    max_port_retries: int = 5,
) -> None:
    """Multi-process test for KvCacheTransceiverV2 using mp.spawn.

    ``workflows`` is a non-empty tuple of names from WORKFLOWS, run in order by one set of
    processes. A tuple keeps every rank on the same workflow at each step; a set could iterate
    in a different order in each spawned process.
    """
    if not isinstance(workflows, tuple) or not workflows or not set(workflows) <= set(WORKFLOWS):
        raise ValueError(
            f"workflows must be a non-empty tuple of names from {WORKFLOWS}, got {workflows!r}"
        )
    world_size = ctx_tp * ctx_pp + gen_tp * gen_pp

    master_addr = "127.0.0.1"

    dp_str = (
        f", ctx_dp={ctx_enable_dp}, gen_dp={gen_enable_dp}"
        if ctx_enable_dp or gen_enable_dp
        else ""
    )
    mla_str = ", MLA" if is_mla else ""
    mode_str = ", " + "/".join(workflows)

    for attempt in range(max_port_retries):
        master_port = find_free_port()

        print(
            f"Starting {world_size} processes for V2 transceiver test: "
            f"ctx_tp={ctx_tp}, ctx_pp={ctx_pp}, gen_tp={gen_tp}, gen_pp={gen_pp}"
            f"{dp_str}{mla_str}{mode_str}"
            f" (port={master_port}, attempt {attempt + 1}/{max_port_retries})"
        )

        try:
            mp.spawn(
                worker_fn,
                args=(
                    world_size,
                    master_addr,
                    master_port,
                    ctx_tp,
                    ctx_pp,
                    gen_tp,
                    gen_pp,
                    ctx_enable_dp,
                    gen_enable_dp,
                    is_mla,
                    workflows,
                ),
                nprocs=world_size,
                join=True,
            )
            break  # success
        except Exception as e:
            if _is_port_conflict_error(e) and attempt < max_port_retries - 1:
                print(
                    f"Port {master_port} conflict on attempt {attempt + 1}/{max_port_retries}, "
                    f"retrying with a new port..."
                )
                continue
            raise

    print(f"Test passed: ctx_tp={ctx_tp}, ctx_pp={ctx_pp}, gen_tp={gen_tp}, gen_pp={gen_pp}\n")


# Topologies for test_v2_transceiver_mp; one spawn per topology runs every workflow in WORKFLOWS.
# Reference: cpp/tests/unit_tests/multi_gpu/cacheTransceiverTest.cpp
MP_TEST_CONFIGS = [
    # (ctx_tp, ctx_pp, gen_tp, gen_pp, ctx_enable_dp, gen_enable_dp, is_mla, test_id)
    # Basic configurations
    (1, 1, 1, 1, False, False, False, "v2_mp_tp1_pp1_to_tp1_pp1"),
    (1, 1, 1, 2, False, False, False, "v2_mp_tp1_pp1_to_tp1_pp2"),
    (1, 2, 1, 1, False, False, False, "v2_mp_tp1_pp2_to_tp1_pp1"),
    (1, 2, 1, 2, False, False, False, "v2_mp_tp1_pp2_to_tp1_pp2"),
    # TP variations
    (2, 1, 1, 2, False, False, False, "v2_mp_tp2_pp1_to_tp1_pp2"),
    (2, 1, 2, 1, False, False, False, "v2_mp_tp2_pp1_to_tp2_pp1"),
    # Mixed TP/PP
    (2, 2, 2, 2, False, False, False, "v2_mp_tp2_pp2_to_tp2_pp2"),
    # DP (Data Parallelism for Attention) configurations
    (2, 1, 2, 1, True, True, False, "v2_mp_tp2_pp1_dp_to_tp2_pp1_dp"),
    (2, 1, 1, 2, True, False, False, "v2_mp_tp2_pp1_dp_to_tp1_pp2"),
    (1, 4, 2, 2, False, True, False, "v2_mp_tp1_pp4_to_tp2_pp2_dp"),
    # MLA configurations
    (2, 1, 2, 1, False, True, True, "v2_mp_tp2_pp1_to_tp2_pp1_dp_mla"),
    (2, 1, 2, 1, True, False, True, "v2_mp_tp2_pp1_dp_to_tp2_pp1_mla"),
]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "ctx_tp,ctx_pp,gen_tp,gen_pp,ctx_enable_dp,gen_enable_dp,is_mla",
    [(c[0], c[1], c[2], c[3], c[4], c[5], c[6]) for c in MP_TEST_CONFIGS],
    ids=[c[7] for c in MP_TEST_CONFIGS],
)
def test_v2_transceiver_mp(
    ctx_tp, ctx_pp, gen_tp, gen_pp, ctx_enable_dp, gen_enable_dp, is_mla, monkeypatch
):
    """Test KvCacheTransceiverV2 across processes.

    One spawn per topology runs every workflow in WORKFLOWS. A KV mismatch is reported at
    the end with every mismatched workflow; an exception names its workflow and stops the
    topology's remaining workflows.
    """
    # Gloo workers own their rank identities and must not inherit the enclosing MPI job.
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    for name in list(os.environ):
        if name.startswith(("SLURM_", "PMIX_", "PMI_", "OMPI_", "I_MPI_", "HYDRA_", "MPI_")):
            monkeypatch.delenv(name)
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # Already set

    run_v2_transceiver_mp(
        ctx_tp=ctx_tp,
        ctx_pp=ctx_pp,
        gen_tp=gen_tp,
        gen_pp=gen_pp,
        ctx_enable_dp=ctx_enable_dp,
        gen_enable_dp=gen_enable_dp,
        is_mla=is_mla,
    )
