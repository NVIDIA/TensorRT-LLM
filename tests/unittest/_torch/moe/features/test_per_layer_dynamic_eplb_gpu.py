# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Per-layer dynamic EPLB on MegaMoE CuteDSL, end to end on four GPUs.

Every forward runs the whole path: HALO-Q exchanges the routing counts, plans
the hot experts, copies their weights into helper slots with an in-switch
multicast and remaps the routes, and MegaMoE computes on the remapped slots.
Three quarters of the tokens pick the experts of one rank, so the plan must
use helper slots.  Three forwards cover a fresh plan, the same plan again, and
a different plan.  The first case gives the layer its own helper slots
(``per_layer_resident``), so the repeated plan finds its helpers resident and
must copy nothing.  A second case removes the pair team objects, so an owner
outside a rank pair writes its share of the copy with unicast stores, as at
EP16; its shared banks are copied in every forward.  A third case captures the
full MoE, replays changing routes on MAIN, and clears and recaptures the parent
graph.  After each forward every rank checks

- the output against the NVFP4 reference MoE;
- every route: a home slot must be the expert's own, and a helper slot must
  hold a byte-exact copy of the expert's weights in every plane;
- that some route used a helper slot;
- in the eager cases, whether the ranks issued a copy.

The path needs two or more EP ranks with NVLink multicast, so one GPU cannot
run it; the planner alone is tested on one GPU by moeRebalanceHaloQTest.
"""

import os
import pickle
import sys
from contextlib import nullcontext
from typing import Any

import cloudpickle
import pytest
import torch
import torch.distributed as dist
from _torch.moe.moe_test_utils import MoeModelConfig, MoeTestFamily, should_skip_megamoe_cutedsl
from _torch.moe.quantize_utils import get_test_quant_params
from cuda.bindings import driver as cuda
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers.configuration_utils import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, create_moe
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancerIterContext,
    maybe_create_moe_load_balancer,
)
from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.manager import (
    PerLayerDynamicMoeLoadBalancer,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._utils import get_sm_version, is_sm_100f, mpi_rank
from tensorrt_llm.llmapi.llm_args import (
    _PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS,
    MoePerLayerDynamicLoadBalancerConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

EP_SIZE = 4
MODEL = MoeModelConfig(num_experts=8, top_k=2, hidden_size=512, intermediate_size=512)
HELPER_SLOTS_PER_RANK = 2
TOKENS_PER_RANK = 128
# The rank whose experts the skewed tokens pick, per forward.
HOT_RANKS = (0, 0, 1)


def _skip_reason() -> str | None:
    if torch.cuda.device_count() < EP_SIZE:
        return f"needs {EP_SIZE} GPUs"
    if not is_sm_100f():
        return "MegaMoE CuteDSL runs on SM10x only"
    reason = should_skip_megamoe_cutedsl(
        MoeTestFamily.MEGAMOE_CUTEDSL,
        quant_algo=QuantAlgo.NVFP4,
        dtype=torch.bfloat16,
        model_config=MODEL,
    )
    if reason:
        return reason
    # Helper slots are fabric-handle memory bound to an NVLink multicast object.
    for attribute in (
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
    ):
        result, supported = cuda.cuDeviceGetAttribute(attribute, 0)
        if result != cuda.CUresult.CUDA_SUCCESS or not supported:
            return f"needs {attribute.name}"
    return None


def _init_worker(custom_paths: list[str]) -> None:
    # Per-layer dynamic EPLB needs the larger launch queues from CUDA start.
    os.environ["CUDA_SCALE_LAUNCH_QUEUES"] = "4x"
    for custom_path in custom_paths:
        if custom_path.endswith("tests/unittest") and custom_path not in sys.path:
            sys.path.append(custom_path)


def _record_routes(
    layer: Any, *, capture_only: bool = False
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Record the logical experts and physical slots of each route the layer plans."""
    records = []
    route = layer.route

    def recording_route(
        token_selected_experts: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        physical = route(token_selected_experts, *args, **kwargs)
        if not capture_only or torch.cuda.is_current_stream_capturing():
            records.append((token_selected_experts, physical))
        return physical

    layer.route = recording_route
    return records


def _gather_slot_rows(plane: torch.Tensor, world_size: int) -> torch.Tensor:
    """Return every rank's slot rows of a weight plane as bytes, rank-major."""
    rows = torch.stack([row.contiguous().reshape(-1).view(torch.uint8) for row in plane])
    gathered = rows.new_empty((world_size * rows.shape[0], rows.shape[1]))
    dist.all_gather_into_tensor(gathered, rows)
    return gathered


def _check_routes(
    layer: Any, records: list[tuple[torch.Tensor, torch.Tensor]], world_size: int
) -> list[str]:
    """Check the last forward's routes against the slot weights; return the errors.

    Collective: it gathers the weight planes and sums the helper routes.
    """
    errors = []
    if layer.replica_plan is not None:
        errors.append("the replica plan was not released")
    if len(records) != 1:
        errors.append(f"expected one planned route, got {len(records)}")
    if records:
        logical, physical = (t.flatten().to(torch.int64) for t in records[-1])
    else:
        logical = physical = torch.empty(0, dtype=torch.int64, device="cuda")
    arena = layer.live_weight_arena
    home, slots = arena.home_experts, arena.slot_count
    in_range = (physical >= 0) & (physical < world_size * slots)
    if not in_range.all():
        errors.append(f"{int((~in_range).sum())} routes fall outside the physical slots")
    # The rank-major row of each expert's home slot.
    home_row = logical // home * slots + logical % home
    is_home = in_range & (physical % slots < home)
    if (is_home & (physical != home_row)).any():
        errors.append("a route reaches a home slot of another expert")
    is_helper = in_range & (physical % slots >= home)
    pairs = torch.unique(torch.stack([physical[is_helper], home_row[is_helper]], dim=1), dim=0)
    for name, plane in zip(arena.plane_names, arena.tekit_alias_views):
        rows = _gather_slot_rows(plane, world_size)
        if (rows[pairs[:, 0]] != rows[pairs[:, 1]]).any():
            errors.append(f"a helper slot read by a route holds another {name}")

    helper_routes = is_helper.sum().reshape(1)
    dist.all_reduce(helper_routes)
    if helper_routes.item() == 0:
        errors.append("no route used a helper slot")
    return errors


def _copy_segments(group: Any) -> int:
    """Return the copy segments that the ranks issued in the last forward.

    Collective: it sums the count of every rank.
    """
    segments = torch.tensor(
        [group.broadcaster.last_mode_counts()[2]], dtype=torch.int64, device="cuda"
    )
    dist.all_reduce(segments)
    return int(segments.item())


def _run_rank(
    world_size: int, team_objects: bool, parent_graph: bool, helper_slot_mode: str
) -> tuple[int, list[str], bool]:
    """Run the forwards on this rank and return its errors and shutdown result."""
    if parent_graph:
        os.environ["MEGAMOE_TACTIC_AUTOTUNE"] = "0"
    if not team_objects:
        from tensorrt_llm._torch.moe.kernels.megamoe_scheduler import geometry

        geometry.MAX_PAIR_TEAM_EP = 2
    rank = mpi_rank()
    # MegaMoE joins the NCCL WORLD group, which it resolves as its EP group, when it is built.
    torch.cuda.set_device(rank)
    # The test utilities create weights and scales on the default device.
    with torch.device(f"cuda:{rank}"):
        # The planner, BCG capture, and replay must all bind to the same MAIN.
        stream_scope = torch.cuda.stream(torch.cuda.Stream()) if parent_graph else nullcontext()
        with stream_scope:
            errors, shut_down = _run_forwards(rank, world_size, parent_graph, helper_slot_mode)
    return rank, errors, shut_down


def _run_forwards(
    rank: int, world_size: int, parent_graph: bool, helper_slot_mode: str
) -> tuple[list[str], bool]:
    dtype = torch.bfloat16
    num_experts = MODEL.num_experts
    home = num_experts // world_size
    tokens = _PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS if parent_graph else TOKENS_PER_RANK
    resident = helper_slot_mode == "per_layer_resident"

    # All ranks draw the same tensors, so they build identical weights with one
    # activation scale; each rank then takes its own tokens.
    torch.manual_seed(0)
    all_x = torch.randn((world_size, tokens, MODEL.hidden_size), dtype=dtype, device="cuda")
    all_logits = torch.randn((world_size, tokens, num_experts), dtype=dtype, device="cuda")
    x = all_x[rank]

    routing_method = RenormalizeMoeRoutingMethod(top_k=MODEL.top_k, force_enable_pytorch_op=True)
    quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
        QuantAlgo.NVFP4, all_x, MoeTestFamily.MEGAMOE_CUTEDSL
    )
    ref_cls = quant_kwargs.pop("ref_cls")
    quantize_util = quantize_util_cls(
        num_experts=num_experts,
        dtype=dtype,
        intermediate_size=MODEL.intermediate_size,
        hidden_size=MODEL.hidden_size,
        quant_config=quant_config,
        num_local_experts=home,
    )
    weights = quantize_util.create_weights(**quant_kwargs)

    mapping = Mapping(
        world_size=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    mapping.rank = rank
    pretrained_config = PretrainedConfig()
    # Any architecture with EPLB support; this one adds no MoE specifics.
    pretrained_config.architectures = ["Qwen3MoeForCausalLM"]
    pretrained_config.num_experts = num_experts
    pretrained_config.hidden_size = MODEL.hidden_size
    pretrained_config.intermediate_size = MODEL.intermediate_size
    pretrained_config.torch_dtype = dtype
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=mapping,
        quant_config=quant_config,
        moe_backend=MoeTestFamily.MEGAMOE_CUTEDSL.value,
        moe_load_balancer=MoePerLayerDynamicLoadBalancerConfig(
            num_slots=num_experts + world_size * HELPER_SLOTS_PER_RANK,
            helper_slot_mode=helper_slot_mode,
        ),
        max_num_tokens=max(256, tokens),
    )

    errors = []
    with (
        # Outputs stay live through the checks.
        nccl_window_tensor_scope(x),
        maybe_create_moe_load_balancer(model_config, mapping) as balancer,
        create_moe(
            routing_method=routing_method, reduce_results=True, model_config=model_config
        ) as moe,
    ):
        moe.create_weights()
        moe.load_weights([weights])
        moe.post_load_weights()
        assert isinstance(balancer, PerLayerDynamicMoeLoadBalancer)
        (layer,) = balancer.single_layer_load_balancers
        records = _record_routes(layer, capture_only=parent_graph)
        ref_moe = quantize_util.create_ref_module(routing_method, ref_cls=ref_cls)
        ref_moe.load_weights([weights])
        ref_moe.cuda(f"cuda:{rank}")

        runner = (
            BreakableCUDAGraphRunner(moe, capture_on_current_stream=True) if parent_graph else None
        )
        group = layer._scheduler_group
        logits = torch.empty_like(all_logits[rank])

        def forward() -> torch.Tensor:
            with MoeLoadBalancerIterContext(balancer):
                return moe.forward(x, logits, all_rank_num_tokens=[tokens] * world_size)

        def warmup_or_capture() -> torch.Tensor:
            assert runner is not None
            if runner.is_capturing:
                with runner.capture_context(), layer.use_parent_moe_graph():
                    return runner.capture_output(forward())
            with layer.use_parent_moe_graph():
                return forward()

        try:
            for step, hot_rank in enumerate((0, 1, 0, 1) if parent_graph else HOT_RANKS):
                logits.copy_(all_logits[rank])
                logits[: tokens * 3 // 4, hot_rank * home : (hot_rank + 1) * home] += 8
                with torch.inference_mode():
                    if runner is None:
                        records.clear()
                        output = forward()
                    else:
                        if step in (0, 2):
                            runner.clear()
                            records.clear()
                            runner.capture(tokens, warmup_or_capture, scope_inputs=x)
                            graph = runner._graphs[tokens]
                            if graph.num_segments != 1 or not graph._segment_replays:
                                errors.append("expected one parent segment containing the MoE")
                        expected_generation = group._generation + 1
                        with MoeLoadBalancerIterContext(balancer):
                            output = runner.replay(tokens)
                        ready = layer.live_weight_arena.terminal_flags_tensor().view(torch.int64)
                        if (
                            group._finished_generation != expected_generation
                            or ready.tolist() != [expected_generation] * world_size
                        ):
                            errors.append(
                                f"forward {step}: the parent replay did not advance READY"
                            )
                        expected_routes, _ = routing_method.apply(logits)
                        if len(records) != 1 or not torch.equal(records[0][0], expected_routes):
                            errors.append(
                                f"forward {step}: the graph did not use the current logical routes"
                            )
                    ref_output = ref_moe.forward(x, logits)
                # Peers write this rank's helper slots, so wait for every rank.
                torch.cuda.synchronize()
                dist.barrier()
                try:
                    ref_moe.check_accuracy(output, ref_output)
                except AssertionError as error:
                    errors.append(f"forward {step}: output: {error}")
                errors += [
                    f"forward {step}: {error}"
                    for error in _check_routes(layer, records, world_size)
                ]
                if runner is None:
                    # Resident helper slots keep their experts, so the copy of a
                    # repeated plan is skipped; shared banks are copied every time.
                    repeated = step > 0 and hot_rank == HOT_RANKS[step - 1]
                    skipped = _copy_segments(group) == 0
                    if skipped != (resident and repeated):
                        errors.append(
                            f"forward {step}: the copy was {'skipped' if skipped else 'issued'}"
                        )
        finally:
            if runner is not None:
                torch.cuda.synchronize()
                runner.clear()
        shut_down = balancer.shutdown()
    return errors, shut_down


@pytest.mark.threadleak(enabled=False)  # the MPIPoolExecutor manager thread outlives the test
@pytest.mark.parametrize(
    ("team_objects", "parent_graph", "helper_slot_mode"),
    [
        (True, False, "per_layer_resident"),
        (False, False, "shared_banks"),
        (True, True, "shared_banks"),
    ],
    ids=["pair_teams_resident", "pair_unicast", "parent_graph"],
)
def test_per_layer_dynamic_eplb_megamoe_cutedsl(
    team_objects: bool, parent_graph: bool, helper_slot_mode: str
) -> None:
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    if parent_graph and get_sm_version() not in (100, 103):
        pytest.skip("Parent MoE graph capture is supported on SM100 and SM103")
    with MPIPoolExecutor(
        initializer=_init_worker, initargs=(sys.path,), max_workers=EP_SIZE
    ) as executor:
        results = list(
            executor.map(
                _run_rank,
                [EP_SIZE] * EP_SIZE,
                [team_objects] * EP_SIZE,
                [parent_graph] * EP_SIZE,
                [helper_slot_mode] * EP_SIZE,
            )
        )
    for rank, errors, shut_down in sorted(results):
        assert not errors, f"rank {rank}: " + "; ".join(errors)
        assert shut_down, f"rank {rank}: per-layer dynamic EPLB did not shut down"


def _run_live_planes_rank(
    world_size: int,
    num_experts: int,
    helper_slots: int,
    top_k: int,
    num_tokens: int,
    helper_slot_mode: str,
) -> tuple[int, list[str], bool]:
    """Run HALO-Q over planes bound with bind_live_weight_planes on one rank."""
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.live_planes import (
        bind_live_weight_planes,
    )

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    experts_per_rank = num_experts // world_size
    errors: list[str] = []

    config = MoePerLayerDynamicLoadBalancerConfig(
        num_slots=num_experts + world_size * helper_slots,
        auxiliary_sms=4,
        helper_slot_mode=helper_slot_mode,
    )
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
    )
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(architectures=["KimiK31ForConditionalGeneration"]),
        mapping=mapping,
        moe_load_balancer=config,
    )

    full_w = torch.empty((num_experts, 16, 32), dtype=torch.uint8)
    full_s = torch.empty((num_experts, 4, 16), dtype=torch.uint8)
    full_a = torch.arange(1, num_experts + 1, dtype=torch.float32) * 0.25
    for e in range(num_experts):
        full_w[e].fill_(e % 251)
        full_s[e].fill_((e * 7 + 3) % 251)

    lo = rank * experts_per_rank
    hi = lo + experts_per_rank

    class _StandInMoE(torch.nn.Module):
        def __init__(self, layer_load_balancer):
            super().__init__()
            self.layer_load_balancer = layer_load_balancer
            self.expert_size_per_partition = experts_per_rank
            self.max_tokens_per_rank_capacity = num_tokens
            self.ep_process_group = None
            self.mapping = mapping
            self.layer_idx = 0
            self.w_plane = torch.nn.Parameter(
                full_w[lo:hi].cuda().contiguous(), requires_grad=False
            )
            self.s_plane = torch.nn.Parameter(
                full_s[lo:hi].cuda().contiguous(), requires_grad=False
            )
            self.register_buffer("a_plane", full_a[lo:hi].cuda().contiguous())

    main = torch.cuda.Stream()
    with maybe_create_moe_load_balancer(model_config, mapping) as balancer:
        assert balancer is not None
        layer = balancer.add_layer(
            expert_count=num_experts,
            top_k=top_k,
            slot_count_per_rank=experts_per_rank + helper_slots,
        )
        module = _StandInMoE(layer)
        bind_live_weight_planes(
            module,
            ("w_plane", "s_plane", "a_plane"),
            hidden=512,
            intermediate=256,
        )
        layer.bind_backend(module)
        for step, hot_rank in enumerate((0, 1)):
            n_tok = 0 if (step == 1 and rank == world_size - 1) else num_tokens
            hot_lo = hot_rank * experts_per_rank
            sel = torch.empty((n_tok, top_k), dtype=torch.int32, device="cuda")
            if n_tok > 0:
                base = torch.arange(n_tok, dtype=torch.int32, device="cuda").unsqueeze(1)
                cols = torch.arange(top_k, dtype=torch.int32, device="cuda").unsqueeze(0)
                sel = hot_lo + ((base + cols) % min(experts_per_rank, max(top_k, 4)))
            main.wait_stream(torch.cuda.default_stream())
            with MoeLoadBalancerIterContext(balancer), torch.cuda.stream(main):
                remapped = layer.route(sel)
                plan = layer.require_replica_plan()
                plan.wait_for_routes()
                remapped = remapped.clone()
                layer.finish_replica_plan(plan)
            # Every rank's helper copies have landed once all devices are idle.
            torch.cuda.synchronize()
            dist.barrier()
            w_snap = module.w_plane.clone()
            s_snap = module.s_plane.clone()
            a_snap = module.a_plane.clone()
            slot_stride = experts_per_rank + helper_slots
            if n_tok > 0:
                flat_orig = sel.cpu().reshape(-1).tolist()
                flat_slot = remapped.cpu().reshape(-1).tolist()
                helper_used = False
                for orig_e, phys in zip(flat_orig, flat_slot, strict=True):
                    dst_rank = phys // slot_stride
                    local_slot = phys % slot_stride
                    if local_slot >= experts_per_rank:
                        helper_used = True
                    if dst_rank == rank:
                        if not torch.equal(w_snap[local_slot].cpu(), full_w[orig_e]):
                            errors.append(
                                f"step {step}: w_plane mismatch for expert {orig_e} at slot {local_slot}"
                            )
                            break
                        if not torch.equal(s_snap[local_slot].cpu(), full_s[orig_e]):
                            errors.append(
                                f"step {step}: s_plane mismatch for expert {orig_e} at slot {local_slot}"
                            )
                            break
                        if float(a_snap[local_slot].cpu()) != float(full_a[orig_e]):
                            errors.append(
                                f"step {step}: a_plane mismatch for expert {orig_e} at slot {local_slot}"
                            )
                            break
                if not helper_used:
                    errors.append(f"step {step}: expected at least one helper-routed assignment")
        shut_down = balancer.shutdown()
    return rank, errors, shut_down


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    ("num_experts", "helper_slots", "top_k", "num_tokens", "helper_slot_mode"),
    [
        pytest.param(64, 2, 4, 256, "per_layer_resident", id="e64-s2"),
        pytest.param(896, 8, 16, 2048, "shared_banks", id="e896-s8-shared-banks"),
    ],
)
def test_per_layer_dynamic_eplb_live_planes(
    num_experts: int,
    helper_slots: int,
    top_k: int,
    num_tokens: int,
    helper_slot_mode: str,
) -> None:
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    with MPIPoolExecutor(
        initializer=_init_worker, initargs=(sys.path,), max_workers=EP_SIZE
    ) as executor:
        results = list(
            executor.map(
                _run_live_planes_rank,
                [EP_SIZE] * EP_SIZE,
                [num_experts] * EP_SIZE,
                [helper_slots] * EP_SIZE,
                [top_k] * EP_SIZE,
                [num_tokens] * EP_SIZE,
                [helper_slot_mode] * EP_SIZE,
            )
        )
    for rank, errors, shut_down in sorted(results):
        assert not errors, f"rank {rank}: " + "; ".join(errors)
        assert shut_down, f"rank {rank}: per-layer dynamic EPLB did not shut down"
