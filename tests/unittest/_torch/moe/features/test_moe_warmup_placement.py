# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE expert placement learned online, on four GPUs (attention DP, EP4) with DeepSeek-V4.1-Flash MoE shapes at
the mid (25 requests x 6 rows per rank) and hi (320 x 4) decode steps.

Three MegaMoE layers on static balancers: a one-copy layer, one under a drafter's row pass (its own rows per
generation request, as DSpark draft stages run) and one with an extra slot per rank. Traffic phases put the hot
experts on a different rank each, with an idle attention-DP rank, a dummy request and half of the requests on their
first decode step. The routing launch counts only the live rows past that step (each pass its own), straight into
the kernel's bucket. A skipped round keeps the placement; every round moves at most a tenth of a layer's slots on
halved counters (swaps, and on the layer with copies copy moves that re-choose its extra copies), the ranks agree and
every per-slot tensor moves. After every round the eager outputs and those of CUDA graphs captured before it stay
bitwise the one-copy identity placement's; after the last one the counters stop.
"""

import collections
import functools
import math
import pickle
import sys
import weakref
from types import SimpleNamespace
from typing import Optional

import cloudpickle
import numpy as np
import pytest
import torch
from _torch.moe.moe_test_utils import count_separate_staging
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import SwigluActivation, create_moe
from tensorrt_llm._torch.moe.fused_moe import moe_warmup_placement as mwp
from tensorrt_llm._torch.moe.fused_moe.interface import MoE
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MoeWarmupPlacementConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_LAYER = 3
_PHASES = 4

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _routing(bias: torch.Tensor) -> DeepSeekV4MoeRoutingMethod:
    return DeepSeekV4MoeRoutingMethod(
        top_k=_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.5,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )


def _build(weights, bias, settings, tokens: int, passes, drift_config=None):
    """One layer per (row pass, rows per request, extra slots per rank) of ``passes`` on a static balancer, with a
    warmup placement controller for ``settings``."""
    rank, world_size = mpi_rank(), mpi_world_size()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )

    def lb_config(extra_slots):
        config = MoeLoadBalancerConfig(
            num_slots=_NUM_EXPERTS + extra_slots * world_size, layer_updates_per_iter=0
        )
        config.setup(ep_rank=rank, ep_size=world_size)
        return config

    model_config = dict(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=tokens,
        moe_max_num_tokens=tokens,
    )
    controller = mwp.WarmupPlacementController(
        settings, ep_rank=rank, ep_size=world_size, drift_config=drift_config
    )
    balancer = MoeLoadBalancer(
        ep_rank=rank, ep_size=world_size, layer_updates_per_iter=0, warmup_placement=controller
    )
    layers = []
    with balancer:
        for i, (row_space, rows_per_request, extra_slots) in enumerate(passes):
            layers.append(
                create_moe(
                    routing_method=_routing(bias),
                    model_config=ModelConfig(
                        **model_config,
                        moe_load_balancer=lb_config(extra_slots),
                        moe_row_space=row_space,
                        moe_row_space_rows_per_request=rows_per_request,
                    ),
                    reduce_results=False,
                    layer_idx=_LAYER + i,
                    activation=SwigluActivation(clamp=10.0),
                    allow_backend_degradation=False,
                )
            )
    for moe in layers:
        moe.load_weights([weights])
        moe.post_load_weights()
    balancer.register_weight_slots_after_to_cuda()
    balancer.finalize_model()
    return layers, balancer, controller


def _forward(moe, balancer, x, logits):
    with MoeLoadBalancerIterContext(balancer):
        return moe(x, logits, all_rank_num_tokens=[x.shape[0]] * mpi_world_size())


def _slot_tensors(backend, slots_per_rank):
    """Every non-empty CUDA parameter or buffer of the backend with a leading per-slot dim."""
    named = list(backend.named_parameters(recurse=False)) + list(
        backend.named_buffers(recurse=False)
    )
    return {
        name: t.detach()
        for name, t in named
        if t.is_cuda and t.dim() > 0 and t.shape[0] == slots_per_rank and t.numel() > 0
    }


def _check_moved_state(controller, moe) -> Optional[str]:
    """The controller moves every per-slot tensor of the backend."""
    layer = controller.layers[moe._warmup_placement_index]
    moved = {t.data_ptr() for t in layer.slot_tensors}
    missed = [
        name
        for name, t in _slot_tensors(moe.backend, layer.slots_per_rank).items()
        if t.data_ptr() not in moved
    ]
    return f"per-slot tensors not moved: {missed}" if missed else None


def _phase_inputs(phase: int, tokens: int):
    """This rank's input in a traffic phase whose hot experts are rank ``phase``'s first 24; the
    last rank is idle (attention-DP dummy rows, zero logits)."""
    gen = torch.Generator(device="cpu").manual_seed(1900 + 13 * mpi_rank() + phase)
    x = torch.randn((tokens, _HIDDEN_SIZE), generator=gen, device="cpu") * 0.2
    logits = torch.randn((tokens, _NUM_EXPERTS), generator=gen, device="cpu")
    hot = phase * (_NUM_EXPERTS // mpi_world_size())
    logits[:, hot : hot + 24] += 4.0
    if mpi_rank() == mpi_world_size() - 1:
        logits.zero_()
    return x.to(torch.bfloat16).cuda(), logits.cuda()


def _phase_requests(gens: int, idle: bool = False):
    """Live generation requests of a forward: half past their first decode step, half on it, then an
    attention-DP dummy; only the dummy on the idle last rank (or anywhere when ``idle``)."""
    dummy = [SimpleNamespace(is_dummy=True)]
    if idle or mpi_rank() == mpi_world_size() - 1:
        return SimpleNamespace(context_requests=[], generation_requests=dummy)
    half = gens // 2
    live = [
        SimpleNamespace(is_dummy=False, max_beam_num_tokens=1100, orig_prompt_len=100)
        for _ in range(half)
    ]
    live += [
        SimpleNamespace(is_dummy=False, max_beam_num_tokens=101, orig_prompt_len=100)
        for _ in range(gens - half)
    ]
    return SimpleNamespace(context_requests=[], generation_requests=live + dummy)


def _check_live_round(controller, layers, balancer, inputs, reference, graphs, before, draft_len):
    """After a round: one table on every rank, copies on distinct ranks, at most the swap budget
    moved, halved counters, and identity outputs eager and replayed."""
    world = mpi_world_size()
    for i, (moe, old) in enumerate(zip(layers, before["assign"])):
        new = moe.initial_global_assignments
        tables = mpi_allgather(new)
        _assert_on_all_ranks(
            None if all(t == tables[0] for t in tables) else f"layer {i}: ranks disagree"
        )
        spr = moe.expert_size_per_partition
        if len(new) > _NUM_EXPERTS:
            cover = mwp.is_replicated_cover(new, _NUM_EXPERTS, spr, world)
            _assert_on_all_ranks(None if cover else f"layer {i}: two copies on one rank")
        else:
            bijective = mwp.is_bijective_placement(new, _NUM_EXPERTS)
            _assert_on_all_ranks(None if bijective else f"layer {i}: placement is not a bijection")
        moved = sum(a != b for a, b in zip(old, new))
        budget = 2 * (int(0.1 * len(new)) // 2)
        _assert_on_all_ranks(
            f"layer {i}: {moved} slots moved > {budget}" if moved > budget else None
        )
        before["moved"][i] += moved
    halved = torch.equal(
        controller._hist, torch.floor(before["hist"].double() * 0.5).to(torch.int32)
    )
    _assert_on_all_ranks(None if halved else "counters not halved after the round")
    controller.set_live_rows(_phase_requests(0, idle=True), draft_len=draft_len)
    for i, moe in enumerate(layers):
        for phase, (x, logits) in enumerate(inputs):
            out = _forward(moe, balancer, x, logits).clone()
            graph, graph_out = graphs[i * _PHASES + phase]
            graph_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            ref = reference[i][phase]
            _assert_on_all_ranks(
                None if torch.equal(out, ref) else f"layer {i} eager phase {phase}"
            )
            _assert_on_all_ranks(
                None if torch.equal(graph_out, ref) else f"layer {i} graph phase {phase}"
            )


def _run_placement(gens: int, draft_len: int) -> None:
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    rows_per_request = 1 + draft_len
    # The live requests' rows, then one dummy request's.
    tokens = (gens + 1) * rows_per_request
    patch = pytest.MonkeyPatch()
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1801)
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05
        quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        settings = MoeWarmupPlacementConfig(
            start_step=0,
            interval_steps=1,
            max_migrations=_PHASES,
            planner="lpt" if gens == 25 else "cost",
            cost_min_batch_size_per_rank=None if gens == 25 else gens,
            min_rows=1,
            min_pos=2,
            decay=0.5,
            max_moved_fraction=0.1,
            min_gain=0.0,
            step_ema=0.0 if gens == 25 else 0.5,
            drift_alpha=0.0 if gens == 25 else 0.4,
        )
        drift_cfg = mwp.OnlineDriftConfig(
            step_ema=settings.step_ema, drift_alpha=settings.drift_alpha
        )
        layers, balancer, controller = _build(
            weights,
            bias,
            settings,
            tokens,
            passes=(("main", None, 0), ("draft", draft_len, 0), ("main", None, 1)),
            drift_config=drift_cfg,
        )
        del weights
        default = list(layers[2].initial_global_assignments)
        assert all(moe.backend.maps_expert_slots for moe in layers)
        inputs = [_phase_inputs(phase, tokens) for phase in range(_PHASES)]
        # The output aliases the bucket's combine buffer, which the next call reuses.
        reference = [[_forward(moe, balancer, x, lg).clone() for x, lg in inputs] for moe in layers]
        for phase in range(_PHASES):
            # Copies hold the same bytes: the layer with extra slots gives the one-copy layer's outputs.
            same = torch.equal(reference[2][phase], reference[0][phase])
            _assert_on_all_ranks(None if same else f"copies change phase {phase}")
        graphs = []
        for moe in layers:
            for x, logits in inputs:
                graph, out = torch.cuda.CUDAGraph(), torch.empty_like(reference[0][0])
                with torch.cuda.graph(graph):
                    out.copy_(_forward(moe, balancer, x, logits))
                graphs.append((graph, out))
        staging, separate_counts = [], []
        count_separate_staging(patch, staging)
        patch.setattr(mwp, "count_routing", lambda *a, **k: separate_counts.append(1))
        moved = [0] * len(layers)
        # Step 1 plans under a min_round_gain no plan meets: it moves nothing but halves the
        # counters as a round that moves does; step 2 then places phase 0 from both of its forwards.
        skip = settings.model_copy(update={"min_round_gain": 1e9})
        for step in range(_PHASES + 2):
            torch.cuda.synchronize()
            before = {
                "hist": controller._hist.clone(),
                "assign": [list(moe.initial_global_assignments) for moe in layers],
                "moved": moved,
            }
            rounds = controller.migrations_done
            controller.settings = skip if step == 1 else settings
            controller.on_step(step)
            ran = controller.migrations_done > rounds
            _assert_on_all_ranks(None if ran == (step > 1) else f"step {step}: round ran {ran}")
            if step == 1:
                kept = all(
                    list(moe.initial_global_assignments) == old
                    for moe, old in zip(layers, before["assign"])
                )
                _assert_on_all_ranks(None if kept else "a skipped round changed the placement")
                halved = torch.equal(
                    controller._hist, torch.floor(before["hist"].double() * 0.5).to(torch.int32)
                )
                _assert_on_all_ranks(None if halved else "a skipped round kept its counters")
            if ran:
                _check_live_round(
                    controller, layers, balancer, inputs, reference, graphs, before, draft_len
                )
            if step == 2:
                for moe in layers:
                    _assert_on_all_ranks(_check_moved_state(controller, moe))
                # The first moving round re-chooses the experts with a second copy.
                assign = layers[2].initial_global_assignments
                rechosen = {e for e in assign if assign.count(e) > 1} != {
                    e for e in default if default.count(e) > 1
                }
                _assert_on_all_ranks(None if rechosen else "no copy moved")
            if step == _PHASES + 1:
                break
            controller.set_live_rows(_phase_requests(gens), draft_len=draft_len)
            x, logits = inputs[max(0, step - 1)]
            for moe in layers:
                _forward(moe, balancer, x, logits)
            torch.cuda.synchronize()
            if step == 0:
                # Only the requests past their first decode step count, each pass its own rows.
                for moe in layers:
                    draft = controller.layers[moe._warmup_placement_index].row_space != 0
                    rows = (gens // 2) * (draft_len if draft else rows_per_request)
                    ids = moe.routing_method.apply(logits)[0][:rows]
                    live = logits[:rows].abs().amax(dim=1) > 0
                    expected = torch.bincount(ids[live].reshape(-1).long(), minlength=_NUM_EXPERTS)
                    counted = controller._hist[moe._warmup_placement_index, :_NUM_EXPERTS].long()
                    same = torch.equal(counted, expected)
                    _assert_on_all_ranks(None if same else "counts differ from the counted rows")
        _assert_on_all_ranks(None if controller.frozen else "not frozen after the last round")
        _assert_on_all_ranks(None if all(moved) else f"a layer never moved: {moved}")
        frozen_counts = controller._hist.clone()
        _forward(layers[0], balancer, *inputs[1])
        torch.cuda.synchronize()
        _assert_on_all_ranks(
            None if torch.equal(controller._hist, frozen_counts) else "counted after the freeze"
        )
        patch.undo()
        _assert_on_all_ranks(
            f"re-staged launches: {len(staging)} by {sorted(set(staging))}" if staging else None
        )
        _assert_on_all_ranks(
            f"separate count launches: {len(separate_counts)}" if separate_counts else None
        )
        if gens == 25:
            _check_controller_lifecycle_contracts(layers[0])


def _check_controller_lifecycle_contracts(moe: MoE) -> None:
    """Exercise production MPI post-decay reduction, fresh-row baseline, alternating-load
    cadence alignment, collective readaptation reopen/refreeze, zero-baseline reopen, and
    deadline rebase (including zero remaining steps) on restart."""
    rank, world = mpi_rank(), mpi_world_size()
    num_experts, spr = 8, 8 // world
    device = torch.device("cuda", rank)

    def make_ctrl(
        settings: MoeWarmupPlacementConfig,
        drift_cfg: mwp.OnlineDriftConfig,
        *,
        movable: bool = False,
    ) -> mwp.WarmupPlacementController:
        ctrl = mwp.WarmupPlacementController(
            settings, ep_rank=rank, ep_size=world, drift_config=drift_cfg
        )
        ctrl._finalized = True
        ctrl._comm = MPI.COMM_WORLD
        with torch.inference_mode(False):
            ctrl._hist = torch.zeros((1, num_experts), dtype=torch.int32, device=device)
            ctrl._flag = torch.zeros(1, dtype=torch.int32, device=device)
            ctrl._bounds = [torch.full((1,), -1, dtype=torch.int32, device=device)]
        ctrl.layers = [
            mwp._Layer(
                index=0,
                num_experts=num_experts,
                top_k=1,
                slots_per_rank=spr,
                moe=weakref.ref(moe),
                balancer=moe.layer_load_balancer,
                assign=list(range(num_experts)),
                movable=movable,
            )
        ]
        return ctrl

    # 1. Production _decay_counters keeps exact retained fresh-row baseline and EMA increment sync
    #    even when every rank's local counter floors to 0 (both EMA/drift disabled and enabled),
    #    without compounding step_ema with decay; movable=True with min_gain=1e9 exercises _round's
    #    rank-0 layer_load + predict_drifted_load path without mutating weights.
    for step_ema, drift_alpha in ((0.0, 0.0), (0.5, 0.4)):
        s_dec = MoeWarmupPlacementConfig(
            start_step=0,
            interval_steps=1,
            max_migrations=4,
            min_rows=1,
            decay=0.5,
            min_gain=1e9,
            min_round_gain=1e9,
            step_ema=step_ema,
            drift_alpha=drift_alpha,
        )
        ctrl = make_ctrl(
            s_dec,
            mwp.OnlineDriftConfig(step_ema=step_ema, drift_alpha=drift_alpha),
            movable=True,
        )
        ctrl.on_step(0)
        ctrl._hist[0, 0] = 1  # 1 pick per rank -> 4 global; each rank floors to 0 at decay=0.5
        ctrl.on_step(1)  # skipped by min_round_gain=1e9, runs _decay_counters
        _assert_on_all_ranks(
            None
            if ctrl._rows_at_last_round == 0
            else f"ema={step_ema}: rows_at_last_round={ctrl._rows_at_last_round} != 0"
        )
        # One fresh row on rank 0 (expert 1) must register as fresh=1, deliver the full +1 delta
        # to EMA, and produce a non-trivial prev_prob update for drift extrapolation.
        if rank == 0:
            ctrl._hist[0, 1] = 1
        ctrl.settings = s_dec.model_copy(update={"min_round_gain": 0.0})
        ctrl.on_step(2)
        _assert_on_all_ranks(
            None
            if ctrl.migrations_done == 1
            else f"ema={step_ema}: 1 fresh row was deferred after floor decay"
        )
        ema_problem = None
        if step_ema > 0.0 and rank == 0:
            # Round 1 observed [4, 0, ...] -> committed EMA=[4.0, 0.0, ...], post-decay baseline=0;
            # round 2 observes [0, 1, ...] -> EMA=[2.0, 1.0, ...] (no decay compounding) and
            # prev_prob=[2/3, 1/3, ...].
            expected_e0 = 0.5 * float(world)
            expected_e1 = 1.0
            expected_p1 = expected_e1 / (expected_e0 + expected_e1)
            ema = ctrl._tracker._ema
            prev_p = ctrl._tracker._prev_prob.get(0)
            if ema is None:
                ema_problem = "tracker has no EMA after two rounds"
            elif not math.isclose(
                float(ema[0, 0]), expected_e0, rel_tol=0.0, abs_tol=1e-9
            ) or not math.isclose(float(ema[0, 1]), expected_e1, rel_tol=0.0, abs_tol=1e-9):
                ema_problem = f"ema=({float(ema[0, 0])}, {float(ema[0, 1])}) != ({expected_e0}, {expected_e1})"
            elif drift_alpha > 0.0 and (
                prev_p is None
                or not math.isclose(float(prev_p[1]), expected_p1, rel_tol=0.0, abs_tol=1e-9)
            ):
                ema_problem = (
                    f"prev_prob[1]={None if prev_p is None else float(prev_p[1])} != {expected_p1}"
                )
        _assert_on_all_ranks(ema_problem)

    # 2. Alternating workload under count_every_steps=2 must not trigger false readaptation;
    #    a true load shift must reopen every rank, reset_schedule must preserve a bounded
    #    rebased deadline (distinguishing readapt_min_window_steps=8 from 3*interval_steps=6),
    #    and the controller must refreeze at deadline without a second reopen.
    def reqs_with_gens(n: int) -> SimpleNamespace:
        live = [
            SimpleNamespace(is_dummy=False, max_beam_num_tokens=1100, orig_prompt_len=100)
            for _ in range(n)
        ]
        return SimpleNamespace(context_requests=[], generation_requests=live)

    s_ra = MoeWarmupPlacementConfig(
        start_step=2,
        interval_steps=2,
        max_migrations=1,
        min_rows=1,
        count_every_steps=2,
        deadline_step=6,
    )
    d_ra = mwp.OnlineDriftConfig(
        step_ema=0.0,
        drift_alpha=0.4,
        max_readapts=1,
        readapt_cooldown_steps=4,
        readapt_check_interval=2,
        readapt_min_window_steps=8,
    )
    ra = make_ctrl(s_ra, d_ra)
    for step in range(7):
        ra.on_step(step)
        if step < 6:
            ra.set_live_rows(reqs_with_gens(10 if step % 2 == 0 else 100), draft_len=0)
    _assert_on_all_ranks(None if ra.frozen and ra.active else "expected frozen with readapt active")

    # Unchanged alternating workload past cooldown + checks must stay frozen.
    for step in range(7, 15):
        ra.on_step(step)
        ra.set_live_rows(reqs_with_gens(10 if step % 2 == 0 else 100), draft_len=0)
    _assert_on_all_ranks(
        None if ra.frozen and ra._readapt_count == 0 else "spurious readapt on alternating load"
    )

    # Real 4x load shift on counted steps reopens all ranks together.
    reopen_step = -1
    for step in range(15, 21):
        ra.on_step(step)
        if ra.frozen:
            ra.set_live_rows(reqs_with_gens(40 if step % 2 == 0 else 100), draft_len=0)
        else:
            reopen_step = step
            break
    orig_window = max(d_ra.readapt_min_window_steps, 3 * s_ra.interval_steps)
    expected_orig_deadline = reopen_step + orig_window
    _assert_on_all_ranks(
        None
        if (
            not ra.frozen
            and ra._readapt_count == 1
            and ra._readapt_deadline == expected_orig_deadline
        )
        else "failed to reopen all ranks on real load shift"
    )

    # Executor restart during open readapt window rebases the remaining unrun steps from
    # start_step, and a repeated reset before the next step is idempotent even with start_step > 0.
    expected_rebased_deadline = s_ra.start_step + max(
        0, expected_orig_deadline - max(s_ra.start_step, reopen_step + 1)
    )
    ra.reset_schedule()
    first_deadline = ra._readapt_deadline
    ra.reset_schedule()
    _assert_on_all_ranks(
        None
        if (
            not ra.frozen
            and first_deadline == expected_rebased_deadline
            and ra._readapt_deadline == expected_rebased_deadline
        )
        else (
            f"reset_schedule deadline mismatch: first={first_deadline}, "
            f"second={ra._readapt_deadline}, expected={expected_rebased_deadline}"
        )
    )
    for step in range(expected_rebased_deadline):
        ra.on_step(step)
    _assert_on_all_ranks(
        None
        if not ra.frozen
        else f"controller froze early before rebased deadline {expected_rebased_deadline}"
    )
    # Reset after the last permitted forward preserves zero remaining steps -> freezes at start_step.
    ra.reset_schedule()
    _assert_on_all_ranks(
        None
        if (not ra.frozen and ra._readapt_deadline == s_ra.start_step)
        else f"zero-remaining reset deadline={ra._readapt_deadline} != {s_ra.start_step}"
    )
    for step in range(s_ra.start_step):
        ra.on_step(step)
    _assert_on_all_ranks(None if not ra.frozen else "froze before restarted start_step")
    ra.on_step(s_ra.start_step)
    _assert_on_all_ranks(
        None
        if (ra.frozen and not ra.active)
        else "controller did not refreeze at start_step or stayed active past max_readapts"
    )

    # Further shifts after reaching max_readapts=1 must never reopen again.
    for step in range(s_ra.start_step + 1, s_ra.start_step + 12):
        ra.on_step(step)
        ra.set_live_rows(reqs_with_gens(80), draft_len=0)
    _assert_on_all_ranks(
        None if (ra.frozen and ra._readapt_count == 1) else "reopened past max_readapts"
    )

    # 3. Frozen reset_schedule resets cooldown/buffer, low-ratio drop reopens all ranks, and a
    #    zero-baseline freeze reopens once live traffic arrives.
    ra_low = make_ctrl(s_ra, d_ra)
    for step in range(7):
        ra_low.on_step(step)
        if step < 6:
            ra_low.set_live_rows(reqs_with_gens(100), draft_len=0)
    ra_low.on_step(8)
    ra_low.set_live_rows(reqs_with_gens(100), draft_len=0)
    ra_low.reset_schedule()
    expected_check = max(s_ra.start_step, d_ra.readapt_cooldown_steps)
    _assert_on_all_ranks(
        None
        if (
            ra_low.frozen
            and ra_low._next_readapt_check == expected_check
            and not ra_low._post_freeze_rows
        )
        else "frozen reset_schedule failed to reset readapt cooldown or buffer"
    )
    for step in range(0, expected_check + 3):
        ra_low.on_step(step)
        if ra_low.frozen:
            ra_low.set_live_rows(reqs_with_gens(40), draft_len=0)
        else:
            break
    _assert_on_all_ranks(
        None
        if (not ra_low.frozen and ra_low._readapt_count == 1)
        else "low-ratio load drop failed to reopen all ranks"
    )

    ra_zero = make_ctrl(s_ra, d_ra)
    ra_zero.on_step(6)  # freezes before any live_rows sample -> baseline 0
    for step in range(7, 13):
        ra_zero.on_step(step)
        if ra_zero.frozen:
            ra_zero.set_live_rows(reqs_with_gens(20), draft_len=0)
        else:
            break
    _assert_on_all_ranks(
        None
        if (not ra_zero.frozen and ra_zero._readapt_count == 1)
        else "zero-baseline freeze failed to reopen when traffic arrived"
    )


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MegaMoE CuteDSL on SM100/SM103")
@pytest.mark.parametrize("gens,draft_len", [(25, 5), (320, 3)], ids=["mid", "hi"])
def test_megamoe_placement(gens: int, draft_len: int) -> None:
    run = functools.partial(_run_placement, gens, draft_len)
    if mpi_world_size() == _WORLD_SIZE:
        run()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with create_mpi_pool_executor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(run) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


@pytest.mark.cpu_only
def test_expected_tiles() -> None:
    assert mwp._expected_tiles(np.empty(0), 256, 0.15).size == 0
    lam = np.array([[-1, 0, 1], [255, 256, 257]])
    tiles = mwp._expected_tiles(lam, 256, 0.15)
    np.testing.assert_allclose(tiles[0], [0, 0, 1 - math.exp(-1)])
    assert tiles[1, 0] < 1.5 < tiles[1, 2]
    assert tiles[1, 1] == pytest.approx(1.5)
    assert mwp._expected_tiles(np.array(512), 256, 0.0) == pytest.approx(2.5)

    # With EP32, batch 512 and draft length 3, a hot expert can see all 65,536 rows.
    hot = np.array([0.0, 256.0, 65536.0, 131072.0])
    np.testing.assert_allclose(mwp._expected_tiles(hot, 256, 0.15), [0, 1.5, 256.5, 512.5])
    # Narrow distributions still need the boundary probability above 64 tiles.
    mean = 256 * 80 + 64
    expected = 1 + sum(
        0.5 * math.erfc((k * 256 - mean) / math.sqrt(2 * mean)) for k in range(1, 100)
    )
    assert mwp._expected_tiles(np.array(mean), 256, 0.0) == pytest.approx(expected)
    max_rows = (2**31 - 1) * 4 * 32
    assert mwp._expected_tiles(np.array(max_rows), 256, 0.15) == max_rows / 256 + 0.5


@pytest.mark.cpu_only
def test_tile_cost_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    load = np.array([450, 200, 150, 100, 90, 34])
    a, b = mwp.cost_coeffs(2)
    assert mwp._tile_cost_params(100, 512)[0] == 0
    assert mwp._tile_cost_params(103, 511.99)[0] == 0
    assert mwp._tile_cost_params(103, 512) == (256, 5.0, 0.014, 0.15)

    # A single SM lookup selects both models with the minimum unset.
    settings = MoeWarmupPlacementConfig(start_step=0, interval_steps=1, planner="cost")
    ctrl = mwp.WarmupPlacementController(settings, ep_rank=0, ep_size=2)
    ctrl._comm = MPI.COMM_SELF
    ctrl._counting_since = 0
    ctrl._live_rows[0].append(1024)
    ctrl._live_rows[1] = collections.deque([512])
    devices = iter([103])
    monkeypatch.setattr(mwp, "get_sm_version", lambda: next(devices))
    cost = ctrl._cost_inputs(1, load)
    assert cost[0].tile_n == 256 and cost[1].tile_n == 0
    small, linear, tiled = mwp._replica_inputs(load, 1, cost[1])
    assert not tiled
    np.testing.assert_allclose(linear(small), a * -np.expm1(-small) + b * small)
    lam, weight, tiled = mwp._replica_inputs(load, 1, cost[0])
    assert tiled
    expected = 5 * mwp._expected_tiles(load, 256, 0.15) + 0.014 * load
    np.testing.assert_allclose(mwp.expert_cost(load, 1, cost[0]), expected)
    np.testing.assert_allclose(weight(lam), expected)

    old = [0, 1, 2, 3, 4, 5, 1, 2]
    new, moves = mwp.plan_layer_copy_moves(lam, old, 4, weight, 1, tile_aware=tiled)
    assert moves == 1 and new == [0, 1, 2, 3, 4, 5, 1, 0]
    assert mwp.is_replicated_cover(new, 6, 4, 2)
    assert mwp._replica_excess(lam, new, 4, weight) < mwp._replica_excess(lam, old, 4, weight)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "minimum, rounds, done, readapts, draft_len, expected",
    [
        (None, 1, 0, 0, 1, 2),
        (512, 1, 0, 0, 0, 1024),
        (512, 2, 0, 0, 1, 2),
        (512, 2, 1, 0, 1, 2048),
        (256, 2, 1, 0, 3, 2048),
        (256, 2, 1, 1, 3, 4),
    ],
)
def test_cost_min_batch_size_per_rank(
    minimum: Optional[int], rounds: int, done: int, readapts: int, draft_len: int, expected: int
) -> None:
    settings = MoeWarmupPlacementConfig(
        start_step=0,
        interval_steps=1,
        planner="cost",
        max_migrations=rounds,
        cost_min_batch_size_per_rank=minimum,
    )
    ctrl = mwp.WarmupPlacementController(settings, ep_rank=0, ep_size=2)
    # COMM_SELF models one rank with traffic and one idle rank.
    ctrl._comm = MPI.COMM_SELF
    ctrl._hist = torch.zeros((1, 2), dtype=torch.int32)
    ctrl._flag = torch.zeros(1, dtype=torch.int32)
    ctrl._bounds = [torch.zeros(1, dtype=torch.int32)]
    ctrl._finalized = True
    ctrl.migrations_done = done
    ctrl._readapt_count = readapts
    ctrl.on_step(0)
    reqs = SimpleNamespace(
        context_requests=[], generation_requests=[SimpleNamespace(is_dummy=False)]
    )
    ctrl.set_live_rows(reqs, draft_len)
    assert ctrl._cost_inputs(1, ctrl._hist.numpy())[0].rows == expected
    assert list(ctrl._live_rows[0]) == [1 + draft_len]
    assert ctrl._bounds[0].item() == 1 + draft_len


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "done, readapts, fresh, expected",
    [(0, 0, 1, [4]), (1, 0, 1, [2048]), (1, 1, 1, [4]), (1, 0, 0, [])],
)
def test_cost_min_batch_deadline(
    monkeypatch: pytest.MonkeyPatch, done: int, readapts: int, fresh: int, expected: list[int]
) -> None:
    settings = MoeWarmupPlacementConfig(
        start_step=0,
        interval_steps=4,
        deadline_step=2,
        max_migrations=2,
        planner="cost",
        cost_min_batch_size_per_rank=256,
        count_every_steps=2,
    )
    ctrl = mwp.WarmupPlacementController(settings, ep_rank=0, ep_size=2)
    ctrl._comm = MPI.COMM_SELF
    ctrl._hist = torch.tensor([[fresh, 0]], dtype=torch.int32)
    ctrl._flag = torch.zeros(1, dtype=torch.int32)
    ctrl._bounds = [torch.zeros(1, dtype=torch.int32)]
    ctrl._finalized = True
    ctrl.layers = [mwp._Layer(0, 2, 1, 1, weakref.ref(ctrl), None, [0, 1], movable=False)]
    ctrl.migrations_done = done
    ctrl._readapt_count = readapts
    if readapts:
        ctrl._readapt_deadline = 2
    seen: list[float] = []
    cost_inputs = ctrl._cost_inputs

    def record(step: int, glob: np.ndarray) -> mwp._CostInputs:
        costs = cost_inputs(step, glob)
        seen.append(costs[0].rows)
        return costs

    monkeypatch.setattr(ctrl, "_cost_inputs", record)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    reqs = SimpleNamespace(
        context_requests=[], generation_requests=[SimpleNamespace(is_dummy=False)]
    )
    ctrl.on_step(0)
    ctrl.set_live_rows(reqs, draft_len=3)
    ctrl.on_step(1)
    ctrl.set_live_rows(reqs, draft_len=0)  # This forward does not contribute to the estimate.
    ctrl.on_step(2)
    assert ctrl.frozen
    assert seen == expected


@pytest.mark.cpu_only
def test_cost_min_batch_passes_and_min_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = MoeWarmupPlacementConfig(start_step=0, interval_steps=1, planner="cost", min_rows=4)
    assert settings.cost_min_batch_size_per_rank is None
    ctrl = mwp.WarmupPlacementController(
        settings.model_copy(update={"cost_min_batch_size_per_rank": 256}), ep_rank=0, ep_size=2
    )
    ctrl._comm = MPI.COMM_SELF
    ctrl._counting_since = 0
    ctrl._rows_per_request[1] = 3
    ctrl._live_rows[1] = collections.deque([12])
    ctrl._hist = torch.tensor([[2, 1]], dtype=torch.int32)
    ctrl.layers = [mwp._Layer(0, 2, 1, 1, weakref.ref(ctrl), None, [0, 1])]
    glob = ctrl._hist.numpy()
    cost = ctrl._cost_inputs(1, glob)
    assert (cost[0].rows, cost[1].rows) == (512, 1536)
    ctrl._live_rows[0].append(3000)
    cost = ctrl._cost_inputs(1, glob)
    assert (cost[0].rows, cost[1].rows) == (3000, 1536)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    ctrl._round(1)
    assert ctrl.migrations_done == 0
    assert ctrl._rows_at_last_round == 0
    np.testing.assert_array_equal(glob, [[2, 1]])


@pytest.mark.cpu_only
def test_round_splits_an_expert_near_a_rank_of_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """An expert with 0.9 of a rank's mean load gets a spare slot in an lpt round, which then
    balances the ranks; kept whole, it and the eight other slots of its rank are >= 35 % over."""
    ep_size, spr, num_experts = 8, 9, 64
    load = np.full(num_experts, 11270, dtype=np.int64)
    load[5] = 90000
    settings = MoeWarmupPlacementConfig(start_step=0, interval_steps=1, max_moved_fraction=1.0)
    ctrl = mwp.WarmupPlacementController(settings, ep_rank=0, ep_size=ep_size)
    ctrl._comm = MPI.COMM_SELF
    ctrl._finalized = True
    ctrl._hist = torch.tensor(load[None], dtype=torch.int32)
    ctrl._flag = torch.ones(1, dtype=torch.int32)
    ctrl._bounds = [torch.zeros(1, dtype=torch.int32)]
    default = [
        (r * num_experts // ep_size + j) % num_experts for r in range(ep_size) for j in range(spr)
    ]
    ctrl.layers = [
        mwp._Layer(
            0, num_experts, 1, spr, weakref.ref(ctrl), None, default, replicated=True, movable=True
        )
    ]
    plans = []

    def record(plan, step):
        plans.append(plan)
        return 0, 0

    monkeypatch.setattr(ctrl, "apply_plan", record)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    ctrl._round(1)
    (new,) = plans[0]
    assert mwp.is_replicated_cover(new, num_experts, spr, ep_size)
    copies = np.bincount(new, minlength=num_experts)
    assert copies[5] == 2
    ranks = np.bincount(np.arange(len(new)) // spr, weights=load[new] / copies[new])
    assert ranks.max() / ranks.mean() - 1 < 0.05


@pytest.mark.cpu_only
def test_online_drift_rebalance_bijection_and_determinism() -> None:
    """Verify drift extrapolation improvement, EMA immutability under lpt replicated planning,
    exact swap parity on min_gain=0 floating-point ties, bijection/cover invariants, and
    fail-closed guards."""
    ep_size, spr, num_experts = 8, 8, 64
    spr_rep = spr + 1
    max_swaps = 4

    def make_phase_counts(hot_weights: dict[int, int], cold: int = 1) -> np.ndarray:
        local = np.full((ep_size, 1, num_experts), cold, dtype=np.int64)
        for rank_idx, val in hot_weights.items():
            local[:, 0, rank_idx * spr : (rank_idx + 1) * spr] = val
        return local

    # Phase 0 concentrates load on rank 0; phase 1 drifts toward rank 3 while rank 0 cools;
    # evaluated out-of-sample on the completed shift to rank 3.
    phases = [
        make_phase_counts({0: 120}),
        make_phase_counts({0: 25, 3: 65}),
    ]
    next_target = make_phase_counts({3: 120}).sum(axis=0)[0].astype(np.float64)

    def run_sequence(
        cfg: mwp.OnlineDriftConfig, decay: float = 0.5
    ) -> tuple[list[int], list[int], list[np.ndarray]]:
        tracker = mwp._OnlineLoadTracker(cfg)
        assign = list(range(num_experts))
        rep_assign = list(range(num_experts)) + list(range(ep_size))
        hist_local = np.zeros((ep_size, 1, num_experts), dtype=np.int64)
        loads_seen: list[np.ndarray] = []
        for delta_local in phases:
            hist_local += delta_local
            glob = hist_local.sum(axis=0)
            ema_next = tracker.preview_ema(glob)
            load, cur_prob = tracker.layer_load(0, num_experts, glob, ema=ema_next)
            assert cur_prob is not None
            loads_seen.append(load.copy())

            assign, _ = mwp.plan_layer_swaps(load[assign], assign, spr, max_swaps, min_gain=0.0)
            assert mwp.is_bijective_placement(assign, num_experts)

            lam, weight, tiled = mwp._replica_inputs(load, top_k=6, cost=None)
            chosen, moves = mwp.plan_layer_copy_moves(
                lam, rep_assign, spr_rep, weight, 2 * max_swaps, tile_aware=tiled
            )
            copies = np.bincount(chosen, minlength=num_experts)
            slot_w = weight(lam[chosen] / copies[chosen])
            rep_assign, _ = mwp.plan_layer_swaps(
                slot_w, chosen, spr_rep, (2 * max_swaps - moves) // 2, min_gain=0.0
            )
            assert mwp.is_replicated_cover(rep_assign, num_experts, spr_rep, ep_size)
            hist_local = np.floor(hist_local.astype(np.float64) * decay).astype(np.int64)
            tracker.commit_round(ema_next, hist_local.sum(axis=0), {0: cur_prob})
        return assign, rep_assign, loads_seen

    default_cfg = mwp.OnlineDriftConfig()
    assert not default_cfg.uses_ema and not default_cfg.uses_drift

    # Exact formula check for predict_drifted_load.
    p_prev = np.array([0.8, 0.2], dtype=np.float64)
    pred, p_cur = mwp.predict_drifted_load(np.array([40.0, 60.0]), p_prev, drift_alpha=0.5)
    np.testing.assert_allclose(p_cur, np.array([0.4, 0.6]))
    np.testing.assert_allclose(pred, np.array([20.0, 80.0]))

    # Drift extrapolation alone (step_ema=0) improves out-of-sample tail excess over static counts.
    drift_a, rep_a, loads_a = run_sequence(
        mwp.OnlineDriftConfig(step_ema=0.0, drift_alpha=0.4), decay=0.5
    )
    static_a, _, _ = run_sequence(default_cfg, decay=0.5)
    assert mwp._excess(next_target, drift_a, spr) < mwp._excess(next_target, static_a, spr)
    assert mwp.is_replicated_cover(rep_a, num_experts, spr_rep, ep_size)
    assert len(loads_a) == len(phases)

    # _create_warmup_placement forwards step_ema and drift_alpha from MoeWarmupPlacementConfig.
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import _create_warmup_placement

    wp_cfg = MoeWarmupPlacementConfig(start_step=0, interval_steps=1, step_ema=0.5, drift_alpha=0.4)
    lb_cfg = MoeLoadBalancerConfig(num_slots=num_experts, warmup_placement=wp_cfg)
    mock_mc = SimpleNamespace(
        moe_load_balancer=lb_cfg,
        pretrained_config=SimpleNamespace(num_hidden_layers=4),
    )
    wired = _create_warmup_placement(mock_mc, ep_rank=0, ep_size=ep_size)
    assert wired is not None
    assert wired.drift_config.step_ema == 0.5
    assert wired.drift_config.drift_alpha == 0.4
    for bad_wp in (
        {"step_ema": float("nan")},
        {"drift_alpha": float("inf")},
        {"drift_alpha": float("nan")},
    ):
        with pytest.raises(ValueError):
            MoeWarmupPlacementConfig(start_step=0, interval_steps=1, **bad_wp)

    # Regression (B1): lpt replicated planning must not mutate tracker._ema through a view.
    ema_tracker = mwp._OnlineLoadTracker(mwp.OnlineDriftConfig(step_ema=0.5, drift_alpha=0.4))
    skew = np.array([[100] + [10] * 7], dtype=np.int64)
    ema_next = ema_tracker.preview_ema(skew)
    assert ema_next is not None
    ema_tracker.commit_round(ema_next, skew, {})
    assert ema_tracker._ema is not None
    before_ema = ema_tracker._ema.copy()
    load_lpt, _ = ema_tracker.layer_load(0, 8, skew)
    assert not np.shares_memory(load_lpt, ema_tracker._ema)
    lam_lpt, w_lpt, tiled = mwp._replica_inputs(load_lpt, top_k=2, cost=None)
    mwp.plan_layer_copy_moves(
        lam_lpt, list(range(8)) + list(range(4)), 3, w_lpt, max_moves=4, tile_aware=tiled
    )
    np.testing.assert_array_equal(ema_tracker._ema, before_ema)

    # Regression (P1): plan_layer_swaps at min_gain=0 must reject exact rank-load exchanges and
    # match the reference acceptance/ranking rules across floating-point tie-heavy cases.
    def ref_plan_swaps(
        slot_w: np.ndarray, slot_e: list[int], rank_slots: int, limit: int
    ) -> tuple[list[int], int]:
        ex = np.asarray(slot_e, dtype=np.int64).reshape(-1, rank_slots).copy()
        wt = np.asarray(slot_w, dtype=np.float64).reshape(-1, rank_slots).copy()
        r = ex.shape[0]
        has_copies = np.bincount(ex.reshape(-1)).max(initial=1) > 1
        lds = wt.sum(axis=1)
        mn = float(lds.mean())
        n_swaps = 0
        while n_swaps < limit and mn > 0:
            order = np.argsort(-lds, kind="stable")
            heavy = order[: max(1, r // 4)]
            light = order[r - max(1, r // 2) :]
            gap = lds[heavy][:, None] - lds[light][None, :]
            p_hi, p_lo = np.nonzero((gap > 0) & (gap >= -1e-9 * lds[heavy][:, None]))
            if p_hi.size == 0:
                break
            his, los = heavy[p_hi], light[p_lo]
            shift = wt[his][:, :, None] - wt[los][:, None, :]
            l_hi, l_lo = lds[his][:, None, None], lds[los][:, None, None]
            drop = 2.0 * shift * ((l_hi - l_lo) - shift)
            ok = (l_hi - np.maximum(l_hi - shift, l_lo + shift)) > 0.0
            if has_copies:
                same = ex[his][:, :, None] == ex[los][:, None, :]
                ok &= ~same.any(axis=2)[:, :, None] & ~same.any(axis=1)[:, None, :]
            drop = np.where(ok, drop, -np.inf)
            p, i, j = np.unravel_index(int(np.argmax(drop)), drop.shape)
            if not np.isfinite(drop[p, i, j]):
                break
            hi, lo, i, j = int(his[p]), int(los[p]), int(i), int(j)
            ex[hi, i], ex[lo, j] = ex[lo, j], ex[hi, i]
            wt[hi, i], wt[lo, j] = wt[lo, j], wt[hi, i]
            lds[hi], lds[lo] = wt[hi].sum(), wt[lo].sum()
            n_swaps += 1
        return ex.reshape(-1).tolist(), n_swaps

    rng = np.random.default_rng(12345)
    for case_idx in range(50):
        r = (4, 8, 16)[case_idx % 3]
        rs = (2, 4, 8)[(case_idx // 3) % 3]
        u = float(rng.uniform(0.9, 1.1))
        counts = rng.integers(0, 6, size=r * rs)
        sw = counts.astype(np.float64) * u / 3.0
        se = list(range(r * rs)) if case_idx % 2 == 0 else [i % (r * rs - r) for i in range(r * rs)]
        assert mwp.plan_layer_swaps(sw, se, rs, 6, 0.0) == ref_plan_swaps(sw, se, rs, 6)

    # Fail-closed validation rejects duplicate/missing experts, bad apply_plan inputs before any
    # collective, and invalid drift bounds / non-integer limits.
    bad_bijection = list(range(num_experts))
    bad_bijection[0] = bad_bijection[1]
    assert not mwp.is_valid_placement(bad_bijection, num_experts, spr, ep_size)
    bad_rep = list(range(num_experts)) + [0] * ep_size
    assert not mwp.is_valid_placement(bad_rep, num_experts, spr_rep, ep_size)

    guard_ctrl = mwp.WarmupPlacementController(
        MoeWarmupPlacementConfig(start_step=0, interval_steps=1), ep_rank=0, ep_size=ep_size
    )
    dummy_ref = weakref.ref(guard_ctrl)
    guard_ctrl.layers = [
        mwp._Layer(
            index=0,
            num_experts=num_experts,
            top_k=6,
            slots_per_rank=spr,
            moe=dummy_ref,
            balancer=None,
            assign=list(range(num_experts)),
            movable=True,
        ),
        mwp._Layer(
            index=1,
            num_experts=num_experts,
            top_k=6,
            slots_per_rank=spr_rep,
            moe=dummy_ref,
            balancer=None,
            assign=list(range(num_experts)) + list(range(ep_size)),
            replicated=True,
            movable=True,
        ),
    ]
    with pytest.raises(ValueError, match="plan length"):
        guard_ctrl.apply_plan([None], step=0)
    with pytest.raises(ValueError, match="invalid placement"):
        guard_ctrl.apply_plan([bad_bijection, None], step=0)
    with pytest.raises(ValueError, match="invalid placement"):
        guard_ctrl.apply_plan([None, bad_rep], step=0)

    with pytest.raises(ValueError, match="step_ema"):
        mwp.OnlineDriftConfig(step_ema=1.0)
    with pytest.raises(ValueError, match="drift_alpha"):
        mwp.OnlineDriftConfig(drift_alpha=-0.1)
    with pytest.raises(ValueError, match="readapt_ratio_low"):
        mwp.OnlineDriftConfig(readapt_ratio_low=1.0)
    with pytest.raises(ValueError, match="readapt_ratio_low"):
        mwp.OnlineDriftConfig(readapt_ratio_low=0.0)
    with pytest.raises(ValueError, match="max_readapts"):
        mwp.OnlineDriftConfig(**{"max_readapts": 1.5})
    with pytest.raises(ValueError, match="max_readapts"):
        mwp.OnlineDriftConfig(max_readapts=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("rows", "live_bound", "use_mask"),
    [(96, 64, True), (2049, 2046, True), (2049, -1, False)],
    ids=["rows1_masked", "rows4_tile_split_masked", "rows4_unmasked_unbounded"],
)
def test_count_routing_early_exit_mask_and_cuda_graph(
    rows: int, live_bound: int, use_mask: bool
) -> None:
    """The Triton route-counting kernel honors flag early-exit, live-row bounds (including
    4-row tile splits above 2048 rows and unbounded bound=-1), row_offset, masked/unmasked modes,
    out-of-range expert ids, and zero-logit filtering under CUDA graph replay."""
    top_k, num_experts = 6, 384
    row_offset = 16
    device = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(2026 + rows + int(use_mask))
    ids = torch.randint(0, num_experts, (rows, top_k), generator=gen, dtype=torch.int32).to(device)
    # Include out-of-range ids to verify they are ignored without corrupting memory.
    ids[0, 0] = -1
    ids[1, 1] = num_experts
    logits = torch.randn((rows, num_experts), generator=gen, dtype=torch.bfloat16).to(device)
    logits[10:20].zero_()

    hist = torch.zeros(num_experts, dtype=torch.int32, device=device)
    flag = torch.ones(1, dtype=torch.int32, device=device)
    bound_val = -1 if live_bound < 0 else row_offset + live_bound
    bound = torch.tensor([bound_val], dtype=torch.int32, device=device)
    mask: Optional[torch.Tensor] = None
    if use_mask:
        mask = torch.zeros(row_offset + rows, dtype=torch.int8, device=device)
        # Stride 3 exercises both even and odd lanes of 4-row programs.
        mask[row_offset : row_offset + rows : 3] = 1
        # Keep both live_bound - 1 and live_bound unmasked so the bound alone separates them.
        mask[row_offset + live_bound - 1] = 1
        mask[row_offset + live_bound] = 1
    counters = mwp.RouteCounters(
        hist=hist, flag=flag, bound=bound, mask=mask, row_offset=row_offset
    )

    # Warmup JIT before graph capture.
    mwp.count_routing(ids, counters, logits)
    torch.cuda.synchronize()
    hist.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mwp.count_routing(ids, counters, logits)

    # Replay 1: active counting with bound, optional mask, row_offset, zero-logit and OOB ids.
    graph.replay()
    torch.cuda.synchronize()
    limit = rows if live_bound < 0 else live_bound
    valid_rows = (torch.arange(rows, device=device) < limit) & (logits.abs().amax(dim=1) > 0)
    if mask is not None:
        valid_rows &= mask[row_offset : row_offset + rows] != 0
    kept_ids = ids[valid_rows].reshape(-1).long()
    kept_ids = kept_ids[(kept_ids >= 0) & (kept_ids < num_experts)]
    expected = torch.bincount(kept_ids, minlength=num_experts).to(torch.int32)
    assert torch.equal(hist, expected)

    # Replay 2: flag cleared -> early exit leaves counters untouched.
    flag.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(hist, expected)

    # Replay 3: flag restored but bound <= row_offset -> zero rows counted.
    flag.fill_(1)
    bound.fill_(row_offset)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(hist, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_live_rows_uploaded_beside_the_forward_count_the_same_rows() -> None:
    """``set_live_rows`` with ``after``: forwards without host syncs count exactly what the current-stream upload
    counts (two passes, ``min_pos``, context requests, dummies, ``count_every_steps``-skipped forwards)."""
    device = torch.device("cuda", 0)
    draft_len, rows_per_request, ctx_rows = 4, 4, 17

    def controller() -> mwp.WarmupPlacementController:
        settings = MoeWarmupPlacementConfig(
            start_step=0, interval_steps=1000, min_pos=2, count_every_steps=1
        )
        ctrl = mwp.WarmupPlacementController(settings, ep_rank=0, ep_size=1)
        ctrl._passes = {"main": 0, "draft": 1}
        ctrl._rows_per_request = {0: None, 1: rows_per_request}
        ctrl._live_rows = {p: collections.deque(maxlen=32) for p in (0, 1)}
        assign = list(range(_NUM_EXPERTS))
        ctrl.layers = [
            mwp._Layer(p, _NUM_EXPERTS, _TOP_K, _NUM_EXPERTS, weakref.ref(ctrl), None, assign, p)
            for p in (0, 1)
        ]
        ctrl._finalized = True
        with torch.inference_mode(False):
            ctrl._hist = torch.zeros((2, _NUM_EXPERTS), dtype=torch.int32, device=device)
            ctrl._flag = torch.ones(1, dtype=torch.int32, device=device)
            ctrl._allocate_live_inputs(device)
        return ctrl

    def forward_inputs(step: int):
        gens = 40 + 7 * step
        generated = [(i + step) % 3 for i in range(gens)]
        live = [
            SimpleNamespace(is_dummy=False, max_beam_num_tokens=100 + g, orig_prompt_len=100)
            for g in generated
        ]
        ctx = (
            [SimpleNamespace(is_dummy=False, context_chunk_size=ctx_rows)] if step % 3 == 2 else []
        )
        requests = SimpleNamespace(
            context_requests=ctx, generation_requests=live + [SimpleNamespace(is_dummy=True)]
        )
        gen = torch.Generator(device="cpu").manual_seed(4000 + step)
        main_rows = len(ctx) * ctx_rows + (gens + 1) * (1 + draft_len)
        draft_rows = (gens + 1) * rows_per_request
        ids = [
            torch.randint(0, _NUM_EXPERTS, (rows, _TOP_K), generator=gen, dtype=torch.int32)
            for rows in (main_rows, draft_rows)
        ]
        return requests, generated, bool(ctx), ids

    steps = 9
    inputs = [forward_inputs(step) for step in range(steps)]
    expected = torch.zeros((2, _NUM_EXPERTS), dtype=torch.int64)
    for step, (_, generated, has_ctx, ids) in enumerate(inputs):
        if step % 4 == 3:
            continue
        off = ctx_rows if has_ctx else 0
        for i, g in enumerate(generated):
            if g < 2:
                continue
            main = ids[0][off + i * (1 + draft_len) : off + (i + 1) * (1 + draft_len)]
            expected[0] += torch.bincount(main.reshape(-1).long(), minlength=_NUM_EXPERTS)
            if not has_ctx:
                draft = ids[1][i * rows_per_request : (i + 1) * rows_per_request]
                expected[1] += torch.bincount(draft.reshape(-1).long(), minlength=_NUM_EXPERTS)

    counts = []
    for side in (False, True):
        ctrl = controller()
        device_ids = [[t.to(device) for t in ids] for _, _, _, ids in inputs]
        torch.cuda.synchronize()
        for step, (requests, _, _, _) in enumerate(inputs):
            ctrl._step = step
            ctrl.settings = ctrl.settings.model_copy(
                update={"count_every_steps": 4 if step % 4 == 3 else 1}
            )
            after = None
            if side:
                after = torch.cuda.Event()
                after.record()
            # The forward's input preparation, which the side upload runs beside.
            torch.cuda._sleep(20000)
            ctrl.set_live_rows(requests, draft_len, after)
            for p in (0, 1):
                ids = device_ids[step][p]
                logits = torch.ones(
                    (ids.shape[0], _NUM_EXPERTS), dtype=torch.bfloat16, device=device
                )
                mwp.count_routing(ids, ctrl.route_counters(p, 0), logits)
        torch.cuda.synchronize()
        counts.append(ctrl._hist.cpu().long())
    assert torch.equal(counts[0], expected)
    assert torch.equal(counts[1], counts[0])
