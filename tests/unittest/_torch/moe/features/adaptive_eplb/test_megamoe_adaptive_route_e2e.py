# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 MegaMoE layers on four GPUs (attention DP, EP4, 384 experts) with and without an
adaptive load balancer (512 slots, home route tables, no runtime), across decode and prefill sizes.
"""

import ctypes
import functools
import os
import pickle
import signal
import sys
import threading
import traceback
from concurrent.futures import FIRST_EXCEPTION, wait
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from _torch.moe.megamoe_live_rows_test_utils import (
    _DSV4_SHAPE,
    _FUSED_SHARED,
    _REAL_REQUESTS,
    _REQUESTS,
    _ROWS_PER_REQUEST,
    _WORLD,
    _megamoe_layer,
    requires_blackwell,
)
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_NUM_SLOTS = 512
_TOP_K = 6
_HIDDEN_SIZE = 7168
_INTERMEDIATE_SIZE = 3072
_CLAMP = 10.0
_SCALING = 2.5
# One row count per SM107 generation-phase bucket (32, 64, 128, 192, 256, 384, 512; 1024 is the first prefill size).
_DECODE_ROWS = (8, 64, 128, 160, 256, 320, 448)
_PREFILL_ROWS = (1024, 4096, 8192)
_MAX_NUM_TOKENS = 8192
_LAYERS = 8  # distinct layers of the adaptive arm (the mixed forward runs them all)
# The run takes minutes on four GPUs. A rank that leaves _run while its peers wait for it in a vote
# or in a MegaMoE exchange would otherwise hold the CI job (and the GPUs) until the job's timeout.
_RUN_TIMEOUT_S = 1800


def _configure_worker_mpi_pickle() -> None:
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _configure_mpi_pickle() -> None:
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    _configure_worker_mpi_pickle()


def _init_worker(paths: list[str], pid_dir: str) -> None:
    open(os.path.join(pid_dir, str(os.getpid())), "w").close()
    sys.path[:] = paths
    _configure_worker_mpi_pickle()


def _isolated_mpi_env(*, disable_mpi: bool = False) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMIX", "PMI_", "OMPI_")) or k.startswith("OMPI_MCA_")
    }
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    if disable_mpi:
        env["TLLM_DISABLE_MPI"] = "1"
    return env


def _kill_pid_dir(pid_dir: str) -> None:
    for name in os.listdir(pid_dir):
        try:
            os.kill(int(name), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _run_pool(pid_dir: str) -> None:
    _configure_mpi_pickle()
    executor = MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path, pid_dir)
    )
    _run_on_workers(executor, _run, _WORLD_SIZE, pid_dir, _RUN_TIMEOUT_S)


def _run_on_workers(executor, run, ranks: int, pid_dir: str, timeout_s: float) -> None:
    futures, finished = [], False
    try:
        futures = [executor.submit(run) for _ in range(ranks)]
        done, pending = wait(futures, timeout=timeout_s, return_when=FIRST_EXCEPTION)
        raised = [future.exception() for future in done if future.exception() is not None]
        if raised:
            raise raised[0]
        assert not pending, f"{len(pending)} of {ranks} ranks did not end in {timeout_s} s"
        finished = True
    finally:
        if finished:
            executor.shutdown(wait=True)
        else:
            _kill_pid_dir(pid_dir)
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False)
            for thread in threading.enumerate():
                target = getattr(thread, "_target", None)
                if thread.ident and getattr(target, "__name__", "").startswith("_manager"):
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_ulong(thread.ident), ctypes.py_object(SystemExit)
                    )


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    problems = mpi_allgather(problem)
    assert not any(problems), problems


# Unit roundoff of bf16 (8 significand bits): a rounding moves a value by at most 2^-8 of it.
_BF16_UNIT_ROUNDOFF = 2.0**-8


def _fixed_order(backend, rows: int, other=None) -> bool:
    if backend._use_in_kernel_fc2_reduce(backend._select_launch_max_tokens(rows)):
        return False
    return (
        other is None
        or other is backend
        or backend._decode_tactic(rows) == other._decode_tactic(rows)
    )


def _pick_terms(backends, run, positions=range(_TOP_K)) -> list:
    """Per-pick terms summed by the top-k reduce (every other pick masked to -1)."""
    terms = []
    for j in positions:
        fused = [backend.try_fused_route_quant for backend in backends]

        def keep_one(*args, _fused, _j=j, **kwargs):
            backend = _fused.__self__
            result = _fused(*args, **kwargs)
            assert result is not None, "splitting the reduce into terms needs the fused route"
            ids = result.token_selected_experts
            picks = [ids]
            staged = backend._prestaged
            if staged is not None and staged[1] is ids:
                picks.append(staged[0][: ids.shape[0]])
            for tensor in picks:
                kept = None if _j is None else tensor[:, _j].clone()
                tensor.fill_(-1)
                if kept is not None:
                    tensor[:, _j] = kept
            return result

        for backend, original in zip(backends, fused):
            backend.try_fused_route_quant = functools.partial(keep_one, _fused=original)
        try:
            terms.append(run())
        finally:
            for backend, original in zip(backends, fused):
                backend.try_fused_route_quant = original
    return terms


def _order_bound(terms, layer: int) -> torch.Tensor:
    """Higham bf16 summation-order bound across ``len(terms)`` terms."""
    u, k = _BF16_UNIT_ROUNDOFF, len(terms)
    gamma = k * u / (1 - k * u)
    magnitude = torch.stack([t[layer].float().abs() for t in terms]).sum(0)
    return 2 * gamma / (1 - u) * magnitude


def _same(got, want, terms=None) -> bool:
    if terms is None:
        return all(torch.equal(a, b) for a, b in zip(got, want))
    return all(
        bool(((a.float() - b.float()).abs() <= _order_bound(terms, i)).all())
        for i, (a, b) in enumerate(zip(got, want))
    )


def _check_terms(terms, want) -> Optional[str]:
    for i, out in enumerate(want):
        bound = _order_bound(terms, i)
        total = torch.stack([t[i].float() for t in terms]).sum(0)
        if not bool(((total - out.float()).abs() <= bound).all()):
            return "the pick terms do not add up to the output"
        if not bool((terms[0][i].float().abs() > bound).any()):
            return "dropping a pick stays within the order bound"
    return None


def _replica_row(packed: list) -> torch.Tensor:
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
        ExpertGeometry,
        build_route_tables,
    )

    geometry = ExpertGeometry(_NUM_EXPERTS, _NUM_SLOTS, _WORLD_SIZE)
    layout = geometry.home_layout().tolist()
    free = [slot for slot, expert in enumerate(layout) if expert < 0]
    for k, slot in enumerate(free):
        layout[slot] = (k * 12) % _NUM_EXPERTS
    shares = [1.0] * _NUM_SLOTS
    for k, slot in enumerate(free):
        shares[slot] = (0.0, 1.0, 0.5, 2.0)[k % 4]
    return torch.tensor(
        build_route_tables(layout, shares, _NUM_EXPERTS, _NUM_SLOTS).packed(), dtype=torch.int32
    )


def _run() -> None:
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import (
        find_backends,
        prepare_layers,
    )
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import maybe_create_moe_load_balancer
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega import (
        block_scaled_swap_ab_mega_moe_kernel as kernel_module,
    )
    from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

    kernel_module._ONE_ROUND_MIN_WORLD_SIZE = 1
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    pretrained = PretrainedConfig(
        architectures=["DeepseekV41ForCausalLM"],
        hidden_size=_HIDDEN_SIZE,
        intermediate_size=_INTERMEDIATE_SIZE,
        num_experts=_NUM_EXPERTS,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=_SCALING,
        n_hash_layers=0,
        n_shared_experts=1,
        vocab_size=129280,
        swiglu_limit=_CLAMP,
        torch_dtype=torch.bfloat16,
    )
    routed_quant = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)

    def model_config(adaptive: bool) -> ModelConfig:
        config = ModelConfig(
            pretrained_config=pretrained,
            mapping=mapping,
            quant_config=routed_quant,
            moe_backend="MEGAMOE_CUTEDSL",
            max_num_tokens=_MAX_NUM_TOKENS,
            moe_max_num_tokens=_MAX_NUM_TOKENS,
        )
        if adaptive:
            config.moe_load_balancer = MoeAdaptiveLoadBalancerConfig(num_slots=_NUM_SLOTS)
        return config

    with device, torch.inference_mode():
        torch.manual_seed(1701)
        quantizer = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=routed_quant,
        )
        weights = quantizer.create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        gate_weight = torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05

        def build(config: ModelConfig, layer_idx: int) -> DeepseekV4MoE:
            moe = DeepseekV4MoE(
                num_experts=_NUM_EXPERTS,
                top_k=_TOP_K,
                hidden_size=_HIDDEN_SIZE,
                intermediate_size=_INTERMEDIATE_SIZE,
                shared_expert_intermediate_size=_INTERMEDIATE_SIZE,
                aux_stream_dict={
                    AuxStreamType.MoeShared: torch.cuda.Stream(),
                    AuxStreamType.MoeChunkingOverlap: torch.cuda.Stream(),
                },
                dtype=torch.bfloat16,
                model_config=config,
                override_quant_config=routed_quant,
                layer_idx=layer_idx,
            )
            moe.experts.load_weights([weights])
            moe.experts.post_load_weights()
            moe.gate.load_weights([{"weight": gate_weight, "e_score_correction_bias": bias}])
            moe.shared_experts = None
            return moe

        # The layers without a balancer only face the eager forwards, which run the first two layers.
        plain = torch.nn.ModuleList(build(model_config(False), i) for i in range(2))
        adaptive_config = model_config(True)
        with maybe_create_moe_load_balancer(adaptive_config, mapping) as balancer:
            adaptive = torch.nn.ModuleList(build(adaptive_config, i) for i in range(_LAYERS))
        assert isinstance(balancer, AdaptiveMoeLoadBalancer)
        balancer.register_weight_slots_after_to_cuda()
        balancer.finalize_model()
        prepare_layers(find_backends(adaptive, balancer.layers), balancer.layers, device)
        backends = [layer.experts.backend for layer in adaptive]
        plain_backend = plain[0].experts.backend
        plain_backends = [layer.experts.backend for layer in plain[:2]]
        router_route = type(backends[0]).routes_adaptive_in_router
        staged_router_route = type(backends[0]).routes_adaptive_in_router_staged

        def use_router(on: bool, staged: Optional[bool] = None) -> None:
            staged = on if staged is None else staged
            for backend in backends:
                backend.routes_adaptive_in_router = (
                    router_route.__get__(backend) if on else (lambda num_tokens: False)
                )
                backend.routes_adaptive_in_router_staged = (
                    staged_router_route.__get__(backend) if staged else (lambda num_tokens: False)
                )

        def record(on: bool) -> None:
            balancer.observe_scheduled_batch(
                1 if on else 0, True, False, lambda start, stop: (0, 0, 0)
            )

        def forward(layers, x, counts):
            return [layer(x, all_rank_num_tokens=counts).clone() for layer in layers[:2]]

        # Bit for bit, decode and prefill sizes, with the statistics of the router's route.
        staged_in_router = []  # the row counts whose staged ids the dispatch router mapped
        for rows in (*_DECODE_ROWS, *_PREFILL_ROWS):
            counts = [rows] * world_size
            torch.manual_seed(2000 + rows + rank)
            x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
            want = forward(plain, x, counts)
            use_router(False)
            staged = forward(adaptive, x, counts)
            stats = balancer.statistics(device)
            stats["storage"].zero_()
            use_router(True)
            record(True)
            # The picks the first layer's fused route returns, as the router reads them from the bucket.
            fused, picked = backends[0].try_fused_route_quant, []

            def capture(*args, _fused=fused, **kwargs):
                result = _fused(*args, **kwargs)
                if result is not None:
                    picked.append(result.token_selected_experts.clone())
                return result

            backends[0].try_fused_route_quant = capture
            routed = forward(adaptive, x, counts)
            backends[0].try_fused_route_quant = fused
            record(False)
            torch.cuda.synchronize()
            _assert_on_all_ranks(
                None if picked else f"{rows} rows: adaptive layer missed fused route"
            )
            picks = torch.bincount(picked[0].reshape(-1).long(), minlength=_NUM_EXPERTS).float()
            problem, terms = None, None
            if rows == _DECODE_ROWS[0] or not _fixed_order(backends[0], rows, plain_backend):
                terms = _pick_terms(backends[:2], lambda: forward(adaptive, x, counts))
                problem = _check_terms(terms, routed)
                problem = problem and f"{rows} rows: {problem}"
            for name, got in (("staged", staged), ("router", routed)):
                exact = _fixed_order(backends[0], rows, plain_backend)
                if problem is None and not _same(got, want, None if exact else terms):
                    problem = f"{rows} rows: {name} route output differs from plain layer"
            exact = _fixed_order(backends[0], rows)
            if problem is None and not _same(routed, staged, None if exact else terms):
                problem = f"{rows} rows: router route output differs from staged route"
            if problem is None and not torch.equal(stats["rows"][0].cpu(), picks.cpu()):
                problem = f"{rows} rows: router statistics differ from routing picks"
            if problem is None and int(stats["forwards"][0].item()) != 1:
                problem = f"{rows} rows: router counted {int(stats['forwards'][0].item())} forwards"
            stats["storage"].zero_()
            use_router(False, staged=True)
            took, handed = [], []
            for backend in backends[:2]:
                takes = backend.routes_adaptive_in_router_staged
                hand = backend.set_adaptive_route_launch
                backend.routes_adaptive_in_router_staged = lambda n, _t=takes: (
                    took.append(_t(n)) or took[-1]
                )
                backend.set_adaptive_route_launch = lambda r, n, _h=hand: (
                    handed.append(n) or _h(r, n)
                )
            record(True)
            separate = forward(adaptive, x, counts)
            record(False)
            for backend in backends[:2]:
                del backend.set_adaptive_route_launch
            use_router(True)
            torch.cuda.synchronize()
            if took and all(took):
                staged_in_router.append(rows)
                if problem is None and handed != [rows, rows]:
                    problem = f"{rows} rows: router took staged ids, launches got {handed}"
            elif problem is None and handed:
                problem = f"{rows} rows: launch got router route its bucket does not take"
            if problem is None and not _same(separate, routed, None if exact else terms):
                problem = f"{rows} rows: staged ids router route differs from fused"
            if problem is None and not torch.equal(stats["rows"][0].cpu(), picks.cpu()):
                problem = f"{rows} rows: staged ids router stats differ from picks"
            if problem is None and int(stats["forwards"][0].item()) != 1:
                problem = f"{rows} rows: staged ids router counted wrong forward count"
            _assert_on_all_ranks(problem)
        _assert_on_all_ranks(
            None if 64 in staged_in_router else f"no router took staged ids: {staged_in_router}"
        )

        off_config = model_config(False)
        off_config.moe_load_balancer = MoeAdaptiveLoadBalancerConfig(
            num_slots=_NUM_SLOTS, balance="off"
        )
        with maybe_create_moe_load_balancer(off_config, mapping) as off_balancer:
            off = torch.nn.ModuleList(build(off_config, i) for i in range(2))
        assert isinstance(off_balancer, AdaptiveMoeLoadBalancer)
        off_balancer.register_weight_slots_after_to_cuda()
        off_balancer.finalize_model()
        off_balancer.prepare_runtime(off, list(_DECODE_ROWS))
        detached = all(layer.experts.layer_load_balancer is None for layer in off)
        problem = None if detached and off_balancer.runtime is None else "balance off kept balancer"
        for rows in (*_DECODE_ROWS, *_PREFILL_ROWS):
            counts = [rows] * world_size
            x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
            want, got = forward(plain, x, counts), forward(off, x, counts)
            terms = None
            if not _fixed_order(off[0].experts.backend, rows, plain_backend):
                terms = _pick_terms(plain_backends, lambda: forward(plain, x, counts))
                found = _check_terms(terms, want)
                problem = problem or (found and f"{rows} rows: balance off: {found}")
            if problem is None and not _same(got, want, terms):
                problem = f"{rows} rows: balance off differs from the layer without a balancer"
        for rows in _DECODE_ROWS:
            launched = _launches(off[0], rows), _launches(plain[0], rows)
            if problem is None and launched[0] != launched[1]:
                problem = f"{rows} rows: balance off launches other kernels than the plain layer"
        _assert_on_all_ranks(problem)

        tables = balancer.route_tables(device)
        home_tables = tables.clone()
        replica_tables = torch.stack(
            [_replica_row(home_tables[i].tolist()) for i in range(_LAYERS)]
        ).to(device)
        malformed = home_tables.clone()
        bad = torch.arange(0, _NUM_EXPERTS, 7, device=device)
        malformed[:, bad[::2]] = 0
        for row in malformed:
            row[2 * _NUM_EXPERTS + row[_NUM_EXPERTS + bad[1::2]].long()] = _NUM_SLOTS
        for rows in (64, 1024):
            counts = [rows] * world_size
            x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
            got = {}
            for router in (False, True):
                use_router(router)
                tables.copy_(home_tables)
                got["full", router] = forward(adaptive, x, counts)
                tables.copy_(malformed)
                got["dropped", router] = forward(adaptive, x, counts)
            torch.cuda.synchronize()
            problem = None
            assert _fixed_order(backends[0], rows), "malformed-table rows sum in one fixed order"
            if _same(got["dropped", False], got["full", False]):
                problem = f"{rows} rows: the malformed table dropped no pick"
            elif not _same(got["dropped", True], got["dropped", False]):
                problem = f"{rows} rows: the router's dropped picks add to the output"
            _assert_on_all_ranks(problem)
        tables.copy_(home_tables)
        use_router(True)
        names = {}
        for arm, router, staged_router in (
            ("adaptive_staged", False, False),
            ("adaptive_router", True, True),
            ("adaptive_staged_ids_router", False, True),
        ):
            use_router(router, staged=staged_router)
            x = torch.randn((64, _HIDDEN_SIZE), dtype=torch.bfloat16)
            adaptive[0](x, all_rank_num_tokens=[64] * world_size)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                adaptive[0](x, all_rank_num_tokens=[64] * world_size)
                torch.cuda.synchronize()
            names[arm] = sorted(
                e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
            )

        is_route_op = lambda n: "adaptiveEplbRoute" in n or "RouteWriter" in n  # noqa: E731
        staged_only = [n for n in names["adaptive_router"] if "StageInputs" in n or is_route_op(n)]
        route_op = [n for n in names["adaptive_staged_ids_router"] if is_route_op(n)]
        problem = None
        if not any(is_route_op(n) for n in names["adaptive_staged"]):
            problem = f"the route op's arm launches no route op: {names['adaptive_staged']}"
        elif staged_only:
            problem = f"the router's route still launches {staged_only}"
        elif route_op:
            problem = f"the staged ids' router route still launches {route_op}"
        _assert_on_all_ranks(problem)

        tables.copy_(home_tables)
        use_router(True)
        inputs, home = {}, {}
        for rows in (1, 64, 1024):
            inputs[rows] = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
            for _ in range(2):
                home[rows] = adaptive[0](
                    inputs[rows], all_rank_num_tokens=[rows] * world_size
                ).clone()
        torch.cuda.synchronize()
        graphs, problem = {}, None
        for rows, x in inputs.items():
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    slot = adaptive[0](x, all_rank_num_tokens=[rows] * world_size).clone()
            except Exception as error:  # noqa: BLE001
                problem = problem or f"{rows} rows: capture on the home tables failed: {error!r}"
                continue
            graphs[rows] = (graph, slot)
        _assert_on_all_ranks(problem)
        homes = _NUM_EXPERTS // world_size
        for backend in backends:
            for name, _ in backend.slot_weight_planes():
                plane = backend.get_parameter(name).data
                plane[homes:].copy_(plane[: plane.shape[0] - homes])
        torch.cuda.synchronize()
        tables.copy_(replica_tables)
        torch.cuda.synchronize()
        for rows, (graph, slot) in graphs.items():
            slot.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            eager = adaptive[0](inputs[rows], all_rank_num_tokens=[rows] * world_size).clone()
            torch.cuda.synchronize()
            terms = None
            if not _fixed_order(backends[0], rows):
                terms = _pick_terms(
                    backends[:1],
                    lambda rows=rows: [
                        adaptive[0](inputs[rows], all_rank_num_tokens=[rows] * world_size).clone()
                    ],
                )
            problem = None
            if rows > 1 and _same([eager], [home[rows]], terms):
                problem = f"{rows} rows: the eager forward on the installed tables is the home one"
            elif not _same([slot], [eager], terms):
                problem = f"{rows} rows: the replay after an install differs from eager"
            _assert_on_all_ranks(problem)
        del graphs
        from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

        use_router(True)
        backends[0].routes_adaptive_in_router = lambda num_tokens: False
        backends[0].routes_adaptive_in_router_staged = lambda num_tokens: False
        for rows in (64, 1024):
            counts = [rows] * world_size
            x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
            forward(adaptive, x, counts)
            torch.cuda.synchronize()
            for _ in range(CUDAGraphRunner.WARMUP_STEPS):
                want = [layer(x, all_rank_num_tokens=counts).clone() for layer in adaptive]
            torch.cuda.synchronize()
            graph, problem = torch.cuda.CUDAGraph(), None
            try:
                with torch.cuda.graph(graph):
                    got = [layer(x, all_rank_num_tokens=counts).clone() for layer in adaptive]
            except Exception as error:  # noqa: BLE001
                problem = f"{rows} rows: capture after the eager warmup failed: {error!r}"
            _assert_on_all_ranks(problem)
            graph.replay()
            torch.cuda.synchronize()
            if not _fixed_order(backends[0], rows):
                problem = f"{rows} rows: the mixed-forward rows do not sum in one fixed order"
            elif not _same(got, want):
                problem = f"{rows} rows: the captured mixed forward differs from eager"
            del graph
            _assert_on_all_ranks(problem)
        use_router(True)


def _launches(layer, rows: int) -> list:
    """(name, grid, block, dynamic shared memory) of every kernel one forward of ``layer`` launches, in order."""
    import json
    import tempfile

    x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16)
    counts = [rows] * mpi_world_size()
    layer(x, all_rank_num_tokens=counts)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        layer(x, all_rank_num_tokens=counts)
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as trace:
        prof.export_chrome_trace(trace.name)
        events = json.load(open(trace.name))["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    keys = ("grid", "block", "shared memory")
    return [(e["name"], *(str(e.get("args", {}).get(k)) for k in keys)) for e in kernels]


@pytest.mark.cpu_only
def test_the_rows_cover_every_sm107_generation_phase_bucket(monkeypatch) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend

    monkeypatch.setattr(backend, "get_sm_version", lambda: 107)
    ladder = backend.TrtllmCutedslMegaMoeNvfp4Impl._resolve_maxt_buckets(_MAX_NUM_TOKENS)
    rows = (*_DECODE_ROWS, _PREFILL_ROWS[0])
    launched = [min(bucket for bucket in ladder if bucket >= count) for count in rows]
    assert [op._sm107_tactic_bucket(bucket) for bucket in launched] == sorted(
        op._SM107_GENPHASE_TACTICS
    ), launched


@pytest.mark.cpu_only
def test_mpi_pickle_isolation_and_fresh_worker_init(tmp_path) -> None:
    import subprocess

    def can_pickle_lambda() -> bool:
        try:
            MPI.pickle.dumps(lambda: 1)
            return True
        except (pickle.PicklingError, AttributeError):
            return False

    registry = getattr(cloudpickle.cloudpickle, "_PICKLE_BY_VALUE_MODULES", set())
    before_protocol = MPI.pickle.PROTOCOL
    before_registry = set(registry)
    before_lambdas = can_pickle_lambda()

    payload = tmp_path / "payload.bin"
    pids = tmp_path / "pids"
    pids.mkdir()
    env = _isolated_mpi_env(disable_mpi=True)
    probe_code = (
        "import importlib.util, pathlib, pickle, sys\n"
        "from mpi4py import MPI\n"
        "spec = importlib.util.spec_from_file_location('e2e_probe', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['e2e_probe'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "try:\n"
        "    MPI.pickle.dumps(lambda: 1)\n"
        "    raise AssertionError('module import mutated MPI.pickle to cloudpickle')\n"
        "except (pickle.PicklingError, AttributeError):\n"
        "    pass\n"
        "mod._configure_mpi_pickle()\n"
        "data = MPI.pickle.dumps((mod._init_worker, (list(sys.path), sys.argv[3])))\n"
        "pathlib.Path(sys.argv[2]).write_bytes(data)\n"
    )
    subprocess.run(
        [sys.executable, "-c", probe_code, __file__, str(payload), str(pids)],
        env=env,
        check=True,
        timeout=120,
    )

    worker_code = (
        "import os, pathlib, pickle, sys\n"
        "from mpi4py import MPI\n"
        "fn, args = MPI.pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())\n"
        "assert 'e2e_probe' not in sys.modules\n"
        "assert '_torch.moe.features.adaptive_eplb.test_megamoe_adaptive_route_e2e' not in sys.modules\n"
        "try:\n"
        "    MPI.pickle.dumps(lambda: 7)\n"
        "    raise AssertionError('MPI.pickle already configured before worker initialization')\n"
        "except (pickle.PicklingError, AttributeError):\n"
        "    pass\n"
        "fn(*args)\n"
        "assert os.path.exists(os.path.join(sys.argv[2], str(os.getpid())))\n"
        "assert MPI.pickle.PROTOCOL == pickle.HIGHEST_PROTOCOL\n"
        "assert MPI.pickle.loads(MPI.pickle.dumps(lambda: 7))() == 7\n"
        "print(os.getpid())\n"
    )
    worker = subprocess.run(
        [sys.executable, "-c", worker_code, str(payload), str(pids)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert (pids / worker.stdout.strip()).is_file()

    assert MPI.pickle.PROTOCOL == before_protocol
    assert set(registry) == before_registry
    assert can_pickle_lambda() is before_lambdas


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < _WORLD_SIZE
    or get_sm_version() not in (100, 103, 107),
    reason=f"Requires {_WORLD_SIZE} SM100/SM103/SM107 GPUs",
)
def test_megamoe_adaptive_route_matches(tmp_path) -> None:
    import subprocess

    if mpi_world_size() > 1:
        pytest.skip("Spawns its own worker processes")
    coord_code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('e2e_coord', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['e2e_coord'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "mod._run_pool(sys.argv[2])\n"
    )
    try:
        subprocess.run(
            [sys.executable, "-c", coord_code, __file__, str(tmp_path)],
            env=_isolated_mpi_env(),
            check=True,
            timeout=_RUN_TIMEOUT_S + 60,
        )
    finally:
        _kill_pid_dir(str(tmp_path))


@pytest.mark.cpu_only
@pytest.mark.parametrize("fails", ["raises", "hangs"])
def test_a_rank_that_fails_or_hangs_ends_the_run_and_its_workers(tmp_path, fails) -> None:
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    peers_wait, peer_done, pool = threading.Event(), threading.Event(), ThreadPoolExecutor(2)
    calls = iter(range(2))
    deadline_s = 60.0 if fails == "raises" else 2.0
    try:
        (tmp_path / str(worker.pid)).touch()

        def rank() -> None:
            if next(calls) == 0 and fails == "raises":
                raise RuntimeError("rank 0 failed before a vote")
            try:
                peers_wait.wait(30)  # in the vote rank 0 never joins, or a kernel that never ends
            finally:
                peer_done.set()

        started = time.monotonic()
        with pytest.raises((RuntimeError, AssertionError), match="rank 0 failed|did not end in"):
            _run_on_workers(pool, rank, 2, str(tmp_path), deadline_s)
        if fails == "raises":
            assert not peer_done.is_set(), "the run waited for the peer of the rank that raised"
        assert time.monotonic() - started < 15
        assert worker.wait(timeout=15) == -signal.SIGKILL
    finally:
        peers_wait.set()
        pool.shutdown(wait=True)
        if worker.poll() is None:
            worker.kill()
            worker.wait()


if torch.cuda.is_available():
    # The 4-GPU MoE cases' shared pool; test_moe_module queries the device when imported.
    from _torch.moe.test_moe_module import moe_multi_gpu_executor  # noqa: F401


# Adaptive routing with a fused shared expert


def _adaptive_shared_worker(real_requests_by_rank: tuple) -> None:
    try:
        _adaptive_shared_worker_impl(real_requests_by_rank)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        patch.stopall()


def _adaptive_shared_worker_impl(real_requests_by_rank: tuple) -> None:
    from tensorrt_llm._torch.utils import model_extra_attrs

    rows, rank = _REQUESTS * _ROWS_PER_REQUEST, mpi_rank()
    real = real_requests_by_rank[rank]
    requests = [SimpleNamespace(is_dummy=index >= real) for index in range(_REQUESTS)]
    seq_lens = torch.full((_REQUESTS,), _ROWS_PER_REQUEST, dtype=torch.int32)
    value = live_rows.forward_word(requests, num_contexts=0, seq_lens=seq_lens)
    live = live_rows.live_row_count(value, rows)
    word = live_rows.LiveRowWord()

    def forward(layer, x, logits, value) -> torch.Tensor:
        word.write(value)
        with torch.inference_mode(), model_extra_attrs({live_rows.LIVE_ROW_WORD_ATTR: word}):
            output = layer.forward(x, logits, all_rank_num_tokens=[rows] * _WORLD).clone()
        torch.cuda.synchronize()
        return output

    with (
        _megamoe_layer("bf16", _FUSED_SHARED) as (plain, x, logits, routing_method, _),
        _megamoe_layer("bf16", _FUSED_SHARED, adaptive=True) as (adaptive, *_, balancer),
    ):
        stats = balancer.statistics(x.device)
        stats["storage"].zero_()
        # Whether the dispatch router maps the routes (a fused route+quant whose launch takes the
        # adaptive route), not the separate route op, which maps and counts the same routes.
        backend, mapped = adaptive.backend, []
        fused = backend.try_fused_route_quant

        def spy(*args, **kwargs):
            result = fused(*args, **kwargs)
            mapped.append(result is not None and result.routes_mapped)
            return result

        backend.try_fused_route_quant = spy
        balancer.observe_scheduled_batch(real, True, False, lambda start, stop: (0, 0, 0))
        got = forward(adaptive, x, logits, value)
        balancer.observe_scheduled_batch(0, True, False, lambda start, stop: (0, 0, 0))
        del backend.try_fused_route_quant
        want = forward(plain, x, logits, value)
        with torch.inference_mode():
            routes, _ = routing_method.apply(logits)
        picks = torch.bincount(routes[:live].long().flatten(), minlength=_DSV4_SHAPE[0]).float()
        # Every rank runs the forwards below whatever it found: a rank that raised here would leave
        # its peers waiting for it in the MegaMoE exchange. The problems are raised at the end.
        problems = []
        if not (mapped and all(mapped)):
            problems.append(f"the dispatch router did not map the routes: {mapped}")
        # The adaptive kernel maps and counts the live rows' routes; the padding rows add nothing.
        if not torch.equal(stats["rows"][0].cpu(), picks.cpu()):
            problems.append("the router counted other routes")
        # The fused shared expert reads the word in the adaptive build too: the dropped rows are zero.
        if got[live:].any() or want[live:].any():
            problems.append("a padding row has an output")
        if _fixed_order(adaptive.backend, rows, plain.backend):
            if not torch.equal(got[:live], want[:live]):
                problems.append("the live rows differ from the layer without a balancer")
        else:
            # Another tactic or an arrival-order sum: within the order bound of the k + 1 terms,
            # the shared expert's (no pick kept) and each pick's (less the shared expert's).
            def run():
                return [forward(plain, x, logits, value)]

            (shared,) = _pick_terms([plain.backend], run, [None])
            terms = [[t[0] - shared[0]] for t in _pick_terms([plain.backend], run)] + [shared]
            bound = _order_bound(terms, 0)[:live]
            if not bool(((got[:live].float() - want[:live].float()).abs() <= bound).all()):
                problems.append("the live rows differ beyond the order bound")
        assert not problems, f"rank {rank}: {problems}"


@requires_blackwell
@pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason=f"needs {_WORLD} GPUs")
@pytest.mark.threadleak(enabled=False)  # the pool's manager thread persists by design
def test_an_adaptive_route_keeps_the_fused_shared_experts_live_rows(moe_multi_gpu_executor) -> None:
    """A layer whose fused shared expert bounds its rows by the live-row word, under an adaptive
    load balancer whose routes its dispatch router maps: its live rows return what the same layer
    without the balancer returns, its padding rows are zero, and its statistics count the live
    rows' routes alone."""
    results = list(moe_multi_gpu_executor.map(_adaptive_shared_worker, [_REAL_REQUESTS] * _WORLD))
    assert results == [None] * _WORLD
