# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests of the MegaMoE CuteDSL backend's input staging."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

pytestmark = pytest.mark.cpu_only

IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.fixture
def preparation_backend(monkeypatch):
    """The backend on CPU tensors, with only quantization and launch endpoints replaced."""

    class Quantize:
        def __call__(self, x, *args, **kwargs):
            return torch.zeros(len(x), 32, dtype=torch.uint8), torch.zeros(
                len(x), 4, dtype=torch.uint8
            )

        def into(self, x, scale, activation, sf, *args):
            activation.zero_()
            sf.zero_()

    def stage(x, scale, activation, sf, ids, weights, out_ids, out_weights, *args):
        activation.zero_()
        sf.zero_()
        out_ids[: len(ids)].copy_(ids)
        out_weights[: len(ids)].copy_(weights)

    monkeypatch.setattr(mm, "_MEGAMOE_PRIME_LADDER", False)
    monkeypatch.setattr(torch.ops.trtllm, "fp4_quantize", Quantize())
    monkeypatch.setattr(torch.ops.trtllm, "megamoe_stage_inputs", stage)
    backend = IMPL.__new__(IMPL)
    torch.nn.Module.__init__(backend)
    for name, value in dict(
        _active_launch_max_tokens=8,
        _active_launch_output_dtype=torch.bfloat16,
        _quantized_into=None,
        _prestaged=None,
        _handed_out_route_staging=None,
        _shared_expert=None,
        _slot_of_expert=None,
        _replicated=False,
        _padding_drop_buckets=set(),
        ep_size=2,
        ep_rank=0,
        tactic_autotune=False,
        _genphase_direct_input_buckets=set(),
        _maxt_buckets=(8, 16),
        max_num_tokens=16,
        _topk_idx_dtype=torch.int64,
        _weights_created=True,
        _symm_providers={16: object()},
        _local_staging_cache={},
        _launch_buffers={},
        dtype=torch.bfloat16,
        hidden_size=64,
        routing_method=SimpleNamespace(experts_per_token=2),
        fc31_input_scale=torch.ones(1),
        fc31_act_scale=None,
        quant_method=object(),
        layer_load_balancer=None,
    ).items():
        setattr(backend, name, value)

    def build(**kwargs):
        bucket, dtype = kwargs["launch_max_T"], kwargs["output_dtype"]
        buffers = mm._MegaMoeBuffers(
            activation=torch.zeros(bucket, 32, dtype=torch.uint8),
            activation_sf=torch.zeros(bucket, 4, dtype=torch.uint8),
            topk_idx_local=torch.zeros(bucket, 2, dtype=torch.int64),
            topk_weights=torch.zeros(bucket, 2),
            combine_output=torch.zeros(bucket, 64, dtype=dtype),
            shared_workspace=torch.zeros(1),
            peer_offsets=(0, 0),
        )
        backend._local_staging_cache[
            mm._StagingKey(bucket, 2, 64, str(kwargs["device"]), dtype)
        ] = {}
        return buffers

    backend._build_buffers = build
    backend._build_weight_view = lambda: None
    backend._stage_inputs = lambda **kwargs: None
    backend._launch_megamoe_kernel = lambda **kwargs: kwargs["combine_output"]
    backend._acquire_buffers(
        top_k=2, hidden=64, device=torch.device("cpu"), output_dtype=torch.bfloat16, launch_max_T=8
    )
    return backend


@pytest.mark.parametrize("drops", [False, True])
@pytest.mark.parametrize("static_slots", [False, True])
def test_routes_replaced_after_the_fused_route_quant_are_staged_without_the_activation(
    preparation_backend, monkeypatch, static_slots, drops
):
    """Regression: routes replaced after the DSV4 fused route+quant (perfect router, calibrator
    replay) made run_moe raise; it now keeps the staged activation and stages only the routes."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    rows, top_k, experts = 3, 2, 4
    backend = preparation_backend
    backend._fuses_route_quant = True
    backend.routing_method = SimpleNamespace(
        experts_per_token=top_k,
        top_k=top_k,
        e_score_correction_bias=torch.zeros(experts),
        routed_scaling_factor=1.0,
    )
    if static_slots:
        backend._slot_of_expert = torch.tensor([3, 2, 1, 0], dtype=torch.int32)
    # A bucket whose kernel drops masked routes: the fused launch stages it under the word.
    backend._padding_drop_buckets = {8} if drops else set()
    word = torch.tensor([1], dtype=torch.int32)
    monkeypatch.setattr(mm.live_rows, "current_word", lambda device: word)
    words = []

    def route_quant(logits, bias, x, scale, k, scaling, dtype, *, staged, slot_of_expert, **kw):
        assert kw["native_sm103"] is False
        words.append(kw.get("live_row_word"))
        ids_out, weights_out, x_out, sf_out = staged
        ids = torch.zeros(rows, k, dtype=torch.int32)
        ids_out[:rows] = ids if slot_of_expert is None else slot_of_expert[ids.long()]
        ids_out[rows:] = -1
        weights_out[:rows] = 1.0
        weights_out[rows:] = 0.0
        x_out[:rows] = 7
        sf_out[:rows] = 5
        return ids, weights_out[:rows], x_out[:rows], sf_out[:rows], None

    staged_routes, stage_activation = [], []
    monkeypatch.setattr(mm, "dsv4_route_nvfp4_quant", route_quant, raising=False)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "megamoe_stage_routes",
        lambda ids, *args: staged_routes.append(ids.clone()),
        raising=False,
    )
    del backend._stage_inputs  # the real staging, down to the route op
    stage = backend._stage_inputs
    backend._stage_inputs = lambda **kw: stage_activation.append(kw["stage_activation"]) or stage(
        **kw
    )
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)

    def forward(routes=None):
        backend.set_adaptive_launch_tokens(8, output_dtype=torch.bfloat16)
        fused = backend.try_fused_route_quant(x, torch.zeros(rows, experts))
        context = MoERunContext(
            x=fused.x,
            x_sf=fused.x_sf,
            token_selected_experts=fused.token_selected_experts if routes is None else routes,
            token_final_scales=fused.token_final_scales,
            output_dtype=torch.bfloat16,
        )
        backend.run_moe(context)

    forward()
    assert not staged_routes and not stage_activation  # The fused launch staged the bucket.
    assert len(words) == 1 and words[0] is (word if drops else None)
    replaced = torch.tensor([[1, 2], [3, 0], [2, 1]], dtype=torch.int32)
    forward(replaced)
    assert stage_activation == [False]
    expected = backend.slots_of_experts(replaced) if static_slots else replaced
    assert len(staged_routes) == 1 and torch.equal(staged_routes[0], expected)
    assert backend._quantized_into is None and backend._prestaged is None


@pytest.mark.parametrize("drop", [True, False])
@pytest.mark.parametrize("failure", [None, "route", "quantize", "vote"])
def test_a_failed_calibration_launch_leaves_the_next_forward_its_own_routes(
    preparation_backend, monkeypatch, failure, drop
):
    """Regression: a calibration launch that raised after ``route_staging`` (its route op, its
    quantization, or the vote on a peer's failure) kept the route hand-out, so the next forward
    with routes of its own raised at the staging identity check: a recoverable calibration error
    stopped serving. ``drop=False`` is the launch without the fix's cleanup. A peer's failure is
    voted at the kernel's enqueue, after ``run_moe`` took the hand-out: it leaves none."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    backend, rows, cpu = preparation_backend, 8, torch.device("cpu")
    launches = []

    def kernel(**kw):  # the op, whose runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        launches.append(kw)
        return kw["combine_output"]

    backend._launch_megamoe_kernel = kernel
    if not drop:
        backend._drop_launch_preparation = lambda: None
    x, scales = torch.zeros(rows, 64, dtype=torch.bfloat16), torch.full((rows, 2), 0.5)
    errors = dict(route=RuntimeError("route op"), quantize=MemoryError("quantize"))

    def step():  # the route op of a fixed-cost design, writing the hinted bucket's staging
        staging = backend.route_staging(rows, 2, cpu)
        assert staging is not None
        if failure == "route":
            raise errors["route"]
        staging.topk_idx[:rows] = 1
        staging.topk_weights[:rows] = 0.5
        return staging.topk_idx[:rows]

    votes = []

    def agree(error):
        votes.append(error)
        if error is not None or failure == "vote":
            raise RuntimeError("the peer could not stage its launch")

    if failure == "quantize":
        backend.quantize_input = lambda x: (_ for _ in ()).throw(errors["quantize"])
    launch = IMPL._calibration_launch
    if failure is None:
        launch(backend, rows, x, scales, torch.bfloat16, step, agree)
        assert votes == [None] and len(launches) == 1
        launches.clear()
    else:
        with pytest.raises(RuntimeError, match="route op|could not stage"):
            launch(backend, rows, x, scales, torch.bfloat16, step, agree)
        assert votes == [errors.get(failure)] and not launches  # no rank entered the kernel
    if failure == "quantize":
        del backend.quantize_input
    # The next forward: the bucket hint, its quantization, then routes of its own.
    backend.set_adaptive_launch_tokens(rows, output_dtype=torch.bfloat16)
    quantized, sf = backend.quantize_input(x)
    context = MoERunContext(
        torch.zeros(rows, 2, dtype=torch.int32), scales, quantized, sf, output_dtype=torch.bfloat16
    )
    if failure in ("route", "quantize") and not drop:
        with pytest.raises(ValueError, match="row-view identity"):
            backend.run_moe(context)
        return
    backend.run_moe(context)
    assert len(launches) == 1 and backend._handed_out_route_staging is None
    # The staging checks hold as before: routes found in the staging without a hand-out.
    bufs = launches[0]
    backend.set_adaptive_launch_tokens(rows, output_dtype=torch.bfloat16)
    quantized, sf = backend.quantize_input(x)
    staged = MoERunContext(
        bufs["topk_idx"][:rows], scales, quantized, sf, output_dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="must come from route_staging"):
        backend.run_moe(staged)


@pytest.mark.parametrize("failure", [None, 1])  # the rank whose fused output cannot be allocated
def test_a_fused_shared_expert_launch_allocates_its_output_before_the_vote(
    preparation_backend, monkeypatch, failure
):
    """Regression: with the FP8 shared expert fused, a calibration launch allocated the kernel's
    output after its vote, so a rank failing there left its peer in the kernel's exchange alone. The
    output is allocated in the voted host part now, and the launch writes into it."""
    import copy
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.utils import ActivationType

    tokens, empty, local = 5, torch.empty, threading.local()
    exchange, vote, votes = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5), {}
    shared = {
        f"shared_{n}": torch.zeros(1)
        for n in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf")
    }
    del preparation_backend._launch_megamoe_kernel  # the real launch, with the op replaced
    for name, value in dict(
        _shared_expert=dict(intermediate_size=64, gate_up_clamp=None),
        _shared_quantized=None,
        _prepared_shared_output=None,
        _ugpu_weight_layout="none",
        _home_slots=None,
        expert_size_per_partition=2,
        _profiling_scratch_provider_ref=None,
        _profiling_scratch_kwargs=None,
        _pending_unreduced_slot=None,
        _adaptive_route_launch=None,
        _cute_weight_cache=None,
        combine_format="bf16",
        apply_topk_in_fc1=False,
        intermediate_size_per_partition=64,
        intermediate_size_expand_ratio=2,
        act_clamp=None,
        activation_type=ActivationType.Swiglu,
        act_alpha=None,
        act_beta=None,
        **shared,
    ).items():
        setattr(preparation_backend, name, value)
    preparation_backend._build_weight_view = lambda: SimpleNamespace(
        **{
            n: torch.zeros(2, 32, dtype=torch.uint8)
            for n in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf")
        },
        fc31_alpha=torch.ones(2),
        fc2_alpha=torch.ones(2),
        fc1_norm_const=torch.ones(2),
    )
    backends = [preparation_backend, copy.deepcopy(preparation_backend)]
    events = [[], []]

    def quantize(backend):
        def quantize_input(x):
            backend._shared_quantized = (8, len(x))
            return torch.zeros(len(x), 32, dtype=torch.uint8), torch.zeros(
                len(x), 4, dtype=torch.uint8
            )

        return quantize_input

    for backend in backends:
        backend.quantize_input = quantize(backend)

    def allocate(*shape, **kwargs):  # the fused output is the only (8, 1, 64) tensor
        if tuple(shape[0] if len(shape) == 1 else shape) == (8, 1, 64):
            events[local.rank].append("allocate")
            if local.rank == failure:
                raise MemoryError("fused shared expert output")
        return empty(*shape, **kwargs)

    def kernel(**kwargs):  # the op: its runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        events[local.rank].append("kernel")
        exchange.wait()
        events[local.rank].append(kwargs["combine_output"].shape)

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    monkeypatch.setattr(mm, "get_sm_version", lambda: 100)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(op, "run_cute_dsl_megamoe_nvfp4_blackwell", kernel, raising=False)
    results = [None, None]

    def run(rank):
        local.rank = rank
        x, ids = (
            torch.zeros(tokens, 64, dtype=torch.bfloat16),
            torch.ones(tokens, 2, dtype=torch.int32),
        )
        try:
            IMPL._calibration_launch(
                backends[rank],
                tokens,
                x,
                torch.full((tokens, 2), 0.5),
                torch.bfloat16,
                lambda: ids,
                agree,
            )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            results[rank] = f"{type(error).__name__}: {error}"

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not exchange.broken, results  # no rank waited in the exchange alone
    if failure is None:
        assert results == ["ok", "ok"]
        assert events == [["allocate", "vote", "kernel", (8, 1, 64)]] * 2  # the prepared output
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["allocate", "vote"]] * 2
    assert all(backend._prepared_shared_output is None for backend in backends)


@pytest.mark.parametrize("failure", [None, 1])  # the rank whose int32 slot ids cannot be made
def test_a_calibration_launch_votes_after_run_moes_host_work_right_before_the_kernel(
    preparation_backend, monkeypatch, failure
):
    """Regression: the forced-route timer's slot ids come in the backend's slot dtype (int64 on
    SM100/103), and ``run_moe`` converted them to a new int32 tensor after the host part's vote, so a
    rank failing there left its peer in the kernel's exchange alone. Every rank now votes at the
    launch's last host step before the enqueue (the op's runner calls ``megamoe_reached_enqueue``),
    after ``run_moe``'s staging, conversions and allocations."""
    import copy
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    tokens, local = 5, threading.local()
    exchange, vote, votes = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5), {}
    events = [[], []]
    to = torch.Tensor.to

    def convert(self, *args, **kwargs):
        if self.dtype == torch.int64 and args[:1] == (torch.int32,):
            events[local.rank].append("convert")
            if local.rank == failure:
                raise MemoryError("int32 slot ids")
        return to(self, *args, **kwargs)

    def kernel(**kwargs):  # the op: its runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        events[local.rank].append("kernel")
        exchange.wait()
        return kwargs["combine_output"]

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    preparation_backend._launch_megamoe_kernel = kernel
    backends = [preparation_backend, copy.deepcopy(preparation_backend)]
    assert backends[0].slot_id_dtype == torch.int64  # SM100/103's, as LiveTimer._ids makes them
    monkeypatch.setattr(torch.Tensor, "to", convert)
    results = [None, None]

    def run(rank):
        local.rank = rank
        ids = torch.ones(tokens, 2, dtype=backends[rank].slot_id_dtype)
        try:
            IMPL._calibration_launch(
                backends[rank],
                tokens,
                torch.zeros(tokens, 64, dtype=torch.bfloat16),
                torch.full((tokens, 2), 0.5),
                torch.bfloat16,
                lambda: ids,
                agree,
            )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            results[rank] = f"{type(error).__name__}: {error}"

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not exchange.broken, results  # no rank waited in the exchange alone
    if failure is None:
        assert results == ["ok", "ok"] and events == [["convert", "vote", "kernel"]] * 2
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["convert", "vote"]] * 2


# 1: the rank whose local workspace cannot be made; "sync": rank 1's first host sync of the fence
# raises a device error of earlier work.
@pytest.mark.parametrize("failure", [None, 1, "sync"])
def test_a_fresh_workspace_pairing_votes_before_the_barrier_fence(monkeypatch, failure):
    """Regression: the first launch of a (local, shared) workspace pairing runs a barrier-reset fence,
    a host sync and WORLD barriers. A cold calibration reaches one for an eager-only bucket, the
    autotuner having evicted the local workspaces before the first capture. The fence came before
    the enqueue hook, so a rank whose local workspace could not be allocated voted its failure while
    its peer waited in the fence's barrier alone. ``Sm100MegaMoENvfp4Runner.forward`` (run here with
    the kernel, its compile and the collectives replaced) now runs every host step and the fence's
    first host sync (where a device error of earlier work surfaces), then the hook, then the fence's
    barriers and the kernel; the pairing's next launch, warmed, runs no fence."""
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    local, events, votes = threading.local(), [[], []], {}
    fence, consensus, exchange, vote = (threading.Barrier(2, timeout=5) for _ in range(4))
    workspaces = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]
    shared = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]

    def allocate(kernel, cache_key, device, latch_in_tuning_mode=True):
        events[local.rank].append("allocate")
        if local.rank == failure:
            raise MemoryError("local workspace")
        return workspaces[local.rank]

    def barrier(*args, **kwargs):  # the fence's WORLD barrier
        events[local.rank].append("fence")
        fence.wait()

    def compile_kernel(kernel, **kwargs):
        def compiled(**launch):  # the kernel's exchange
            events[local.rank].append("kernel")
            exchange.wait()

        return compiled

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    cute = SimpleNamespace(compile=compile_kernel)
    monkeypatch.setattr(op, "_get_or_alloc_local_workspace", allocate)
    monkeypatch.setattr(op, "_require_megamoe_shared_workspace", lambda *args: None)
    monkeypatch.setattr(op, "_megamoe_barrier_reset_slices", lambda kernel: (0, 8, 0, 8, "test"))
    monkeypatch.setattr(
        op, "_verify_megamoe_barrier_protocol_consensus", lambda *args, **kwargs: consensus.wait()
    )
    monkeypatch.setattr(op, "_MEGAMOE_FENCED_KEYS", set())
    monkeypatch.setattr(op, "_MEGAMOE_FENCED_KEY_WS_REFS", {})
    monkeypatch.setattr(op, "_MEGAMOE_CAPTURED_SHARED_PTRS", set())
    monkeypatch.setattr(op, "_ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE", None)
    monkeypatch.setattr(op, "_ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE", None)
    monkeypatch.setattr(op, "_MEGAMOE_RECORDING_LAUNCHES", False)
    # The real AutoTuner reads the device when it is first made.
    tuner = SimpleNamespace(is_tuning_mode=False)
    monkeypatch.setattr(op, "AutoTuner", SimpleNamespace(get=lambda: tuner))
    monkeypatch.setattr(
        op, "_cute_launch_helpers", lambda: (lambda t, *a, **k: t, None, dict, cute)
    )
    monkeypatch.setattr(op, "_to_cute_ptr_cached", lambda t, *args, **kwargs: t)
    monkeypatch.setattr(op, "_current_cu_stream", lambda: 0)
    monkeypatch.setattr(op.Sm100MegaMoENvfp4Runner, "kernel_cache", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def synchronize():
        if failure == "sync" and local.rank == 1:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    stream = SimpleNamespace(synchronize=synchronize)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: stream)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 2)
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    runners = []
    for rank in range(2):
        runner = op.Sm100MegaMoENvfp4Runner.__new__(op.Sm100MegaMoENvfp4Runner)
        runner.__dict__.update(
            ugpu_weight_layout="none",
            world_size=2,
            local_rank=rank,
            num_experts_per_rank=2,
            num_topk=2,
            hidden_size=64,
            adaptive_route_experts=0,
            shared_intermediate_size=None,
            helper_expert_count=0,
            tactic_autotune=False,
            ready_generation_from_device=False,
            _profiling_scratch=None,
            _resolve_kernel_descriptor=lambda tactic, allow_fallback: (SimpleNamespace(), tactic),
            _tactic_cache_key=lambda tactic: ("fresh pairing",),
        )
        runners.append(runner)
    tokens = 4
    inputs = [torch.zeros(tokens, 32, dtype=torch.uint8), torch.zeros(tokens, 4, dtype=torch.uint8)]
    inputs += [torch.zeros(tokens, 2, dtype=torch.int32), torch.zeros(tokens, 2)]
    inputs += [
        torch.zeros(2, 64, 32, dtype=torch.uint8),
        torch.zeros(2, 64, 4, dtype=torch.uint8),
    ] * 2
    inputs += [torch.ones(2)] * 3 + [torch.zeros(tokens, 1, 64, dtype=torch.bfloat16)]
    results = [None, None]

    def launch(rank):  # one calibration launch, voted as _calibration_launch votes it
        local.rank, voted = rank, []

        def vote_once(error):
            if not voted:
                voted.append(error)
                agree(error)

        try:
            with op.megamoe_before_enqueue(lambda: vote_once(None)):
                runners[rank].forward(
                    inputs, tactic=("t",), peer_offsets=[0, 0], shared_workspace=shared[rank]
                )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            try:
                vote_once(error)
            except Exception as agreed:  # noqa: BLE001 - the vote raises on every rank
                error = agreed
            results[rank] = f"{type(error).__name__}: {error}"

    for _ in range(1 if failure else 2):  # a fresh pairing, then (no failure) the warmed one
        threads = [threading.Thread(target=launch, args=(rank,)) for rank in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not consensus.broken and not fence.broken and not exchange.broken, (results, events)
    if failure is None:
        assert results == ["ok", "ok"]
        cold, warm = (
            ["allocate", "vote", "fence", "fence", "kernel"],
            ["allocate", "vote", "kernel"],
        )
        assert events == [cold + warm] * 2
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["allocate", "vote"]] * 2  # neither rank entered the fence


def test_the_enqueue_hook_runs_only_inside_its_scope_and_thread():
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    calls = []
    op.megamoe_reached_enqueue()  # no hook: nothing
    with op.megamoe_before_enqueue(lambda: calls.append("outer")):
        op.megamoe_reached_enqueue()
        with op.megamoe_before_enqueue(lambda: calls.append("inner")):
            op.megamoe_reached_enqueue()
        op.megamoe_reached_enqueue()
        other = threading.Thread(target=op.megamoe_reached_enqueue)  # another thread's launch
        other.start()
        other.join()
    op.megamoe_reached_enqueue()
    assert calls == ["outer", "inner", "outer"] and not op._MEGAMOE_BEFORE_ENQUEUE


def test_the_megamoe_runner_calls_the_enqueue_hook_right_before_its_kernel():
    """The hook is the launch's last host step: ``Sm100MegaMoENvfp4Runner.forward`` calls
    ``megamoe_reached_enqueue()`` right before ``self._launch_compiled(...)`` (whose body ends with
    ``compiled(**runtime_kwargs)``), after the runner build and the compile on a cache miss, with
    only the barrier-reset fence of a fresh workspace pairing (``if _fence:``, the launch's other
    collective) between them (read from the source: the op needs a GPU)."""
    import ast
    from pathlib import Path

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    tree = ast.parse(Path(op.__file__).read_text())
    runner = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "Sm100MegaMoENvfp4Runner"
    )
    forward = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    launch = next(
        n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "_launch_compiled"
    )
    assert ast.unparse(launch.body[-1]) == "compiled(**runtime_kwargs)"
    blocks = [
        getattr(node, field)
        for node in ast.walk(forward)
        for field in ("body", "orelse", "finalbody")
        if isinstance(getattr(node, field, None), list)
    ]

    def is_launch(statement: ast.stmt) -> bool:
        return ast.unparse(statement).startswith("self._launch_compiled(")

    before = [
        [ast.unparse(s).split("\n")[0] for s in block[max(i - 2, 0) : i]]
        for block in blocks
        for i, statement in enumerate(block)
        if is_launch(statement)
    ]
    assert before == [["megamoe_reached_enqueue()", "if _fence:"]]
    # The fence's barriers are its only collective, and they come after the hook.
    barriers = [
        n
        for n in ast.walk(forward)
        if isinstance(n, ast.Call) and ast.unparse(n) == "_dist.barrier()"
    ]
    fence = next(b[i - 1] for b in blocks for i, s in enumerate(b) if is_launch(s))
    assert len(barriers) == 2 and all(b in list(ast.walk(fence)) for b in barriers)


_GLM_SM107 = (
    "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"
)


def _glm_sm107_moe(*names):
    """The GLM-5.2 SM107 MoE modules, or a skip where the op or the target is absent."""
    from tensorrt_llm._torch.modeling_v2._native import NoTarget
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as shared

    if not shared.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip("the MegaMoE CuteDSL op is not available")
    try:
        return [importlib.import_module(f"{_GLM_SM107}.ops.moe.{name}") for name in names]
    except NoTarget as error:
        pytest.skip(f"this installation does not carry the GLM-5.2 SM107 target: {error}")


def test_rubin_direct_launch_spends_the_quantize_input_preparation(preparation_backend):
    """Regression: a GLM-5.2 SM107 direct launch kept the output dtype and the staged-rows record
    of quantize_input, so a later launch into a bucket without a staging raised at its check."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    (megamoe,) = _glm_sm107_moe("megamoe")
    backend = preparation_backend
    backend.__class__ = megamoe.RubinMegaMoE
    backend._pending_direct_stage = backend._deferred_topk_tokens = None
    backend._launch_defer, backend._maxt_buckets = False, (4, 8, 16)
    backend.set_adaptive_launch_tokens(None)  # a forward that set neither the hint nor a dtype
    cpu = torch.device("cpu")
    backend._acquire_buffers(
        top_k=2, hidden=64, device=cpu, output_dtype=torch.bfloat16, launch_max_T=16
    )
    x, ids, weights = torch.zeros(3, 64).bfloat16(), torch.zeros(3, 2).int(), torch.ones(3, 2)

    def launch(quantized, sf):
        context = MoERunContext(ids, weights, quantized, sf, output_dtype=torch.bfloat16)
        backend.run_moe(context)

    for _ in range(2):  # direct decodes, in RubinFusedCommScheduler's order
        rows = torch.zeros(8, 32, dtype=torch.uint8), torch.zeros(8, 4, dtype=torch.uint8)
        stage = megamoe.DirectStage(8, 3, ids, weights, *rows)
        quantized = backend.quantize_input_into(x, stage)
        backend.set_adaptive_launch_tokens(8)
        launch(*quantized)
    backend.set_adaptive_launch_tokens(4, output_dtype=torch.bfloat16)  # a bucket never launched
    launch(*backend.quantize_input(x))


def test_rubin_glm_buckets_read_the_kernel_properties_by_name(monkeypatch):
    """Regression: GLM-5.2 SM107 multi-rank init failed unpacking the kernel-properties record."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as shared
    from tensorrt_llm._torch.utils import ActivationType

    runner, megamoe = _glm_sm107_moe("megamoe_runner", "megamoe")

    class GenerationPhaseRunner:
        def __init__(self, local_rank, output_dtype, **kwargs):
            self.max_tokens_per_rank = kwargs["max_tokens_per_rank"]

        def unique_id(self):
            return "generation-phase"

        def _default_tactic(self, num_tokens):
            return None

        def _resolve_kernel_descriptor(self, tactic, allow_fallback):
            return SimpleNamespace(get_workspace_sizes=lambda: (0, 2048)), None

    generic = shared.MegaMoeKernelProperties(4096, False, True)
    monkeypatch.setattr(
        shared, "query_megamoe_kernel_properties", lambda **kw: generic, raising=False
    )
    monkeypatch.setattr(runner, "RubinMegaMoERunner", GenerationPhaseRunner)
    providers = []
    monkeypatch.setattr(
        shared,
        "get_megamoe_symm_provider",
        lambda **kw: providers.append(kw["shared_workspace_bytes"]) or object(),
        raising=False,
    )
    ladder = (32, 64, 128, 192, 256, 1024, 4096)
    backend = SimpleNamespace(
        _ep_pg=object(),
        routing_method=SimpleNamespace(experts_per_token=8),
        _maxt_buckets=ladder,
        _profiling_scratch_provider_ref=None,
        _launch_buffers={},
        ep_size=16,
        ep_rank=0,
        compute_slot_count=16,
        hidden_size=6144,
        intermediate_size_per_partition=2048,
        expand_intermediate_size_per_partition=4096,
        apply_topk_in_fc1=True,
        act_clamp=None,
        activation_type=ActivationType.Swiglu,
        act_alpha=None,
        act_beta=None,
        _use_in_kernel_fc2_reduce=lambda max_T: False,
        combine_format="bf16",
        _genphase_direct_input_buckets=set(),
        _padding_drop_buckets=set(),
        dtype=torch.bfloat16,
        _symm_providers={},
        tactic_autotune=False,
    )
    megamoe.RubinMegaMoE._alloc_symm_provider(backend)
    generation_phase = set(runner.GEN_TOKEN_BUCKETS) & set(ladder)
    assert backend._genphase_direct_input_buckets == generation_phase
    assert backend._padding_drop_buckets == set(ladder) - generation_phase
    assert providers == [2048 if bucket in generation_phase else 4096 for bucket in ladder]
    for bucket in (64, 256):
        properties = runner.query_rubin_kernel_properties(max_tokens_per_rank=bucket)
        assert isinstance(properties, shared.MegaMoeKernelProperties)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("bucket", [32, 64, 128, 192])
def test_rubin_generation_buckets_issue_before_launch_before_the_kernel(
    preparation_backend, monkeypatch, bucket, direct
):
    """Regression: GLM-5.2 SM107's generation-bucket launches dropped MoERunContext.before_launch,
    so under online EPLB the kernel could run alongside the statistic allreduce and hang."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    runner, megamoe = _glm_sm107_moe("megamoe_runner", "megamoe")
    assert bucket in runner.GEN_TOKEN_BUCKETS
    backend = preparation_backend
    backend.__class__ = megamoe.RubinMegaMoE
    del backend._launch_megamoe_kernel  # the generation-bucket launch, down to the runner
    backend._pending_direct_stage = backend._deferred_topk_tokens = None
    backend._launch_defer = False
    backend._maxt_buckets, backend.max_num_tokens = (32, 64, 128, 192), 192
    backend._symm_providers = {b: SimpleNamespace(cute_views=None) for b in backend._maxt_buckets}
    backend._use_in_kernel_fc2_reduce = lambda max_T: False
    backend._cute_weight_cache = None
    # compute_slot_count and expand_intermediate_size_per_partition derive from these.
    for name, value in dict(
        expert_size_per_partition=4,
        intermediate_size_per_partition=32,
        intermediate_size_expand_ratio=2,
        apply_topk_in_fc1=True,
        act_clamp=None,
        combine_format="bf16",
    ).items():
        setattr(backend, name, value)
    weights = SimpleNamespace(
        **{name: torch.zeros(1, dtype=torch.uint8) for name in ("fc1_weight", "fc2_weight")},
        **{name: torch.zeros(1, dtype=torch.uint8) for name in ("fc1_weight_sf", "fc2_weight_sf")},
        fc31_alpha=None,
        fc2_alpha=None,
        fc1_norm_const=None,
    )
    backend._build_weight_view = lambda: weights
    trace = []
    monkeypatch.setattr(megamoe, "get_rubin_runner", lambda **kw: object())
    monkeypatch.setattr(megamoe, "run_rubin_megamoe", lambda *a, **kw: trace.append("launch"))
    rows = 3
    x = torch.zeros(rows, 64).bfloat16()
    ids, weights_in = torch.zeros(rows, 2).int(), torch.ones(rows, 2)
    if direct:  # RubinFusedCommScheduler's order: quantize into the stage, then the bucket hint
        backend.set_adaptive_launch_tokens(None)
        activation = torch.zeros(bucket, 32, dtype=torch.uint8)
        stage = megamoe.DirectStage(
            bucket, rows, ids, weights_in, activation, torch.zeros(bucket, 4, dtype=torch.uint8)
        )
        quantized, sf = backend.quantize_input_into(x, stage)
        backend.set_adaptive_launch_tokens(bucket)
    else:
        backend.set_adaptive_launch_tokens(bucket, output_dtype=torch.bfloat16)
        quantized, sf = backend.quantize_input(x)
    context = MoERunContext(
        ids,
        weights_in,
        quantized,
        sf,
        output_dtype=torch.bfloat16,
        before_launch=lambda: trace.append("wait"),
    )
    backend.run_moe(context)
    assert trace == ["wait", "launch"]
