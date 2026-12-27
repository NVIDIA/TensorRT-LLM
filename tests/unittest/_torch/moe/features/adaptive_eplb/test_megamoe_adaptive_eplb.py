# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE adaptive EPLB execution and staged routing."""

from contextlib import nullcontext
from types import SimpleNamespace

import pynvml
import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe import moe_scheduler as ms
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer as balancer_module
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLayerLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import TimeModel
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import LayerBlockLayout, SlotPlane
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm
from tensorrt_llm._torch.moe.kernels.megamoe_scheduler.sami.geometry import BundleLayout

pytestmark = pytest.mark.cpu_only

IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.mark.parametrize("fail,expected", [(0, [1, 2, 3]), (1, [0]), (2, [1, 2]), (3, [1, 2, 0])])
def test_megamoe_collective_profile(fail: int, expected: list[int]) -> None:
    from tensorrt_llm._torch.autotuner import AutoTuner, _CollectiveReplayError

    votes = []

    def gather(stage: int) -> list[int]:
        votes.append(stage)
        return [stage, 0 if fail == stage == 2 else stage]

    error = _CollectiveReplayError if fail == 2 else RuntimeError
    with pytest.raises(error) if fail else nullcontext():
        with AutoTuner._collective_profile(gather) as checkpoint:
            if fail == 1:
                raise MemoryError
            checkpoint(1)
            checkpoint(2)
            if fail == 3:
                raise MemoryError
    assert votes == expected


@pytest.mark.parametrize("graph", [False, True])
def test_megamoe_submission_timeout_stops_profiling(monkeypatch, graph):
    from tensorrt_llm._torch.autotuner import AutoTuner, TuningConfig, _CollectiveReplayError
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    if not graph and not op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip(str(op.MEGAMOE_OP_UNAVAILABLE_REASON))
    # Avoid the profiling cache's CUDA queries and share this tuner with the eager runner.
    tuner = object.__new__(AutoTuner)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    attempts = []

    def gather(code):
        if code == (2 if graph else 1):
            raise TimeoutError("injected submission timeout")
        return [code]

    def forward(inputs, profile_vote):
        profile_vote("enqueue")

    runner = SimpleNamespace(forward=forward, get_valid_tactics=lambda *_: [1, 2])

    def profile(tactic, **kwargs):
        attempts.append(tactic)
        if graph:
            with tuner._collective_profile(gather) as checkpoint:
                checkpoint(1)
                checkpoint(2)
        else:
            op.Sm100MegaMoENvfp4Runner.__call__(runner, [], coordinate=True)

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    monkeypatch.setattr(tuner, "profile_votes", gather)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("unsafe wait"))
    with pytest.raises(_CollectiveReplayError) as exc:
        tuner._profile_runners_impl("test", [runner], [], None, TuningConfig(), deal=False)
    assert isinstance(exc.value.__cause__, TimeoutError) and attempts == [1]


@pytest.mark.parametrize("world", [8, 16])
def test_megamoe_reserves_both_helper_layouts(monkeypatch: pytest.MonkeyPatch, world: int) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    def probe(
        *, num_experts_per_rank: int, helper_expert_count: int = 0, **kwargs
    ) -> op.MegaMoeKernelProperties:
        assert num_experts_per_rank == 384 // world + 1
        size = 2048 if bool(helper_expert_count) == (world == 16) else 1024
        return op.MegaMoeKernelProperties(
            shared_workspace_bytes=size, supports_direct_inputs=False, masks_invalid_routes=False
        )

    layer = _sizing_backend(monkeypatch, home_only=False)
    monkeypatch.setattr(op, "query_megamoe_kernel_properties", probe)
    layer.ep_size = world
    layer.expert_size_per_partition = 384 // world
    layer.compute_slot_count = layer.expert_size_per_partition + 1
    layer.apply_topk_in_fc1 = True
    layer.intermediate_size_per_partition = 2304
    layer.expand_intermediate_size_per_partition = 4608
    layer.act_clamp = layer.activation_type = None
    layer._use_in_kernel_fc2_reduce = lambda _: False
    kernel = layer._bind_kernel(256, layer.compute_slot_count)
    assert kernel.properties.shared_workspace_bytes == 2048
    monkeypatch.setattr(mm, "get_sm_version", lambda: 103)
    flash = IMPL._resolve_maxt_buckets(4096, flash_decode=True)
    assert flash == [64, 96, 128, 192, 256, 512, 1024, 4096]
    assert IMPL._resolve_maxt_buckets(4096) == [256, 1024, 4096]


def test_clock_uses_the_visible_devices_uuid(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid="GPU-B")
    )
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", {"GPU-B": 1}.__getitem__)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMaxClockInfo", lambda h, clock: [1200, 2400][h])
    assert IMPL.max_sm_clock_mhz() == 2400


def test_slot_weight_planes_are_the_quant_methods_live_planes():
    bundle = BundleLayout.create(hidden=512, intermediate=256)
    slots = 4
    params = {}
    for plane in bundle.planes:
        shape, stride, dtype_name, _, _ = plane.storage_metadata(slots)
        params[plane.name] = torch.empty_strided(shape, stride, dtype=getattr(torch, dtype_name))
    backend = SimpleNamespace(
        quant_method=SimpleNamespace(live_weight_plane_spec=lambda module: bundle),
        compute_slot_count=slots,
        layer_idx=3,
        get_parameter=params.__getitem__,
    )
    declared = IMPL.slot_weight_planes(backend)
    assert [name for name, _ in declared] == [plane.name for plane in bundle.planes]
    planes = []
    for name, alignment in declared:
        param = params[name]
        shape, stride = tuple(param.shape), tuple(param.stride())
        planes.append(SlotPlane(name, shape, stride, param.dtype, alignment))
    assert [plane.slot_bytes for plane in planes] == [plane.nbytes for plane in bundle.planes]
    layout = LayerBlockLayout(planes, slots)
    assert all(layout.offsets[plane.name] % plane.alignment == 0 for plane in planes)
    first = bundle.planes[0].name
    shape, stride, dtype_name, _, _ = bundle.planes[0].storage_metadata(slots)
    assert dtype_name == "uint8"
    # The wrong shape, then the right shape and stride as int8.
    for param in (
        torch.empty(1, dtype=torch.uint8),
        torch.empty_strided(shape, stride, dtype=torch.int8),
    ):
        params[first] = param
        with pytest.raises(ValueError, match=f"plane {first!r}"):
            IMPL.slot_weight_planes(backend)


def test_weights_stop_being_movable_once_the_kernel_holds_views():
    backend = SimpleNamespace(_cute_weight_cache={}, layer_idx=5)
    IMPL.check_weights_movable(backend)
    backend._cute_weight_cache["views"] = object()
    with pytest.raises(RuntimeError, match="MoE layer 5 has launched its kernel"):
        IMPL.check_weights_movable(backend)


def test_decode_time_model_streams_the_expert_bytes_and_prices_the_row_flops():
    bandwidth, peak = 8.0e12, 15.0e15  # any rates: a calibration gives them
    hidden, expand, inner = 7168, 6144, 3072
    backend = SimpleNamespace(
        hidden_size=hidden,
        expand_intermediate_size_per_partition=expand,
        intermediate_size_per_partition=inner,
    )
    model = TimeModel(**IMPL.decode_time_model(backend, 37158924, (bandwidth, peak), tile_rows=256))
    # A slot with rows streams its expert once; a row costs its FC1 and FC2 FLOPs at the peak.
    assert model.per_active_slot_us == pytest.approx(37158924 / bandwidth * 1e6)
    row_us = 2 * hidden * (expand + inner) / peak * 1e6
    assert model.per_row_us == pytest.approx(row_us)
    # A tile is 256 rows; every extra tile of the busiest slot costs half a tile more.
    assert model.tile_rows == 256 and model.per_extra_tile_us == pytest.approx(256 * row_us)
    assert model.hot_slot_extra_tile_us == pytest.approx(128 * row_us)
    assert model.scale == 1.0  # the calibration's, per bucket


def test_a_calibration_prices_any_gpu_and_its_identity_resolves_tactics_without_a_launch(
    monkeypatch,
):
    def ladder(tokens):  # as the backend's: the smallest bucket that holds them, none past the top
        if tokens > 4096:
            raise RuntimeError("exceeds the top adaptive bucket")
        return next(bucket for bucket in (256, 1024, 4096) if bucket >= tokens)

    backend = SimpleNamespace(
        hidden_size=64,
        expand_intermediate_size_per_partition=64,
        intermediate_size_per_partition=32,
        _select_launch_max_tokens=ladder,
        _maxt_buckets=[256, 1024, 4096],
        _bucket_tactics={},
        _use_in_kernel_fc2_reduce=lambda max_tokens: False,
        apply_topk_in_fc1=False,
        combine_format="16e2m1xbf16",
        tactic_autotune=False,
        routing_method=SimpleNamespace(experts_per_token=6),
        ep_size=4,
        compute_slot_count=8,
        num_experts=6,
        _shared_expert=None,
    )
    backend._decode_launch_hint = lambda tokens: IMPL._decode_launch_hint(backend, tokens)
    backend._decode_tactic = lambda tokens: IMPL._decode_tactic(backend, tokens)
    monkeypatch.setattr(mm, "get_sm_version", lambda: 103)
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    # Without a sizing record, the fallback uses the live token count.
    small = repr(op._unpack_tactic(op._MEGAMOE_QUANTIZED_COMBINE_TACTIC))
    bulk = repr(op._unpack_tactic(op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC))
    threshold = op._MEGAMOE_NVFP4_COMBINE_BULK_MIN_TOKENS
    assert 1024 < threshold <= 4096
    tokens = [32, 1024, threshold - 1, threshold]
    identity = IMPL.decode_calibration_identity(backend, tokens)
    assert identity["tactics"] == dict(zip(map(str, tokens), (small, small, small, bulk)))
    assert (identity["num_experts"], identity["expand_intermediate_size"]) == (6, 64)  # geometry
    assert identity["top_k"] == 6
    assert identity["launch_buckets"] == dict(zip(map(str, tokens), (256, 1024, 4096, 4096)))
    assert identity["launch_ladder"] == [256, 1024, 4096]  # the kernel of a launch of any size
    # The fused FP8 shared expert is another kernel: another identity, so another cache file.
    backend._shared_expert = dict(intermediate_size=128, gate_up_clamp=None)
    fused = IMPL.decode_calibration_identity(backend, tokens)
    assert fused == dict(identity, shared_expert=[128, None]) and identity["shared_expert"] is None
    backend._shared_expert = None
    # No launch takes more tokens than the top bucket: such a bucket has no tactic.
    assert list(IMPL.decode_calibration_identity(backend, [32, 8192])["tactics"]) == ["32"]
    # A sized bucket uses its resolved kernel across the bulk threshold.
    backend._bucket_tactics[4096] = op._unpack_tactic(op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC)
    assert IMPL.decode_calibration_identity(backend, [threshold - 1])["tactics"] == {
        str(threshold - 1): bulk
    }
    backend._bucket_tactics[256] = op.default_megamoe_tactic(256)
    sized = IMPL.decode_calibration_identity(backend, [32])
    assert sized["tile_rows"] == {"32": 128}
    assert sized["tactics"] == {"32": repr(backend._bucket_tactics[256])}
    # Autotuned, a bucket takes the tactic its last launch ran (the autotuner's choice), tile and
    # all; before any launch it has none.
    backend.tactic_autotune = True
    identity = IMPL.decode_calibration_identity(backend, [32])
    assert (identity["tactics"], identity["tile_rows"]) == ({"32": "autotune"}, {"32": None})
    key = op.megamoe_launch_key(4, 6, 8, 64, 32, 256, "16e2m1xbf16")
    tuned = op._unpack_tactic(op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC)
    monkeypatch.setitem(op._MEGAMOE_LAUNCHED_TACTICS, key, tuned)
    identity = IMPL.decode_calibration_identity(backend, [32])
    assert (identity["tactics"], identity["tile_rows"]) == (
        {"32": bulk},
        {"32": tuned[0][1] * tuned[1][1]},
    )
    # The SM107 plain-TMA SF transport (MEGAMOE_GENPHASE_SF_PLAIN_TRANSPORT=1) is another kernel of
    # the EP32 buckets whose SF plane reaches 4 MiB (hidden 7168: 448 B a row, so 1024 and 4096, not
    # 256): the identity names them, and only then, so EP16 and runs without it keep their fit.
    monkeypatch.setattr(mm, "get_sm_version", lambda: 107)
    monkeypatch.delenv(op._SM107_GENPHASE_SF_PLAIN_ENV_VAR, raising=False)
    backend.hidden_size, backend.ep_size, backend._decode_tactic = 7168, 32, lambda tokens: None
    tagged = IMPL.decode_calibration_identity(backend, tokens)
    assert "sf_plain_transport" not in tagged
    monkeypatch.setenv(op._SM107_GENPHASE_SF_PLAIN_ENV_VAR, "1")
    plain = IMPL.decode_calibration_identity(backend, tokens)
    assert plain == dict(tagged, sf_plain_transport=[1024, 4096])
    backend.ep_size = 16
    assert IMPL.decode_calibration_identity(backend, tokens) == tagged


@pytest.mark.parametrize(
    "tactic_name, bucket, rows",
    [
        # SM107 generation-phase defaults: an N128 MMA tile on a (4, 1) cluster takes 128 token rows,
        # not the 256 weight rows of its M.
        ("_SM107_GENPHASE_TACTICS", 128, 128),
        ("_SM107_GENPHASE_TACTICS", 512, 128),
        ("_SM107_GENPHASE_TACTICS", 1024, 256),
    ],
)
def test_the_token_tile_is_the_mma_n_times_the_cluster_n(tactic_name, bucket, rows):
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    tactic = op._unpack_tactic(getattr(op, tactic_name)[bucket])
    assert op.megamoe_token_tile_rows(tactic) == rows == tactic[0][1] * tactic[1][1]


def test_kimi_k31_buckets_take_their_tuned_token_tiles():
    """Kimi K3.1 EP16 (the replica-slot geometry resolves to the home tactic): bucket 512 runs the N256
    tactic (256 token rows), bucket 128 the generation-phase N128 default (128 token rows)."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    for bucket, rows in ((512, 256), (128, 128)):
        key = op._sm107_kimi_k3_problem_key(16, bucket, 60)
        tactic = op._sm107_genphase_shape_tactic(key) or op._SM107_GENPHASE_TACTICS[bucket]
        assert op.megamoe_token_tile_rows(op._unpack_tactic(tactic)) == rows


def test_an_adaptive_route_launch_builds_its_dsl_scalars_once():
    """An adaptive route launch's DSL scalars are made once per value, not per launch: a layer
    launches with the same device addresses and few row counts."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    first = op._adaptive_route_scalar(float, 1 << 40)  # float() makes a new object on every call
    assert op._adaptive_route_scalar(float, 1 << 40) is first and first == float(1 << 40)
    assert op._adaptive_route_scalar(float, 8) == 8.0


def test_an_adaptive_route_launch_checks_its_buffers_and_keeps_only_their_addresses():
    """The op checks the route's buffers before the router reads them by address (a table of
    ``2 E + 2 S`` entries, S with the helper slots; E statistics; one word each), and the runner
    keeps their addresses: a cached runner holds no balancer storage after its last launch."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    experts, slots, cpu = 4, 6, torch.device("cpu")

    def buffers(**change):
        tensors = dict(
            tables=torch.zeros(2 * experts + 2 * slots, dtype=torch.int32),
            stats=torch.zeros(experts),
            forwards=torch.zeros(1, dtype=torch.int64),
            stats_enabled=torch.zeros(1, dtype=torch.int32),
            live_word=torch.zeros(1, dtype=torch.int32),
        )
        tensors.update(change)
        return tuple(tensors[name] for name in op._ADAPTIVE_ROUTE_BUFFERS)

    good = buffers()
    addresses = op._adaptive_route_addresses(good, experts, slots, cpu)
    assert addresses == tuple(t.data_ptr() for t in good)
    assert all(type(address) is int for address in addresses)
    for name, tensor in (
        ("tables", torch.zeros(2 * experts + 2 * (slots - 1), dtype=torch.int32)),
        ("stats", torch.zeros(experts, dtype=torch.float64)),
        ("forwards", torch.zeros(2, dtype=torch.int64)),
        ("tables", torch.zeros(4 * experts + 4 * slots, dtype=torch.int32)[::2]),  # strided
        ("stats_enabled", torch.zeros(1, dtype=torch.int64)),
        ("live_word", torch.zeros(1, dtype=torch.int32, device="meta")),
    ):
        with pytest.raises(ValueError, match=f"adaptive_route_{name} must be"):
            op._adaptive_route_addresses(buffers(**{name: tensor}), experts, slots, cpu)
    with pytest.raises(ValueError, match="every adaptive_route_"):
        op._adaptive_route_addresses(buffers(stats=None), experts, slots, cpu)


def test_the_launches_note_their_tactics_only_while_the_backend_asks(monkeypatch):
    """The balancer has the backend note the launches' tactics while a calibration waits for them:
    a fresh record from the start, kept for the reader after the stop. Off, a launch notes nothing."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    monkeypatch.setattr(op, "_MEGAMOE_LAUNCHED_TACTICS", {"stale": (1,)})
    monkeypatch.setattr(op, "_MEGAMOE_RECORDING_LAUNCHES", False)
    IMPL.record_decode_launches(SimpleNamespace(), True)
    assert op._MEGAMOE_RECORDING_LAUNCHES and op._MEGAMOE_LAUNCHED_TACTICS == {}
    op._MEGAMOE_LAUNCHED_TACTICS["key"] = (2,)
    IMPL.record_decode_launches(SimpleNamespace(), False)
    assert not op._MEGAMOE_RECORDING_LAUNCHES and op._MEGAMOE_LAUNCHED_TACTICS == {"key": (2,)}


def test_only_a_bucket_whose_kernel_has_the_adaptive_route_maps_routes_in_its_router(monkeypatch):
    """A bucket whose kernel has no adaptive route in its dispatch router (an SM107 generic
    bucket on the dedup combine, for one): its adaptive layers route through the adaptive EPLB
    route op, with a log line naming the bucket."""
    logged = []
    monkeypatch.setattr(mm, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(mm, "get_sm_version", lambda: 107)
    monkeypatch.setattr(mm.logger, "info_once", lambda *msg, key: logged.append((msg, key)))
    backend = SimpleNamespace(
        _genphase_direct_input_buckets=set(),
        _padding_drop_buckets=set(),
        _adaptive_router_buckets=set(),
        _bucket_tactics={},
        layer_load_balancer=SimpleNamespace(router_route=object()),
        _slot_of_expert=None,
        _route_quant_fuses=lambda: True,
        _router_launch_max_tokens=lambda num_tokens: 2048,
    )
    for bucket, has_route in ((2048, False), (4096, True)):
        properties = SimpleNamespace(
            supports_direct_inputs=False,
            masks_invalid_routes=True,
            routes_adaptive=has_route,
            resolved_tactic=None,
        )
        IMPL._record_bucket_kernel(backend, bucket, properties)
    assert backend._adaptive_router_buckets == {4096}
    assert backend._padding_drop_buckets == {2048, 4096}
    assert [key for _, key in logged] == [("megamoe_no_adaptive_router", 2048)]
    assert "SM107 kernel of bucket 2048 has no adaptive route" in logged[0][0][0]
    assert not IMPL.routes_adaptive_in_router(backend, 8)
    backend._router_launch_max_tokens = lambda num_tokens: 4096
    assert IMPL.routes_adaptive_in_router(backend, 8)


def test_a_route_without_a_staging_gets_the_live_row_word_of_the_next_launch(monkeypatch):
    """With no staging to route into (``MEGAMOE_TACTIC_AUTOTUNE=1``, say), the balancer's route op
    still gets the forward's live-row word where the next launch's bucket drops the rows of padding
    requests, so its statistics count the rows the kernel computes."""
    word = torch.tensor([(8 << 16) | 5], dtype=torch.int32)  # 5 of 8 requests live
    monkeypatch.setattr(mm.live_rows, "current_word", lambda device: word)
    backend = SimpleNamespace(
        _maxt_buckets=[16, 64],
        tactic_autotune=False,
        _active_launch_max_tokens=8,
        _padding_drop_buckets={16},
    )
    backend._select_launch_max_tokens = IMPL._select_launch_max_tokens.__get__(backend)
    cpu = torch.device("cpu")
    assert IMPL.route_live_row_word(backend, 8, cpu) is word
    # Rows past the bucket, or a bucket whose kernel computes every row: every row counts.
    assert IMPL.route_live_row_word(backend, 17, cpu) is None
    backend._padding_drop_buckets = {64}
    assert IMPL.route_live_row_word(backend, 8, cpu) is None


def test_home_slots_launch_the_kernel_and_weights_of_a_layer_without_a_balancer():
    """A layer whose balancer is off launches as without one: the kernel of the experts per rank,
    its bucket properties, and leading views (no copy) of the weight tensors, whose leading axis
    is the slot: the home slots."""
    backend = SimpleNamespace(
        num_experts=8,
        ep_size=2,
        expert_size_per_partition=6,
        layer_load_balancer=None,
        _home_slots=IMPL._home_slots,  # the class default a subclass without __init__ reads
        _maxt_buckets=[256, 1024],
        _genphase_direct_input_buckets={256},
        _padding_drop_buckets={256},
        _adaptive_router_buckets={256},
        _bucket_tactics={256: ("replica",)},
    )
    slot_count = lambda: IMPL.compute_slot_count.fget(backend)  # noqa: E731
    assert slot_count() == 6

    def bind_kernel(max_T: int, slots: int) -> SimpleNamespace:
        big = max_T > 256
        properties = SimpleNamespace(
            supports_direct_inputs=big,
            masks_invalid_routes=big,
            routes_adaptive=False,
            resolved_tactic=("home",) if big else None,
        )
        return SimpleNamespace(properties=properties, slots=slots)

    backend._bind_kernel = bind_kernel
    backend._record_bucket_kernel = lambda max_T, p: IMPL._record_bucket_kernel(backend, max_T, p)
    IMPL.serve_home_slots(backend)
    assert slot_count() == 4
    assert {t: k.slots for t, k in backend._fixed_kernels.items()} == {256: 4, 1024: 4}
    assert backend._genphase_direct_input_buckets == backend._padding_drop_buckets == {1024}
    assert backend._bucket_tactics == {1024: ("home",)}
    assert not backend._adaptive_router_buckets
    names = ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf")
    names += ("fc31_alpha", "fc2_alpha", "fc1_norm_const")
    for name in names:
        setattr(backend, name, torch.arange(6 * 3).view(6, 3))
    view = IMPL._build_weight_view(backend)
    for name in names:
        tensor = getattr(view, name.removeprefix("mega_"))
        full = getattr(backend, name)
        assert tensor.shape[0] == 4 and tensor.data_ptr() == full.data_ptr()
        assert torch.equal(tensor, full[:4])


# trtllm's SM107 EP8 DeepSeek-V4-Pro figures (BF16 combine, 4,096-token bucket): the 48 home slots'
# default tactic combines with dedup and needs more shared workspace than the 50-slot one.
_SHARED_BYTES_4096 = {48: 472_171_392, 50: 354_732_928}


def _sizing_backend(monkeypatch, home_only: bool):
    """A 384-expert layer over 8 ranks with 50 weight slots a rank, whose adaptive balancer serves
    the 48 home slots alone when ``home_only``; providers record what they were asked for."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    provider = lambda **kwargs: SimpleNamespace(**kwargs)  # noqa: E731
    monkeypatch.setattr(op, "get_megamoe_symm_provider", provider, raising=False)

    def properties(*, max_tokens_per_rank, num_experts_per_rank, world_size, **kwargs):
        assert world_size == 8
        full_bytes = _SHARED_BYTES_4096[num_experts_per_rank]
        return SimpleNamespace(
            shared_workspace_bytes=full_bytes * max_tokens_per_rank // 4096,
            supports_direct_inputs=False,
            masks_invalid_routes=False,
            routes_adaptive=True,
            resolved_tactic=None,
        )

    monkeypatch.setattr(op, "query_megamoe_kernel_properties", properties, raising=False)
    backend = SimpleNamespace(
        _ep_pg=object(),
        routing_method=SimpleNamespace(experts_per_token=6),
        _maxt_buckets=[1024, 4096],
        num_experts=384,
        ep_size=8,
        ep_rank=1,
        compute_slot_count=50,
        expert_size_per_partition=50,
        hidden_size=7168,
        intermediate_size_per_partition=2048,
        activation_type=mm.ActivationType.Swiglu,
        act_clamp=None,
        apply_topk_in_fc1=True,
        _use_in_kernel_fc2_reduce=lambda max_T: False,
        dtype=torch.bfloat16,
        combine_format="bf16",
        _ugpu_weight_layout="none",
        layer_load_balancer=SimpleNamespace(home_slots_only=home_only, router_route=object()),
        tactic_autotune=True,
        _symm_providers={},
        _launch_buffers={},
        _home_slots=None,
        _genphase_direct_input_buckets=set(),
        _padding_drop_buckets=set(),
        _adaptive_router_buckets=set(),
        _bucket_tactics={},
    )
    backend._bind_kernel = IMPL._bind_kernel.__get__(backend)
    backend._record_bucket_kernel = lambda max_T, p: IMPL._record_bucket_kernel(backend, max_T, p)
    return backend


def test_balance_off_sizes_the_workspaces_for_the_home_kernel(monkeypatch):
    """Under balance off the layer launches only the kernel of its 48 home slots, with all 50
    weight slots allocated: its providers and the tuning scratch hold that kernel's shared
    workspace, so the home kernel's workspace guard passes at its first launch."""
    backend = _sizing_backend(monkeypatch, home_only=True)
    IMPL._alloc_symm_provider(backend)
    held = {T: p.shared_workspace_bytes for T, p in backend._symm_providers.items()}
    assert held == {1024: _SHARED_BYTES_4096[48] // 4, 4096: _SHARED_BYTES_4096[48]}
    assert backend._profiling_scratch_kwargs["shared_workspace_bytes"] == _SHARED_BYTES_4096[48]
    IMPL.serve_home_slots(backend)
    assert backend._home_slots == 48
    for t, provider in backend._symm_providers.items():
        assert provider.adaptive_route
        slots = backend._fixed_kernels[t].problem.local_experts
        assert provider.num_experts_per_rank == slots == 48


def test_balancing_keeps_the_workspaces_of_every_slot_and_refuses_a_home_kernel_they_cannot_hold(
    monkeypatch,
):
    """A balancing layer launches the kernel of every slot only: its providers stay that size (no
    memory for a kernel it does not launch). Serving the home slots on them would overrun the
    shared workspace, so serve_home_slots refuses before any launch and the layer is unchanged."""
    backend = _sizing_backend(monkeypatch, home_only=False)
    IMPL._alloc_symm_provider(backend)
    held = {T: p.shared_workspace_bytes for T, p in backend._symm_providers.items()}
    assert held == {1024: _SHARED_BYTES_4096[50] // 4, 4096: _SHARED_BYTES_4096[50]}
    with pytest.raises(RuntimeError, match="48 home slots per rank needs more shared workspace"):
        IMPL.serve_home_slots(backend)
    assert backend._home_slots is None and backend._adaptive_router_buckets == {1024, 4096}
    assert {k.problem.local_experts for k in backend._fixed_kernels.values()} == {50}


def test_an_sm107_generation_phase_bucket_takes_the_adaptive_route_in_its_kernel(monkeypatch):
    """An SM107 generation-phase bucket reads its inputs where the fused route+quant leaves them and
    its kernel maps and counts the expert ids itself: its adaptive layers skip the route op too. A
    staged bucket the fused launch cannot write still routes through it."""
    monkeypatch.setattr(mm, "IS_CUTLASS_DSL_AVAILABLE", True)
    backend = SimpleNamespace(
        _active_launch_max_tokens=128,
        tactic_autotune=False,
        _select_launch_max_tokens=lambda hint: hint,
        _genphase_direct_input_buckets={128},
        _adaptive_router_buckets=set(),
        _padding_drop_buckets=set(),
        _slot_of_expert=None,
        _replicated=False,
        # The SM103 route+quant on (sm103_lowm_route_quant): the adaptive route stays the same.
        _sm103_lowm_route_quant=True,
        _route_quant_fuses=lambda: True,
        _route_quant_bucket=lambda *args: None,
        _shared_activation_target=lambda num_tokens: None,
        _adaptive_route_launch=None,
        routing_method=SimpleNamespace(
            top_k=6, e_score_correction_bias=None, routed_scaling_factor=2.5
        ),
        fc31_input_scale=None,
    )
    for name in ("_router_launch_max_tokens", "routes_adaptive_in_router"):
        setattr(backend, name, getattr(IMPL, name).__get__(backend))
    assert backend._router_launch_max_tokens(64) == 128
    assert backend._router_launch_max_tokens(256) is None
    assert not backend.routes_adaptive_in_router(64)  # the bucket's kernel has no adaptive route
    backend._adaptive_router_buckets.add(128)
    assert backend.routes_adaptive_in_router(64) and not backend.routes_adaptive_in_router(0)

    def route_quant(*args, staged=None, slot_of_expert=None, **kwargs):
        # Expert ids, left where the kernel reads them.
        assert staged is None and slot_of_expert is None
        assert kwargs["native_sm103"] is True
        ids = torch.zeros((args[2].shape[0], 6), dtype=torch.int32)
        return ids, torch.zeros(ids.shape), args[2], args[2], None

    monkeypatch.setattr(mm, "dsv4_route_nvfp4_quant", route_quant, raising=False)
    x, logits = torch.zeros((64, 8)), torch.zeros((64, 384))
    route = ("table", "rows", "fw", "on", True)
    result = IMPL.try_fused_route_quant(backend, x, logits, adaptive_route=route)
    assert result is not None and result.routes_mapped
    assert backend._adaptive_route_launch == ("table", "rows", "fw", "on", 64, True)
    # A staged bucket the fused launch cannot write (no hint yet, say) keeps the route op.
    backend._genphase_direct_input_buckets = set()
    backend._adaptive_route_launch = None
    assert IMPL.try_fused_route_quant(backend, x, logits, adaptive_route=route) is None
    assert backend._adaptive_route_launch is None


def test_prime_ladder_warms_adaptive_router_buckets_with_zero_rows_and_distinct_key(monkeypatch):
    """``_prime_ladder`` warms both the unrouted (0-token rank or fallback) and 0-row,
    ``first=False`` adaptive-router variants on ``_adaptive_router_buckets`` (including ``live_T``'s
    complementary variant without touching its staged buffers), leaves buckets outside
    ``_adaptive_router_buckets`` unrouted, restores the live launch's route, and keys
    ``primed_ladders`` separately from a non-adaptive layer of the same geometry."""
    monkeypatch.setattr(mm, "_routes_recorded_for_priming", lambda: False)
    launches, route_calls, recorded = [], [], []

    class PrimingBackend(SimpleNamespace):
        def _launch_megamoe_kernel(self, **kw):
            route = self._adaptive_route_launch
            self._adaptive_route_launch = None
            launches.append((kw["launch_max_T"], kw["num_tokens"], kw["topk_idx"].clone(), route))

    def make_backend(*, adaptive_buckets, balancer=None, live_route=None):
        buckets = {}

        def acquire_buffers(**kw):
            max_t, k = kw["launch_max_T"], kw["top_k"]
            if max_t not in buckets:
                buckets[max_t] = SimpleNamespace(
                    activation="act",
                    activation_sf="sf",
                    topk_idx_local=torch.full((max_t, k), 42, dtype=torch.int32),
                    topk_weights=torch.full((max_t, k), 0.5, dtype=torch.float32),
                    combine_output="out",
                    shared_workspace="sw",
                    peer_offsets=[0],
                )
            return buckets[max_t]

        def stage_inputs(**kw):
            assert kw["num_tokens"] == 0 and not kw["stage_activation"]
            kw["bufs"].topk_idx_local.fill_(-1)
            kw["bufs"].topk_weights.zero_()

        backend = PrimingBackend(
            _maxt_buckets=[128, 512, 2048],
            ep_size=8,
            ep_rank=0,
            num_experts=384,
            intermediate_size_per_partition=256,
            compute_slot_count=50,
            combine_format="bf16",
            act_clamp=None,
            act_alpha=None,
            act_beta=None,
            apply_topk_in_fc1=False,
            _shared_expert=None,
            _ugpu_weight_layout="none",
            tactic_autotune=False,
            _slot_of_expert=None,
            _adaptive_router_buckets=set(adaptive_buckets),
            _adaptive_route_launch=live_route,
            layer_load_balancer=balancer,
            _acquire_buffers=acquire_buffers,
            _stage_inputs=stage_inputs,
        )

        for name in (
            "_can_prime_adaptive_route",
            "_prime_ladder",
            "_prime_adaptive_route",
            "_prime_ladder_buckets",
        ):
            setattr(backend, name, getattr(IMPL, name).__get__(backend))
        return backend, buckets

    def summary():
        assert all(n == 0 and bool((ids == -1).all()) for _, n, ids, _ in launches)
        return [(cap, n, route) for cap, n, _, route in launches]

    primed_ladders = set()
    common = dict(
        weight_view="w",
        top_k=6,
        hidden=64,
        device=torch.device("cpu"),
        output_dtype=torch.bfloat16,
        primed_ladders=primed_ladders,
    )
    plain, plain_bufs = make_backend(adaptive_buckets=())
    plain._prime_ladder(live_T=128, **common)
    assert summary() == [(512, 0, None), (2048, 0, None)] and len(primed_ladders) == 1
    assert 128 not in plain_bufs

    launches.clear()
    balancer = SimpleNamespace(
        records_routed_rows=True,
        router_route=lambda first, **kw: (
            route_calls.append((first, kw)) or ("tbl", "rows", "fw", "off", first)
        ),
        record_routed_rows=lambda ids: recorded.append(tuple(ids.shape)),
    )
    adaptive, adaptive_bufs = make_backend(
        adaptive_buckets={128, 512}, balancer=balancer, live_route=None
    )
    adaptive._prime_ladder(live_T=2048, **common)
    assert route_calls == [(False, {"records_rows": True})] and recorded == [(0, 6)]
    assert summary() == [
        (128, 0, None),
        (128, 0, ("tbl", "rows", "fw", "off", 0, False)),
        (512, 0, None),
        (512, 0, ("tbl", "rows", "fw", "off", 0, False)),
    ]
    assert 2048 not in adaptive_bufs
    assert bool((adaptive_bufs[128].topk_idx_local == -1).all())
    assert not adaptive_bufs[128].topk_weights.any()
    assert adaptive._adaptive_route_launch is None and len(primed_ladders) == 2
    adaptive._prime_ladder(live_T=2048, **common)
    assert len(launches) == 4  # adaptive_key hit

    launches.clear()
    route_calls.clear()
    live_route = ("tbl", "rows", "fw", "on", 64, True)
    handed, handed_bufs = make_backend(
        adaptive_buckets={128, 512}, balancer=balancer, live_route=live_route
    )
    handed._acquire_buffers(launch_max_T=128, top_k=6)
    handed._prime_ladder(live_T=128, **{**common, "primed_ladders": set()})
    assert route_calls == []
    assert summary() == [
        (128, 0, None),
        (512, 0, None),
        (512, 0, ("tbl", "rows", "fw", "on", 0, False)),
        (2048, 0, None),
    ]
    assert bool((handed_bufs[128].topk_idx_local == 42).all())
    assert bool((handed_bufs[128].topk_weights == 0.5).all())
    assert handed._adaptive_route_launch == live_route

    launches.clear()
    route_calls.clear()
    recorded.clear()
    empty_rank, empty_bufs = make_backend(
        adaptive_buckets={128, 512}, balancer=balancer, live_route=None
    )
    empty_rank._acquire_buffers(launch_max_T=128, top_k=6)
    empty_rank._prime_ladder(live_T=128, **{**common, "primed_ladders": set()})
    assert route_calls == [(False, {"records_rows": True})] and recorded == [(0, 6)]
    assert summary() == [
        (128, 0, ("tbl", "rows", "fw", "off", 0, False)),
        (512, 0, None),
        (512, 0, ("tbl", "rows", "fw", "off", 0, False)),
        (2048, 0, None),
    ]
    assert bool((empty_bufs[128].topk_idx_local == 42).all())
    assert bool((empty_bufs[128].topk_weights == 0.5).all())
    assert empty_rank._adaptive_route_launch is None

    # When router_route returns None (e.g. a mixed batch without records_routed_rows), the unrouted
    # ladder primes once under key and subsequent None calls hit key instead of re-priming; once
    # router_route yields a route, the adaptive variants prime and cache adaptive_key.
    launches.clear()
    route_calls.clear()
    maybe_route = [None]
    deferred_balancer = SimpleNamespace(
        records_routed_rows=False,
        router_route=lambda first: route_calls.append(first) or maybe_route[0],
    )
    deferred_ladders = set()
    deferred, _ = make_backend(
        adaptive_buckets={128, 512}, balancer=deferred_balancer, live_route=None
    )
    deferred._prime_ladder(live_T=2048, **{**common, "primed_ladders": deferred_ladders})
    assert summary() == [(128, 0, None), (512, 0, None)] and len(deferred_ladders) == 1
    deferred._prime_ladder(live_T=2048, **{**common, "primed_ladders": deferred_ladders})
    assert len(launches) == 2 and route_calls == [False, False]
    maybe_route[0] = ("tbl", "rows", "fw", "off", False)
    deferred._prime_ladder(live_T=2048, **{**common, "primed_ladders": deferred_ladders})
    assert len(launches) == 6 and len(deferred_ladders) == 2
    deferred._prime_ladder(live_T=2048, **{**common, "primed_ladders": deferred_ladders})
    assert len(launches) == 6 and len(route_calls) == 3

    # With route recording enabled (ExpertStatistic / calibrator), serving never launches the
    # adaptive router variant, so priming builds only the unrouted ladder under key.
    launches.clear()
    route_calls.clear()
    monkeypatch.setattr(mm, "_routes_recorded_for_priming", lambda: True)
    recorded_ladders = set()
    stat_backend, _ = make_backend(adaptive_buckets={128, 512}, balancer=balancer, live_route=None)
    stat_backend._prime_ladder(live_T=2048, **{**common, "primed_ladders": recorded_ladders})
    assert route_calls == [] and summary() == [(128, 0, None), (512, 0, None)]
    assert len(recorded_ladders) == 1
    stat_backend._prime_ladder(live_T=2048, **{**common, "primed_ladders": recorded_ladders})
    assert len(launches) == 2


# Staged routing


def _backend(**overrides):
    backend = SimpleNamespace(
        _slot_of_expert=None,
        _active_launch_max_tokens=8,
        tactic_autotune=False,
        _select_launch_max_tokens=lambda hint: 256,
        _adaptive_router_buckets={256},
        _route_quant_fuses=lambda: False,  # a routing the fused route+quant does not implement
        _adaptive_route_launch=None,
    )
    vars(backend).update(overrides)
    for name in (
        "_router_launch_max_tokens",
        "routes_adaptive_in_router",
        "routes_adaptive_in_router_staged",
        "set_adaptive_route_launch",
    ):
        setattr(backend, name, getattr(IMPL, name).__get__(backend))
    return backend


def test_a_bucket_with_the_adaptive_route_takes_the_ids_of_any_routing(monkeypatch):
    logged = []
    monkeypatch.setattr(mm, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(mm.logger, "info_once", lambda *msg, key: logged.append(key))
    backend = _backend()
    # The fused route+quant does not take this routing; the router takes its staged ids all the
    # same.
    assert not backend.routes_adaptive_in_router(8)
    assert backend.routes_adaptive_in_router_staged(8)
    assert logged == [("megamoe_staged_router", 256)]
    # No row, no bucket hint, tactic autotuning, a static placement: the route op, as before.
    assert not backend.routes_adaptive_in_router_staged(0)
    backend._active_launch_max_tokens = None
    assert not backend.routes_adaptive_in_router_staged(8)
    backend._active_launch_max_tokens = 8
    backend.tactic_autotune = True
    assert not backend.routes_adaptive_in_router_staged(8)
    backend.tactic_autotune = False
    backend._slot_of_expert = torch.arange(4)
    assert not backend.routes_adaptive_in_router_staged(8)
    backend._slot_of_expert = None
    # A bucket whose kernel has no adaptive route falls back to the route op, with a log line.
    backend._adaptive_router_buckets = set()
    assert not backend.routes_adaptive_in_router_staged(8)
    assert logged[-1] == ("megamoe_staged_router_fallback", 256)


def test_the_staged_launch_gets_the_arguments_of_a_fused_one():
    backend = _backend()
    backend.set_adaptive_route_launch(("table", "rows", "fw", "on", True), 8)
    assert backend._adaptive_route_launch == ("table", "rows", "fw", "on", 8, True)


def _separately_routed(balancer, router_takes, ids, weights, trace):
    """A ``FusedCommMoEScheduler`` over an adaptive layer whose routing runs apart from a fused
    route+quant, with ``balancer`` and a backend whose bucket router takes the staged ids when
    ``router_takes``; ``trace`` records what the forward calls."""

    def run_moe(ctx: MoERunContext) -> str:
        trace.append(("run_moe", ctx.token_selected_experts, ctx.route))
        if ctx.route is not None:
            trace.append(("staged", ctx.route().tolist()))
        return "out"

    backend = SimpleNamespace(
        fused_route_quant_enabled=True,
        replica_plan_fuses_route_quant=True,
        takes_router_logit_partials=lambda: False,
        routes_adaptive_in_router=lambda num_tokens: False,
        routes_adaptive_in_router_staged=lambda num_tokens: router_takes,
        set_adaptive_route_launch=lambda r, n: trace.append(("launch_route", r, n)),
        set_adaptive_launch_tokens=lambda tokens, output_dtype: trace.append(("bucket", tokens)),
        supports_fused_prepare=lambda: True,
        takes_before_launch=True,
        run_moe=run_moe,
    )
    moe = SimpleNamespace(
        apply_router_weight_on_input=False,
        mapping=SimpleNamespace(moe_ep_rank=0),
        layer_idx=3,
        num_experts=4,
        num_slots=6,
        use_dp=True,
        layer_load_balancer=balancer,
        backend=backend,
        routing_method=SimpleNamespace(apply=lambda logits, input_ids: (ids, weights)),
        _maybe_get_perfect_router_expert_ids=lambda routes: routes,
        _load_balancer_start_wait_gpu_stage=lambda first: None,
        _load_balancer_done_wait_gpu_stage=lambda first: trace.append("done_wait_gpu"),
        _load_balancer_update_statistic=lambda routes, *a, **k: trace.append("update_statistic"),
        _load_balancer_wait_for_statistic_allreduce=lambda: None,
        _load_balancer_uses_replica_plan=lambda: False,
        _load_balancer_route=lambda routes, use_dp, token_final_scales=None: (
            trace.append("route") or routes + 2
        ),
        _load_balancer_start_set_cpu_stage=lambda last: None,
        _load_balancer_done_set_cpu_stage=lambda last: None,
        _using_dynamic_load_balancer=lambda: False,
        _warmup_placement_route_counters=lambda row_offset: None,
        _load_balancer_count_warmup=lambda *args: None,
    )
    return ms.FusedCommMoEScheduler(moe)


def _forward(scheduler, rows: int = 2):
    return scheduler._forward_chunk(
        torch.zeros((rows, 8), dtype=torch.bfloat16),
        torch.zeros((rows, 4)),
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=[rows, rows],
        do_finalize=True,
    )


@pytest.mark.parametrize("router_takes", [True, False])
def test_a_separately_routed_adaptive_layer_skips_the_route_op_where_the_router_maps(
    monkeypatch, router_takes
):
    monkeypatch.setattr(ms, "_routes_recorded", lambda: False)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    trace = []
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    weights = torch.full((2, 2), 0.5)
    route = ("table", "rows", "fw", "on", True)
    balancer = SimpleNamespace(
        stages_routes=True,
        router_route=lambda first: trace.append(("router_route", first)) or route,
    )
    out = _forward(_separately_routed(balancer, router_takes, ids, weights, trace))
    assert out == "out"
    if router_takes:
        # The expert ids reach run_moe as they are; the launch's router maps and counts them.
        assert trace == [
            ("bucket", 2),
            ("router_route", True),
            "done_wait_gpu",
            ("launch_route", route, 2),
            ("run_moe", ids, None),
        ]
    else:
        # The balancer's route op maps them, deferred into run_moe's staging, as on the head.
        assert trace[:3] == [("bucket", 2), "done_wait_gpu", "update_statistic"]
        assert trace[3][0] == "run_moe" and trace[3][1] is ids and trace[3][2] is not None
        assert trace[4:] == ["route", ("staged", [[5, 3], [4, 2]])]


def test_a_separately_routed_mixed_batch_counts_its_generation_rows_through_the_scheduler(
    monkeypatch,
):
    """A batch with context requests on a generation server, through the scheduler and the real
    adaptive layer: the bucket's router maps every row without counting them (the launch's route
    points at the layer's off flag), and the scheduler's callback counts the generation rows (the
    second of two) once, as the forward's first call."""
    monkeypatch.setattr(ms, "_routes_recorded", lambda: False)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    trace = []
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    layer = make_layer((1, 2))
    out = _forward(_separately_routed(layer, True, ids, torch.full((2, 2), 0.5), trace))
    assert out == "out" and "update_statistic" not in trace and "route" not in trace
    ((_, route, rows),) = [t for t in trace if isinstance(t, tuple) and t[0] == "launch_route"]
    assert rows == 2 and route[3] is layer._off  # mapped, not counted, by the router
    ((counted, first),) = layer.statistics.recorded
    assert first is True and torch.equal(counted, ids[1:2])


def test_replayed_slots_reach_the_launch_with_the_gate_weights(monkeypatch):
    """A recorder that may replace the slots (the layer-wise calibrator replaying, expert
    statistics) gets them outside the launch bucket: the route op is given no gate weights to stage
    beside them, and run_moe gets the replayed slots with the original gate weights, which it
    stages together."""
    monkeypatch.setattr(ms, "_routes_recorded", lambda: True)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    weights = torch.full((2, 2), 0.5)  # contiguous float32: a route op could stage them
    live = torch.tensor([[5, 1], [2, 4]], dtype=torch.int32)
    replay = torch.tensor([[0, 4], [5, 3]], dtype=torch.int32)  # not the live slots
    staged_weights, recorded, launches = [], [], []
    monkeypatch.setattr(
        ms, "_record_routes", lambda moe, routes, num_slots: recorded.append(routes) or replay
    )
    backend = SimpleNamespace(
        fused_route_quant_enabled=True,
        replica_plan_fuses_route_quant=True,
        takes_router_logit_partials=lambda: False,
        routes_adaptive_in_router=lambda num_tokens: True,
        routes_adaptive_in_router_staged=lambda num_tokens: True,
        set_adaptive_launch_tokens=lambda tokens, output_dtype: None,
        supports_fused_prepare=lambda: True,
        takes_before_launch=True,
        run_moe=lambda ctx: launches.append(ctx) or "out",
    )
    moe = SimpleNamespace(
        apply_router_weight_on_input=False,
        mapping=SimpleNamespace(moe_ep_rank=0),
        layer_idx=3,
        num_experts=4,
        num_slots=6,
        use_dp=True,
        layer_load_balancer=SimpleNamespace(stages_routes=True, router_route=lambda first: None),
        backend=backend,
        routing_method=SimpleNamespace(apply=lambda logits, input_ids: (ids, weights)),
        _maybe_get_perfect_router_expert_ids=lambda routes: routes,
        _load_balancer_start_wait_gpu_stage=lambda first: None,
        _load_balancer_done_wait_gpu_stage=lambda first: None,
        _load_balancer_update_statistic=lambda routes, *a, **k: None,
        _load_balancer_wait_for_statistic_allreduce=lambda: None,
        _load_balancer_uses_replica_plan=lambda: False,
        _load_balancer_route=lambda routes, use_dp, token_final_scales=None: (
            staged_weights.append(token_final_scales) or live
        ),
        _load_balancer_start_set_cpu_stage=lambda last: None,
        _load_balancer_done_set_cpu_stage=lambda last: None,
        _using_dynamic_load_balancer=lambda: False,
        _warmup_placement_route_counters=lambda row_offset: None,
        _load_balancer_count_warmup=lambda *args: None,
    )
    out = ms.FusedCommMoEScheduler(moe)._forward_chunk(
        torch.zeros((2, 8), dtype=torch.bfloat16),
        torch.zeros((2, 4)),
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=[2, 2],
        do_finalize=True,
    )
    assert out == "out" and staged_weights == [None]
    assert len(recorded) == 1 and recorded[0] is live
    (ctx,) = launches
    assert ctx.token_selected_experts is replay and ctx.token_final_scales is weights
    assert ctx.route is None  # routed here, not deferred into the launch's staging


def _priming_backend(trace, route, fail_at=None):
    """A backend whose priming launches record the route that is handed to the next launch."""
    backend = SimpleNamespace(
        _maxt_buckets=[8, 16, 32],
        _parent_graph_bucket=16,
        ep_size=1,
        ep_rank=0,
        tactic_autotune=False,
        _slot_of_expert=None,
        _adaptive_router_buckets=set(),
        layer_load_balancer=None,
        _adaptive_route_launch=route,
        _acquire_buffers=lambda **kwargs: SimpleNamespace(
            topk_idx_local=torch.zeros((0, 2), dtype=torch.int32),
            topk_weights=torch.zeros((0, 2)),
            activation=None,
            activation_sf=None,
            combine_output=None,
            shared_workspace=None,
            peer_offsets=None,
        ),
        _stage_inputs=lambda **kwargs: None,
    )

    def launch(**kwargs):
        # As the launch does: it takes the route handed to it, if any.
        trace.append((kwargs["launch_max_T"], backend._adaptive_route_launch))
        backend._adaptive_route_launch = None
        if kwargs["launch_max_T"] == fail_at:
            raise RuntimeError("a priming launch failed")

    backend._launch_megamoe_kernel = launch
    backend._prime_ladder_buckets = IMPL._prime_ladder_buckets.__get__(backend)
    return backend


def _prime(backend, primed):
    backend._prime_ladder_buckets(
        live_T=8,
        top_k=2,
        hidden=4,
        device="cpu",
        output_dtype=torch.bfloat16,
        weight_view=None,
        primed=primed,
    )


def test_priming_the_other_buckets_leaves_the_route_handed_to_the_live_launch():
    route = ("table", "rows", "fw", "on", 8, True)
    trace, primed = [], []
    backend = _priming_backend(trace, route)
    _prime(backend, primed)
    # No priming launch carries the route, so none consumes it; the live launch still finds it.
    assert primed == [16, 32] and trace == [(16, None), (32, None)]
    assert backend._adaptive_route_launch is route
    # Without a route handed over, priming leaves none.
    trace.clear()
    backend._adaptive_route_launch = None
    _prime(backend, [])
    assert trace == [(16, None), (32, None)] and backend._adaptive_route_launch is None


def test_a_failing_priming_launch_drops_the_route():
    """The failure leaves the forward before its live launch, so no later launch takes its route."""
    route = ("table", "rows", "fw", "on", 8, True)
    backend = _priming_backend([], route, fail_at=32)
    with pytest.raises(RuntimeError, match="priming launch failed"):
        _prime(backend, [])
    assert backend._adaptive_route_launch is None


# ------ Router route of mixed batches (was test_adaptive_eplb_mixed_route.py) ---------------------


E, R, LOCAL = 8, 2, 6


# --- The router route of a batch with context requests ---


class FakeStatistics(SimpleNamespace):
    def record(self, ids, first=True, live_row_word=None):
        self.recorded.append((ids.clone(), first))


def make_layer(counted_rows, recording=True):
    manager = SimpleNamespace(ep_size=R, ep_rank=0, counted_rows=counted_rows, recording=recording)
    layer = AdaptiveMoeLayerLoadBalancer(
        manager, layer_idx=0, expert_count=E, slot_count_per_rank=LOCAL
    )
    layer.statistics = FakeStatistics(
        rows=torch.zeros(E),
        forwards=torch.zeros(1, dtype=torch.int64),
        enabled=torch.ones(1, dtype=torch.int32),
        recorded=[],
    )
    layer._off = torch.zeros(1, dtype=torch.int32)
    layer._table_row = torch.zeros(2 * (E + R * LOCAL), dtype=torch.int32)
    return layer


def test_a_decode_batch_routes_and_counts_in_the_router():
    layer = make_layer(None)
    route = layer.router_route(True, records_rows=True)
    assert route[3] is layer.statistics.enabled and route[4] is True
    layer.record_routed_rows(torch.arange(12, dtype=torch.int32).view(6, 2))
    assert layer.statistics.recorded == []  # the router counted


def test_a_mixed_batch_maps_in_the_router_and_counts_its_generation_rows_apart():
    ids = torch.arange(20, dtype=torch.int32).view(10, 2) % E
    stock = make_layer((6, 10))
    assert stock.router_route(True) is None  # a caller that does not record keeps the stock path
    layer = make_layer((6, 10))
    route = layer.router_route(True, records_rows=True)
    assert route is not None and route[3] is layer._off  # mapped, not counted, by the router
    layer.record_routed_rows(ids)
    ((counted, first),) = layer.statistics.recorded
    assert first is True and torch.equal(counted, ids[6:10])
    # A second chunk of the same forward: its rows follow the first chunk's 10.
    layer.manager.counted_rows = (6, 14)
    layer.router_route(False, records_rows=True)
    layer.record_routed_rows(ids[:6])
    counted, first = layer.statistics.recorded[1]
    assert first is False and torch.equal(counted, ids[:4])
    # Not recording: nothing is counted; a later call of another path drops the pending record.
    idle = make_layer((0, 4), recording=False)
    idle.router_route(True, records_rows=True)
    idle.record_routed_rows(ids)
    assert idle.statistics.recorded == []
    stale = make_layer((0, 4))
    stale.router_route(True, records_rows=True)
    stale.update_local_statistic(ids, True, True)
    stale.record_routed_rows(ids)
    assert len(stale.statistics.recorded) == 0 and stale._pending is not None


def test_a_router_record_that_is_dropped_is_counted_and_warned_about_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(balancer_module.logger, "warning", warnings.append)
    ids = torch.arange(20, dtype=torch.int32).view(10, 2) % E
    layer = make_layer((6, 10))
    assert layer.dropped_routed_rows == 0
    # A record that record_routed_rows consumed is not a drop, nor is a decode batch's (no record).
    layer.router_route(True, records_rows=True)
    layer.record_routed_rows(ids)
    assert layer.dropped_routed_rows == 0
    decode = make_layer(None)
    decode.router_route(True, records_rows=True)
    assert decode.dropped_routed_rows == 0 and warnings == []
    # A caller that skips record_routed_rows: the next router_route replaces the record.
    layer.router_route(True, records_rows=True)
    layer.router_route(True, records_rows=True)
    assert layer.dropped_routed_rows == 1 and len(warnings) == 1
    assert "layer 0" in warnings[0] and "record_routed_rows" in warnings[0]
    # Another path's call (update_local_statistic) drops it too: counted, not logged again.
    layer.update_local_statistic(ids, True, True)
    assert layer.dropped_routed_rows == 2 and len(warnings) == 1
    # Nothing pending, nothing dropped.
    layer.update_local_statistic(ids, True, True)
    assert layer.dropped_routed_rows == 2
