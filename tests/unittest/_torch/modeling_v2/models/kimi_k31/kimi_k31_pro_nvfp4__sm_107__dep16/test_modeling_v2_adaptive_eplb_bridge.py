# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Kimi K3.1 dep16 target's adaptive EPLB bridge (``adaptive_eplb.py``).

The functions and the backend class are read from the source by name and run on stand-in objects, so
the tests need neither a GPU nor the compiled extensions. They cover which balancer the target
follows (through the catalog's EPLB entry, whose adaptive functions are read from its source the
same way) and the capacity check under ``balance`` off, the weight slots per rank, the layer
registration, the layer's slot planes, the three hand-offs to the dispatch router (the route of a
launch, the count of the generation rows of a mixed step and the route op for a launch without
the adaptive route) and the MoE chunk of ``modeling.py`` that makes them, staged or in its bucket.
"""

import __future__

import ast
import gc
import sys
import types
import typing
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[7]
TARGET = ROOT / "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16"
BRIDGE = TARGET / "adaptive_eplb.py"
MODELING = TARGET / "modeling.py"
KERNEL = TARGET / "kernels/moe/rubin_megamoe.py"
CATALOG_EPLB = ROOT / "tensorrt_llm/_torch/modeling_v2/catalog/moe/eplb.py"
CATALOG_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.moe.eplb"


def _load(names: list, namespace: dict, path: Path = BRIDGE) -> dict:
    """Run the top-level definitions ``names`` of ``path`` (the bridge) in ``namespace`` and return it."""
    wanted = set(names)
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found = {node.name}
        elif isinstance(node, ast.Assign):
            found = {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found = {node.target.id}
        else:
            continue
        if found & wanted:
            nodes.append(node)
            wanted -= found
    assert not wanted, f"{path.name} lacks {sorted(wanted)}"
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)  # noqa: S102 - the repository's own source, read from the checkout
    return namespace


class _Logger:
    def __init__(self):
        self.keys = []

    def info_once(self, message, key=None):
        self.keys.append(key)

    def info(self, message):
        pass


def _catalog_backend_base() -> type:
    """Catalog ``AdaptiveEplbBackendModule`` read from source over ``AdaptiveEplbModule``."""
    transport = ROOT / "tensorrt_llm/_torch/moe/fused_moe/adaptive_eplb/transport.py"
    base_ns = {
        "torch": SimpleNamespace(nn=SimpleNamespace(Module=object), Tensor=object, device=object),
        "time": __import__("time"),
        "Callable": object,
        "Sequence": object,
    }
    eplb_module = _load(["AdaptiveEplbModule"], base_ns, transport)["AdaptiveEplbModule"]
    namespace = {
        "AdaptiveEplbModule": eplb_module,
        "MoEStaticCapability": lambda **kw: SimpleNamespace(**kw),
    }
    return _load(["AdaptiveEplbBackendModule"], namespace, CATALOG_EPLB)[
        "AdaptiveEplbBackendModule"
    ]


def _route_staging_type() -> type:
    """The target's ``MegaMoeRouteStaging``, read from its kernel module's source."""
    namespace = {
        "NamedTuple": typing.NamedTuple,
        "Optional": typing.Optional,
        "torch": SimpleNamespace(),
    }
    return _load(["MegaMoeRouteStaging"], namespace, KERNEL)["MegaMoeRouteStaging"]


def _bridge(_register_names=False, **extra):
    namespace = {
        "logger": _Logger(),
        "Any": object,
        "Optional": object,
        "Tuple": tuple,
        "List": list,
        "Dict": dict,
        "Callable": object,
        "weakref": weakref,
        "nn": SimpleNamespace(Parameter=object, ModuleList=list),
        "torch": SimpleNamespace(Tensor=object, dtype=object, device=object),
        "AdaptiveEplbBackendModule": _catalog_backend_base(),
        "MegaMoeRouteStaging": _route_staging_type(),
        "MegaMoeBucket": object,
        "TOPK_DTYPE": "int32",
        "MAX_M": _load(["MAX_M"], {}, TARGET / "ops/moe/rubin_route_topk_out.py")["MAX_M"],
        "NamedTuple": typing.NamedTuple,
    }
    namespace.update(extra)
    names = [
        "SLOT_PLANES",
        "TOP_K",
        "adaptive_balancer",
        "local_slots",
        "K31Dep16AdaptiveBackend",
        "router_kwargs",
        "record_routed_rows",
        "route_fallback",
        "RouteSlotMap",
        "route_slot_map",
    ]
    if _register_names:
        names.append("register_layers")
    return _load(names, namespace)


def _engine_balancer(monkeypatch, balancer):
    """The catalog's EPLB entry, its adaptive functions read from its source, over ``balancer`` as the
    engine's load balancer: the only way the bridge reaches it."""
    module = types.ModuleType(CATALOG_MODULE)
    module.__dict__.update(
        {
            "get_moe_load_balancer": lambda: balancer,
            "Any": object,
            "Optional": object,
            "NamedTuple": typing.NamedTuple,
            "torch": SimpleNamespace(Tensor=object),
        }
    )
    _load(
        ["adaptive_eplb_balancer", "adaptive_eplb_add_layer", "AdaptiveRoute", "adaptive_route"],
        module.__dict__,
        CATALOG_EPLB,
    )
    monkeypatch.setitem(sys.modules, CATALOG_MODULE, module)
    return module


@pytest.fixture(autouse=True)
def _catalog_without_a_balancer(monkeypatch):
    """Every test reaches the catalog's EPLB entry read from its source, never the compiled stack; a
    test that needs a balancer installs it with ``_engine_balancer``."""
    _engine_balancer(monkeypatch, None)


class _Config(SimpleNamespace):
    """A load balancer configuration whose capacity check records its expert count, and refuses
    fewer slots than experts as ``MoeAdaptiveLoadBalancerConfig.validate_expert_capacity`` does."""

    def validate_expert_capacity(self, num_experts):
        self.checked = num_experts
        if self.num_slots < num_experts:
            raise ValueError(f"`num_slots` ({self.num_slots}) must be at least `num_experts`")


def _balancer(mode="adaptive", balance="on", slots=60, num_slots=960):
    return SimpleNamespace(
        config=_Config(mode=mode, balance=balance, num_slots=num_slots), num_local_slots=slots
    )


@pytest.mark.parametrize(
    "balancer, followed",
    [(_balancer(), True), (None, False), (_balancer(mode="standard"), False)]
    + [(_balancer(balance="off"), False)],
    ids=["adaptive", "none", "other-mode", "balance-off"],
)
def test_the_target_follows_only_an_adaptive_balancer_that_balances(
    monkeypatch, balancer, followed
):
    _engine_balancer(monkeypatch, balancer)
    assert _bridge()["adaptive_balancer"](896) is (balancer if followed else None)


@pytest.mark.parametrize("balance", ["on", "off"])
def test_the_capacity_is_checked_also_when_balancing_is_off(monkeypatch, balance):
    """``balance: off`` builds as without a balancer, but not on a configuration that cannot hold
    every expert: 512 slots for 896 experts is refused either way, as the generic stack refuses it
    when it registers a layer."""
    balancer = _balancer(balance=balance, num_slots=512)
    _engine_balancer(monkeypatch, balancer)
    ns = _bridge()
    with pytest.raises(ValueError, match="at least `num_experts`"):
        ns["adaptive_balancer"](896)
    with pytest.raises(ValueError, match="at least `num_experts`"):
        ns["local_slots"]("generation", 56, 896)
    assert balancer.config.checked == 896


def test_balancing_off_with_room_for_every_expert_holds_the_home_slots(monkeypatch):
    balancer = _balancer(balance="off", slots=60, num_slots=960)
    _engine_balancer(monkeypatch, balancer)
    assert _bridge()["local_slots"]("generation", 56, 896) == 56
    assert balancer.config.checked == 896


def test_another_mode_is_not_checked_for_adaptive_capacity(monkeypatch):
    balancer = _balancer(mode="standard", num_slots=512)
    _engine_balancer(monkeypatch, balancer)
    assert _bridge()["adaptive_balancer"](896) is None
    assert not hasattr(balancer.config, "checked")


@pytest.mark.parametrize(
    "balancer, role, slots",
    [(_balancer(slots=60), "generation", 60), (_balancer(slots=60), "context", 56)]
    + [(None, "generation", 56)],
    ids=["generation", "context", "no-balancer"],
)
def test_the_weight_slots_per_rank(monkeypatch, balancer, role, slots):
    _engine_balancer(monkeypatch, balancer)
    assert _bridge()["local_slots"](role, 56, 896) == slots


def test_a_balancer_with_fewer_slots_than_home_experts_is_refused(monkeypatch):
    _engine_balancer(monkeypatch, _balancer(slots=48))
    with pytest.raises(ValueError, match="fewer than the 56 home experts"):
        _bridge()["local_slots"]("generation", 56, 896)


class _AddLayerBalancer(SimpleNamespace):
    def add_layer(self, expert_count, top_k, slot_count_per_rank):
        self.added.append((expert_count, top_k, slot_count_per_rank))
        return SimpleNamespace(layer_idx=len(self.added) - 1)


class _RegisteringCore:
    """A generation server's core as ``register_layers`` reads it (weakly referenced by the backends)."""

    def __init__(self, local_slots=60):
        self.role = "generation"
        self.dims = SimpleNamespace(
            num_experts=896, local_experts=56, local_slots=local_slots, moe_layers=(1, 2, 5)
        )


def _registering_core(local_slots=60):
    return _RegisteringCore(local_slots)


def test_every_moe_layer_registers_through_the_catalog_in_layer_order(monkeypatch):
    balancer = _AddLayerBalancer(
        config=_Config(mode="adaptive", balance="on", num_slots=960), num_local_slots=60, added=[]
    )
    _engine_balancer(monkeypatch, balancer)
    ns = _bridge(_register_names=True)
    backends, handles = ns["register_layers"](_registering_core())
    assert balancer.added == [(896, 16, 60)] * 3
    assert sorted(handles) == [1, 2, 5] and [b.global_layer_idx for b in backends] == [1, 2, 5]
    assert [h.layer_idx for h in handles.values()] == [0, 1, 2]


def test_balancing_off_registers_no_layer(monkeypatch):
    balancer = _AddLayerBalancer(
        config=_Config(mode="adaptive", balance="off", num_slots=960), num_local_slots=60, added=[]
    )
    _engine_balancer(monkeypatch, balancer)
    ns = _bridge(_register_names=True)
    assert ns["register_layers"](_registering_core(local_slots=0)) == (None, {})
    assert balancer.added == [] and balancer.config.checked == 896


class _Core:
    def __init__(self, **weights):
        self.w = weights


def _backend(ns, core, layer=5, handle=None):
    handle = handle or SimpleNamespace(layer_idx=2)
    return ns["K31Dep16AdaptiveBackend"](core, layer, handle)


def test_the_backend_names_the_seven_slot_planes_of_the_weight_table():
    ns = _bridge()
    core = _Core()
    backend = _backend(ns, core)
    planes = backend.slot_weight_planes()
    assert [name for name, _ in planes] == [
        "fc1_w",
        "fc1_s",
        "fc2_w",
        "fc2_s",
        "fc31_alpha",
        "fc2_alpha",
        "fc1_norm_const",
    ]
    assert backend.capabilities.supports_adaptive_eplb
    assert backend.slot_id_dtype == "int32"


def test_a_plane_is_the_parameter_of_the_weight_table_not_a_copy():
    ns = _bridge()
    plane = object()
    core = _Core(l5_moe_fc1_w=plane)  # the backend keeps a weak reference only
    backend = _backend(ns, core, layer=5)
    assert backend.get_parameter("fc1_w") is plane
    with pytest.raises(AttributeError, match="no slot plane 'fc2_w'"):
        backend.get_parameter("fc2_w")


def test_the_planes_are_movable_once_and_the_target_is_not_kept_alive():
    ns = _bridge()
    core = _Core(l5_moe_fc1_w=object())
    backend = _backend(ns, core)
    backend.check_weights_movable()
    backend.adaptive_eplb_block = object()
    with pytest.raises(RuntimeError, match="already in MNNVL memory"):
        backend.check_weights_movable()
    del core
    gc.collect()
    with pytest.raises(RuntimeError, match="the target was released"):
        backend.get_parameter("fc1_w")


@pytest.mark.parametrize("failure", [None, "route", "quantize", "vote", "launch"])
def test_a_calibration_launch_votes_its_host_part_before_the_bucket_kernel(failure):
    """A probe launch of the calibration: its routes, quantization and staging, then the vote, and
    the kernel only once every rank staged its launch (a failure on any rank raises on all). The
    vote runs at the op's last host step before the enqueue, so a launch that fails before it
    (``launch``: a compile, an allocation) votes its error instead."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    calls, votes = [], []

    def host(name):
        def run(*args):
            calls.append(name)
            if failure == name:
                raise MemoryError(name)

        return run

    def run_in_bucket(*args):  # the op: its runner calls the enqueue hook right before the kernel
        if failure == "launch":
            calls.append("launch")
            raise MemoryError("launch")
        op.megamoe_reached_enqueue()
        calls.append("kernel")

    ns = _bridge(
        rubin_megamoe_quantize=host("quantize"), stage=host("stage"), run_in_bucket=run_in_bucket
    )
    backend = _backend(ns, _Core())
    bucket = SimpleNamespace(
        max_tokens=8, activation=None, activation_sf=None, topk_idx=None, topk_weights=None
    )

    def step():
        assert backend._calibration_bucket is bucket  # the route op's staging, while it runs
        host("route")()
        return "slots"

    def agree(error):
        votes.append(error)
        if error is not None or failure == "vote":
            raise RuntimeError("an EP rank could not stage its launch")

    stage_step, on_error = backend._calibration_stage(
        8,
        SimpleNamespace(shape=(8, 64)),
        None,
        overrides=(SimpleNamespace(top_k=16), bucket, (), None),
    )
    if failure is None:
        backend.run_calibration_launch(stage_step, step, agree, on_error=on_error)
    else:
        with pytest.raises(RuntimeError, match="could not stage"):
            backend.run_calibration_launch(stage_step, step, agree, on_error=on_error)
    staged = ["route", "quantize", "stage"]
    expected = {
        None: [*staged, "kernel"],
        "vote": staged,
        "route": staged[:1],
        "launch": [*staged, "launch"],
    }
    assert calls == expected.get(failure, staged[:2])  # quantize: its routes, then it
    failed = failure in (*staged, "launch")
    assert [type(v).__name__ for v in votes] == ["MemoryError" if failed else "NoneType"]
    assert backend._calibration_bucket is None and not backend._staging_handed_out


def _live_rows(monkeypatch):
    module = types.ModuleType("tensorrt_llm._torch.moe.live_rows")
    module.current_word = lambda device: ("current", device)
    module.all_rows_word = lambda device: ("all", device)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # ``from tensorrt_llm._torch.moe import live_rows`` reads the package attribute first, which is the real
    # module once the real stack has imported it; replace it there too.
    package = sys.modules.get("tensorrt_llm._torch.moe")
    if package is not None:
        monkeypatch.setattr(package, "live_rows", module, raising=False)


def _bucket(routes_adaptive=True, masks_invalid_routes=True, max_tokens=64):
    return SimpleNamespace(
        routes_adaptive=routes_adaptive,
        masks_invalid_routes=masks_invalid_routes,
        max_tokens=max_tokens,
        combine_output=SimpleNamespace(device="cuda:0"),
    )


class _Handle:
    expert_count = 896

    def __init__(self, route, records_routed_rows=None):
        self.calls = []
        self._route = route
        if records_routed_rows is not None:
            self.records_routed_rows = records_routed_rows

    def router_route(self, first, **kwargs):
        self.calls.append((first, kwargs))
        return self._route


TABLE, STATS, FORWARDS = "table", "stats", "forwards"


class _Buffer:
    """A staging tensor of the calibration bucket: what was last written into it."""

    value = None


def _calibration_timer(monkeypatch):
    """The dep16 backend's decode-step timer (``prepare_time_decode_steps``) over stand-ins of torch, the
    bucket and its launches (no GPU), and what each launch's kernel read from the bucket."""
    launched = []
    bucket = SimpleNamespace(
        max_tokens=16,
        topk_idx=_Buffer(),
        topk_weights=_Buffer(),
        activation=_Buffer(),
        activation_sf=_Buffer(),
    )

    def stage(into, x, x_sf, slots, gates, tokens, top_k, quantize):
        into.topk_idx.value, into.topk_weights.value = slots, gates

    def run_in_bucket(ws, into, experts, tokens):
        launched.append((into.topk_idx.value, into.topk_weights.value))

    event = SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 1.0)
    torch_ = SimpleNamespace(
        Tensor=object,
        dtype=object,
        device=lambda kind, index: f"{kind}:{index}",
        Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None),
        randn=lambda shape, **kwargs: SimpleNamespace(shape=shape),  # the launch reads x.shape[0]
        full=lambda *args, **kwargs: "gates",
        float32="float32",
        bfloat16="bfloat16",
        inference_mode=lambda: (lambda function: function),
        cuda=SimpleNamespace(
            current_device=lambda: 0,
            synchronize=lambda: None,
            _sleep=lambda cycles: None,
            Event=lambda enable_timing: event,
        ),
    )
    ns = _bridge(
        torch=torch_,
        time=__import__("time"),
        bucket_for=lambda ws, tokens, rows: bucket,
        stage=stage,
        run_in_bucket=run_in_bucket,
        rubin_megamoe_quantize=lambda *args: None,
        TOP_K=16,  # the source's, where its definitions above do not set it
    )
    core = _Core(
        **{f"l5_moe_{name}": name for name, _ in ns["SLOT_PLANES"]}, l5_moe_fc31_in_scale=1.0
    )
    core._rt = SimpleNamespace(megamoe=SimpleNamespace(hidden=64, top_k=16, ep_rank=0))
    backend = _backend(ns, core)
    return backend, backend.prepare_time_decode_steps(8, 1980), launched, core


def test_the_calibration_timer_launches_each_steps_own_routes_staged_or_handed_ids(monkeypatch):
    """A timed step's routes reach its launch either through the route op writing the bucket's
    staging (``route_staging``, the balancer's route) or as slots the launch stages with the gate
    weights. In a pass that runs a staged step, then a step of slots, then the staged one again,
    every launch reads its own step's routes: the staging handed out to one step does not stand in
    for the next step's slots, and no staging is handed out between steps."""
    backend, time_steps, launched, core = _calibration_timer(monkeypatch)
    assert backend.route_staging(8, 16, "cuda:0") is None  # outside a timed step

    def staged():  # the route op writes the bucket's staging, as LiveTimer._route does
        staging = backend.route_staging(8, 16, "cuda:0")
        staging.topk_idx.value, staging.topk_weights.value = "routed", "routed_weights"
        return staging.topk_idx

    def slots():  # a step of slot ids (LiveTimer's designs)
        return "slots"

    times, _ = time_steps([staged, slots, staged], warmup=1, iters=2)
    assert times == [500.0] * 3  # 1 ms over 2 iterations, in us
    staged_launch, slots_launch = ("routed", "routed_weights"), ("slots", "gates")
    # The first step once before timing, then warmup + iters of it to time the host; then each step.
    assert (
        launched
        == [staged_launch] * 4 + [staged_launch] * 3 + [slots_launch] * 3 + [staged_launch] * 3
    )
    assert backend.route_staging(8, 16, "cuda:0") is None and core is not None


def test_a_launch_gets_the_router_tail_from_the_balancers_route(monkeypatch):
    _live_rows(monkeypatch)
    handle = _Handle((TABLE, STATS, FORWARDS, True, False))
    tail = _bridge()["router_kwargs"](handle, _bucket(), 48, first=True)
    assert handle.calls == [(True, {})]
    assert tail == dict(
        adaptive_route_experts=896,
        adaptive_route_tables=TABLE,
        adaptive_route_stats=STATS,
        adaptive_route_forwards=FORWARDS,
        adaptive_route_stats_enabled=True,
        adaptive_route_live_word=("current", "cuda:0"),
        adaptive_route_stats_tokens=48,
        adaptive_route_stats_first=False,
    )


def test_a_balancer_that_records_routed_rows_is_asked_to_map_every_row(monkeypatch):
    _live_rows(monkeypatch)
    handle = _Handle((TABLE, STATS, FORWARDS, False, True), records_routed_rows=True)
    tail = _bridge()["router_kwargs"](handle, _bucket(), 48, first=False)
    assert handle.calls == [(False, {"records_rows": True})]
    assert tail["adaptive_route_stats_enabled"] is False and tail["adaptive_route_stats_first"]


def test_the_chunks_of_a_split_step_and_buckets_that_keep_masked_routes_count_every_row(
    monkeypatch,
):
    _live_rows(monkeypatch)
    route = (TABLE, STATS, FORWARDS, True, True)
    ns = _bridge()
    chunked = ns["router_kwargs"](_Handle(route), _bucket(), 8, first=True, multi_chunk=True)
    assert chunked["adaptive_route_live_word"][0] == "all"
    unmasked = ns["router_kwargs"](
        _Handle(route), _bucket(masks_invalid_routes=False), 8, first=True
    )
    assert unmasked["adaptive_route_live_word"][0] == "all"


def test_a_launch_without_the_adaptive_route_takes_none_and_says_so_once(monkeypatch):
    _live_rows(monkeypatch)
    ns = _bridge()
    handle = _Handle((TABLE, STATS, FORWARDS, True, True))
    assert ns["router_kwargs"](handle, _bucket(routes_adaptive=False), 8, first=True) is None
    assert handle.calls == []
    assert ns["logger"].keys == [("k31_dep16_no_adaptive_router", 64)]
    assert ns["router_kwargs"](None, _bucket(), 8, first=True) is None


def test_a_balancer_without_a_route_for_this_batch_takes_none(monkeypatch):
    _live_rows(monkeypatch)
    handle = _Handle(None)
    assert _bridge()["router_kwargs"](handle, _bucket(), 8, first=True) is None
    assert handle.calls == [(True, {})]


def test_the_generation_rows_of_a_mixed_step_are_counted_through_the_handle():
    ns = _bridge()
    recorded = []
    handle = SimpleNamespace(record_routed_rows=recorded.append)
    ns["record_routed_rows"](handle, "ids")
    assert recorded == ["ids"]
    ns["record_routed_rows"](SimpleNamespace(), "ids")  # a balancer without it
    ns["record_routed_rows"](None, "ids")


class _Ids:
    def __init__(self, rows):
        self.shape = (rows, 16)


def test_the_route_op_maps_and_counts_a_launch_without_the_adaptive_route():
    calls = []
    handle = SimpleNamespace(
        update_local_statistic=lambda ids, is_first_stage, is_last_stage: calls.append(
            ("count", is_first_stage, is_last_stage)
        ),
        route=lambda ids: calls.append(("route",)) or "slots",
    )
    ids = _Ids(4)
    assert _bridge()["route_fallback"](handle, ids, first=True, last=False) == "slots"
    assert calls == [("count", True, False), ("route",)]


def test_a_rank_without_rows_counts_but_routes_nothing():
    calls = []
    handle = SimpleNamespace(
        update_local_statistic=lambda ids, is_first_stage, is_last_stage: calls.append("count"),
        route=lambda ids: calls.append("route"),
    )
    ids = _Ids(0)
    assert _bridge()["route_fallback"](handle, ids, first=False, last=True) is ids
    assert calls == ["count"]


# ---- the MoE chunk of modeling.py: what each launch receives ----------------------------------------------------

#: A chunk's expert ids (top-16 of 896) as the routing writes them, and the slot a route op maps each to.
_SLOT_OFFSET = 1000


def _expert_ids(rows):
    import torch

    return (torch.arange(rows * 16, dtype=torch.int32).reshape(rows, 16) * 7) % 896


class _RoutingHandle(_Handle):
    """A layer handle whose route op maps expert ``e`` to slot ``e + 1000`` and records its counts."""

    def __init__(self, route):
        super().__init__(route)
        self.counted = []

    def update_local_statistic(self, ids, is_first_stage, is_last_stage):
        self.counted.append((tuple(ids.shape), is_first_stage, is_last_stage))

    def route(self, ids):
        return ids + _SLOT_OFFSET


def _chunk(monkeypatch, *, routes_adaptive, max_tokens=64):
    """``_moe_megamoe_chunk`` of the target (and the two helpers it calls) over the real bridge, the
    kernels replaced by recorders: ``(namespace, launches)``. The routing stand-in writes the expert ids, or with a
    slot map the slots ``e + 1000`` (as the route op's stand-in maps them) and records the map."""
    import torch

    _live_rows(monkeypatch)
    ns = _bridge()
    launches = []
    bucket = SimpleNamespace(
        routes_adaptive=routes_adaptive,
        masks_invalid_routes=True,
        max_tokens=max_tokens,
        combine_output=SimpleNamespace(device="cuda:0"),
        topk_idx=torch.full((max_tokens, 16), -1, dtype=torch.int32),
    )

    def rubin_megamoe(x4, sf, ids, weights, *planes_ws_chunk_rows, **_):
        *planes, ws, chunk_max, rows, ak = planes_ws_chunk_rows
        launches.append(dict(entry="staged", ids=ids.clone(), ak=ak, rows=rows, planes=planes))
        return "out"

    def rubin_megamoe_in_bucket(b, *planes_ws_rows):
        *planes, ws, rows, ak = planes_ws_rows
        launches.append(dict(entry="bucket", ids=b.topk_idx[:rows].clone(), ak=ak, rows=rows))
        return "out"

    def _moe_bucket_route(L, logits, b, rows, slot_map=None):
        if slot_map is None:
            b.topk_idx[:rows].copy_(_expert_ids(rows))
        else:
            b.topk_idx[:rows].copy_(_expert_ids(rows) + _SLOT_OFFSET)
            launches.append(dict(entry="route", slot_map=slot_map))

    ns.update(
        torch=torch,
        _MOE_ROUTE_MAX_M=2048,
        _MOE_TOP_K=16,
        _MOE_SF_VEC=16,
        megamoe_bucket=lambda ws, chunk_max, rows: ws.bucket,
        rubin_megamoe=rubin_megamoe,
        rubin_megamoe_in_bucket=rubin_megamoe_in_bucket,
        _moe_route=lambda L, logits: (_expert_ids(logits.shape[0]), "weights"),
        _moe_quantize=lambda L, latent_in: ("x4", "sf"),
        _moe_bucket_route=_moe_bucket_route,
        _moe_bucket_quantize=lambda L, latent_in, b: None,
    )
    _load(
        ["_MOE_ROUTE_SKIP_M", "_moe_bucket_rows", "_moe_bucket_launch", "_moe_megamoe_chunk"],
        ns,
        MODELING,
    )
    rt = SimpleNamespace(megamoe=SimpleNamespace(bucket=bucket))
    return ns, launches, rt


def _layer(handle):
    planes = ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "fc31_alpha", "fc2_alpha", "fc1_norm_const")
    return SimpleNamespace(layer_lb=handle, **{p: p for p in planes})


def _run(ns, rt, handle, rows, chunk_max=64):
    import torch

    x = torch.zeros(rows, 32)
    return ns["_moe_megamoe_chunk"](_layer(handle), x, x, chunk_max, rt)


def test_a_staged_launch_of_an_adaptive_bucket_gets_the_expert_ids_and_the_route(monkeypatch):
    """32 rows take the staged path (``_MOE_ROUTE_SKIP_M``): the launch's dispatch router maps the
    expert ids itself, so it must receive them unmapped together with the layer's route table."""
    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=True)
    handle = _RoutingHandle((TABLE, STATS, FORWARDS, True, True))
    assert ns["_moe_bucket_rows"](32) is False
    assert _run(ns, rt, handle, 32) == "out"
    (launch,) = launches
    assert launch["entry"] == "staged" and launch["rows"] == 32
    assert bool((launch["ids"] == _expert_ids(32)).all())
    assert launch["ak"]["adaptive_route_tables"] == TABLE
    assert launch["ak"]["adaptive_route_stats"] == STATS
    assert launch["ak"]["adaptive_route_experts"] == 896
    assert launch["ak"]["adaptive_route_stats_tokens"] == 32
    assert handle.calls == [(True, {})] and handle.counted == []


def test_a_staged_launch_without_the_adaptive_route_gets_the_mapped_slots(monkeypatch):
    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=False)
    handle = _RoutingHandle((TABLE, STATS, FORWARDS, True, True))
    _run(ns, rt, handle, 32)
    (launch,) = launches
    assert launch["entry"] == "staged" and launch["ak"] is None
    assert bool((launch["ids"] == _expert_ids(32) + _SLOT_OFFSET).all())
    assert handle.calls == [] and handle.counted == [((32, 16), True, True)]


def test_a_staged_launch_without_a_balancer_gets_the_expert_ids_as_slots(monkeypatch):
    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=True)
    _run(ns, rt, None, 32)
    (launch,) = launches
    assert launch["ak"] is None and bool((launch["ids"] == _expert_ids(32)).all())


@pytest.mark.parametrize("routes_adaptive", [True, False])
def test_a_launch_in_its_bucket_gets_expert_ids_and_the_route_or_mapped_slots(
    monkeypatch, routes_adaptive
):
    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=routes_adaptive)
    handle = _RoutingHandle((TABLE, STATS, FORWARDS, True, True))
    _run(ns, rt, handle, 8)
    (launch,) = launches
    assert launch["entry"] == "bucket" and launch["rows"] == 8
    if routes_adaptive:
        assert launch["ak"]["adaptive_route_tables"] == TABLE
        assert bool((launch["ids"] == _expert_ids(8)).all())
    else:
        assert launch["ak"] is None
        assert bool((launch["ids"] == _expert_ids(8) + _SLOT_OFFSET).all())


# ---- the routing launch maps the slots itself (``route_slot_map``): 1..2048 rows, pure decode steps ----------------


class _SlotHandle(_RoutingHandle):
    """A layer handle with the balancer fields ``route_slot_map`` reads: its manager (EP rank, the counted rows of a
    batch with context requests) and the layer's slots."""

    num_slots = 960

    def __init__(self, route, counted_rows=None):
        super().__init__(route)
        self.manager = SimpleNamespace(ep_rank=3, counted_rows=counted_rows)


@pytest.mark.parametrize(
    "case", ["no-balancer", "zero-rows", "over-max-rows", "mixed-step", "no-route"]
)
def test_the_routing_launch_keeps_expert_ids_where_the_router_must_map(monkeypatch, case):
    _live_rows(monkeypatch)
    ns = _bridge()
    route = (TABLE, STATS, FORWARDS, True, True)
    handle, rows = _SlotHandle(route), 510
    if case == "no-balancer":
        handle = None
    elif case == "zero-rows":
        rows = 0
    elif case == "over-max-rows":
        rows = 2049
    elif case == "mixed-step":
        handle = _SlotHandle(route, counted_rows=(0, 100))
    else:
        handle = _SlotHandle(None)
    assert ns["route_slot_map"](handle, _bucket(max_tokens=512), rows, first=True) is None
    if case in ("zero-rows", "over-max-rows", "mixed-step"):
        assert handle.calls == []  # the router's route is left for the launch


@pytest.mark.parametrize("rows", [1, 32, 2048])
def test_a_bucket_launch_gets_the_routing_slots_and_no_route_across_1_to_2048(monkeypatch, rows):
    """Pure decode across 1..2048 rows: the bucket path writes and counts slots in routing and
    launches MegaMoE with ``ak=None`` (except ``M = 32``, where ``_MOE_ROUTE_SKIP_M`` takes the
    staged dispatch-router path), and a mixed step with context requests falls back to the dispatch
    router."""
    cap = max(64, rows)
    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=True, max_tokens=cap)
    handle = _SlotHandle((TABLE, STATS, FORWARDS, True, True))
    _run(ns, rt, handle, rows, chunk_max=rows)
    if rows == 32:
        (launch,) = launches
        assert launch["entry"] == "staged" and launch["ak"]["adaptive_route_tables"] == TABLE
        assert bool((launch["ids"] == _expert_ids(rows)).all())
        assert handle.calls == [(True, {})] and handle.counted == []
        return
    route, launch = launches
    slot_map = route["slot_map"]
    assert route["entry"] == "route" and slot_map.stats_tokens == rows
    assert (slot_map.tables, slot_map.stats, slot_map.forwards) == (TABLE, STATS, FORWARDS)
    assert slot_map.stats_enabled is True and slot_map.stats_first is True
    assert (slot_map.ep_rank, slot_map.num_slots) == (3, 960)
    assert slot_map.live_word == ("current", "cuda:0")
    chunked = ns["route_slot_map"](
        _SlotHandle(handle._route), _bucket(max_tokens=cap), rows, first=True, multi_chunk=True
    )
    assert chunked.live_word == ("all", "cuda:0")
    assert launch["entry"] == "bucket" and launch["ak"] is None
    assert bool((launch["ids"] == _expert_ids(rows) + _SLOT_OFFSET).all())
    assert handle.calls == [(True, {})] and handle.counted == []

    ns, launches, rt = _chunk(monkeypatch, routes_adaptive=True, max_tokens=cap)
    mixed_handle = _SlotHandle((TABLE, STATS, FORWARDS, False, True), counted_rows=(0, 1))
    _run(ns, rt, mixed_handle, rows, chunk_max=rows)
    (launch,) = launches
    assert launch["ak"]["adaptive_route_tables"] == TABLE
    assert bool((launch["ids"] == _expert_ids(rows)).all())


def test_rubin_megamoe_prime_warms_both_variants_and_precompiles_routing(monkeypatch):
    """Under adaptive EPLB ``rubin_megamoe._prime`` warms both MegaMoE variants (``None`` for
    routing-mapped pure decode, ``route_kwargs`` for staged and mixed launches) on every
    ``routes_adaptive`` bucket without overwriting ``live``'s staged rows, and precompiles the
    K3 routing kernels once on CUDA."""
    import torch

    launches, precompiled, synced = [], [], []
    pkg = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
    tail_mod = types.ModuleType(f"{pkg}.kernels.moe.rubin_route_tail")
    tail_mod.precompile_k3_route_slot_map = precompiled.append
    cute_mod = types.ModuleType("tensorrt_llm._torch.cute_dsl_utils")
    cute_mod.IS_CUTLASS_DSL_AVAILABLE = True
    monkeypatch.setitem(sys.modules, tail_mod.__name__, tail_mod)
    monkeypatch.setitem(sys.modules, cute_mod.__name__, cute_mod)
    monkeypatch.setattr(torch.cuda, "synchronize", synced.append)

    ns = {
        "__package__": f"{pkg}.kimi_k31_pro_nvfp4__sm_107__dep16.kernels.moe",
        "Any": typing.Any,
        "Mapping": typing.Mapping,
        "NamedTuple": typing.NamedTuple,
        "Optional": typing.Optional,
        "Sequence": typing.Sequence,
        "time": __import__("time"),
        "torch": torch,
        "weakref": weakref,
        "logger": _Logger(),
        "TOPK_DTYPE": torch.int32,
        "_launch": lambda ws, b, act, sf, ids, w, ex, n, ak=None: launches.append(
            (b.max_tokens, n, ids.clone(), ak)
        ),
    }
    _load(
        [
            "_PRIMED",
            "MegaMoeBucket",
            "MegaMoeWorkspace",
            "stage",
            "_prime_adaptive_kwargs",
            "_prime",
        ],
        ns,
        KERNEL,
    )
    shared = torch.zeros(64, dtype=torch.uint8)

    def make_bucket(cap, routes_adaptive, fill_id=99, combine_device=None):
        combine = (
            SimpleNamespace(device=combine_device)
            if combine_device is not None
            else torch.zeros(cap, 1, 32, dtype=torch.bfloat16)
        )
        return ns["MegaMoeBucket"](
            max_tokens=cap,
            activation=torch.zeros(cap, 16, dtype=torch.uint8),
            activation_sf=torch.zeros(cap, 2, dtype=torch.uint8),
            topk_weights=torch.full((cap, 16), 0.5),
            combine_output=combine,
            shared_workspace=shared,
            peer_offsets=[0],
            topk_idx=torch.full((cap, 16), fill_id, dtype=torch.int32),
            direct_inputs=False,
            routes_adaptive=routes_adaptive,
        )

    buckets = (make_bucket(128, True, fill_id=42), make_bucket(512, True), make_bucket(2048, False))
    ws = ns["MegaMoeWorkspace"](
        buckets=buckets,
        ep_rank=0,
        ep_size=16,
        num_local_experts=60,
        hidden=32,
        intermediate=16,
        top_k=16,
        chunk_tokens=2048,
        situ=(1.0, 1.0),
        adaptive_route_experts=896,
    )
    ns["_prime"](ws, buckets[0], (), adaptive_kwargs=None)
    assert [(cap, ak is not None) for cap, _, _, ak in launches] == [
        (128, False),
        (128, True),
        (512, False),
        (512, True),
        (2048, False),
    ]
    assert all(n == 0 and bool((ids == -1).all()) for _, n, ids, _ in launches)
    ak = launches[1][3]
    assert (ak["adaptive_route_experts"], ak["adaptive_route_stats_tokens"]) == (896, 0)
    assert ak["adaptive_route_stats_first"] is False
    assert ak["adaptive_route_tables"].numel() == 2 * (896 + 960)
    assert bool((buckets[0].topk_idx == 42).all()) and bool((buckets[0].topk_weights == 0.5).all())
    assert bool((buckets[1].topk_idx == -1).all()) and not buckets[1].topk_weights.any()

    ns["_prime"](ws, buckets[0], (), adaptive_kwargs=None)
    assert len(launches) == 5  # _PRIMED hit

    launches.clear()
    ns["_prime"](ws._replace(adaptive_route_experts=0), buckets[0], ())
    assert [(cap, ak) for cap, _, _, ak in launches] == [(512, None), (2048, None)]

    launches.clear()
    cuda_dev = SimpleNamespace(type="cuda")
    cuda_buckets = (
        make_bucket(128, True, fill_id=7, combine_device=cuda_dev),
        make_bucket(512, True, combine_device=cuda_dev),
    )
    handed = dict(
        adaptive_route_experts=896,
        adaptive_route_tables="T",
        adaptive_route_stats_tokens=64,
        adaptive_route_stats_first=True,
    )
    ns["_prime"](ws._replace(buckets=cuda_buckets), cuda_buckets[0], (), adaptive_kwargs=handed)
    assert precompiled == [960] and synced == []
    got = [
        (cap, ak and (ak["adaptive_route_stats_tokens"], ak["adaptive_route_stats_first"]))
        for cap, _, _, ak in launches
    ]
    assert got == [(128, None), (128, (0, False)), (512, None), (512, (0, False))]

    # All three variant sets belong to one live storage, not its reusable address.
    assert len(ns["_PRIMED"]) == 1
    del ws, buckets, cuda_buckets
    shared = None
    gc.collect()
    assert not ns["_PRIMED"]


# ---- the target reaches the balancer and its own kernels, not the engine's MoE backends -----------------------------


def test_the_backend_is_the_catalogs_adaptive_eplb_backend_module():
    """The layer's backend derives from the catalog's base, whose capabilities declare adaptive EPLB (the balancer's
    ``find_backends`` takes it): the target imports no balancer or MoE backend type itself."""
    ns = _bridge()
    backend_cls = ns["K31Dep16AdaptiveBackend"]
    assert issubclass(backend_cls, ns["AdaptiveEplbBackendModule"])
    assert "capabilities" not in vars(backend_cls)
    assert backend_cls.capabilities.supports_adaptive_eplb


def test_a_calibration_step_gets_the_buckets_staging_with_the_fields_the_balancer_reads():
    """``route_staging`` hands the calibration bucket's routing buffers out as the target's own
    ``MegaMoeRouteStaging``, whose fields the balancer and the calibration read by name (``topk_idx``,
    ``topk_weights``, ``live_row_word``), and only while a step of at most the bucket's rows runs."""
    ns = _bridge()
    backend = _backend(ns, _Core())
    assert backend.route_staging(8, 16, "cuda:0") is None  # no timed step
    bucket = SimpleNamespace(max_tokens=16, topk_idx="idx", topk_weights="weights")
    backend._calibration_bucket = bucket
    assert backend.route_staging(17, 16, "cuda:0") is None  # more rows than the bucket
    assert backend.route_staging(8, 8, "cuda:0") is None  # another top-k
    staging = backend.route_staging(8, 16, "cuda:0")
    assert isinstance(staging, ns["MegaMoeRouteStaging"])
    assert (staging.topk_idx, staging.topk_weights, staging.bucket, staging.live_row_word) == (
        "idx",
        "weights",
        16,
        None,
    )
    assert backend._staging_handed_out


# Where the target may import from ``tensorrt_llm._torch.moe``: the MegaMoE kernel library and the CuTe DSL
# MegaMoE op module its launcher binds (workspace provider, kernel properties, tactic tables), the engine's
# live-row word, and the MoE A2A timeout guard, as on main. No fused MoE backend, quant method, MoE contract
# or balancer module: the balancer through ``catalog/moe/eplb.py`` only.
_MOE_IMPORTS_ALLOWED = (
    "tensorrt_llm._torch.moe.kernels.",
    "tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op",
    "tensorrt_llm._torch.moe.live_rows",
    "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard",
)


def _moe_imports(path: Path) -> list:
    """The ``tensorrt_llm._torch.moe`` names ``path`` imports, as ``<module>.<name>`` for ``from <module> import
    <name>``, with their line numbers."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "tensorrt_llm._torch.moe" or node.module.startswith(
                "tensorrt_llm._torch.moe."
            ):
                found += [(f"{node.module}.{alias.name}", node.lineno) for alias in node.names]
        elif isinstance(node, ast.Import):
            found += [
                (alias.name, node.lineno)
                for alias in node.names
                if alias.name.startswith("tensorrt_llm._torch.moe")
            ]
    return found


def test_the_target_imports_no_engine_moe_backend_or_balancer_module():
    """modeling_v2/README.md: a ModelCore does not import Modeling V1 fused MoE code, and reaches the balancer
    through the catalog only. Every ``_torch.moe`` import of the dep16 target is on the allowed list."""
    imports = {
        f"{path.relative_to(TARGET)}:{line}": module
        for path in sorted(TARGET.rglob("*.py"))
        for module, line in _moe_imports(path)
    }
    assert imports, "the scan reads the target's imports"
    refused = {
        where: module
        for where, module in imports.items()
        if not any(module.startswith(allowed) for allowed in _MOE_IMPORTS_ALLOWED)
    }
    assert not refused, refused
