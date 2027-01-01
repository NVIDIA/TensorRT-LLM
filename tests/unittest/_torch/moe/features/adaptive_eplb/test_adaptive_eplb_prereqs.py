# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB model prerequisites and allocation order."""

import __future__

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[6]
MOE = ROOT / "tensorrt_llm/_torch/moe"
CUSTOM_OP = MOE / "custom_ops/cute_dsl_megamoe_custom_op.py"
LOAD_BALANCER = MOE / "core/moe_load_balancer.py"


def _load(path: Path, names: list, namespace: dict) -> dict:
    """Run the top-level definitions ``names`` of ``path`` in ``namespace`` and return it."""
    tree = ast.parse(path.read_text())
    wanted = set(names)
    nodes = []
    for node in tree.body:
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
    # Annotations stay unevaluated strings, as in the source files.
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)  # noqa: S102 - the repository's own source, read from the checkout
    return namespace


HOME_EXPERTS = 56
WORLD = 16
SLOTS = 60  # 56 home experts and 4 replica slots per rank
TUNED = ("tuned", "home")


def _tactics(table):
    namespace = {
        "torch": SimpleNamespace(bfloat16="torch.bfloat16"),
        "Tuple": tuple,
        "Optional": object,
        "_SM107_GENPHASE_TACTICS": {32: None, 64: None},
        "_SM107_GENPHASE_MAX_TOKENS_PER_RANK": 1024,
    }
    _load(
        CUSTOM_OP,
        [
            "_sm107_tactic_bucket",
            "_sm107_key_shape",
            "_SM107_GENPHASE_SHAPE_BUCKETS",
            "_sm107_kimi_k3_problem_key",
        ],
        namespace,
    )
    namespace["_SM107_GENPHASE_SHAPE_TACTICS"] = table(namespace["_sm107_kimi_k3_problem_key"])
    namespace["_SM107_GENPHASE_LAUNCH_TACTICS"] = {}
    _load(CUSTOM_OP, ["_sm107_genphase_shape_tactic"], namespace)
    return namespace


def test_the_kimi_k3_key_defaults_to_the_home_experts_and_takes_a_slot_count():
    key = _tactics(lambda make: {})["_sm107_kimi_k3_problem_key"]
    home = key(WORLD, 32)
    assert home[3] == HOME_EXPERTS
    assert key(WORLD, 32, None) == home
    slotted = key(WORLD, 32, SLOTS)
    assert slotted[3] == SLOTS
    assert slotted[:3] == home[:3] and slotted[4:] == home[4:]


def test_a_layer_with_replica_slots_takes_the_tactic_of_its_home_geometry():
    ns = _tactics(lambda make: {make(WORLD, 32): TUNED})
    key, lookup = ns["_sm107_kimi_k3_problem_key"], ns["_sm107_genphase_shape_tactic"]
    assert lookup(key(WORLD, 32)) == TUNED
    assert lookup(key(WORLD, 32, SLOTS)) == TUNED
    # A bucket the home geometry has no tactic for stays without one.
    assert lookup(key(WORLD, 64, SLOTS)) is None


def test_a_slot_count_below_the_home_experts_or_another_model_gets_no_tactic():
    ns = _tactics(lambda make: {make(WORLD, 32): TUNED})
    key, lookup = ns["_sm107_kimi_k3_problem_key"], ns["_sm107_genphase_shape_tactic"]
    assert lookup(key(WORLD, 32, HOME_EXPERTS - 8)) is None
    other_model = key(WORLD, 32, SLOTS)[:4] + (4096,) + key(WORLD, 32, SLOTS)[5:]
    assert lookup(other_model) is None


def test_an_exact_tactic_of_the_slot_geometry_wins_over_the_home_one():
    ns = _tactics(lambda make: {make(WORLD, 32): TUNED, make(WORLD, 32, SLOTS): ("tuned", "slots")})
    key, lookup = ns["_sm107_kimi_k3_problem_key"], ns["_sm107_genphase_shape_tactic"]
    assert lookup(key(WORLD, 32, SLOTS)) == ("tuned", "slots")


def _eplb_mode(architecture: str, **balancer):
    """``moe_load_balancer_mode`` of ``architecture`` over 16 EP ranks with the load balancer
    config ``balancer``."""
    names = [
        "moe_model_arch_list",
        "adaptive_only_moe_model_arch_list",
        "per_layer_dynamic_only_moe_model_arch_list",
        "_balances_architecture",
    ]
    namespace = _load(LOAD_BALANCER, [*names, "moe_load_balancer_mode"], {"Optional": object})
    config = SimpleNamespace(
        moe_load_balancer=SimpleNamespace(**balancer),
        pretrained_config=SimpleNamespace(architectures=[architecture]),
    )
    mapping = SimpleNamespace(moe_ep_size=16, moe_cluster_size=1, moe_tp_size=1)
    return namespace["moe_load_balancer_mode"](config, mapping)


_STATIC = dict(mode="standard", layer_updates_per_iter=0)


def test_the_engine_balances_kimi_k31_under_adaptive_and_per_layer_dynamic_eplb_only():
    """Kimi K3.1 runs adaptive and per-layer dynamic EPLB through the engine's balancer. Under
    standard EPLB the engine creates none for it, as before adaptive EPLB: its targets read a
    static expert placement themselves, and the targets' EPLB mode check sees no ``static`` mode
    to refuse."""
    k31 = "KimiK31ForConditionalGeneration"
    assert _eplb_mode(k31, mode="adaptive") == "adaptive"
    assert _eplb_mode(k31, mode="per_layer_dynamic") == "per_layer_dynamic"
    assert _eplb_mode(k31, **_STATIC) is None
    assert _eplb_mode(k31, mode="standard", layer_updates_per_iter=1) is None
    # Kimi K3, in moe_model_arch_list, is balanced under every mode.
    k3 = "KimiK3ForConditionalGeneration"
    assert _eplb_mode(k3, **_STATIC) == "static"
    assert _eplb_mode(k3, mode="adaptive") == "adaptive"
    assert _eplb_mode("NoSuchMoeForCausalLM", mode="adaptive") is None


# Memory allocation order


_CREATOR = ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor_creator.py"
_ADAPTIVE = ROOT / "tensorrt_llm/_torch/moe/fused_moe/adaptive_eplb"
# torch calls that allocate a tensor.
_ALLOCATIONS = {
    "empty",
    "zeros",
    "ones",
    "full",
    "tensor",
    "arange",
    "rand",
    "randn",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "empty_strided",
}


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _function(tree: ast.AST, name: str, cls: str | None = None) -> ast.FunctionDef:
    scope = tree
    if cls is not None:
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node: ast.AST) -> list[tuple[int, str]]:
    """``(line, dotted callee)`` of every call under ``node``, in source order."""
    found = []
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            found.append((call.lineno, ast.unparse(call.func)))
    return sorted(found)


def _first(calls: list[tuple[int, str]], suffix: str) -> int:
    lines = [line for line, name in calls if name.endswith(suffix)]
    assert lines, f"no call to {suffix}"
    return lines[0]


def test_the_load_balancer_prepares_its_runtime_before_the_kv_cache_is_sized():
    calls = _calls(_function(_tree(_CREATOR), "_create_py_executor"))
    prepared = _first(calls, "moe_load_balancer.prepare_runtime")
    # The KV cache is sized from free memory (no estimation) in build_managers, or from the
    # memory the estimation executor (built and warmed up in create_py_executor_instance) leaves.
    for later in (
        "KvCacheCreator",
        "kv_cache_creator.try_prepare_estimation",
        "kv_cache_creator.build_managers",
        "create_py_executor_instance",
        "kv_cache_creator.configure_kv_cache_capacity",
    ):
        assert prepared < _first(calls, later), later


def test_the_device_state_of_every_layer_exists_after_prepare_runtime():
    balancer = _tree(_ADAPTIVE / "balancer.py")
    calls = _calls(_function(balancer, "prepare_runtime", "AdaptiveMoeLoadBalancer"))
    # The layers' statistics and route tables are bound before the slot planes move.
    assert _first(calls, "prepare_layers") < _first(calls, "migrate_model_weights")
    bound = {name for _, name in _calls(_function(balancer, "prepare_device_state"))}
    assert {"manager.recording_flag", "manager.statistics", "manager.route_tables"} <= bound
    binds = {
        name for _, name in _calls(_function(_tree(_ADAPTIVE / "transport.py"), "prepare_layers"))
    }
    assert "layer.prepare_device_state" in binds
    # Each getter builds its buffer once; later callers (start_runtime) get the same tensor.
    for getter, field in (
        ("statistics", "_statistics"),
        ("route_tables", "_route_tables"),
        ("recording_flag", "_recording_flag"),
    ):
        body = _function(balancer, getter, "AdaptiveMoeLoadBalancer").body
        guard = next(node for node in body if isinstance(node, ast.If))
        assert ast.unparse(guard.test) == f"self.{field} is None", getter


@pytest.mark.parametrize("method", ["before_capture", "_calibrate", "start_runtime"])
def test_the_warmup_steps_allocate_no_tensor_of_their_own(method):
    """The calibration and the runtime start run in the CUDA graph warmup, which follows the KV
    cache's sizing when the estimation is skipped; the kernels they launch use the backend's
    buffers."""
    body = _function(_tree(_ADAPTIVE / "balancer.py"), method, "AdaptiveMoeLoadBalancer")
    allocations = [
        name
        for _, name in _calls(body)
        if name.startswith("torch.") and name.split(".")[-1] in _ALLOCATIONS
    ]
    assert not allocations, (method, allocations)


def test_a_calibration_returns_its_transient_memory_before_the_capture():
    """A calibration that is not read from the cache allocates transient tensors (the snapshots'
    scratch, the timer's inputs and routes); ``before_capture`` empties the allocator's cache right
    after it, as the capture's private pool cannot reuse those cached blocks."""
    balancer = _tree(_ADAPTIVE / "balancer.py")
    calls = _calls(_function(balancer, "before_capture", "AdaptiveMoeLoadBalancer"))
    calibrated = _first(calls, "self._calibrate")
    emptied = [line for line, name in calls if name == "torch.cuda.empty_cache"]
    assert emptied and min(emptied) > calibrated, (calibrated, emptied)
    assert min(emptied) < _first(calls, "self.start_runtime")


def test_the_runtime_keeps_its_buffers_on_the_host():
    """The runtime's copies of the device statistics and route tables are host (pinned) tensors,
    and none of its allocations names another device."""
    tree = _tree(_ADAPTIVE / "runtime.py")
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func).startswith("torch.")):
            continue
        if ast.unparse(call.func).split(".")[-1] not in _ALLOCATIONS:
            continue
        device = next((k.value for k in call.keywords if k.arg == "device"), None)
        where = f"runtime.py:{call.lineno}"
        if device is not None:
            assert isinstance(device, ast.Constant) and device.value == "cpu", where
        source = ast.unparse(call.args[0]) if call.args else ""
        if ast.unparse(call.func).endswith("_like") and ("storage" in source or "tables" in source):
            assert device is not None, where
