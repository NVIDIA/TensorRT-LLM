# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the generic hooks a model-owned MoE module needs for adaptive EPLB.

The functions under test are read from the source files by name and run on stand-in objects, so the
tests need neither a GPU nor the compiled extensions: the sm_107 Kimi K3 tactic key and its lookup in
the MegaMoE custom op, and the architectures the MoE load balancer balances under each mode.
``find_backends`` is covered in ``test_adaptive_eplb_transport.py``.
"""

import __future__

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[4]
MOE = ROOT / "tensorrt_llm/_torch/moe"
CUSTOM_OP = MOE / "custom_ops/cute_dsl_megamoe_custom_op.py"
LOAD_BALANCER = MOE / "fused_moe/moe_load_balancer.py"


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
    _load(CUSTOM_OP, ["_sm107_tactic_bucket", "_sm107_kimi_k3_problem_key"], namespace)
    namespace["_SM107_GENPHASE_SHAPE_TACTICS"] = table(namespace["_sm107_kimi_k3_problem_key"])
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
    namespace = {"Optional": object}
    names = [
        "moe_model_arch_list",
        "adaptive_only_moe_model_arch_list",
        "_pretrained_num_experts",
        "_balances_architecture",
    ]
    _load(LOAD_BALANCER, [*names, "moe_load_balancer_mode"], namespace)
    config = SimpleNamespace(
        moe_load_balancer=SimpleNamespace(**balancer),
        pretrained_config=SimpleNamespace(architectures=[architecture], num_experts=896),
    )
    mapping = SimpleNamespace(moe_ep_size=16, moe_cluster_size=1)
    return namespace["moe_load_balancer_mode"](config, mapping)


_STATIC = dict(mode="standard", layer_updates_per_iter=0)


def test_the_engine_balances_kimi_k31_under_adaptive_eplb_only():
    """Kimi K3.1 runs adaptive EPLB and default-slot online/redundant-slot standard EPLB through
    the engine's balancer, while 1:1 static placements (with initial_global_assignments or
    identity num_slots == num_experts and layer_updates_per_iter == 0) create no engine balancer."""
    k31 = "KimiK31ForConditionalGeneration"
    assert _eplb_mode(k31, mode="adaptive") == "adaptive"
    assert _eplb_mode(k31, **_STATIC) is None
    assert _eplb_mode(k31, mode="standard", layer_updates_per_iter=0, num_slots=896) is None
    assert (
        _eplb_mode(
            k31,
            mode="standard",
            layer_updates_per_iter=0,
            num_slots=896,
            initial_global_assignments={0: list(range(896))},
        )
        is None
    )
    assert _eplb_mode(k31, mode="standard", layer_updates_per_iter=1) == "online"
    assert _eplb_mode(k31, mode="standard", layer_updates_per_iter=1, num_slots=896) == "online"
    assert _eplb_mode(k31, mode="standard", layer_updates_per_iter=0, num_slots=900) == "static"
    assert _eplb_mode(k31, mode="per_layer_dynamic") is None
    # Kimi K3, in moe_model_arch_list, is balanced under every mode.
    k3 = "KimiK3ForConditionalGeneration"
    assert _eplb_mode(k3, **_STATIC) == "static"
    assert _eplb_mode(k3, mode="adaptive") == "adaptive"
    assert _eplb_mode("NoSuchMoeForCausalLM", mode="adaptive") is None
