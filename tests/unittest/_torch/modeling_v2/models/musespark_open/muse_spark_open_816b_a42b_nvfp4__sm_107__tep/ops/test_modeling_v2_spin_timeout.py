# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded device spin-waits (``ops/spin_timeout.py``, the ``spin_timeout`` lever).

* ``configure`` takes nanoseconds in ``0..MAX_TIMEOUT_NS``; the cache-key suffix is empty when off.
* The lever: an opt-in bitwise row with its MS parameter, served at sm107 TEP4 and TEP8, configured by
  ``lever_settings.apply``; the former environment variable is retired.
* The sites read the bound when they build, and their compiled-kernel caches key on it.
* Off (0), the row-split router's polls emit exactly the unbounded PTX, the SWA OTC tail keeps its source, and
  the pex kernel's bounded-wait statements sit under ``const_expr(self.spin_ns > 0)`` only.
* On, every bounded form reads ``%globaltimer`` and traps.
* PEXS-T8 traps on a slot-table overflow instead of clamping silently.

Source-level checks executed from the modules' text with stand-ins: no torch, no cutlass, no GPU.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[8]
_M = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)


def _exec(path, names, extra=None):
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    tree = ast.parse(path.read_text())
    wanted = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            wanted.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            wanted.append(node)
    namespace = dict(extra or {})
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _module(path):
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    namespace = {}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    return namespace


def test_configure_bound():
    ns = _module(_M / "ops/spin_timeout.py")
    assert ns["SPIN_TIMEOUT_NS"] == 0 and ns["cache_key"]() == ()
    ns["configure"](timeout_ns=60_000 * 10**6)
    assert ns["SPIN_TIMEOUT_NS"] == 60_000_000_000
    assert ns["cache_key"]() == (("spin_timeout_ns", 60_000_000_000),)
    ns["configure"](ns["MAX_TIMEOUT_NS"])
    for bad in (-1, ns["MAX_TIMEOUT_NS"] + 1):
        with pytest.raises(ValueError):
            ns["configure"](bad)
    ns["configure"](0)
    assert ns["SPIN_TIMEOUT_NS"] == 0 and ns["cache_key"]() == ()
    # No environment read: the lever settings are the only source.
    tree = ast.parse((_M / "ops/spin_timeout.py").read_text())
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr in ("environ", "getenv")
    ]


def _literal_dict_entry(tree, target, key):
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    return v
    raise AssertionError(f"{key} not found in {target}")


def test_lever_row_and_retired_name():
    path = _M / "levers.py"
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    tree = ast.parse(path.read_text())
    row = ast.unparse(_literal_dict_entry(tree, "LEVERS", "spin_timeout"))
    assert row == "Lever(Kind.BITWISE, NEVER, params=(Param('MS', 60000, low=1, high=600000),))"
    retired = ast.unparse(_literal_dict_entry(tree, "RETIRED", "MUSESPARK_OPEN_SPIN_TIMEOUT_MS"))
    assert retired == "PREFIX + 'SPIN_TIMEOUT__MS'"


def test_lever_is_registered_served_and_configured():
    dispatch = (_M / "dispatch.py").read_text()
    modeling = (_M / "modeling.py").read_text()
    settings = (_M / "lever_settings.py").read_text()
    tree = ast.parse(dispatch)
    paths = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "FastPath"
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "spin_timeout"
    ]
    assert len(paths) == 1 and paths[0].args[2].value == "construct" and len(paths[0].args) == 3
    names = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AnnAssign) and ast.unparse(n.target) == "LEVER_NAMES"
    ]
    assert len(names) == 1 and "'spin_timeout'" in ast.unparse(names[0].value)
    served = [
        n
        for n in ast.walk(ast.parse(modeling))
        if isinstance(n, ast.Assign) and any(ast.unparse(t) == "_SM107_LEVERS" for t in n.targets)
    ]
    assert len(served) == 1 and "'spin_timeout'" in ast.unparse(served[0].value)
    entry = [
        n
        for n in ast.walk(ast.parse(settings))
        if isinstance(n, ast.Tuple)
        and n.elts
        and isinstance(n.elts[0], ast.Constant)
        and n.elts[0].value == "ops.spin_timeout"
    ]
    assert len(entry) == 1
    assert ast.unparse(entry[0].elts[1]) == (
        "dict(timeout_ns=int(plan.param('spin_timeout', 'MS')) * 10 ** 6 if on('spin_timeout') else 0)"
    )
    assert ast.unparse(entry[0].elts[2]) == "dict(timeout_ns=0)"


def test_sites_read_the_bound_at_build_and_key_their_caches():
    pex = (_M / "ops/moe/pex_kernel.py").read_text()
    # Read in the kernel's constructor, never at import.
    assert "self.spin_ns = int(_spin_timeout.SPIN_TIMEOUT_NS)" in pex and "_SPIN_NS" not in pex
    experts = (_M / "ops/moe/pex_experts.py").read_text()
    assert experts.count("_spin_timeout.cache_key()") == 2  # the build key and the lookup key
    rrs = (_M / "ops/moe/router_row_split.py").read_text()
    assert "_compiled_round(512, _SPIN.SPIN_TIMEOUT_NS)(" in rrs
    # Whitespace-insensitive: the formatter may wrap the call's arguments across lines.
    assert "".join("src, True, trig, _SPIN.SPIN_TIMEOUT_NS)".split()) in "".join(rrs.split())
    assert rrs.count("_built_with(spin_ns)") == 2
    otc = (_M / "ops/attention/swa_t5_otc.py").read_text()
    assert "fn = _FN.get((index, spin_ns))" in otc and "bounded_source(SRC_OTC, spin_ns)" in otc
    hops = (_M / "kernels/drafter_hops/hops.py").read_text()
    assert (
        "timeout_ns=_spin.SPIN_TIMEOUT_NS" in hops
    )  # read at install; the rowshard compile keys on timeout_ns


def test_row_split_polls():
    ns = _exec(
        _M / "ops/moe/router_row_split.py",
        {"_POLL4", "_POLL1", "_bounded", "_poll4_text", "_poll1_text"},
    )
    assert ns["_poll4_text"](0) is ns["_POLL4"] and ns["_poll1_text"](0) is ns["_POLL1"]
    for text in (ns["_POLL4"], ns["_POLL1"]):
        assert "globaltimer" not in text and "trap" not in text
    for fn, ld in (("_poll4_text", "v4.b32"), ("_poll1_text", "global.b32")):
        text = ns[fn](3_000_000)
        assert text.count("%globaltimer") == 2 and "@p trap;" in text and "3000000;" in text
        assert text.count(ld) == 2  # the first poll before the timer, then the bounded loop
        assert text.startswith("{") and text.endswith("}")


def test_otc_bounded_source():
    ns = _exec(_M / "ops/attention/swa_t5_otc.py", {"_GT", "_WAITS", "bounded_source"})
    src = "pre\n" + "".join(old for old, _ in ns["_WAITS"]) + "post\n"
    assert ns["bounded_source"](src, 0) is src
    out = ns["bounded_source"](src, 7_000_000)
    assert out.count("__trap()") == 2 and out.count("%%globaltimer") == 4 and "7000000ull" in out
    assert "OTC_SPIN_TIMEOUT_NS" not in out
    with pytest.raises(RuntimeError):
        ns["bounded_source"]("no anchors", 1)


def test_pex_kernel_bounds_only_under_const_expr():
    path = _M / "ops/moe/pex_kernel.py"
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    tree = ast.parse(path.read_text())
    gated = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "spin_ns > 0" in ast.unparse(node.test):
            assert ast.unparse(node.test) == "cutlass.const_expr(self.spin_ns > 0)"
            gated += 1
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) in ("ptx.globaltimer_u64", "ptx.trap_if_late")
    ]
    # each bounded wait: the timer read before the loop and the check in its body, both under the gate
    assert gated == 10
    assert sum(ast.unparse(c.func) == "ptx.trap_if_late" for c in calls) == 5


def test_pexs_t8_traps_on_overflow():
    path = _M / "ops/moe/pexs_t8_kernel.py"
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    tree = ast.parse(path.read_text())
    clamps = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.unparse(n.test) in ("nn > cap", "nb > self.ms")
    ]
    assert len(clamps) == 2
    for clamp in clamps:
        assert "ptx.trap_if(Int32(1))" in ast.unparse(clamp)
