# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transition matrix of the cache levels: the base default and the cells each method defines, the user's
overrides, validation, what is derived per life cycle. ONE rule (the owner's model): a cell can be taken exactly
when a behaviour defines it; between gpu.hi and gpu.lo the base default defines no cell, so a page moves there
only through a cell a METHOD defines, of any kind the method declares (SCOPE items 21, 22 and 24). The first
design's rule ("generated": every convertible pair got a kind from the level list) is gone, and so are its tests.

Pure Python: no manager is built and no GPU is used. The matrices on real managers:
``_torch/pyexecutor/kv_cache/test_level_mix_policy_api.py``.
"""

import itertools

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix as lm
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_matrix as mx

pytestmark = pytest.mark.cpu_only

KEEP, DEMOTE = "keep_precision", "demote_first"
SIX = ["gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo"]


# ---------------------------------------------------------------------------------------------
# "defined_cells": the base default + the cells of the configured method (what a manager uses)
# ---------------------------------------------------------------------------------------------

# method -> (levels, the plan that builds them, the matrix). Cells the base default defines: pressure to the next
# deeper level of the page's own precision, the return to the shallowest level of its own precision a request can
# read it in, main's prefetch below the GPU. Everything else is the method's, or not defined ("-").
METHODS = {
    "traditional offloading": (
        ["gpu.hi", "host.hi", "disk.hi"],
        ("offload", "gpu+host+disk", {}),
        [
            [".", "P pack", "-"],
            ["R unpack", ".", "P copy"],
            ["R unpack", "A copy", "."],
        ],
    ),
    # The method's cells: gpu.hi -> host.lo pressure, quantize; host.lo / disk.lo -> gpu.hi return, decode.
    "cold page offloading": (
        ["gpu.hi", "host.lo", "disk.lo"],
        ("cold_page", "gpu+host+disk", {}),
        [
            [".", "P enc", "-"],
            ["R dec", ".", "P copy"],
            ["R dec", "A copy", "."],
        ],
    ),
    "cold page offloading without a disk": (
        ["gpu.hi", "host.lo"],
        ("cold_page", "gpu+host", {}),
        [[".", "P enc"], ["R dec", "."]],
    ),
    # The method's ONE cell: gpu.hi -> gpu.lo pressure, quantize (SCOPE item 25: what was quantized never returns
    # to gpu.hi, so no cell leads from a low level into gpu.hi). The low chain and the returns into gpu.lo are the
    # base default.
    "cold page without re-quantization": (
        ["gpu.hi", "gpu.lo", "host.lo", "disk.lo"],
        ("no_requant_cold_page", "gpu+host+disk", {}),
        [
            [".", "P enc", "-", "-"],
            ["-", ".", "P copy", "-"],
            ["-", "R copy", ".", "P copy"],
            ["-", "R copy", "A copy", "."],
        ],
    ),
    # The method's one cell: gpu.hi -> gpu.lo algorithm, quantize. Nothing brings a low page back to gpu.hi.
    "mixed precision, two levels": (
        ["gpu.hi", "gpu.lo"],
        ("first_last_n", "gpu", {}),
        [[".", "A enc"], ["-", "."]],
    ),
    "mixed precision, four levels": (
        ["gpu.hi", "gpu.lo", "host.hi", "host.lo"],
        ("first_last_n", "gpu+host", {"host": 0.5}),
        [
            [".", "A enc", "P pack", "-"],
            ["-", ".", "-", "P copy"],
            ["R unpack", "-", ".", "-"],
            ["-", "R copy", "-", "."],
        ],
    ),
    "mixed precision, six levels": (
        ["gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo"],
        ("first_last_n", "gpu+host+disk", {"host": 0.5, "disk": 0.5}),
        [
            [".", "A enc", "P pack", "-", "-", "-"],
            ["-", ".", "-", "P copy", "-", "-"],
            ["R unpack", "-", ".", "-", "P copy", "-"],
            ["-", "R copy", "-", ".", "-", "P copy"],
            ["R unpack", "-", "A copy", "-", ".", "-"],
            ["-", "R copy", "-", "A copy", "-", "."],
        ],
    ),
    # A host that holds low precision only (SCOPE item 26): what leaves gpu.hi can only be stored in low
    # precision, so the pages the method keeps high are quantized when memory pressure takes them: the pressure
    # cell gpu.hi -> gpu.lo of cold page without re-quantization, BOTH next to the algorithm's own cell. A low
    # page goes gpu.lo -> host.lo under pressure and returns into gpu.lo; nothing returns to gpu.hi.
    "mixed precision with a low host only": (
        ["gpu.hi", "gpu.lo", "host.lo"],
        ("first_last_n", "gpu+host", {"host": 1.0}),
        [
            [".", "B enc", "-"],
            ["-", ".", "P copy"],
            ["-", "R copy", "."],
        ],
    ),
    # The hot / cold method: the same levels and cells, another policy class.
    "hot / cold, two levels": (["gpu.hi", "gpu.lo"], ("policy:least_recently_selected", "gpu", {}), [[".", "A enc"], ["-", "."]]),
    "hot / cold, four levels": (
        ["gpu.hi", "gpu.lo", "host.hi", "host.lo"],
        ("policy:least_recently_selected", "gpu+host", {"host": 0.5}),
        [
            [".", "A enc", "P pack", "-"],
            ["-", ".", "-", "P copy"],
            ["R unpack", "-", ".", "-"],
            ["-", "R copy", "-", "."],
        ],
    ),
}


def _method_plan(mode, hardware, fractions, **settings):
    gib = 1 << 30
    quota = {"gpu": {"gpu": 60 * gib}, "gpu+host": {"gpu": 60 * gib, "host": 100 * gib},
             "gpu+host+disk": {"gpu": 60 * gib, "host": 100 * gib, "disk": 400 * gib}}[hardware]
    mode, _, policy = mode.partition(":")
    if policy:
        settings["policy"] = policy
    model = lm.ModelDeclaration(
        "DSACacheManagerV2",
        (lm.LowFormat("fp8rope", frozenset({"convert"})), lm.LowFormat("cold_page_nvfp4")),
        (lm.LifeCycle("attention", (lm.Layer(True),)),),
    )
    return lm.build_level_plan(lm.LevelMixSettings(mode, lo_fraction=fractions, **settings), group_quota=quota, model=model)


@pytest.mark.parametrize("method", list(METHODS))
def test_each_method_is_the_base_default_plus_its_own_cells(method):
    levels, (mode, hardware, fractions), expected = METHODS[method]
    built = _method_plan(mode, hardware, fractions)
    matrix = built.matrix
    assert list(built.names) == levels and matrix.rule == "defined_cells"
    assert matrix.rows() == expected, "\n" + matrix.table()
    # The plan builds a GPU level below level 0 only as one that is read in place.
    assert [spec.read_in_place for spec in matrix.levels] == [name == "gpu.lo" for name in levels]
    # The base default never changes a precision: every cell that does is one the method wrote.
    base = mx.base_default_cells(matrix.levels, matrix.precision_list)
    for (src, dst), kind in base.items():
        assert matrix.levels[src].precision == matrix.levels[dst].precision or not matrix.precision_list
    written = {
        (levels[src], levels[dst])
        for src in range(len(levels))
        for dst in range(len(levels))
        if src != dst and matrix.kind(src, dst) is not mx.TransitionKind.FORBIDDEN and (src, dst) not in base
    }
    declared = {pair for pair, _ in mx.method_cells(matrix.levels, built.hot_pressure, built.policy)}
    assert written == declared, (written, declared)


def test_between_the_gpu_levels_only_a_methods_cell_exists_and_it_may_have_any_kind():
    """SCOPE items 21, 22 and 24. Between gpu.hi and gpu.lo a page moves only through a cell a METHOD defines:
    the base default defines none there. That cell may have any kind the method declares. "Cold page without
    re-quantization" follows the pressure machinery to choose its pages (memory pressure quantizes gpu.hi pages
    into gpu.lo, once; SCOPE item 25: what was quantized never returns to gpu.hi, the method defines no cell from
    a low level into gpu.hi): that is this method's algorithm, and the method is built like every other one."""
    assert "no_requant_cold_page" in lm.MODE_PRESETS and not hasattr(lm, "NO_PRESSURE_BETWEEN_GPU_LEVELS")
    for hardware, levels in (
        ("gpu", ["gpu.hi", "gpu.lo"]),
        ("gpu+host", ["gpu.hi", "gpu.lo", "host.lo"]),
        ("gpu+host+disk", ["gpu.hi", "gpu.lo", "host.lo", "disk.lo"]),
    ):
        built = _method_plan("no_requant_cold_page", hardware, {})
        rows = built.matrix.rows()
        assert list(built.names) == levels, built.names
        assert rows[0][1] == "P enc" and built.matrix.pressure_chain(0) == tuple(range(1, len(levels)))
        # no cell leads from a low level into gpu.hi (nothing is decoded) ...
        assert [rows[level][0] for level in range(1, len(levels))] == ["-"] * (len(levels) - 1)
        # ... and a low level below the GPU returns to gpu.lo by a plain copy, where its pages are read
        assert [rows[level][1] for level in range(2, len(levels))] == ["R copy"] * (len(levels) - 2)
        assert tuple(built.pressure_order[0]) == tuple(range(1, len(levels)))
    # A model with a layer group that is NOT read in gpu.lo (a sliding-window cache: its pages pass gpu.lo by, keep
    # their bytes below the GPU and are locked at gpu.hi): the low levels below the GPU return to gpu.hi, a cell
    # only such a page takes. gpu.lo itself never does.
    windowed = lm.ModelDeclaration(
        "DeepseekV4CacheManager",
        (lm.LowFormat("dsv4_records", frozenset({"convert"})),),
        (lm.LifeCycle("history", (lm.Layer(True),)), lm.LifeCycle("window", (lm.Layer(True, read_in_gpu_lo=False),))),
    )
    gib = 1 << 30
    built = lm.build_level_plan(
        lm.LevelMixSettings("no_requant_cold_page"),
        group_quota={"gpu": 60 * gib, "host": 100 * gib, "disk": 400 * gib},
        model=windowed,
    )
    assert built.matrix.rows() == [
        [".", "P enc", "-", "-"],
        ["-", ".", "P copy", "-"],
        ["R dec", "R copy", ".", "P copy"],
        ["R dec", "R copy", "A copy", "."],
    ], "\n" + built.matrix.table()
    assert built.matrix.return_targets("host.lo") == (1, 0) and built.matrix.return_targets("gpu.lo") == ()
    # "Demote first" in a policy mode: the user lets memory pressure quantize into gpu.lo next to the policy's
    # own cell: the pair is BOTH, and nothing leads from a low level back into gpu.hi.
    built = _method_plan("first_last_n", "gpu+host", {"host": 0.5}, hot_pressure="demote_first")
    assert built.matrix.rows()[0] == [".", "B enc", "-", "-"] and built.matrix.rows()[3] == ["-", "R copy", "-", "."]

    # The base default defines no cell between the two GPU levels, for any level list ...
    for levels in all_level_lists():
        if "gpu.lo" in levels:
            base = mx.base_default_cells([mx.matrix_level(name) for name in levels], True)
            assert (0, 1) not in base and (1, 0) not in base, levels
    # ... so a gpu.lo that no cell of a method fills is a start-up error ...
    four = ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
    assert "no behaviour defines a move into it" in error_of(lambda: mx.generate_transition_matrix(four))
    # ... and a cell a method writes there may have any kind: the matrix holds exactly that kind.
    returns = [(("gpu.lo", "gpu.hi"), "return"), (("host.lo", "gpu.hi"), "return")]
    for cells, hot, cold in (
        ([(("gpu.hi", "gpu.lo"), "pressure")] + returns, "P enc", "R dec"),
        ([(("gpu.hi", "gpu.lo"), "both")] + returns, "B enc", "R dec"),
        ([(("gpu.hi", "gpu.lo"), "algorithm"), (("gpu.hi", "gpu.lo"), "pressure")] + returns, "B enc", "R dec"),
        # (a page's own pressure target: the Python plan counts only a pressure or an algorithm cell as "fills
        # gpu.lo", so here host.lo -> gpu.lo is an algorithm's cell too)
        (
            [(("gpu.hi", "gpu.lo"), "page_pressure"), (("host.lo", "gpu.lo"), "algorithm"), (("host.lo", "gpu.hi"), "return")],
            "T enc",
            "-",
        ),
        ([(("gpu.hi", "gpu.lo"), "algorithm")], "A enc", "-"),
        ([(("gpu.hi", "gpu.lo"), "algorithm"), (("gpu.lo", "gpu.hi"), "algorithm")], "A enc", "A dec"),
        ([(("gpu.hi", "gpu.lo"), "algorithm"), (("gpu.lo", "gpu.hi"), "return")], "A enc", "R dec"),
    ):
        matrix = mx.generate_transition_matrix(four, cells=cells)
        assert (matrix.rows()[0][1], matrix.rows()[1][0]) == (hot, cold), (cells, matrix.table())
    # The cells of the mode itself, as the mode writes them.
    levels = ["gpu.hi", "gpu.lo", "host.lo", "disk.lo"]
    cells = mx.method_cells([mx.matrix_level(name, name == "gpu.lo") for name in levels], DEMOTE)
    assert cells == [(("gpu.hi", "gpu.lo"), "pressure")], cells
    assert mx.generate_transition_matrix(levels, hot_pressure=DEMOTE, cells=cells).rows() == [
        [".", "P enc", "-", "-"],
        ["-", ".", "P copy", "-"],
        ["-", "R copy", ".", "P copy"],
        ["-", "R copy", "A copy", "."],
    ]
    cells = mx.method_cells([mx.matrix_level(name, name == "gpu.lo") for name in levels], DEMOTE, unread_life_cycles=True)
    assert cells == [(("gpu.hi", "gpu.lo"), "pressure"), (("host.lo", "gpu.hi"), "return"), (("disk.lo", "gpu.hi"), "return")]
    # What stays refused there is refused by the rules every pair has: pressure only falls to a colder level, and
    # a return cell alone does not fill gpu.lo (a request brings back only what a behaviour put there before).
    assert "cannot be a pressure entry" in error_of(
        lambda: mx.generate_transition_matrix(four, cells=[(("gpu.hi", "gpu.lo"), "algorithm"), (("gpu.lo", "gpu.hi"), "pressure")])
    )
    assert "no behaviour defines a move into it" in error_of(
        lambda: mx.generate_transition_matrix(four, cells=[(("gpu.hi", "gpu.lo"), "return")])
    )
    # "Demote first" below the GPU: memory pressure quantizes on the way OUT of the GPU.
    built = _method_plan("cold_page", "gpu+host", {"host": 0.5}, hot_pressure="demote_first")
    assert list(built.names) == ["gpu.hi", "host.hi", "host.lo"] and built.matrix.rows()[0] == [".", "-", "P enc"]


def test_defined_cells_rules():
    four = ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
    # A low-precision GPU level that no behaviour fills is a start-up error.
    assert mx.RULES == ("defined_cells",) and mx.MATRIX_RULE == "defined_cells"
    assert "is gone" in error_of(lambda: mx.generate_transition_matrix(four, rule="generated"))
    message = error_of(lambda: mx.generate_transition_matrix(four))
    assert message == (
        "the low-precision GPU level gpu.lo is built, but no behaviour defines a move into it (no pressure or "
        "algorithm cell gpu.hi->gpu.lo): configure a policy that moves blocks there, or a mode without a "
        "low-precision GPU level."
    )
    assert "no behaviour defines a move into it" in error_of(lambda: _method_plan("policy:none", "gpu", {}))
    assert "no behaviour defines a move into it" in error_of(
        lambda: _method_plan("first_last_n", "gpu", {}, transitions={"gpu.hi->gpu.lo": "forbidden"})
    )
    cell = {("gpu.hi", "gpu.lo"): "algorithm"}
    # A policy that declares a cell memory pressure uses may take it too: the cell becomes BOTH.
    matrix = mx.generate_transition_matrix(four, cells=[*cell.items(), (("gpu.hi", "host.hi"), "algorithm")])
    assert matrix.rows()[0] == [".", "A enc", "B pack", "-"]
    # An algorithm may define any cell that has a conversion, also the way back up (the hot / cold method may
    # move a block that became hot again); it is not defined unless a behaviour says so.
    matrix = mx.generate_transition_matrix(four, cells=[*cell.items(), (("gpu.lo", "gpu.hi"), "algorithm")])
    assert matrix.rows()[1] == ["A dec", ".", "-", "P copy"]
    # A cell without a conversion is "not implemented yet", said at start-up.
    message = error_of(
        lambda: mx.generate_transition_matrix(four, cells=[*cell.items(), (("host.hi", "host.lo"), "algorithm")])
    )
    assert message == (
        "host.hi->host.lo cannot be defined: the conversion between a hi-precision level and a lo-precision level "
        "below cache level 0 does not exist yet."
    )
    # The user's rules write cells too: pressure_order moves the pressure cell of a row, transitions set a kind.
    matrix = mx.generate_transition_matrix(
        four, cells=cell, successor=[mx.GENERATED, None, mx.GENERATED, mx.GENERATED],
        transitions={"gpu.hi->host.lo": "pressure"},
    )
    assert matrix.rows()[:2] == [[".", "A enc", "-", "P enc"], ["-", ".", "-", "-"]]
    # A cell a policy bound to a built manager declares: pressure -> both, not defined -> algorithm; never against
    # the user's rules, never without a conversion.
    cold = _method_plan("cold_page", "gpu+host+disk", {}).matrix
    assert cold.rows()[0] == [".", "P enc", "-"]
    declared = mx.with_algorithm_cell(cold, "gpu.hi", "host.lo")
    assert declared.rows()[0] == [".", "B enc", "-"] and mx.with_algorithm_cell(declared, "gpu.hi", "host.lo") is declared
    assert mx.with_algorithm_cell(cold, "gpu.hi", "disk.lo").rows()[0] == [".", "P enc", "A enc"]
    by_user = _method_plan("cold_page", "gpu+host+disk", {}, transitions={"gpu.hi->host.lo": "pressure"}).matrix
    assert mx.with_algorithm_cell(by_user, "gpu.hi", "host.lo") is None
    assert mx.with_algorithm_cell(_method_plan("first_last_n", "gpu+host", {"host": 0.5}).matrix, "host.hi", "host.lo") is None


# ---------------------------------------------------------------------------------------------
# Helpers: the cells the tests below run on
# ---------------------------------------------------------------------------------------------


def every_cell(levels):
    """Every cell the rules allow, the way a method passes its cells (for the tests of overrides, chains and
    life cycles, which need pages to be able to reach every level): the algorithm's cell gpu.hi -> gpu.lo; when
    no high-precision level is below the GPU, memory pressure quantizes gpu.hi pages into the first low level
    BELOW the GPU (and an algorithm may take that cell too); an algorithm may move gpu.hi pages into every other
    low level below the GPU; every low level below the GPU returns to gpu.hi decoded. The rest is the base
    default. Between gpu.hi and gpu.lo there is only the algorithm's cell."""
    names = [level if isinstance(level, str) else level.name for level in levels]
    low_below_gpu = [name for name in names[1:] if name.endswith(".lo") and not name.startswith("gpu")]
    high_below = any(name.endswith(".hi") for name in names[1:])
    cells = []
    if "gpu.lo" in names:
        cells.append((("gpu.hi", "gpu.lo"), "algorithm"))
    for position, name in enumerate(low_below_gpu):
        cells.append((("gpu.hi", name), "both" if position == 0 and not high_below else "algorithm"))
        cells.append(((name, "gpu.hi"), "return"))
    return cells


def rows(levels, hot_pressure=KEEP, **settings):
    settings.setdefault("cells", every_cell(levels))
    return mx.generate_transition_matrix(levels, hot_pressure=hot_pressure, **settings).rows()


def matrix_of(levels, **settings):
    settings.setdefault("cells", every_cell(levels))
    return mx.generate_transition_matrix(levels, **settings)


def error_of(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


# ---------------------------------------------------------------------------------------------
# The matrices of "every cell", cell by cell (rows = from, columns = to)
# P pressure, A algorithm, B both, R return, - not defined, . the level itself
# ---------------------------------------------------------------------------------------------

EVERY_CELL = {
    "traditional manager (main's tiers)": (
        ["gpu.hi", "host.hi", "disk.hi"],
        dict(precision_list=False),
        [
            [".", "P pack", "-"],
            ["R unpack", ".", "P copy"],
            ["R unpack", "A copy", "."],
        ],
    ),
    "only low levels below the GPU": (
        ["gpu.hi", "host.lo", "disk.lo"],
        {},
        [
            [".", "B enc", "A enc"],
            ["R dec", ".", "P copy"],
            ["R dec", "A copy", "."],
        ],
    ),
    "two levels": (
        ["gpu.hi", "gpu.lo"],
        {},
        [[".", "A enc"], ["-", "."]],
    ),
    "four levels": (
        ["gpu.hi", "gpu.lo", "host.hi", "host.lo"],
        {},
        [
            [".", "A enc", "P pack", "A enc"],
            ["-", ".", "-", "P copy"],
            ["R unpack", "-", ".", "-"],
            ["R dec", "R copy", "-", "."],
        ],
    ),
    "six levels": (
        SIX,
        {},
        [
            [".", "A enc", "P pack", "A enc", "-", "A enc"],
            ["-", ".", "-", "P copy", "-", "-"],
            ["R unpack", "-", ".", "-", "P copy", "-"],
            ["R dec", "R copy", "-", ".", "-", "P copy"],
            ["R unpack", "-", "A copy", "-", ".", "-"],
            ["R dec", "R copy", "-", "A copy", "-", "."],
        ],
    ),
    "a low host only below two GPU levels": (
        ["gpu.hi", "gpu.lo", "host.lo"],
        {},
        [
            [".", "A enc", "B enc"],
            ["-", ".", "P copy"],
            ["R dec", "R copy", "."],
        ],
    ),
}


@pytest.mark.parametrize("name", list(EVERY_CELL))
def test_matrix_with_every_cell(name):
    levels, settings, expected = EVERY_CELL[name]
    matrix = matrix_of(levels, **settings)
    assert matrix.rows() == expected, "\n" + matrix.table()
    assert matrix.names == tuple(levels) and matrix.rule == "defined_cells"
    # A level to itself is "forbidden, plain copy".
    assert all(matrix.at(level, level) == mx.Transition(mx.TransitionKind.FORBIDDEN, lm.Conversion.COPY) for level in levels)


def test_chains_and_returns():
    """Pressure follows the PRESSURE / BOTH entry of every row; a request's return takes the plain-copy
    destination first and level 0 last."""
    six = matrix_of(SIX)
    assert six.successors() == (2, 3, 4, 5, None, None)
    assert [six.pressure_chain(level) for level in range(6)] == [(2, 4), (3, 5), (4,), (5,), (), ()]
    # gpu.lo has no return: its pages are read where they are, and nothing but an algorithm moves them to gpu.hi.
    assert [six.return_targets(level) for level in range(6)] == [(), (), (0,), (1, 0), (0,), (1, 0)]
    # Memory pressure never changes a precision here: no chain crosses from .hi to .lo.
    for level, chain in enumerate(six.pressure_chain(level) for level in range(6)):
        assert {SIX[below].split(".")[1] for below in chain} <= {SIX[level].split(".")[1]}
    # The first N / last N method alone (no cell but its own): a low level returns to gpu.lo only.
    method = mx.generate_transition_matrix(SIX, cells={("gpu.hi", "gpu.lo"): "algorithm"})
    assert [method.return_targets(level) for level in range(6)] == [(), (), (0,), (1,), (0,), (1,)]
    cold = mx.generate_transition_matrix(
        ["gpu.hi", "host.lo", "disk.lo"],
        cells=mx.method_cells([mx.matrix_level(name) for name in ["gpu.hi", "host.lo", "disk.lo"]], KEEP),
    )
    assert cold.pressure_chain(0) == (1, 2) and cold.return_targets("disk.lo") == (0,)
    # Without a precision list every level takes the next one and every level returns to level 0.
    traditional = mx.generate_transition_matrix(["gpu.hi", "host.hi", "disk.hi"], precision_list=False)
    assert traditional.successors() == (1, 2, None) and traditional.return_targets(2) == (0,)
    # What an algorithm may ask for: exactly the ALGORITHM and BOTH entries.
    assert six.algorithm_targets("gpu.hi") == (1, 3, 5) and not six.algorithm_may("gpu.hi", "host.hi")
    assert not cold.algorithm_may("gpu.hi", "host.lo") and not cold.algorithm_may("host.lo", "disk.lo")
    assert not six.algorithm_may("gpu.lo", "gpu.hi") and not six.algorithm_may("host.lo", "gpu.lo")


def test_without_a_methods_cell_memory_pressure_never_moves_a_page_between_the_gpu_levels():
    """gpu.hi and gpu.lo are managed independently (the owner, 2026-12-02 13:15Z, 13:19Z, 15:17Z): each sends its
    own pages down its own chain. With a method that defines only its algorithm's cell gpu.hi -> gpu.lo (first N /
    last N) nothing else moves a page between the two; a cell there exists only when a method (or the user's
    rules) writes it."""
    for levels, successor in (
        (["gpu.hi", "gpu.lo"], None),
        (["gpu.hi", "gpu.lo", "host.lo"], None),
        (["gpu.hi", "gpu.lo", "host.lo", "disk.lo"], None),
        (["gpu.hi", "gpu.lo", "host.hi", "host.lo"], 2),
        (SIX, 2),
    ):
        # The first N / last N method: the base default plus its one cell.
        matrix = mx.generate_transition_matrix(levels, cells={("gpu.hi", "gpu.lo"): "algorithm"})
        assert matrix.pressure_successor(0) == successor
        assert matrix.kind("gpu.hi", "gpu.lo") is mx.TransitionKind.ALGORITHM
        assert matrix.kind("gpu.lo", "gpu.hi") is mx.TransitionKind.FORBIDDEN
        for name in levels[1:]:
            if name.endswith(".lo"):
                assert matrix.kind(name, "gpu.hi") is mx.TransitionKind.FORBIDDEN  # nothing decodes by itself
    # A written cell is taken as written, whatever its kind.
    for kind, cell in (("pressure", "P enc"), ("both", "B enc")):
        matrix = mx.generate_transition_matrix(["gpu.hi", "gpu.lo"], transitions={"gpu.hi->gpu.lo": kind})
        assert matrix.rows()[0] == [".", cell] and matrix.pressure_successor(0) == 1
    matrix = mx.generate_transition_matrix(
        ["gpu.hi", "gpu.lo"], cells={("gpu.hi", "gpu.lo"): "algorithm"}, transitions={"gpu.lo->gpu.hi": "return"}
    )
    assert matrix.rows() == [[".", "A enc"], ["R dec", "."]] and matrix.return_targets("gpu.lo") == (0,)
    # Main's tier lists (no precision list) keep what main does with a second GPU tier.
    levels = [mx.matrix_level("gpu.hi"), mx.MatrixLevel("gpu1.hi", "gpu", "hi"), mx.matrix_level("host.hi")]
    assert mx.generate_transition_matrix(levels, precision_list=False).rows()[0] == [".", "P pack", "-"]


def all_level_lists():
    for size in range(0, 6):
        for rest in itertools.combinations(SIX[1:], size):
            yield ["gpu.hi", *rest]


def test_every_level_list_gives_a_valid_matrix():
    """The rules on the 32 level lists, with every cell and with the base default alone."""
    count = 0
    for levels in all_level_lists():
        matrix = matrix_of(levels)
        mx.validate_transition_matrix(matrix)
        base = mx.base_default_cells(matrix.levels, True)
        for src in range(len(levels)):
            pressure = [dst for dst in range(len(levels)) if matrix.kind(src, dst).by_pressure]
            assert len(pressure) <= 1 and all(dst > src for dst in pressure)  # V3
            for dst in range(len(levels)):
                entry = matrix.at(src, dst)
                if src == dst or entry.kind is mx.TransitionKind.FORBIDDEN:
                    continue
                assert entry.op is not None  # V2
                if entry.kind is mx.TransitionKind.RETURN:  # V4
                    assert dst == 0 or (levels[dst] == "gpu.lo" and entry.op is lm.Conversion.COPY)
                if levels[src].startswith("gpu") and levels[dst].startswith("gpu"):
                    # every_cell writes only the algorithm's cell there, and the base default none
                    assert entry.kind is mx.TransitionKind.ALGORITHM and (src, dst) not in base
                # No cell of the base default changes a precision.
                if (src, dst) in base:
                    assert entry.op not in (lm.Conversion.ENCODE, lm.Conversion.DECODE) or matrix.kind(src, dst) is not base[(src, dst)]
            if src and levels[src] != "gpu.lo":
                assert matrix.return_targets(src)  # V4: a page of the level can be taken back
        for (src, dst), kind in base.items():
            assert matrix.levels[src].precision == matrix.levels[dst].precision
        # The base default alone is a valid matrix exactly when no low level is built.
        if any(name.endswith(".lo") for name in levels):
            assert error_of(lambda: mx.generate_transition_matrix(levels))
        else:
            assert mx.generate_transition_matrix(levels).rows() == matrix.rows()
        count += 1
    assert count == 32


# ---------------------------------------------------------------------------------------------
# Overrides: rules.transitions and rules.pressure_order
# ---------------------------------------------------------------------------------------------

FOUR = ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]


def test_transitions_override_one_kind_per_pair():
    matrix = matrix_of(
        FOUR, transitions={"gpu.hi->host.lo": "forbidden", "gpu.hi->host.hi": "both", "gpu.hi->disk.lo": "both"}
    )
    assert matrix.rows()[0] == [".", "A enc", "B pack", "-"]
    # A pair that names a level that is not built is dropped; the rest is recorded.
    assert matrix.overrides == (("gpu.hi", "host.lo", "forbidden"), ("gpu.hi", "host.hi", "both"))
    # An override to PRESSURE / BOTH makes the pair the successor of its row; the cell that was the successor is
    # no longer defined (a row has one pressure cell).
    matrix = matrix_of(FOUR, transitions={("gpu.hi", "host.lo"): mx.TransitionKind.PRESSURE})
    assert matrix.rows()[0] == [".", "A enc", "-", "P enc"] and matrix.pressure_successor(0) == 3
    # The conversion of a pair cannot be overridden: only who may take it.
    assert matrix.op("gpu.hi", "host.lo") is lm.Conversion.ENCODE


def test_pressure_order_sets_the_successor():
    matrix = matrix_of(SIX, successor=[mx.GENERATED, "disk.lo", None, mx.GENERATED, mx.GENERATED, mx.GENERATED])
    assert matrix.successors() == (2, 5, None, 5, None, None)
    assert matrix.rows()[1] == ["-", ".", "-", "-", "-", "P copy"]
    assert matrix.successor_overrides == ((1, 5), (2, None))
    message = error_of(lambda: matrix_of(FOUR, successor=[mx.GENERATED, 2, mx.GENERATED, mx.GENERATED]))
    assert message == (
        "the pressure route of gpu.lo names host.hi: pages under pressure move only to a colder level they can "
        "be converted into."
    )


@pytest.mark.parametrize(
    "transitions, message",
    [
        (  # V2
            {"host.hi->host.lo": "algorithm"},
            "host.hi->host.lo cannot be algorithm: a page of host.hi cannot be converted into what host.lo stores "
            "(a hi-precision page and a lo-precision level below cache level 0).",
        ),
        (  # V3: one successor per level
            {"gpu.hi->host.hi": "both", "gpu.hi->host.lo": "pressure"},
            "kv_cache_config.level_mix.rules.transitions gives gpu.hi more than one pressure entry (host.hi, "
            "host.lo): a level has one pressure successor.",
        ),
        (  # V3: only downwards
            {"host.lo->gpu.lo": "pressure"},
            "kv_cache_config.level_mix.rules.transitions['host.lo->gpu.lo'] cannot be a pressure entry: pages "
            "under pressure only fall to a colder level.",
        ),
        (  # V4: a level keeps a way back
            {"host.hi->gpu.hi": "forbidden"},
            "no return cell is defined for host.hi: a page there could never be used again.",
        ),
        (  # the successor of a row cannot silently lose its kind
            {"gpu.hi->host.hi": "return"},
            "kv_cache_config.level_mix.rules.transitions makes gpu.hi->host.hi return, but it is where the pages "
            "of gpu.hi go under memory pressure; give gpu.hi another pressure entry, or write "
            "rules.pressure_order['gpu.hi'] = ['drop'] if its pages are meant to be dropped.",
        ),
        (
            {"gpu.hi->host.hi": "forbidden"},
            "kv_cache_config.level_mix.rules.transitions makes gpu.hi->host.hi forbidden, but it is where the "
            "pages of gpu.hi go under memory pressure; give gpu.hi another pressure entry, or write "
            "rules.pressure_order['gpu.hi'] = ['drop'] if its pages are meant to be dropped.",
        ),
        (
            {"gpu.hi>host.hi": "both"},
            "kv_cache_config.level_mix.rules.transitions has the key 'gpu.hi>host.hi'; write it as "
            "'<from level>-><to level>'.",
        ),
        (
            {"gpu.hi->host.hi": "sideways"},
            "kv_cache_config.level_mix.rules.transitions['gpu.hi->host.hi'] = 'sideways' is not one of "
            "['forbidden', 'pressure', 'algorithm', 'both', 'return'].",
        ),
        (
            {"gpu.hi->tape.lo": "both"},
            "cache level name 'tape.lo' is not <hardware>.hi or <hardware>.lo.",
        ),
        (
            {"gpu.hi->gpu.hi": "both"},
            "kv_cache_config.level_mix.rules.transitions has gpu.hi->gpu.hi: from and to must differ.",
        ),
    ],
)
def test_refused_overrides(transitions, message):
    if "tape" in str(transitions):
        # A hardware name the level list does not know is not refused by its spelling: the pair is dropped
        # as "not built"; only a name that is not <hardware>.<hi|lo> is a spelling error.
        matrix_of(FOUR, transitions=transitions)
        message_of = error_of(lambda: matrix_of(FOUR, transitions={"gpu.hi->tape": "both"}))
        assert message_of == "cache level name 'tape' is not <hardware>.hi or <hardware>.lo."
        return
    assert error_of(lambda: matrix_of(FOUR, transitions=transitions)) == message


def test_what_is_allowed_now_that_there_is_one_rule():
    # An algorithm may define the decode of a low page (the hot / cold method may warm a block): V5 is gone.
    assert matrix_of(FOUR, transitions={"gpu.lo->gpu.hi": "algorithm"}).rows()[1] == ["A dec", ".", "-", "P copy"]
    assert matrix_of(FOUR, transitions={"host.lo->gpu.hi": "algorithm"}).rows()[3] == ["A dec", "R copy", "-", "."]
    # A low level that returns to gpu.lo needs no way back to gpu.hi.
    assert matrix_of(FOUR, transitions={"host.lo->gpu.hi": "forbidden"}).rows()[3] == ["-", "R copy", "-", "."]
    # A cell between the two GPU levels may have any kind (SCOPE item 24): a request's return gpu.lo -> gpu.hi.
    assert matrix_of(FOUR, transitions={"gpu.lo->gpu.hi": "return"}).rows()[1] == ["R dec", ".", "-", "P copy"]


def test_a_return_entry_ends_where_a_request_can_read():
    message = error_of(lambda: matrix_of(SIX, transitions={"disk.hi->host.hi": "return"}))
    assert message == (
        "disk.hi->host.hi cannot be a return entry: a request reads a page only in cache level 0, or in a level "
        "that is read in place when a plain copy brings the page there."
    )
    # The pressure route and an override must not contradict each other.
    message = error_of(
        lambda: matrix_of(
            FOUR, successor=[None, mx.GENERATED, mx.GENERATED, mx.GENERATED], transitions={"gpu.hi->host.hi": "pressure"}
        )
    )
    assert message == (
        "kv_cache_config.level_mix.rules.transitions makes gpu.hi->host.hi the pressure entry of gpu.hi, but "
        "rules.pressure_order['gpu.hi'] names drop; write one of the two."
    )
    # "Drop" with the successor entry made an algorithm entry is consistent: pressure drops, an algorithm may move.
    matrix = matrix_of(
        FOUR, successor=[None, mx.GENERATED, mx.GENERATED, mx.GENERATED], transitions={"gpu.hi->host.hi": "algorithm"}
    )
    assert matrix.rows()[0] == [".", "A enc", "A pack", "A enc"] and matrix.pressure_successor(0) is None


def test_level_list_checks():
    assert error_of(lambda: mx.generate_transition_matrix(["gpu.lo", "host.lo"])) == (
        "cache level 0 is gpu.lo, but it must be the high-precision GPU level: new tokens are written there."
    )
    assert "names a level twice" in error_of(lambda: mx.generate_transition_matrix(["gpu.hi", "host.lo", "host.lo"]))
    assert "the high one first" in error_of(lambda: mx.generate_transition_matrix(["gpu.hi", "host.lo", "host.hi"]))
    assert "are not next to each other" in error_of(
        lambda: mx.generate_transition_matrix(["gpu.hi", "host.hi", "disk.hi", "host.lo"])
    )
    assert "is not one of" in error_of(lambda: matrix_of(FOUR, hot_pressure="sideways"))
    # Main's tier lists (no precision list) are not held to the two-levels-per-hardware rule: a second GPU
    # tier that is not read in place is main's cold GPU tier.
    levels = [mx.matrix_level("gpu.hi"), mx.MatrixLevel("gpu1.hi", "gpu", "hi"), mx.matrix_level("host.hi")]
    matrix = mx.generate_transition_matrix(levels, precision_list=False)
    assert matrix.rows() == [[".", "P pack", "-"], ["R unpack", ".", "P copy"], ["R unpack", "-", "."]]


def test_plain_words_and_plain_data():
    matrix = matrix_of(FOUR)
    lines = matrix.describe()
    assert lines[0] == (
        "gpu.hi (GPU, high precision; new tokens are written here): under memory pressure its pages go to host.hi "
        "(lossless pack); an algorithm may move pages to gpu.lo (encode to low precision), host.lo (encode to low "
        "precision)."
    )
    assert lines[3].startswith("host.lo (host, low precision): under memory pressure a page nobody holds is dropped")
    assert "a page a request needs returns to gpu.lo (plain copy), else gpu.hi (decode from low precision)" in lines[3]
    data = matrix.to_dict()
    assert data["table"] == matrix.rows() and data["hot_pressure"] == KEEP and data["precision_list"]
    assert data["rule"] == "defined_cells" and "keep_precision_enters_gpu_lo" not in data
    assert data["entries"]["gpu.hi->gpu.lo"] == {"kind": "algorithm", "op": "encode"}
    assert data["entries"]["gpu.lo->gpu.hi"] == {"kind": "forbidden", "op": "decode"}
    assert data["entries"]["host.hi->host.lo"] == {"kind": "forbidden", "op": None}
    assert data["pressure_chains"][0] == ["gpu.hi", "host.hi", "drop"]
    assert data["returns"] == {"gpu.lo": [], "host.hi": ["gpu.hi"], "host.lo": ["gpu.lo", "gpu.hi"]}
    assert matrix.pairs()["host.lo->gpu.lo"] == "R copy" and "host.hi->host.lo" not in matrix.pairs()
    assert matrix.table().splitlines()[1].split("|")[1].strip() == "."
    # Read-only and hashable: two equal matrices are one key.
    assert hash(matrix) == hash(matrix_of(FOUR)) and matrix == matrix_of(FOUR)
    with pytest.raises(Exception):
        matrix.levels = ()


# ---------------------------------------------------------------------------------------------
# The matrix of a level plan: every mode is a level list + the cells of its method
# ---------------------------------------------------------------------------------------------

GIB = 1 << 30
MODEL = lm.ModelDeclaration(
    "DSACacheManagerV2",
    (lm.LowFormat("fp8rope", frozenset({"convert"})), lm.LowFormat("cold_page_nvfp4")),
    (lm.LifeCycle("attention", (lm.Layer(True),)),),
)


def plan(mode, quota, **settings):
    if mode == "policy":
        settings.setdefault("policy", "first_last_n")
    return lm.build_level_plan(lm.LevelMixSettings(mode, **settings), group_quota=quota, model=MODEL)


GPU = {"gpu": 60 * GIB}
HOST = {**GPU, "host": 100 * GIB}
DISK = {**HOST, "disk": 400 * GIB}


@pytest.mark.parametrize(
    "mode, quota, fractions, levels, chains",
    [
        ("offload", DISK, {}, ["gpu.hi", "host.hi", "disk.hi"], [(1, 2), (2,), ()]),
        ("cold_page", DISK, {}, ["gpu.hi", "host.lo", "disk.lo"], [(1, 2), (2,), ()]),
        ("cold_page", HOST, {}, ["gpu.hi", "host.lo"], [(1,), ()]),
        ("first_last_n", GPU, {}, ["gpu.hi", "gpu.lo"], [(), ()]),
        ("first_last_n", HOST, {"host": 0.5}, ["gpu.hi", "gpu.lo", "host.hi", "host.lo"], [(2,), (3,), (), ()]),
        ("first_last_n", DISK, {"host": 0.5, "disk": 0.5}, SIX, [(2, 4), (3, 5), (4,), (5,), (), ()]),
        # A host that holds low precision only: gpu.hi ends its chain.
        ("first_last_n", HOST, {"host": 1.0}, ["gpu.hi", "gpu.lo", "host.lo"], [(1, 2), (2,), ()]),
        # The hot / cold method: the same level lists and chains, another policy class.
        ("policy", GPU, {}, ["gpu.hi", "gpu.lo"], [(), ()]),
        ("policy", HOST, {"host": 0.5}, ["gpu.hi", "gpu.lo", "host.hi", "host.lo"], [(2,), (3,), (), ()]),
        ("policy", DISK, {"host": 0.5, "disk": 0.5}, SIX, [(2, 4), (3, 5), (4,), (5,), (), ()]),
    ],
)
def test_the_pressure_order_of_a_plan_is_the_chain_of_its_matrix(mode, quota, fractions, levels, chains):
    """ONE answer to "where do the pages of a level fall": the plan's pressure order is the pressure chain of
    its transition matrix (the copy of the old rule, ``_default_pressure_order``, is gone)."""
    built = plan(mode, quota, lo_fraction=fractions)
    assert list(built.names) == levels
    assert [tuple(order) for order in built.pressure_order] == chains
    assert [built.matrix.pressure_chain(level) for level in range(len(levels))] == chains
    assert built.matrix.precision_list == any(name.endswith(".lo") for name in levels)
    assert built.gpu_hi_can_evict == bool(chains[0])


def test_rules_reach_the_plan_matrix():
    built = plan(
        "first_last_n",
        HOST,
        lo_fraction={"host": 0.5},
        pressure_order={"gpu.lo": ["drop"]},
        transitions={"gpu.hi->host.lo": "forbidden"},
    )
    assert built.matrix.rows()[:2] == [[".", "A enc", "P pack", "-"], ["-", ".", "-", "-"]]
    assert built.describe().splitlines()[1].startswith("L1 gpu.lo") and "when full: drop" in built.describe().splitlines()[1]
    # The spelling of a rule is checked with the settings, before any level is built.
    assert "write it as" in error_of(
        lambda: lm.resolve_settings(lm.LevelMixSettings("first_last_n", transitions={"gpu.hi=>host.lo": "both"}))
    )
    # A rule that breaks the matrix is a start-up error of the plan.
    assert "cannot be a pressure entry" in error_of(
        lambda: plan("first_last_n", HOST, transitions={"host.lo->gpu.lo": "pressure"})
    )
    # A user's rule may let memory pressure take the policy's cell gpu.hi -> gpu.lo too (the row's successor then).
    assert plan("first_last_n", HOST, lo_fraction={"host": 0.5}, transitions={"gpu.hi->gpu.lo": "both"}).matrix.rows()[0] == [
        ".", "B enc", "-", "-"
    ]
    # The user may define a cell no behaviour defines, also a decode on purpose (an algorithm must ask for it).
    assert plan("first_last_n", HOST, transitions={"gpu.lo->gpu.hi": "algorithm"}).matrix.rows()[1][0] == "A dec"
    # A policy class's entries join the user's; the user's win.
    merged = mx.merge_transitions({"gpu.hi->host.lo": "forbidden"}, {("gpu.hi", "host.lo"): "both", ("gpu.hi", "disk.lo"): "both"})
    assert merged == {"gpu.hi->host.lo": "forbidden", "gpu.hi->disk.lo": "both"}


# ---------------------------------------------------------------------------------------------
# Per life cycle: where it holds slots, where its pages fall, where they return
# ---------------------------------------------------------------------------------------------

# Two life cycles: 0 = compressed history, read in place at gpu.lo; 1 = a sliding window (or recurrent
# state), never read there and kept as it is by the codec.


def holds_of(levels, hot_pressure=KEEP, pool_groups=None, **settings):
    matrix = matrix_of(levels, hot_pressure=hot_pressure, **settings)
    read = [(levels.index("gpu.lo"),) if "gpu.lo" in levels else (), ()]
    holds = mx.life_cycle_holds(matrix, read, pool_groups)
    mx.validate_life_cycles(matrix, holds)  # V6 holds for what the rule generates
    return matrix, holds, read


@pytest.mark.parametrize(
    "levels, window_holds, window_chain, window_returns",
    [
        (["gpu.hi", "host.hi", "disk.hi"], ["gpu.hi", "host.hi", "disk.hi"], ["host.hi", "disk.hi"], "gpu.hi"),
        (["gpu.hi", "host.lo", "disk.lo"], ["gpu.hi", "host.lo", "disk.lo"], ["host.lo", "disk.lo"], "gpu.hi"),
        # Low levels only below two GPU levels: the window falls gpu.hi -> host.lo; gpu.lo is not on its way.
        (["gpu.hi", "gpu.lo", "host.lo", "disk.lo"], ["gpu.hi", "host.lo", "disk.lo"], ["host.lo", "disk.lo"], "gpu.hi"),
        # Two levels: nothing below; a page nobody holds is dropped, a held page stays.
        (["gpu.hi", "gpu.lo"], ["gpu.hi"], [], None),
        # Four and six levels: only the high-precision levels.
        (["gpu.hi", "gpu.lo", "host.hi", "host.lo"], ["gpu.hi", "host.hi"], ["host.hi"], "gpu.hi"),
        (SIX, ["gpu.hi", "host.hi", "disk.hi"], ["host.hi", "disk.hi"], "gpu.hi"),
    ],
)
def test_a_life_cycle_that_is_never_read_in_the_low_gpu_level(levels, window_holds, window_chain, window_returns):
    matrix, holds, read = holds_of(levels)
    history, window = holds
    assert all(history), "the compressed history holds slots in every level"
    assert [name for name, has in zip(levels, window) if has] == window_holds
    chain, level = [], 0
    while (level := mx.pressure_target(matrix, window, level)) is not None:
        chain.append(levels[level])
    assert chain == window_chain
    for name in window_holds[1:]:
        assert levels[mx.return_level(matrix, window, read[1], levels.index(name))] == window_returns
    # The history returns to gpu.lo by a plain copy where that exists, else to gpu.hi.
    for level, name in enumerate(levels[1:], 1):
        if name == "gpu.lo":
            continue  # read where it is
        back = mx.return_level(matrix, history, read[0], level)
        assert levels[back] == ("gpu.lo" if name.endswith(".lo") and "gpu.lo" in levels else "gpu.hi")
    skipped = mx.skipped_layer_groups(holds)
    assert skipped == (None if all(window) else [[] if has else [1] for has in window])


def test_holds_exceptions():
    # A level nobody's pages reach holds nothing: gpu.lo told to drop, so nothing reaches host.lo from it, and
    # level 0 ends its own chain (first N / last N with a low host only).
    matrix = mx.generate_transition_matrix(
        ["gpu.hi", "gpu.lo", "host.lo"], cells={("gpu.hi", "gpu.lo"): "algorithm"}, successor=[mx.GENERATED, None, mx.GENERATED],
        transitions={"host.lo->gpu.lo": "return"},
    )
    holds = mx.life_cycle_holds(matrix, [(1,), ()], None)
    assert holds == ((True, True, False), (True, False, False))
    # A life cycle that shares a pool group of a level with one that holds slots there holds them too (case B):
    # at gpu.lo and so at every low-precision level.
    shared = [[0, 1], [0, 0], [0, 1], [0, 0]]
    _, holds, _ = holds_of(["gpu.hi", "gpu.lo", "host.hi", "host.lo"], pool_groups=shared)
    assert holds == ((True, True, True, True), (True, True, True, True))
    # V6 is checked for any holds table: a chain that ends where the life cycle has nothing is refused.
    matrix = matrix_of(["gpu.hi", "host.lo"])
    message = error_of(lambda: mx.validate_life_cycles(matrix, [(True, True), (True, False)]))
    assert message == (
        "layer group 1 holds slots in gpu.hi, whose pages fall to host.lo under memory pressure, but it holds "
        "slots in none of them: its pages would have nowhere to go."
    )
