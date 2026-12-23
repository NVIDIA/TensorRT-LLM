# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_dense_gemm_pin``: the decode step's BF16 dense projections on pinned cuBLASLt algorithms.

A DEP rank runs every attention head and the whole MoE pool / unpool on its own requests, so a
decode step of ``b`` requests at K = 7 multiplies ``8 b`` rows by four replicated BF16 weights
per layer: the fused QKV projection ``[18432, 8192]``, the attention output projection
``[8192, 8192]``, the MoE pooler ``[4096, 8192]`` and unpooler ``[8192, 4096]``. Above 32 rows
the built-in ``Linear`` runs ``F.linear``, which takes cuBLAS's heuristic pick for the row
count. At some of the row counts a DEP16 GEN runs, that pick streams the weight well below the
rate another algorithm of the library's own heuristic list reaches on the same product
(``PINS``).

``install`` (at construction) re-classes those four ``Linear`` modules of every decoder layer
with ``PinnedDenseLinear`` in front of the class each has, unarmed: until ``arm`` hands them the
pins, every call is the class behind. ``arm`` (once the weights have loaded) gives them the
``DensePins`` that ``check`` built and proved. The construction may run under the loader's meta
initialization, where no tensor holds data, so nothing touches the device before ``check``.
An armed module's ``apply_linear`` runs the pinned algorithm for a call ``DensePins.takes``: a 2-D
contiguous BF16 input of a pinned row count for the weight's shape on the module's own device, a
BF16 contiguous weight of a pinned shape, no bias, no LoRA, no other GEMM backend selected on the
module, not compiling. Every other call is the class behind it, unchanged. The choice reads shapes,
dtypes and the row count only, so every rank takes the same path at every call.

Values: bitwise the built-in path's. Every pinned algorithm is split-K 1 with the 64-wide K
step of cuBLAS's own pick at that row count, so each output element accumulates the same
products in the same order. ``check`` proves it on the device before any module changes: for
every pinned (shape, row count) the pinned product of a seeded random weight with a normal and
a heavy-tailed input (massive channels, zero rows) must equal ``F.linear``'s bit for bit, or the
install is refused. It is also refused on another device capability or cuBLASLt version than
the table was measured on, when the library's heuristic list does not hold a pinned
configuration, or when ``cublasLtMatmulAlgoCheck`` fails or asks for workspace.

The cuBLASLt bindings (library lookup, algorithm and heuristic structures, enums) are the TEP
target's ``kernels.pool_gemm_pin.pin`` (``TEP_MODULES``), read, never changed.
"""

from __future__ import annotations

import ctypes
import functools
from importlib import import_module
from types import ModuleType
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from . import _tep

#: The log tag of this module.
TAG = "[musespark_open dep] dep_dense_gemm_pin:"

#: The TEP target modules this module reads (relative to ``_tep.TEP_PACKAGE``), and what for.
TEP_MODULES: Mapping[str, str] = {
    "kernels.pool_gemm_pin.pin": "the cuBLASLt bindings: library lookup, algorithm and heuristic "
    "structures, enums and configuration attributes",
    "ops.gemm.splitk_gemm": "the CuTe DSL cluster split-K BF16 GEMM (DSMEM owner reduction in "
    "cluster-rank order, one BF16 rounding, no separate reduce launch; wide64 for 33..128 rows)",
}

#: The split-K pins (off in this build: ``SPLITK_ENABLED``) add
#: ``SPLITK`` to the pins: the four sites at the listed decode row counts run the TEP target's split-K
#: kernel instead of the built-in low-M race (<= 32 rows) or F.linear (> 32 rows). Numerics: order-only
#: (Q2): FP32 sums of the same products in another K order, one BF16 rounding; a row's bits depend on
#: split_k only (not on the row count or the tile), so the path is batch-invariant. ``check`` proves
#: the row invariance and an error vs an FP64 product within F.linear's on the device, or refuses.
SPLITK_ENABLED = False

#: site -> ((row counts, (mma_m, mma_n, split_k, ab_stages)), ...): the pinned split-K tactics per decode row count.
#: 24 rows takes the 32-row tactic (same tile).
SPLITK: Mapping[str, Tuple[Tuple[Tuple[int, ...], Tuple[int, int, int, int]], ...]] = {
    "qkv": (((8,), (64, 8, 2, 18)), ((16,), (128, 16, 1, 9)), ((24, 32), (128, 32, 1, 8))),
    "o_proj": (
        ((8,), (128, 8, 1, 9)),
        ((16,), (128, 16, 1, 9)),
        ((24, 32), (128, 32, 1, 8)),
        ((40, 48, 56, 64), (64, 64, 1, 7)),
    ),
    "pool": (
        ((8,), (128, 8, 4, 9)),
        ((16,), (128, 16, 4, 8)),
        ((24, 32), (128, 32, 4, 6)),
        ((40, 48, 56, 64), (64, 64, 2, 9)),
    ),
    "unpool": (((8,), (128, 8, 1, 9)), ((16,), (128, 16, 1, 9)), ((24, 32), (128, 32, 1, 8))),
}
#: The row counts the split-K kernel takes in one launch, and with run_splitk_dense_tiles.
SPLITK_MAX_ROWS = 64
SPLITK_TILES_MAX_ROWS = 128


def splitk_enabled() -> bool:
    return SPLITK_ENABLED


def tep(name: str) -> ModuleType:
    """The TEP target's module ``name`` (a key of ``TEP_MODULES``), imported on first use.

    Raises:
        KeyError: for a module this target does not declare it reads.
    """
    if name not in TEP_MODULES:
        raise KeyError(f"{TAG} the dep target does not read the TEP module {name!r}")
    return import_module(f"{_tep.TEP_PACKAGE}.{name}")


#: The projections of a decoder layer: ``(N, K)`` of the BF16 weight ``[N, K]`` and the
#: attribute path of the ``Linear`` in the layer.
SITES: Mapping[str, Tuple[Tuple[int, int], Tuple[str, str]]] = {
    "qkv": ((18432, 8192), ("self_attn", "qkv_proj")),
    "o_proj": ((8192, 8192), ("self_attn", "o_proj")),
    "pool": ((4096, 8192), ("feed_forward", "pooler")),
    "unpool": ((8192, 4096), ("feed_forward", "unpooler")),
}

#: The device capabilities and cuBLASLt versions (``cublasLtGetVersion``) ``PINS`` is measured on.
VALIDATED_CAPABILITIES = frozenset({(10, 7)})
VALIDATED_LT_VERSIONS = frozenset({130800})

#: Rows of one request of a decode step: the last accepted token and 7 drafts.
ROW_STEP = 8
#: Above this many rows the built-in ``Linear`` no longer asks the low-M dispatcher.
LOW_M_ROWS = 32

#: The fields of a pinned algorithm's configuration (``cublasLtMatmulAlgoConfigGetAttribute``),
#: in the order of the TEP pin's ``_CONFIG_ATTRS``.
CONFIG_FIELDS = ("id", "tile", "splitk", "red", "swz", "custom", "stages", "inner", "cluster")
Config = Tuple[int, ...]


def _rows(first: int, last: int) -> Tuple[int, ...]:
    return tuple(range(first, last + 1, ROW_STEP))


#: site -> ((row counts, configuration), ...): the pinned algorithm per row count, measured on
#: sm107 / cuBLASLt 13.8.0 in 62-layer chains of distinct cold random weights captured in one
#: CUDA graph, then confirmed against ``F.linear`` in interleaved rounds: at each row count, the
#: fastest split-K-1 algorithm of the library's heuristic list that needs no workspace and whose
#: product equals ``F.linear``'s bit for bit, kept where it beats cuBLAS's own pick in both
#: measurements. The pinned row bands:
#:
#: * QKV: 96 and 104..128 rows (cuBLAS picks a 176x128 tile at 104..128). 136..256 rows: no
#:   algorithm beats the pick reproducibly.
#: * attention output: 96..112 and 200..224 rows.
#: * pool: 136..224 rows.
#: * unpool: 136..160 and 200..256 rows.
#:
#: Row counts not listed keep ``F.linear``.
PINS: Mapping[str, Tuple[Tuple[Tuple[int, ...], Config], ...]] = {
    "qkv": (
        ((96,), (66, 21, 1, 0, 0, 2, 35, 0, 7)),
        (_rows(104, 128), (66, 208, 1, 0, 0, 2, 35, 0, 5)),
    ),
    "o_proj": (
        (_rows(96, 112), (66, 27, 1, 0, 0, 2, 35, 0, 6)),
        (_rows(200, 224), (66, 193, 1, 0, 0, 2, 35, 0, 5)),
    ),
    "pool": (
        (_rows(136, 160), (66, 318, 1, 0, 0, 3, 35, 0, 6)),
        (_rows(168, 192), (66, 26, 1, 0, 0, 1, 35, 0, 6)),
        (_rows(200, 224), (66, 27, 1, 0, 0, 0, 35, 0, 8)),
    ),
    "unpool": (
        (_rows(136, 160), (66, 326, 1, 0, 0, 3, 35, 0, 11)),
        (_rows(200, 224), (66, 193, 1, 0, 0, 2, 35, 0, 5)),
        (_rows(232, 256), (66, 208, 1, 0, 0, 0, 35, 0, 8)),
    ),
}


def pinned_rows(site: str, pins: Optional[Mapping] = None) -> FrozenSet[int]:
    """The row counts ``pins`` (default ``PINS``) pins for ``site``."""
    pins = PINS if pins is None else pins
    return frozenset(row for rows, _ in pins.get(site, ()) for row in rows)


def check_table(pins: Optional[Mapping] = None) -> List[str]:
    """What is wrong with a pin table (empty: nothing). Pure.

    Every site is a ``SITES`` name; every row count a multiple of ``ROW_STEP`` above
    ``LOW_M_ROWS``, pinned once per site; every configuration has the ``CONFIG_FIELDS`` and
    split-K 1 (the built-in pick's summation order).
    """
    pins = PINS if pins is None else pins
    problems = []
    for site, cells in pins.items():
        if site not in SITES:
            problems.append(f"unknown site {site!r}")
            continue
        seen = set()
        for rows, config in cells:
            for row in rows:
                if row <= LOW_M_ROWS or row % ROW_STEP:
                    problems.append(f"{site}: {row} rows is not a multiple of 8 above 32")
                if row in seen:
                    problems.append(f"{site}: {row} rows pinned twice")
                seen.add(row)
            if len(config) != len(CONFIG_FIELDS):
                problems.append(f"{site}: configuration {tuple(config)} has not 9 fields")
            elif config[CONFIG_FIELDS.index("splitk")] != 1:
                problems.append(f"{site}: configuration {tuple(config)} is not split-K 1")
    return problems


class DensePins:
    """``F.linear(x, weight)`` for the pinned ``(N, K)`` weights at the pinned row counts, each
    on its pinned cuBLASLt algorithm, built for the current device.

    Raises:
        ValueError: at construction for a bad table, another device or cuBLASLt version, a
            configuration the heuristic list does not hold, or an algorithm check that fails or
            asks for workspace.
    """

    def __init__(self, pins: Optional[Mapping] = None) -> None:
        pins = PINS if pins is None else pins
        problems = check_table(pins)
        if problems:
            raise ValueError(f"{TAG} bad pin table: {'; '.join(problems)}")
        capability = tuple(torch.cuda.get_device_capability())
        if capability not in VALIDATED_CAPABILITIES:
            raise ValueError(
                f"{TAG} measured on sm_107 only, not sm_{capability[0]}{capability[1]}"
            )
        lt = tep("kernels.pool_gemm_pin.pin")
        self._lt = lt
        lib = lt._library()
        self.version = int(lib.cublasLtGetVersion())
        if self.version not in VALIDATED_LT_VERSIONS:
            raise ValueError(
                f"{TAG} measured on cuBLASLt {sorted(VALIDATED_LT_VERSIONS)}, not {self.version}"
            )
        self.device = torch.cuda.current_device()
        self._lib = lib
        self._handle = ctypes.c_void_p()
        self._ok(lib.cublasLtCreate(ctypes.byref(self._handle)), "create")
        self._desc = ctypes.c_void_p()
        self._ok(
            lib.cublasLtMatmulDescCreate(
                ctypes.byref(self._desc), ctypes.c_int(lt._COMPUTE_32F), ctypes.c_int(lt._R_32F)
            ),
            "matmul descriptor",
        )
        # D[N, rows] (column-major) = op_T(W as K x N column-major) x X (K x rows).
        for attr, op in ((lt._DESC_TRANSA, lt._OP_T), (lt._DESC_TRANSB, lt._OP_N)):
            value = ctypes.c_int32(op)
            self._ok(
                lib.cublasLtMatmulDescSetAttribute(
                    self._desc, ctypes.c_int(attr), ctypes.byref(value), ctypes.c_size_t(4)
                ),
                "transpose",
            )
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._layouts: Dict[Tuple[int, int], ctypes.c_void_p] = {}
        #: (N, K) -> rows -> (algorithm, weight layout, input layout, output layout)
        self._algos: Dict[Tuple[int, int], Dict[int, tuple]] = {}
        self._sites: Dict[Tuple[int, int], str] = {}
        for site, cells in pins.items():
            shape = SITES[site][0]
            self._sites[shape] = site
            for rows_list, config in cells:
                for rows in rows_list:
                    self._algos.setdefault(shape, {})[rows] = self._pin(shape, rows, tuple(config))
        self._reported = set()
        #: (N, K) -> rows -> split-K tactic (``SPLITK``, under ``SPLITK_ENABLED``)
        self._splitk: Dict[Tuple[int, int], Dict[int, object]] = {}
        self._sk = None
        if splitk_enabled() and SPLITK:
            import os

            sk = tep("ops.gemm.splitk_gemm")
            sk.configure(wide64=True)
            self._sk = sk
            self._pdl = os.environ.get("TRTLLM_ENABLE_PDL", "0") == "1"
            for site, cells in SPLITK.items():
                shape = SITES[site][0]
                self._sites[shape] = site
                n, k = shape
                for rows_list, fields in cells:
                    tactic = sk.SplitKTactic(*(int(f) for f in fields))
                    for rows in rows_list:
                        if rows % ROW_STEP or not 0 < rows <= SPLITK_TILES_MAX_ROWS:
                            raise ValueError(f"{TAG} split-K {site}: bad row count {rows}")
                        sk.validate_tactic(tactic, min(rows, SPLITK_MAX_ROWS), n, k)
                        self._splitk.setdefault(shape, {})[rows] = tactic

    @staticmethod
    def _ok(status: int, what: str) -> None:
        if int(status) != 0:
            raise ValueError(f"{TAG} cuBLASLt {what} status {int(status)}")

    def _layout(self, rows: int, cols: int) -> ctypes.c_void_p:
        if (rows, cols) not in self._layouts:
            layout = ctypes.c_void_p()
            self._ok(
                self._lib.cublasLtMatrixLayoutCreate(
                    ctypes.byref(layout),
                    ctypes.c_int(self._lt._R_16BF),
                    ctypes.c_uint64(rows),
                    ctypes.c_uint64(cols),
                    ctypes.c_int64(rows),
                ),
                "matrix layout",
            )
            self._layouts[rows, cols] = layout
        return self._layouts[rows, cols]

    def _config(self, algo) -> Config:
        values = []
        for _, attr, size in self._lt._CONFIG_ATTRS:
            value = ctypes.c_uint64(0)
            written = ctypes.c_size_t(0)
            status = self._lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                ctypes.c_int(attr),
                ctypes.byref(value),
                ctypes.c_size_t(size),
                ctypes.byref(written),
            )
            values.append(int(value.value) if int(status) == 0 else -1)
        return tuple(values)

    def _pin(self, shape: Tuple[int, int], rows: int, config: Config) -> tuple:
        """The pinned configuration as the library's own heuristic result at ``rows`` (never
        hand-built), checked to run without workspace."""
        n, k = shape
        layouts = (self._layout(k, n), self._layout(k, rows), self._layout(n, rows))
        lt = self._lt
        preference = ctypes.c_void_p()
        self._ok(self._lib.cublasLtMatmulPreferenceCreate(ctypes.byref(preference)), "preference")
        found = None
        try:
            for workspace in (0, lt._SEARCH_WORKSPACE):
                limit = ctypes.c_uint64(workspace)
                self._ok(
                    self._lib.cublasLtMatmulPreferenceSetAttribute(
                        preference,
                        ctypes.c_int(lt._PREF_MAX_WORKSPACE),
                        ctypes.byref(limit),
                        ctypes.c_size_t(8),
                    ),
                    "preference workspace",
                )
                results = (lt._Heuristic * lt._HEURISTIC_COUNT)()
                count = ctypes.c_int(0)
                status = self._lib.cublasLtMatmulAlgoGetHeuristic(
                    self._handle,
                    self._desc,
                    layouts[0],
                    layouts[1],
                    layouts[2],
                    layouts[2],
                    preference,
                    ctypes.c_int(lt._HEURISTIC_COUNT),
                    results,
                    ctypes.byref(count),
                )
                if int(status) != 0:
                    continue
                for i in range(count.value):
                    if self._config(results[i].algo) == config:
                        found = lt._Algo((ctypes.c_uint64 * 8)(*list(results[i].algo.data)))
                        break
                if found is not None:
                    break
        finally:
            self._lib.cublasLtMatmulPreferenceDestroy(preference)
        if found is None:
            raise ValueError(
                f"{TAG} cuBLASLt {self.version} lists no algorithm "
                f"{dict(zip(CONFIG_FIELDS, config))} for {rows} rows of [{n}, {k}]"
            )
        result = lt._Heuristic()
        self._ok(
            self._lib.cublasLtMatmulAlgoCheck(
                self._handle,
                self._desc,
                layouts[0],
                layouts[1],
                layouts[2],
                layouts[2],
                ctypes.byref(found),
                ctypes.byref(result),
            ),
            f"algorithm check at {rows} rows of [{n}, {k}]",
        )
        if int(result.workspaceSize) != 0:
            raise ValueError(
                f"{TAG} the pinned algorithm asks for {int(result.workspaceSize)} bytes of "
                f"workspace at {rows} rows of [{n}, {k}]"
            )
        return (found,) + layouts

    def shapes(self) -> Dict[Tuple[int, int], FrozenSet[int]]:
        """``(N, K)`` -> the pinned row counts (cuBLASLt pins and split-K cells)."""
        out = {shape: set(by_rows) for shape, by_rows in self._algos.items()}
        for shape, by_rows in self._splitk.items():
            out.setdefault(shape, set()).update(by_rows)
        return {shape: frozenset(rows) for shape, rows in out.items()}

    def _run_splitk(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, tactic
    ) -> torch.Tensor:
        rows = hidden_states.shape[0]
        output = torch.empty(
            (rows, weight.shape[0]), device=hidden_states.device, dtype=torch.bfloat16
        )
        if rows > SPLITK_MAX_ROWS:
            self._sk.run_splitk_dense_tiles(hidden_states, weight.t(), output, self._pdl, tactic)
        else:
            self._sk.run_splitk_dense(hidden_states, weight.t(), None, output, self._pdl, tactic)
        return output

    def __call__(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The pinned product of a call ``takes`` accepted, on the current stream."""
        rows = hidden_states.shape[0]
        tactic = self._splitk.get(tuple(weight.shape), {}).get(rows)
        if tactic is not None:
            return self._run_splitk(hidden_states, weight, tactic)
        algo, w_layout, x_layout, d_layout = self._algos[tuple(weight.shape)][rows]
        output = torch.empty(
            (rows, weight.shape[0]), device=hidden_states.device, dtype=torch.bfloat16
        )
        status = self._lib.cublasLtMatmul(
            self._handle,
            self._desc,
            ctypes.byref(self._alpha),
            ctypes.c_void_p(weight.data_ptr()),
            w_layout,
            ctypes.c_void_p(hidden_states.data_ptr()),
            x_layout,
            ctypes.byref(self._beta),
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.byref(algo),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_void_p(torch.cuda.current_stream(hidden_states.device).cuda_stream),
        )
        if int(status) != 0:
            raise RuntimeError(f"{TAG} cublasLtMatmul status {int(status)}")
        return output

    def takes(self, module, hidden_states, bias, lora_params) -> bool:
        """Whether ``module``'s GEMM of ``hidden_states`` runs a pinned algorithm."""
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(hidden_states, torch.Tensor):
            return False
        shape = tuple(weight.shape)
        pinned = set(self._algos.get(shape, ())) | set(self._splitk.get(shape, ()))
        return (
            bool(pinned)
            and not torch.compiler.is_compiling()
            and bias is None
            and not lora_params
            and getattr(module, "lora", None) is None
            and not getattr(module, "use_cute_dsl_bf16_gemm", False)
            and not getattr(module, "use_custom_cublas_mm", False)
            and hidden_states.is_cuda
            and hidden_states.device.index == self.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and hidden_states.shape[0] in pinned
            and hidden_states.shape[1] == weight.shape[1]
            and hidden_states.is_contiguous()
            and weight.device == hidden_states.device
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )

    def report(self, shape: Tuple[int, int], rows: int) -> Optional[str]:
        """The log line of the first pinned call of each (site, row count); None after that."""
        if (shape, rows) in self._reported:
            return None
        self._reported.add((shape, rows))
        return f"{TAG} a {rows}-row {self._sites.get(shape, shape)} GEMM runs its pinned algorithm"

    def prove_bitwise(self, seed: int = 0) -> List[str]:
        """Every pinned (shape, row count) whose product differs from ``F.linear``'s on a
        seeded random weight with a normal and a heavy-tailed input (empty: none)."""
        generator = torch.Generator(device="cuda").manual_seed(seed)
        differ = []
        for (n, k), by_rows in sorted(self._algos.items()):
            weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            weight.mul_(0.02)
            top = max(by_rows)
            normal = torch.randn(top, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            tailed = torch.randn(top, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            tailed.mul_(0.3)
            tailed[:, :16].mul_(200.0)
            tailed[::7] = 0
            for rows in sorted(by_rows):
                if rows in self._splitk.get((n, k), {}):
                    continue  # order-only cells: prove_order_only
                for x in (normal[:rows], tailed[:rows]):
                    if not torch.equal(self(x, weight), torch.nn.functional.linear(x, weight)):
                        differ.append(f"{self._sites.get((n, k))} at {rows} rows")
                        break
            del weight, normal, tailed
        torch.cuda.synchronize()
        return differ + self.prove_order_only(seed)

    def prove_order_only(self, seed: int = 0) -> List[str]:
        """Every split-K cell that is not order-only (empty: none): for a seeded random weight and a
        normal and a heavy-tailed input, (1) each row equals the same row of an 8-row call at the same
        split_k bit for bit (the row's sum depends on split_k only), and (2) the max and mean error vs
        the FP64 product are within F.linear's (x 1.25, + one BF16 ulp of the output scale)."""
        bad = []
        if not self._splitk:
            return bad
        generator = torch.Generator(device="cuda").manual_seed(seed + 1)
        sk = self._sk
        for (n, k), by_rows in sorted(self._splitk.items()):
            weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            weight.mul_(0.02)
            top = max(by_rows)
            normal = torch.randn(top, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            tailed = torch.randn(top, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            tailed.mul_(0.3)
            tailed[:, :16].mul_(200.0)
            tailed[::7] = 0
            for rows, tactic in sorted(by_rows.items()):
                t8 = sk.SplitKTactic(tactic.mma_m, 8, tactic.split_k, 2)
                for x in (normal[:rows].contiguous(), tailed[:rows].contiguous()):
                    got = self._run_splitk(x, weight, tactic)
                    head = self._run_splitk(x[:8].contiguous(), weight, t8)
                    ref = x.double() @ weight.double().t()
                    lin = torch.nn.functional.linear(x, weight)
                    e_new = (got.double() - ref).abs()
                    e_lin = (lin.double() - ref).abs()
                    ulp = ref.abs().max().item() * 2.0**-8
                    site = self._sites.get((n, k))
                    if not torch.equal(head, got[:8]):
                        bad.append(f"{site} at {rows} rows: not row-invariant")
                        break
                    if e_new.max().item() > 1.25 * e_lin.max().item() + ulp or (
                        e_new.mean().item() > 1.25 * e_lin.mean().item()
                    ):
                        bad.append(
                            f"{site} at {rows} rows: error {e_new.max().item():.3e} / "
                            f"{e_new.mean().item():.3e} vs F.linear {e_lin.max().item():.3e} / "
                            f"{e_lin.mean().item():.3e}"
                        )
                        break
            del weight, normal, tailed
        torch.cuda.synchronize()
        return bad


class PinnedDenseLinear:
    """Mixin re-classed in front of a projection ``Linear``'s class: pinned calls on the pins."""

    _dep_dense_pins: Optional[DensePins] = None

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        pins = self._dep_dense_pins
        if pins is not None and pins.takes(self, input, bias, lora_params):
            line = pins.report(tuple(self.weight.shape), input.shape[0])
            if line is not None:
                logger.info(line)
            return pins(input, self.weight)
        return super().apply_linear(input, bias, lora_params, layer_idx)


@functools.lru_cache(maxsize=None)
def _pinned_class(base: type) -> type:
    """``base`` with ``PinnedDenseLinear`` in front, one class per base."""
    return type(f"{base.__name__}DepDenseGemmPin", (PinnedDenseLinear, base), {})


def site_modules(model) -> Dict[str, List[torch.nn.Module]]:
    """``site`` -> the ``Linear`` of that site in every decoder layer of ``model``, in layer order.

    Raises:
        ValueError: if a layer lacks one, or its weight is not the site's ``[N, K]``.
    """
    out: Dict[str, List[torch.nn.Module]] = {site: [] for site in SITES}
    wrong = []
    for layer in model.layers:
        for site, (shape, (owner, name)) in SITES.items():
            module = getattr(getattr(layer, owner, None), name, None)
            weight = getattr(module, "weight", None)
            if (
                weight is None
                or tuple(weight.shape) != shape
                or not callable(getattr(module, "apply_linear", None))
            ):
                wrong.append(f"layer {getattr(layer, 'layer_idx', '?')} {site}")
                continue
            out[site].append(module)
    if wrong:
        raise ValueError(f"{TAG} no pinnable projection: {', '.join(wrong)}")
    return out


def check(model, pins: Optional[DensePins] = None) -> DensePins:
    """The pins for this device, proven bitwise against ``F.linear``, after checking the
    model's projections. Changes no module.

    Raises:
        ValueError: as ``DensePins`` and ``site_modules``, or for a pinned product that is not
            ``F.linear``'s bit for bit.
    """
    site_modules(model)
    pins = DensePins() if pins is None else pins
    differ = pins.prove_bitwise()
    if differ:
        raise ValueError(f"{TAG} not bitwise F.linear: {', '.join(differ)}")
    return pins


def install(model) -> Dict[str, int]:
    """Re-class the ``Linear`` of every site in every decoder layer with ``PinnedDenseLinear`` in
    front, unarmed; returns site -> modules re-classed. No device work.

    Raises:
        ValueError: as ``site_modules`` (nothing changes then).
    """
    counts = {}
    for site, modules in site_modules(model).items():
        for module in modules:
            if not isinstance(module, PinnedDenseLinear):
                module.__class__ = _pinned_class(type(module))
            module._dep_dense_pins = None
        counts[site] = len(modules)
    return counts


def arm(model, pins: DensePins) -> Dict[str, int]:
    """Hand ``pins`` to the installed modules of the pinned shapes; returns site -> modules
    armed. ``install`` at construction and ``check`` (on every rank) first."""
    counts = {}
    shapes = pins.shapes()
    for site, modules in site_modules(model).items():
        if SITES[site][0] not in shapes:
            continue
        for module in modules:
            if not isinstance(module, PinnedDenseLinear):
                raise ValueError(f"{TAG} {site} of a layer was not installed before arming")
            module._dep_dense_pins = pins
        counts[site] = len(modules)
    return counts


def describe(pins: Optional[Mapping] = None) -> str:
    """The pinned row counts per site, in words."""
    pins = PINS if pins is None else pins
    parts = []
    for site in pins:
        rows = sorted(pinned_rows(site, pins))
        if rows:
            parts.append(f"{site} at {len(rows)} row counts ({rows[0]}..{rows[-1]})")
    if splitk_enabled():
        for site, cells in SPLITK.items():
            rows = sorted(r for rs, _ in cells for r in rs)
            if rows:
                parts.append(f"{site} split-K at {len(rows)} row counts ({rows[0]}..{rows[-1]})")
    return "; ".join(parts) or "nothing pinned"
