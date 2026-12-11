# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``dense_gemm_pin``: wide decode dense projections on pinned split-K-1 cuBLASLt algorithms.

Where the calls are: on a TP4 generation server, a decode step above 512 rows runs every
layer's BF16 dense projections on the built-in ``Linear`` (``apply_linear`` ->
``UnquantizedLinearMethod`` -> ``F.linear``): the QKV projection ``[4608, 8192]``, ``o_proj``
``[8192, 2048]`` (the rank's column shard), and the MoE's replicated pool ``[4096, 8192]`` and
unpool ``[8192, 4096]``. ``F.linear`` takes cuBLAS's heuristic pick for the row count. On sm107
the library's own heuristic list holds, for some row bands, another split-K-1 kernel that runs
the same product faster:

========  ===========  ======================================  ===============================
site      rows         pinned configuration (algo 66)          built-in pick (``nvjet_sm107``)
========  ===========  ======================================  ===============================
qkv       744..768     tile 30, custom 0, cluster 6            ``192x128_64x11_2x2_2cta_h``
o_proj    584..640     tile 268, custom 2, cluster 5           ``192x160_64x9_2x1_2cta_v``
o_proj    744..768     tile 194, custom 2, cluster 5           ``128x256_64x9_2x1_2cta_v``
unpool    584..640     tile 414, custom 1, cluster 3           ``192x160_64x9_2x1_2cta_v``
pool      584..640     tile 21, custom 0, cluster 7            ``128x160_64x11_2x4_2cta_h``
pool      744..768     tile 29, custom 1, cluster 4            ``192x128_64x11_2x2_2cta_h``
========  ===========  ======================================  ===============================

``install`` re-classes each selected site's ``Linear`` in every layer with ``PinnedDenseLinear``
in front of the class it has (``dense_gemms``' ``MuseSparkOpenTepDenseLinear`` or the built-in
``Linear``). Its ``apply_linear`` runs the site's pinned algorithm (``PinnedDenseGemm``) for a
call it ``takes``: a 2-D contiguous BF16 input of a pinned row count on the module's own device,
the site's BF16 contiguous weight, no bias, no LoRA, the default GEMM backend, not compiling, and
no dense GEMM batch plan armed. Every other call is the class behind it, unchanged. The choice
reads shapes, dtypes and the row count only, so every rank takes the same path at every call.

Values. Bitwise the built-in path's: split-K 1 with the same 64-wide K step, so every output
element accumulates the same products in the same order. Measured on sm107 with cuBLASLt
13.8.0.4 at every pinned row count on the checkpoint's weights of 19 layers (layers 0 and 61
included) with four input kinds (normal, heavy-tailed with massive channels, zero rows, x30).
The pin is refused (``install`` raises ``ValueError``) on another device capability, another
cuBLASLt version, when the library's heuristic list does not hold a pinned configuration, or
when one fails ``cublasLtMatmulAlgoCheck`` (or asks for workspace) at a pinned row count.
"""

from __future__ import annotations

import ctypes
import functools
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

import torch

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm.logger import logger

#: The row counts a pin may cover: decode steps of 65..96 requests at K = 7 (8 rows each).
MIN_ROWS = 520
MAX_ROWS = 768
ROW_STEP = 8
#: The row counts searched for a pinned configuration in the library's heuristic list (the
#: list depends on the row count; a configuration found at one is checked at every pinned one).
SEARCH_ROWS = tuple(range(MIN_ROWS, 1024 + 1, ROW_STEP))
#: The device capabilities and cuBLASLt versions (``cublasLtGetVersion``) the pin is validated on.
VALIDATED_CAPABILITIES = frozenset({(10, 7)})
VALIDATED_LT_VERSIONS = frozenset({130800})

Config = Tuple[Tuple[str, int], ...]


def _config(tile: int, custom: int, cluster: int) -> Config:
    """A split-K-1, no-reduction, no-swizzle configuration of the 64-wide-K nvjet family
    (algo id 66, 35 stages) with ``tile``, ``custom`` option and ``cluster`` shape."""
    return (
        ("id", 66),
        ("tile", tile),
        ("splitk", 1),
        ("red", 0),
        ("swz", 0),
        ("custom", custom),
        ("stages", 35),
        ("inner", 0),
        ("cluster", cluster),
    )


#: The order sites are reported and installed in.
SITE_ORDER = ("qkv", "o_proj", "unpool", "pool")
#: Per site: the rank's weight shape ``(out_features, in_features)`` on a TP4 server.
SHAPES: Mapping[str, Tuple[int, int]] = {
    "qkv": (4608, 8192),
    "o_proj": (8192, 2048),
    "unpool": (8192, 4096),
    "pool": (4096, 8192),
}
#: Per site: ``((low, high), configuration)`` bands, the configuration pinned at every multiple
#: of 8 in ``low..high``.
PINS: Mapping[str, Tuple[Tuple[Tuple[int, int], Config], ...]] = {
    "qkv": (((744, 768), _config(30, 0, 6)),),
    "o_proj": (((584, 640), _config(268, 2, 5)), ((744, 768), _config(194, 2, 5))),
    "unpool": (((584, 640), _config(414, 1, 3)),),
    "pool": (((584, 640), _config(21, 0, 7)), ((744, 768), _config(29, 1, 4))),
}

# cuBLASLt enums (cublasLt.h).
_COMPUTE_32F = 68
_R_32F = 0
_R_16BF = 14
_DESC_TRANSA = 3
_DESC_TRANSB = 4
_PREF_MAX_WORKSPACE = 1
_OP_N = 0
_OP_T = 1
_HEURISTIC_COUNT = 128
#: The search preference's workspace: the pinned algorithms themselves run without one.
_SEARCH_WORKSPACE = 64 << 20
#: ``(name, attribute, size)`` of the configuration attributes a ``Config`` names.
_CONFIG_ATTRS = (
    ("id", 0, 4),
    ("tile", 1, 4),
    ("splitk", 2, 4),
    ("red", 3, 4),
    ("swz", 4, 4),
    ("custom", 5, 4),
    ("stages", 6, 4),
    ("inner", 7, 2),
    ("cluster", 8, 2),
)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heuristic(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def pinned_rows(low: int, high: int) -> FrozenSet[int]:
    """The multiples of 8 in the inclusive band ``low..high``.

    Raises:
        ValueError: for a band outside ``MIN_ROWS..MAX_ROWS`` or one with no multiple of 8.
    """
    if not MIN_ROWS <= low <= high <= MAX_ROWS:
        raise ValueError(
            f"[musespark_open] dense_gemm_pin rows {low}..{high} outside {MIN_ROWS}..{MAX_ROWS}"
        )
    rows = frozenset(r for r in range(low, high + 1) if r % ROW_STEP == 0)
    if not rows:
        raise ValueError(f"[musespark_open] dense_gemm_pin rows {low}..{high}: no multiple of 8")
    return rows


def site_table(site: str) -> Dict[int, Config]:
    """Row count -> pinned configuration of ``site``.

    Raises:
        ValueError: for an unknown site or overlapping bands.
    """
    if site not in PINS:
        raise ValueError(f"[musespark_open] dense_gemm_pin: unknown site {site!r}")
    table: Dict[int, Config] = {}
    for (low, high), config in PINS[site]:
        for rows in pinned_rows(low, high):
            if rows in table:
                raise ValueError(f"[musespark_open] dense_gemm_pin: {site} pins {rows} rows twice")
            table[rows] = config
    return table


def _library() -> ctypes.CDLL:
    """The cuBLASLt library this process's torch loaded (the one ``F.linear`` runs)."""
    if torch.cuda.is_available():
        # cuBLAS(Lt) loads lazily: one small GEMM makes sure it is mapped.
        x = torch.zeros(8, 8, device="cuda", dtype=torch.bfloat16)
        torch.matmul(x, x)
        torch.cuda.synchronize()
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libcublasLt.so" in line:
                return ctypes.CDLL(line.split()[-1])
    raise ValueError("[musespark_open] dense_gemm_pin: no cuBLASLt library is loaded")


def _check(status: int, what: str) -> None:
    if int(status) != 0:
        raise ValueError(f"[musespark_open] dense_gemm_pin: cuBLASLt {what} status {int(status)}")


class PinnedDenseGemm:
    """``F.linear(x, weight)`` for one site's BF16 ``[rows, in] x [out, in]`` on the pinned
    cuBLASLt algorithm of each pinned row count (built for the current device)."""

    def __init__(self, site: str) -> None:
        self.site = site
        self.out_features, self.in_features = SHAPES[site]
        self.table: Dict[int, Config] = site_table(site)
        self.rows = frozenset(self.table)
        self._reported = set()
        capability = tuple(torch.cuda.get_device_capability())
        if capability not in VALIDATED_CAPABILITIES:
            raise ValueError(
                f"[musespark_open] dense_gemm_pin is validated on sm_107 only, not sm_"
                f"{capability[0]}{capability[1]}"
            )
        lib = _library()
        self.version = int(lib.cublasLtGetVersion())
        if self.version not in VALIDATED_LT_VERSIONS:
            raise ValueError(
                f"[musespark_open] dense_gemm_pin is validated on cuBLASLt "
                f"{sorted(VALIDATED_LT_VERSIONS)}, not {self.version}"
            )
        self.device = torch.cuda.current_device()
        self._lib = lib
        self._handle = ctypes.c_void_p()
        _check(lib.cublasLtCreate(ctypes.byref(self._handle)), "create")
        self._desc = ctypes.c_void_p()
        _check(
            lib.cublasLtMatmulDescCreate(
                ctypes.byref(self._desc), ctypes.c_int(_COMPUTE_32F), ctypes.c_int(_R_32F)
            ),
            "matmul descriptor",
        )
        # D[out, rows] (column-major) = op_T(W as in x out column-major) x X (in x rows).
        for attr, op in ((_DESC_TRANSA, _OP_T), (_DESC_TRANSB, _OP_N)):
            value = ctypes.c_int32(op)
            _check(
                lib.cublasLtMatmulDescSetAttribute(
                    self._desc, ctypes.c_int(attr), ctypes.byref(value), ctypes.c_size_t(4)
                ),
                "transpose",
            )
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._weight_layout = self._layout(self.in_features, self.out_features, self.in_features)
        self._layouts: Dict[int, Tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        found = {config: self._find(config) for config in sorted(set(self.table.values()))}
        self._algos: Dict[int, _Algo] = {rows: found[self.table[rows]] for rows in self.rows}
        for rows in sorted(self.rows):
            workspace = self._algo_check(rows)
            if workspace != 0:
                raise ValueError(
                    f"[musespark_open] dense_gemm_pin: the pinned {site} algorithm asks for "
                    f"{workspace} bytes of workspace at {rows} rows"
                )

    def _layout(self, rows: int, cols: int, ld: int) -> ctypes.c_void_p:
        layout = ctypes.c_void_p()
        _check(
            self._lib.cublasLtMatrixLayoutCreate(
                ctypes.byref(layout),
                ctypes.c_int(_R_16BF),
                ctypes.c_uint64(rows),
                ctypes.c_uint64(cols),
                ctypes.c_int64(ld),
            ),
            "matrix layout",
        )
        return layout

    def _layouts_of(self, rows: int) -> Tuple[ctypes.c_void_p, ctypes.c_void_p]:
        if rows not in self._layouts:
            self._layouts[rows] = (
                self._layout(self.in_features, rows, self.in_features),
                self._layout(self.out_features, rows, self.out_features),
            )
        return self._layouts[rows]

    def _config(self, algo: _Algo) -> Tuple[Tuple[str, Optional[int]], ...]:
        config = []
        for name, attr, size in _CONFIG_ATTRS:
            value = ctypes.c_uint64(0)
            written = ctypes.c_size_t(0)
            status = self._lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                ctypes.c_int(attr),
                ctypes.byref(value),
                ctypes.c_size_t(size),
                ctypes.byref(written),
            )
            config.append((name, int(value.value) if int(status) == 0 else None))
        return tuple(config)

    def _find(self, config: Config) -> _Algo:
        """``config`` as the library's own heuristic result (never hand-built): the lists of the
        row counts it is pinned at first, then those of ``SEARCH_ROWS``."""
        preference = ctypes.c_void_p()
        _check(self._lib.cublasLtMatmulPreferenceCreate(ctypes.byref(preference)), "preference")
        try:
            limit = ctypes.c_uint64(_SEARCH_WORKSPACE)
            _check(
                self._lib.cublasLtMatmulPreferenceSetAttribute(
                    preference,
                    ctypes.c_int(_PREF_MAX_WORKSPACE),
                    ctypes.byref(limit),
                    ctypes.c_size_t(8),
                ),
                "preference workspace",
            )
            own = tuple(sorted(rows for rows, pinned in self.table.items() if pinned == config))
            for rows in own + tuple(r for r in SEARCH_ROWS if r not in own):
                x_layout, d_layout = self._layouts_of(rows)
                results = (_Heuristic * _HEURISTIC_COUNT)()
                count = ctypes.c_int(0)
                status = self._lib.cublasLtMatmulAlgoGetHeuristic(
                    self._handle,
                    self._desc,
                    self._weight_layout,
                    x_layout,
                    d_layout,
                    d_layout,
                    preference,
                    ctypes.c_int(_HEURISTIC_COUNT),
                    results,
                    ctypes.byref(count),
                )
                if int(status) != 0:
                    continue
                for i in range(count.value):
                    if self._config(results[i].algo) == config:
                        return _Algo((ctypes.c_uint64 * 8)(*list(results[i].algo.data)))
        finally:
            self._lib.cublasLtMatmulPreferenceDestroy(preference)
        raise ValueError(
            f"[musespark_open] dense_gemm_pin: cuBLASLt {self.version} lists no {self.site} "
            f"algorithm {dict(config)}"
        )

    def _algo_check(self, rows: int) -> int:
        x_layout, d_layout = self._layouts_of(rows)
        result = _Heuristic()
        _check(
            self._lib.cublasLtMatmulAlgoCheck(
                self._handle,
                self._desc,
                self._weight_layout,
                x_layout,
                d_layout,
                d_layout,
                ctypes.byref(self._algos[rows]),
                ctypes.byref(result),
            ),
            f"{self.site} algorithm check at {rows} rows",
        )
        return int(result.workspaceSize)

    def __call__(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The pinned product of a call ``takes`` accepted, on the current stream."""
        rows = hidden_states.shape[0]
        x_layout, d_layout = self._layouts[rows]
        output = torch.empty(
            (rows, self.out_features), device=hidden_states.device, dtype=torch.bfloat16
        )
        status = self._lib.cublasLtMatmul(
            self._handle,
            self._desc,
            ctypes.byref(self._alpha),
            ctypes.c_void_p(weight.data_ptr()),
            self._weight_layout,
            ctypes.c_void_p(hidden_states.data_ptr()),
            x_layout,
            ctypes.byref(self._beta),
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.byref(self._algos[rows]),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_void_p(torch.cuda.current_stream(hidden_states.device).cuda_stream),
        )
        if int(status) != 0:
            raise RuntimeError(
                f"[musespark_open] dense_gemm_pin: {self.site} cublasLtMatmul status {int(status)}"
            )
        return output

    def report(self, rows: int) -> None:
        """Log the first pinned call at each row count, so a served log shows what ran."""
        if rows not in self._reported:
            self._reported.add(rows)
            logger.info(
                f"[musespark_open] dense_gemm_pin: a {rows}-row {self.site} GEMM runs the pinned "
                f"algorithm"
            )

    def takes(self, module: Linear, hidden_states: torch.Tensor, bias, lora_params) -> bool:
        """Whether ``module.apply_linear(hidden_states, bias, ...)`` runs the pinned algorithm."""
        weight = getattr(module, "weight", None)
        fp8 = module.__dict__.get("_context_fp8")
        dispatcher = module.__dict__.get("_low_m_dispatcher")
        plan = getattr(getattr(dispatcher, "site", None), "plan", None)
        return (
            not torch.compiler.is_compiling()
            and bias is None
            and not lora_params
            and weight is not None
            and getattr(module, "bias", None) is None
            and getattr(module, "lora", None) is None
            and not getattr(module, "use_cute_dsl_bf16_gemm", False)
            and not getattr(module, "use_custom_cublas_mm", False)
            and getattr(plan, "batch", None) is None
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
            and hidden_states.device.index == self.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and hidden_states.shape[0] in self.rows
            and hidden_states.shape[1] == self.in_features
            and hidden_states.is_contiguous()
            and weight.device == hidden_states.device
            and weight.dtype == torch.bfloat16
            and tuple(weight.shape) == (self.out_features, self.in_features)
            and weight.is_contiguous()
            and not (fp8 is not None and fp8.takes(hidden_states, None))
        )


class PinnedDenseLinear:
    """Mixin re-classed in front of a dense ``Linear``'s class: pinned row counts on the pin."""

    _dense_gemm_pin: Optional[PinnedDenseGemm] = None

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        pin = self._dense_gemm_pin
        if pin is not None and pin.takes(self, input, bias, lora_params):
            pin.report(input.shape[0])
            return pin(input, self.weight)
        return super().apply_linear(input, bias, lora_params, layer_idx)


@functools.lru_cache(maxsize=None)
def _pinned_class(base: type) -> type:
    """``base`` with ``PinnedDenseLinear`` in front, one class per base."""
    return type(f"{base.__name__}DenseGemmPin", (PinnedDenseLinear, base), {})


def site_module(layer: torch.nn.Module, site: str) -> Optional[torch.nn.Module]:
    """The module of ``site`` in one decoder layer (None where the layer has none)."""
    if site in ("qkv", "o_proj"):
        attention = getattr(layer, "self_attn", None)
        return getattr(attention, "qkv_proj" if site == "qkv" else "o_proj", None)
    feed_forward = getattr(layer, "feed_forward", None)
    return getattr(feed_forward, "pooler" if site == "pool" else "unpooler", None)


def describe(sites: Iterable[str]) -> str:
    """The pinned bands of ``sites``, for the install line."""
    return "; ".join(
        f"{site} {SHAPES[site]} at "
        + ", ".join(
            f"{low}..{high} rows on tile {dict(config)['tile']} cluster {dict(config)['cluster']}"
            for (low, high), config in PINS[site]
        )
        for site in sites
    )


def install(model: torch.nn.Module, sites: Iterable[str]) -> Dict[str, PinnedDenseGemm]:
    """Re-class every layer's ``Linear`` of each of ``sites`` with ``PinnedDenseLinear`` in front;
    returns the pin of each site, built for the current device.

    Every layer and site is checked and every pin built before any module is re-classed.

    Raises:
        ValueError: for sites that are not a non-empty subset of ``SITE_ORDER``, a layer whose
            site is not a ``Linear`` of the site's shape, or a pin refused (see the module
            docstring).
    """
    wanted = set(sites)
    chosen = [site for site in SITE_ORDER if site in wanted]
    if not chosen or wanted - set(SITE_ORDER):
        raise ValueError(
            f"[musespark_open] dense_gemm_pin: sites {sorted(wanted)} are not a non-empty subset "
            f"of {list(SITE_ORDER)}"
        )
    layers = list(model.layers)
    modules: Dict[str, List[torch.nn.Module]] = {}
    for site in chosen:
        found = [site_module(layer, site) for layer in layers]
        wrong = [
            layer.layer_idx
            for layer, module in zip(layers, found)
            if not isinstance(module, Linear)
            or getattr(module, "weight", None) is None
            or tuple(module.weight.shape) != SHAPES[site]
        ]
        if wrong:
            raise ValueError(
                f"[musespark_open] dense_gemm_pin: layers {wrong} have no {site} Linear of shape "
                f"{SHAPES[site]}"
            )
        modules[site] = found
    pins = {site: PinnedDenseGemm(site) for site in chosen}
    for site in chosen:
        for module in modules[site]:
            if not isinstance(module, PinnedDenseLinear):
                module.__class__ = _pinned_class(type(module))
            module._dense_gemm_pin = pins[site]
    logger.info(
        f"[musespark_open] dense_gemm_pin: {describe(chosen)} (cuBLASLt "
        f"{pins[chosen[0]].version}, {len(layers)} layers); other calls keep the built-in "
        "F.linear"
    )
    return pins
