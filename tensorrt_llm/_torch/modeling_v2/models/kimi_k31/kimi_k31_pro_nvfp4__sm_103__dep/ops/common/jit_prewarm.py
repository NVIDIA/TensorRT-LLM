# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serving-path JIT of the Kimi K3.1 NVFP4 DEP target: compile at warmup what the serving path would compile
lazily, and report every compile after warmup.

Under attention DP the ranks run in lockstep, so one rank compiling a CuTe DSL kernel on the host (about 0.5-1 s)
stalls every other rank at the next collective. Several kernels of the context path compile one variant per
runtime shape class, on first use:

- the packed KDA prefill convolution (``kernels/ssm/kda_packed_prefill_conv``): one variant per (tokens in
  {4096, 8192, 12288}, requests 1-5, warps 1 or 2): 24 variants;
- the native MXFP8 low-M / mid-M GEMM (``kernels/gemm/mxfp8_lowm_gemm``): per projection (N, K), one kernel per
  tactic that ``select_lowm_tactic`` / ``select_preq_tactic`` picks for M = 1..256, plus the mid-M activation quant
  per (K, scale blocks);
- the R128c4 MXFP8 activation quant (``kernels/gemm/mxfp8_quantize_r128c4``): per K, one variant per
  ``default_config`` tile class of M x K;
- the GVR prefill Top-K engines (``kernels/attention/gvr_topk_decode_host.warmup_prefill``, already compiled on the
  first wide indexer call; called here too so the warmup does not depend on that call);
- FlashInfer's cute-dsl MXFP8 GEMM, which the ctx takes for its DEP / TEP projection shapes at M in (256, 8192]:
  compiled on its first call (one call per recorded shape at M = 257);
- cached builders whose key carries a row-count class (``COMPLETIONS``): the NVFP4 MegaMoE route + quant stage
  (quant rows 2 / 8 from 513 rows), the MoE prologue (weights mode from 65 rows, quant rows), the wide routing
  (8 or 16 tokens per CTA from 1025 rows), the MLA V-up gate (tensor-core path to 64 rows, single tile or chunk)
  and the MLA query chain (single chunk to 8 rows). Each key the warmup forward builds is completed with the
  other classes of its shape.

``TRTLLM_K31_NV_PREWARM_ALL=1`` compiles all of them after the first forward the engine runs (its warmup forward;
never under CUDA-graph capture), for the (N, K) projections that forward passed through the MXFP8 low-M checks,
and logs one line ``[K31 prewarm] rank R: compiled N variants ... in S s``. The compiles call the same cached
functions with the same arguments the serving path would, so the kernels that run are unchanged; only when they
are built moves.

``TRTLLM_K31_NV_JIT_WATCH=1`` (also on with PREWARM_ALL) times every ``cutlass.cute.compile`` call, arms the
engine's late-compile detector (``RuntimeHooks.late_compile_detect``, ``tensorrt_llm/_torch/late_compile.py``:
it also reports Triton JIT compiles), logs ``[K31 JIT] rank R: N compiles before serving (S s)`` once serving
starts and then one warning per compile ``[K31 JIT] late compile rank R: <kernel> at <site> (<args>) <ms> ms``, so
a served run can show zero late compiles. Both are off by default: unset, nothing here runs.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from tensorrt_llm.logger import logger

ENV_PREWARM = "TRTLLM_K31_NV_PREWARM_ALL"
ENV_WATCH = "TRTLLM_K31_NV_JIT_WATCH"


def prewarm_enabled() -> bool:
    return os.environ.get(ENV_PREWARM, "0") == "1"


def watch_enabled() -> bool:
    return prewarm_enabled() or os.environ.get(ENV_WATCH, "0") == "1"


def _rank() -> int:
    try:
        from tensorrt_llm._utils import mpi_rank

        return int(mpi_rank())
    except Exception:  # noqa: BLE001  (a log label only)
        return int(os.environ.get("SLURM_PROCID", os.environ.get("OMPI_COMM_WORLD_RANK", "-1")))


def _server_ready() -> bool:
    """Whether the executor finished its warmup (the engine detector's flag, set by ``mark_server_ready``)."""
    try:
        from tensorrt_llm._torch import late_compile

        return bool(late_compile._ready[0])
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------------------------------------------
# Watcher
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class WatchState:
    installed: bool = False
    before: int = 0
    before_ms: float = 0.0
    late: int = 0
    late_ms: float = 0.0
    summary_done: bool = False
    #: (kernel, site) -> count before serving
    sites: Dict[Tuple[str, str], int] = dataclasses.field(default_factory=dict)


WATCH = WatchState()


def _short(value: Any) -> Optional[str]:
    if isinstance(value, (bool, int, str)):
        return repr(value) if isinstance(value, str) else str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = (f"{f.name}={getattr(value, f.name)}" for f in dataclasses.fields(value))
        return f"{type(value).__name__}({', '.join(fields)})"
    if (
        isinstance(value, tuple)
        and len(value) <= 8
        and all(isinstance(v, (bool, int)) for v in value)
    ):
        return str(value)
    return None


def describe_compile(args: tuple, frame) -> Tuple[str, str, str]:
    """``(kernel, site, args)`` of one ``cute.compile`` call: the compiled object's name, the calling function
    (``file:line name``; for the cached builders it holds the variant key) and that function's scalar arguments."""
    target = args[0] if args else None
    kernel = getattr(target, "__qualname__", None) or type(target).__name__
    if frame is None:
        return kernel, "?", ""
    code = frame.f_code
    site = f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}"
    params = []
    for name in code.co_varnames[: code.co_argcount]:
        text = _short(frame.f_locals.get(name))
        if text is not None:
            params.append(f"{name}={text}")
    return kernel, site, ", ".join(params)


def _record(args: tuple, frame, ms: float) -> None:
    if _server_ready():
        WATCH.late += 1
        WATCH.late_ms += ms
        kernel, site, params = describe_compile(args, frame)
        logger.warning(
            f"[K31 JIT] late compile rank {_rank()}: {kernel} at {site} ({params}) {ms:.0f} ms "
            f"(#{WATCH.late} after warmup, {WATCH.late_ms / 1e3:.1f} s)"
        )
        return
    WATCH.before += 1
    WATCH.before_ms += ms
    kernel, site, _ = describe_compile(args, frame)
    key = (kernel, site.split(":")[0])
    WATCH.sites[key] = WATCH.sites.get(key, 0) + 1


class TimedCompile:
    """Stands in for ``cutlass.cute.compile``: times each call, then records it (``cute.compile[...]`` included)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        frame = sys._getframe(1)
        # Past the engine detector's own wrapper (late_compile._CuteCompile) to the builder that compiles.
        while frame is not None and frame.f_code.co_filename.endswith("late_compile.py"):
            frame = frame.f_back
        start = time.perf_counter()
        try:
            return self._inner(*args, **kwargs)
        finally:
            try:
                _record(args, frame, (time.perf_counter() - start) * 1e3)
            except Exception:  # noqa: BLE001  (the watcher must never break a compile)
                pass
            del frame

    def __getitem__(self, item: Any) -> "TimedCompile":
        return TimedCompile(self._inner[item])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install_watch() -> bool:
    """Wrap ``cutlass.cute.compile`` once per process (idempotent); False when CuTe DSL is missing."""
    if WATCH.installed:
        return True
    try:
        import cutlass.cute as cute
    except ImportError:
        return False
    if not isinstance(cute.compile, TimedCompile):
        cute.compile = TimedCompile(cute.compile)
    WATCH.installed = True
    return True


def late_compile_hooks(hooks):
    """``hooks`` with the engine's late-compile detector armed when the watcher is on, else ``hooks`` itself."""
    if not watch_enabled() or getattr(hooks, "late_compile_detect", True):
        return hooks
    return dataclasses.replace(hooks, late_compile_detect=True)


def _log_summary() -> None:
    WATCH.summary_done = True
    top = sorted(WATCH.sites.items(), key=lambda kv: -kv[1])[:6]
    tops = "; ".join(f"{kernel} ({site}) x{n}" for (kernel, site), n in top)
    logger.info(
        f"[K31 JIT] rank {_rank()}: {WATCH.before} compiles before serving ({WATCH.before_ms / 1e3:.1f} s); "
        f"prewarm {PREWARM.compiled} variants in {PREWARM.seconds:.1f} s; top: {tops}"
    )


# ---------------------------------------------------------------------------------------------------------------
# Prewarm
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class PrewarmState:
    pending: bool = False
    compiled: int = 0
    seconds: float = 0.0
    by_kind: Dict[str, int] = dataclasses.field(default_factory=dict)


PREWARM = PrewarmState()

#: Token counts and request counts the packed KDA prefill convolution serves (try_packed_prefill_conv).
PACKED_CONV_TOKENS = (4096, 8192, 12288)
PACKED_CONV_MAX_REQUESTS = 5
#: Largest context step (tokens per rank) the R128c4 activation quant configs are enumerated for.
QUANT_MAX_ROWS = 16384


def packed_conv_variants() -> List[Tuple[int, int, int]]:
    """Every (tokens, requests, warps) ``try_packed_prefill_conv`` can compile: two warps only from 3 requests."""
    return [
        (tokens, requests, warps)
        for tokens in PACKED_CONV_TOKENS
        for requests in range(1, PACKED_CONV_MAX_REQUESTS + 1)
        for warps in ((1, 2) if requests >= 3 else (1,))
    ]


def prewarm_packed_conv() -> int:
    import cuda.bindings.driver as cuda
    import torch

    from ....kernels.ssm import kda_packed_prefill_conv as conv

    device = torch.device("cuda", torch.cuda.current_device())
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    count = 0
    with torch.cuda.device(device):
        for tokens, requests, warps in packed_conv_variants():
            key = (device, tokens, requests, warps)
            if key not in conv._kernels:
                conv._kernels[key] = conv._compile(tokens, requests, warps, stream)
                count += 1
    return count


def _cache_size(fn) -> int:
    return fn.cache_info().currsize


def mxfp8_variants(
    shapes: Set[Tuple[int, int]], prequantized: Set[Tuple[int, int]]
) -> List[Tuple[str, tuple]]:
    """The distinct (builder, args) the low-M / mid-M GEMM entry points compile for M = 1..MAX_M: per (N, K) of
    ``run_mxfp8_lowm_gemm`` (``shapes``) and of ``run_mxfp8_lowm_prequantized`` (``prequantized``)."""
    from ....kernels.gemm import mxfp8_lowm_gemm as mx

    pdl = mx.get_env_enable_pdl()
    out: Dict[Tuple[str, tuple], None] = {}
    for n, k in sorted(shapes):
        for m in range(1, mx.MAX_M + 1):
            tactic = mx.select_lowm_tactic(m, n, k)
            if isinstance(tactic, mx.Mxfp8MidMTactic):
                out[("mid_quant", (k, mx._sf_blocks(tactic.mma_n) * tactic.m_tiles, pdl))] = None
                out[("mid", (n, k, tactic, pdl, False))] = None
            else:
                out[("low", (n, k, tactic, pdl, False))] = None
    for n, k in sorted(prequantized):
        for m in range(1, mx.MAX_M + 1):
            tactic = mx.select_preq_tactic(m, n, k)
            if isinstance(tactic, mx.Mxfp8MidMTactic):
                out[("mid", (n, k, tactic, pdl, True))] = None
            else:
                out[("low", (n, k, tactic, pdl, True))] = None
    return list(out)


def prewarm_mxfp8(
    shapes: Set[Tuple[int, int]], prequantized: Set[Tuple[int, int]]
) -> Tuple[int, int]:
    """Compile the low-M / mid-M GEMM variants and the R128c4 activation quant configs; ``(gemm, quant)`` counts."""
    from ....kernels.gemm import mxfp8_lowm_gemm as mx
    from ....kernels.gemm import mxfp8_quantize_r128c4 as q

    builders = {
        "low": mx._compiled_low_kernel,
        "mid": mx._compiled_mid_kernel,
        "mid_quant": mx._compiled_mid_quant,
    }
    before = sum(_cache_size(b) for b in builders.values())
    for kind, args in mxfp8_variants(shapes, prequantized):
        builders[kind](*args)
    gemm = sum(_cache_size(b) for b in builders.values()) - before
    pdl = q.get_env_enable_pdl()
    before = _cache_size(q._compiled)
    for k in sorted({k for _, k in shapes | prequantized}):
        if k % q.SF_VEC:
            continue
        for config in sorted({q.default_config(m, k) for m in range(1, QUANT_MAX_ROWS + 1)}):
            q._compiled(k, *config, pdl)
    return gemm, _cache_size(q._compiled) - before


def prewarm_flashinfer_ctx(shapes: Set[Tuple[int, int]]) -> int:
    """One FlashInfer cute-dsl MXFP8 GEMM per recorded ctx shape (``mxfp8_linear._FI_CUTEDSL_CTX_SHAPES``, taken at
    257 <= M <= 8192) on zero operands: its first call compiles (measured: 2 kernels, ~0.7 s, then no compile for any
    other M or shape), and the warmup forward's 12288-row steps never take that path. Returns the compiles seen."""
    import torch

    from ....ops.gemm import mxfp8_linear as ml

    fi_shapes = getattr(ml, "_FI_CUTEDSL_CTX_SHAPES", frozenset())
    targets = sorted(s for s in shapes if s in fi_shapes)
    if not targets or not hasattr(ml, "_run_flashinfer_ctx_gemm"):
        return 0
    before = WATCH.before + WATCH.late
    m = int(getattr(ml, "MXFP8_LOWM_MAX_M", 256)) + 1
    for n, k in targets:
        w = torch.zeros(n, k, dtype=torch.float8_e4m3fn, device="cuda")
        ws = torch.full((-(-n // 128) * (k // 128) * 512,), 127, dtype=torch.uint8, device="cuda")
        act, act_scale = ml.mxfp8_quantize_activation(
            torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
        )
        ml._run_flashinfer_ctx_gemm(act, act_scale, w, ws)
        del w, ws, act, act_scale
    torch.cuda.synchronize()
    return WATCH.before + WATCH.late - before


def prewarm_gvr_prefill() -> int:
    import torch

    from ....ops.attention import indexer_topk_prefill_gvr as gvr

    key = (torch.cuda.current_device(), 2048)
    if key in gvr._WARMED:
        return 0
    gvr.warmup_prefill(2048, gvr._WARMUP_COLUMNS)
    gvr._WARMED.add(key)
    return 1


class KeyRecorder:
    """Stands in for a cached builder while the first forward runs: records each positional key it is called
    with and forwards the call (attributes, e.g. ``cache_info``, go to the builder)."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn
        self.keys: Dict[tuple, None] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not kwargs:
            self.keys[args] = None
        return self.fn(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.fn, name)


_EXTRA_COMPLETIONS: List[Tuple[Any, str, Any]] = []


def register_completion(module: Any, builder_name: str, complete_fn: Any) -> None:
    """Allow a ModelCore to register its own cached-builder completion hook without family->target imports."""
    entry = (module, builder_name, complete_fn)
    if entry not in _EXTRA_COMPLETIONS:
        _EXTRA_COMPLETIONS.append(entry)


def completions() -> List[Tuple[Any, str, Any]]:
    """``(module, builder, complete(key) -> [(builder, key), ...])`` of the cached builders whose key carries a
    row-count class: every key the warmup builds, completed with the other classes of the same shape."""
    out: List[Tuple[Any, str, Any]] = list(_EXTRA_COMPLETIONS)
    try:
        from ....kernels.moe import moe_prologue as mp

        fast, plain = mp.WEIGHTS_BF16_F64_FAST, mp.WEIGHTS_BF16
        rows = (mp._QUANT_ROWS, mp._QUANT_ROWS_WIDE)

        def prologue(a):
            modes = (fast, plain) if a[1] in (fast, plain) else (a[1],)
            return [("_compiled", (a[0], w, a[2], r, *a[4:])) for w in modes for r in rows]

        out.append((mp, "_compiled", prologue))
    except (ImportError, AttributeError):
        pass
    try:
        from ....kernels.moe import route_tail as rt

        if hasattr(rt, "_compiled_wide"):
            out.append(
                (
                    rt,
                    "_compiled_wide",
                    lambda a: [("_compiled_wide", (8, 8)), ("_compiled_wide", (16, 16))],
                )
            )
    except ImportError:
        pass
    try:
        from ....kernels.attention import mla_vb_gate as vb

        if hasattr(vb, "_compile_tc"):
            tc = vb.tc_enabled()

            def gate(a):
                pdl, preload = a[0], a[1]
                keys = [("_compile", (pdl, preload, single)) for single in (True, False)]
                if tc:
                    keys += [
                        ("_compile_tc", (pdl, preload, vb.TC_WARPS, single))
                        for single in (True, False)
                    ]
                return keys

            out.append((vb, "_compile", gate))
            out.append((vb, "_compile_tc", gate))
    except ImportError:
        pass
    try:
        from ....kernels.attention import mla_nope_query_chain as nq

        if hasattr(nq, "_compile"):
            out.append(
                (
                    nq,
                    "_compile",
                    lambda a: [("_compile", (a[0], a[1], single)) for single in (True, False)],
                )
            )
    except ImportError:
        pass
    return out


_RECORDERS: List[Tuple[Any, str, KeyRecorder, Any]] = []


def _record_builders() -> None:
    for module, name, complete in completions():
        fn = getattr(module, name)
        if isinstance(fn, KeyRecorder):
            continue
        recorder = KeyRecorder(fn)
        setattr(module, name, recorder)
        _RECORDERS.append((module, name, recorder, complete))


def prewarm_completions() -> int:
    """Build the completed keys of every recorded builder, then put the builders back."""
    count = 0
    try:
        for module, name, recorder, complete in _RECORDERS:
            for key in list(recorder.keys):
                for target, args in complete(key):
                    builder = getattr(module, target)
                    builder = builder.fn if isinstance(builder, KeyRecorder) else builder
                    before = _cache_size(builder)
                    builder(*args)
                    count += _cache_size(builder) - before
    finally:
        for module, name, recorder, _ in _RECORDERS:
            if getattr(module, name) is recorder:
                setattr(module, name, recorder.fn)
        _RECORDERS.clear()
    return count


def begin() -> None:
    """At model import: install the watcher and start recording the MXFP8 low-M (N, K) shapes and the
    row-class builders' keys when enabled."""
    if watch_enabled():
        install_watch()
    if prewarm_enabled():
        from ....kernels.gemm import mxfp8_lowm_gemm as mx

        mx.record_lowm_shapes(True)
        try:
            _record_builders()
        except Exception as error:  # noqa: BLE001  (prewarm is an optimization)
            logger.warning(f"[K31 prewarm] key recording unavailable ({error!r})")
        PREWARM.pending = True


def run_prewarm() -> None:
    """Compile every variant (module docstring); a failing kind is logged and skipped (it stays lazy)."""
    import torch

    from ....kernels.gemm import mxfp8_lowm_gemm as mx
    from ....ops.attention.dsa_prefill_share import disagg_role

    start = time.perf_counter()
    role = disagg_role() or "aggregated"
    shapes, prequantized = mx.recorded_lowm_shapes()
    steps = [
        ("mxfp8", lambda: prewarm_mxfp8(shapes, prequantized)),
        ("row_classes", prewarm_completions),
        ("gvr_prefill", prewarm_gvr_prefill),
    ]
    if role != "generation":
        steps.insert(0, ("packed_conv", prewarm_packed_conv))
        steps.insert(
            2, ("flashinfer_ctx_gemm", lambda: prewarm_flashinfer_ctx(shapes | prequantized))
        )
    for kind, step in steps:
        t0 = time.perf_counter()
        try:
            result = step()
        except Exception as error:  # noqa: BLE001  (prewarm is an optimization; the lazy path stays)
            logger.warning(
                f"[K31 prewarm] rank {_rank()}: {kind} failed ({error!r}); it stays lazy"
            )
            continue
        counts = result if isinstance(result, tuple) else (result,)
        PREWARM.by_kind[kind] = sum(counts)
        logger.debug(f"[K31 prewarm] {kind}: {counts} in {time.perf_counter() - t0:.1f} s")
    torch.cuda.synchronize()
    mx.record_lowm_shapes(False)
    PREWARM.compiled = sum(PREWARM.by_kind.values())
    PREWARM.seconds = time.perf_counter() - start
    logger.info(
        f"[K31 prewarm] rank {_rank()} ({role}): compiled {PREWARM.compiled} variants "
        f"({', '.join(f'{k} {v}' for k, v in PREWARM.by_kind.items())}; MXFP8 low-M shapes "
        f"{sorted(shapes)} + prequantized {sorted(prequantized)}) in {PREWARM.seconds:.1f} s ({ENV_PREWARM})"
    )


def after_forward() -> None:
    """Called after each forward of the target: the pending prewarm once (outside capture), the watcher summary
    once serving has started. Two flag checks per forward otherwise."""
    if PREWARM.pending:
        import torch

        if not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling():
            PREWARM.pending = False
            run_prewarm()
    if WATCH.installed and not WATCH.summary_done and _server_ready():
        _log_summary()
