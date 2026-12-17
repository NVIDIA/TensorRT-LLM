# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_FA4: the DSpark drafter's windowed block attention as one FlashAttention-4 launch.

The drafter attends each block query to its non-causal window, keys ``[p - left, p + right]`` of the paged context
plus the block. The TRTLLM backend runs that as the trtllm-gen paged causal decode (with its log-sum-exp) and then the
native later-key merge: three launches a layer. FlashAttention-4's SM100-family forward (``flash_attn.cute``)
takes the non-causal window as it is (``window_size_left`` / ``window_size_right``) over the same paged HND pool (an
NHD view, no copy), with the query heads of a KV head packed into one tile, so the layer is one launch (plus its
split-KV combine). The block's K / V are already in the pool: the fused q / k norm + RoPE wrote them, as for the
decode.

Single-GPU microbenchmark at the DEP32 served shape (64 q / 4 kv heads, hd 128, window 4096, page 64, ~178K context; 5
cold pools, CUDA graph), us a layer at 10 / 8 requests: the served decode + MXFP8 merge 26.73 / 23.54, FlashAttention-4
with its split heuristic 18.89 / 18.08 (o_proj then quantizes its own input, ~2.5 us). Error against an fp32 reference
3.0e-3 vs the served path's 3.7e-3. The same BF16 operands, window and keys; a different reduction order, so not bitwise
the served path: drafter-only, gated on natural AL. The KV tile is the pool's page (128 x 64 at page 64), which takes
the kernel's TMA paged-KV path instead of its per-row path: 20.01 -> 18.64 / 19.03 -> 17.84 us a layer at 10 / 8
requests.

The hook (``modeling_dflash.install_block_attention``, on the drafter) is installed whenever ``flash_attn.cute``
imports: on the DEP4 accuracy pair GSM8K strict 0.9666 vs 0.9659 and the natural acceptance length on GSM8K -0.5 %.
The KV split count is FlashAttention-4's heuristic. A call outside the contract (dtypes, shapes, an FP8 pool,
torch.compile) or a build without ``flash_attn.cute`` keeps the paged decode + merge. Engagement: the install line and
one "taken" line per request count, from the code doing the work. The kernels compile on their first (eager, warmup)
call.

DRAFT_COMBINE_MXFP8: with KV splits, FlashAttention-4's forward ends with its split-KV combine; here that combine is
``kernels/attention/fa4_combine_mxfp8`` (the same kernel arithmetic, so the same BF16 output bit for bit) which also
writes the output's MXFP8 rows (bit for bit ``trtllm::mxfp8_quantize``) and zero-fills the o_proj's split-K output, and
hands them to the routed o_proj (``drafter_mxfp8.COMBINE_SLOT``): one launch instead of the combine + the o_proj's own
quantize launch, the GEMM operands unchanged. A forward without a combine (one split), or a combine call outside its
contract, runs as before.

DRAFT_FA4_PDL (with PDL): the forward launches as a programmatic dependent of the q / k norm + RoPE before it
(FlashAttention-4's forward has no PDL form), so its CTAs start, initialize their barriers, allocate tensor memory and
prefetch the TMA descriptors while the RoPE kernel drains. The forward class is FlashAttention-4's with one change: each
warp role (load, MMA, softmax, correction, epilogue) starts with ``griddepcontrol.wait``, so nothing past the prologue
reads Q / K / V or writes the outputs before the RoPE kernel has completed (``PDL_TRIGGER``, off: the load warp would
also release the split-KV combine right after its wait). Same arithmetic in the same order: the output is the plain
launch's bit for bit. The PDL forms compile into their own JIT cache (``fwd_m31pdl_<source md5>``) so a plain-launch
entry is never reused for them or vice versa. Engagement: one "DRAFT_FA4_PDL taken" line per process, from the call that
swaps the class in.

DRAFT_FA4_PREFIX_PREWAIT (with DRAFT_FA4_PDL): in a split whose first KV tile lies wholly before the block's appended
positions (``[seqlen_k - seqlen_q, seqlen_k)``, the only KV the RoPE + append predecessor writes), the load warp issues
that tile's K TMA before its ``griddepcontrol.wait``; Q and every later tile load after the wait, and the other warp
roles still wait first. The page table and sequence lengths it reads before the wait are written by earlier, completed
launches. The same loads into the same stages in the same order: the output is bit for bit. The load is
FlashAttention-4's own source with the two waits inserted (anchors checked; a source without them keeps the wait-first
form).

DRAFT_FA4_TRIGGER_BAND (with DRAFT_FA4_PDL): at the request counts in ``TRIGGER_REQUESTS`` the forward takes the
``PDL_TRIGGER`` form (the load warp releases the split-KV combine right after its wait; the prefix pre-wait is then not
used). The combine still waits for the forward to complete before it reads the partials, so the output is the same bit
for bit. Single-GPU 5-layer drafter chain at the DEP32 shape (window 4096, ~178K context), us a step against the
prefix pre-wait form: 3 requests +2.0..+2.4, 4 requests -4.1..-4.2, 5 / 6 / 8 requests +3.8..+6.4; so only 4 requests
take it. Engagement: one "DRAFT_FA4_TRIGGER_BAND taken" line per process.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.models import modeling_dflash as _dflash
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import drafter_mxfp8

#: Page sizes whose KV tile can match the page (the kernel's TMA paged-KV path).
PAGE_TILES = (64, 128)
TAG = "[M3.1 DEP] DEP_DRAFT_FA4"
HEAD_DIM = 128
#: The request counts a rank serves through the hook (inclusive); others keep the paged decode + merge.
MIN_REQUESTS, MAX_REQUESTS = 1, 64

_FWD: list = []
_COMBINE: list = []
#: DRAFT_FA4_PDL: {(FlashAttention-4's forward class, PDL_TRIGGER): (the PDL forward class, its JIT cache) or None
#: when it cannot be built}.
_PDL: dict = {}
#: The FlashAttention-4 SM100 forward's warp-role methods; each waits on the PDL predecessor first.
_FA4_ROLES = ("load", "mma", "softmax_loop", "correction_loop", "epilogue_s2g")
#: DRAFT_FA4_PDL: the load warp also releases the dependent (split-KV combine) right after its wait.
PDL_TRIGGER = False
#: DRAFT_FA4_TRIGGER_BAND: the request counts a rank runs with the load warp's trigger.
TRIGGER_REQUESTS = frozenset({4})
#: DRAFT_FA4_PDL: PDL launches traced into a compiled forward (one per compile; a diagnostic only, the engagement proof
#: is the forward starting before its predecessor ends in a kernel trace).
_PDL_BUILDS = [0]
#: DRAFT_FA4_PREFIX_PREWAIT: why the patched load was not built (empty when it was, or not tried).
_PREFIX_WHY: list = []
#: DRAFT_FA4_PREFIX_PREWAIT: why a forward with the patched load failed (the wait-first form runs from then on).
_PREFIX_FAILED: list = []
#: The source lines the patched load inserts its waits before (the first tile's K load; Q's first load; the
#: block-sparse producer).
_K0_ANCHOR = (
    "load_K(block=n_block_max - 1, producer_state=kv_producer_state, page_idx=page_idx)  # K0"
)
_Q0_ANCHOR = "load_Q(block=0, stage=0)"
_BS_ANCHOR = "kv_producer_state, q_producer_phase = produce_block_sparse_loads_sm100("


def _prefix_prewait_load(base):
    """DRAFT_FA4_PREFIX_PREWAIT: FlashAttention-4's ``base.load`` source with (1) ``griddepcontrol.wait`` before the
    first tile's K load unless that tile ends at or before ``seqlen_k - seqlen_q``, (2) ``griddepcontrol.wait`` before
    Q's first load and before the block-sparse producer; compiled in the forward module's globals. None (reason in
    ``_PREFIX_WHY``) when an anchor is missing or appears more than once."""
    import inspect
    import sys
    import textwrap

    del _PREFIX_WHY[:]
    try:
        fn = inspect.unwrap(base.load)
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError, AttributeError) as err:
        _PREFIX_WHY.append(f"no load source ({type(err).__name__})")
        return None
    lines = src.split("\n")
    # CuTe DSL's preprocessor transforms only a function whose source carries the jit decorator: keep it as a
    # plain ``@cute.jit`` line (the function this returns is already the jit function).
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    out = ["@cute.jit"]
    hits = {"k0": 0, "q0": 0, "bs": 0}
    for i, line in enumerate(lines):
        stripped = line.strip()
        ind = line[: len(line) - len(line.lstrip())]
        if stripped == _K0_ANCHOR and i and lines[i - 1].strip() == "if issue_kv_for_this_warp:":
            # The guard is the line before: insert the conditional wait above it.
            guard = out.pop()
            gind = guard[: len(guard) - len(guard.lstrip())]
            out += [
                f"{gind}if n_block_max * self.n_block_size > seqlen.seqlen_k - seqlen.seqlen_q:",
                f"{gind}    cute.arch.griddepcontrol_wait()",
                guard,
            ]
            hits["k0"] += 1
        elif stripped == _Q0_ANCHOR and i and lines[i - 1].strip() == "if issue_q_for_this_warp:":
            guard = out.pop()
            gind = guard[: len(guard) - len(guard.lstrip())]
            out += [f"{gind}cute.arch.griddepcontrol_wait()", guard]
            hits["q0"] += 1
        elif stripped.startswith(_BS_ANCHOR):
            out.append(f"{ind}cute.arch.griddepcontrol_wait()")
            hits["bs"] += 1
        out.append(line)
    if hits != {"k0": 1, "q0": 1, "bs": 1}:
        _PREFIX_WHY.append(f"load source anchors {hits}")
        return None
    # CuTe DSL re-reads a jit function's source by its module and file: compile it from a real file (named by its
    # md5) as its own module whose globals are the forward module's.
    text = "\n".join(out) + "\n"
    try:
        import hashlib
        import os
        import tempfile
        import types

        digest = hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()[:12]
        # A private directory of this process: nothing another user wrote is ever compiled.
        path = os.path.join(tempfile.mkdtemp(prefix="m31_fa4_prefix_load_"), f"load_{digest}.py")
        with open(path, "w") as f:
            f.write(text)
        name = f"m31_fa4_prefix_load_{digest}"
        mod = types.ModuleType(name)
        mod.__dict__.update(
            {k: v for k, v in sys.modules[fn.__module__].__dict__.items() if not k.startswith("__")}
        )
        mod.__file__ = path
        sys.modules[name] = mod
        exec(compile(text, path, "exec"), mod.__dict__)  # nosec B102 - our own generated source
    except Exception as err:  # noqa: BLE001 - the wait-first form keeps serving
        _PREFIX_WHY.append(f"patched load does not compile ({type(err).__name__}: {err})")
        return None
    return mod.__dict__.get("load")


#: The interface module-level name of the forward class.
_FWD_CLASS_NAME = "FlashAttentionForwardSm100"
#: The module-level name FlashAttention-4's forward calls its split-KV combine by.
_COMBINE_NAME = "_flash_attn_fwd_combine"
_LOGGED: set = set()


def _log_once(detail: str) -> None:
    if detail not in _LOGGED:
        _LOGGED.add(detail)
        logger.info(f"{TAG}: {detail}")


def fa4_forward():
    """``flash_attn.cute.interface._flash_attn_fwd``, or None when this build lacks it."""
    if not _FWD:
        fn = None
        try:
            from tensorrt_llm._torch.cute_dsl_utils import install_cutlass_dsl_compatibility

            install_cutlass_dsl_compatibility()
            from flash_attn.cute.interface import _flash_attn_fwd as fn
        except (ImportError, OSError, AttributeError) as err:
            _log_once(
                f"FlashAttention-4 unavailable ({type(err).__name__}: {err}); the paged decode runs"
            )
        _FWD.append(fn)
    return _FWD[0]


def _trigger_for(requests: int) -> bool:
    """Whether the forward's load warp releases the split-KV combine right after its wait at this request count."""
    return bool(PDL_TRIGGER) or requests in TRIGGER_REQUESTS


def _pdl_forward(fwd, trigger: Optional[bool] = None):
    """(the PDL forward class, its JIT cache) for DRAFT_FA4_PDL, or None (off, no PDL, or it cannot be built).
    ``trigger`` (default ``PDL_TRIGGER``): the load warp also releases the dependent right after its wait."""
    if not get_env_enable_pdl():
        return None
    base = getattr(fwd, "__globals__", {}).get(_FWD_CLASS_NAME)
    if not isinstance(base, type):
        return None
    trigger = bool(PDL_TRIGGER) if trigger is None else bool(trigger)
    prefix = not trigger and not _PREFIX_FAILED
    key = (base, trigger, prefix)
    if key not in _PDL:
        built = None
        try:
            import hashlib
            import inspect

            import cutlass.cute as cute
            from flash_attn.cute.cache_utils import get_jit_cache

            def waits(name, trigger=False):
                """``base.<name>`` with griddepcontrol.wait first (and launch_dependents after it with ``trigger``)."""
                inner = getattr(base, name)

                @cute.jit
                def role(self, *args, **kwargs):
                    cute.arch.griddepcontrol_wait()
                    if trigger:
                        cute.arch.griddepcontrol_launch_dependents()
                    return inner(self, *args, **kwargs)

                return role

            # Every warp role waits before its first instruction past the prologue (barrier init, tensor memory
            # allocation, descriptor prefetch), so nothing reads the predecessor's output or writes this kernel's
            # outputs before the predecessor has completed.
            attrs = {
                name: waits(name, trigger=trigger and name == "load")
                for name in _FA4_ROLES
                if hasattr(base, name)
            }
            if prefix:
                load = _prefix_prewait_load(base)
                if load is not None:
                    attrs["load"] = load

            def kernel(self):
                inner = base.kernel.__get__(self, type(self))

                def call(*args, **kwargs):
                    return _PdlLaunch(inner(*args, **kwargs))

                return call

            attrs["kernel"] = property(kernel)
            cls = type("FlashAttentionForwardSm100Pdl", (base,), attrs)
            tag = hashlib.md5(
                (
                    inspect.getsource(_pdl_forward) + inspect.getsource(_prefix_prewait_load)
                ).encode(),
                usedforsecurity=False,
            ).hexdigest()[:8]
            pre = "_pre" if prefix and not _PREFIX_WHY else ""
            built = (cls, get_jit_cache(f"fwd_m31pdl_{tag}_{int(trigger)}{pre}"))
        except Exception as err:  # noqa: BLE001
            _log_once(
                f"DRAFT_FA4_PDL not taken ({type(err).__name__}: {err}); the plain launch runs"
            )
        _PDL[key] = built
    return _PDL[key]


class _PdlLaunch:
    """A CuTe DSL kernel launcher whose ``launch`` adds ``use_pdl=True``."""

    def __init__(self, launcher):
        self._launcher = launcher

    def launch(self, *args, **kwargs):
        kwargs.setdefault("use_pdl", True)
        out = self._launcher.launch(*args, **kwargs)
        _PDL_BUILDS[0] += 1
        return out

    def __getattr__(self, name):
        return getattr(self._launcher, name)


def decline_reason(
    query: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    window_size: Tuple[int, int],
    out: torch.Tensor,
) -> Optional[str]:
    """Why the hook does not take a call, or None."""
    if is_torch_compiling():
        return "torch.compile"
    if (
        not query.is_cuda
        or query.dim() != 4
        or query.dtype != torch.bfloat16
        or query.shape[-1] != HEAD_DIM
    ):
        return f"query {tuple(query.shape)} {query.dtype}"
    if not MIN_REQUESTS <= query.shape[0] <= MAX_REQUESTS:
        return f"{query.shape[0]} requests"
    if out.shape != query.shape or out.dtype != query.dtype or not out.is_contiguous():
        return f"out {tuple(out.shape)} {out.dtype}"
    if (
        layer_cache.dim() != 5
        or layer_cache.shape[1] != 2
        or layer_cache.shape[-1] != HEAD_DIM
        or layer_cache.dtype != torch.bfloat16
        or query.shape[2] % layer_cache.shape[2]
    ):
        return f"cache {tuple(layer_cache.shape)} {layer_cache.dtype}"
    if (
        block_tables.dim() != 2
        or block_tables.dtype != torch.int32
        or block_tables.shape[0] != query.shape[0]
    ):
        return f"block tables {tuple(block_tables.shape)} {block_tables.dtype}"
    if seq_lens.dtype != torch.int32 or tuple(seq_lens.shape) != (query.shape[0],):
        return f"seq lens {tuple(seq_lens.shape)} {seq_lens.dtype}"
    if window_size[0] < 0 or window_size[1] < 0:
        return f"window {window_size}"
    return None


def block_attention(
    query: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    window_size: Tuple[int, int],
    scale: float,
    out: torch.Tensor,
) -> bool:
    """The drafter's block attention hook (``modeling_dflash.install_block_attention``): writes ``out``
    [B, blk, Hq, D] and returns True, or returns False (nothing written) for a call it does not take."""
    reason = decline_reason(query, layer_cache, block_tables, seq_lens, window_size, out)
    fwd = fa4_forward() if reason is None else None
    if fwd is None:
        if reason is not None:
            _log_once(f"not taken ({reason}); the paged decode + merge run")
        return False
    page = int(layer_cache.shape[3])
    drafter_mxfp8.COMBINE_SLOT.clear()
    drafter_mxfp8.COMBINE_ZERO[0] = None
    fused = _fused_combine(out, fwd)
    if fused is not None:
        fwd.__globals__[_COMBINE_NAME] = fused[0]
    trigger = _trigger_for(int(query.shape[0]))
    pdl = _pdl_forward(fwd, trigger)
    stock_cls = stock_cache = None
    if pdl is not None:
        stock_cls, stock_cache = fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache
        fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache = pdl
    args = (query, layer_cache[:, 0].transpose(1, 2), layer_cache[:, 1].transpose(1, 2))
    kwargs = dict(
        seqused_k=seq_lens,
        page_table=block_tables,
        softmax_scale=scale,
        causal=False,
        window_size_left=int(window_size[0]),
        window_size_right=int(window_size[1]),
        num_splits=0,
        pack_gqa=True,
        tile_mn=(128, page) if page in PAGE_TILES else None,
        out=out,
    )
    try:
        try:
            fwd(*args, **kwargs)
        except Exception as err:  # noqa: BLE001
            # A PDL form that fails to build (eager warmup, before any capture) falls back to the plain launch.
            if pdl is None or torch.cuda.is_current_stream_capturing():
                raise
            fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache = stock_cls, stock_cache
            prefix_key = (stock_cls, trigger, True)
            if not trigger and not _PREFIX_FAILED and prefix_key in _PDL:
                # The patched load failed: retry once with the wait-first form.
                _PREFIX_FAILED.append(f"{type(err).__name__}: {str(err)[:300]}")
                _log_once(
                    f"DRAFT_FA4_PREFIX_PREWAIT not taken ({_PREFIX_FAILED[0]}); the load warp waits first"
                )
                pdl = _pdl_forward(fwd, trigger)
                if pdl is not None:
                    fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache = pdl
                    try:
                        fwd(*args, **kwargs)
                        err = None
                    except Exception as err2:  # noqa: BLE001
                        fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache = stock_cls, stock_cache
                        err = err2
            if err is not None:
                _PDL[(stock_cls, trigger, False)] = None
                _PDL[prefix_key] = None
                pdl = None
                _log_once(
                    f"DRAFT_FA4_PDL not taken ({type(err).__name__}: {str(err)[:300]}); the plain launch runs"
                )
                fwd(*args, **kwargs)
    finally:
        if fused is not None:
            fwd.__globals__[_COMBINE_NAME] = fused[3]
        if pdl is not None:
            fwd.__globals__[_FWD_CLASS_NAME], fwd.compile_cache = stock_cls, stock_cache
    if fused is not None and fused[1]:
        q8, sf, zero = fused[2]
        rows = int(out.shape[0]) * int(out.shape[1])
        drafter_mxfp8.COMBINE_SLOT.publish(out.view(rows, -1), q8, sf)
        drafter_mxfp8.COMBINE_ZERO[0] = zero
    if not torch.cuda.is_current_stream_capturing():
        _log_once(
            f"taken at {query.shape[0]} requests x {query.shape[1]} rows (window {tuple(window_size)})"
        )
        if pdl is not None:
            _log_once(
                f"DRAFT_FA4_PDL taken at {query.shape[0]} requests: the forward launches as a PDL dependent"
            )
            if trigger and not PDL_TRIGGER:
                _log_once(
                    f"DRAFT_FA4_TRIGGER_BAND taken at {query.shape[0]} requests: the load warp releases the "
                    "split-KV combine after its wait"
                )
            elif PDL_TRIGGER:
                pass
            elif _PREFIX_WHY or _PREFIX_FAILED:
                _log_once(
                    "DRAFT_FA4_PREFIX_PREWAIT not taken ("
                    + (_PREFIX_WHY or _PREFIX_FAILED)[0]
                    + "); the load warp waits first"
                )
            else:
                _log_once(
                    f"DRAFT_FA4_PREFIX_PREWAIT taken at {query.shape[0]} requests: a prefix tile's K load is "
                    "issued before the grid dependency wait"
                )
        if fused is not None and fused[1]:
            _log_once(
                f"DRAFT_COMBINE_MXFP8 taken at {query.shape[0]} requests ({fused[1][0]} KV splits): the combine "
                "writes the o_proj's MXFP8 rows"
                + (" and zero-fills its split-K output" if fused[2][2] is not None else "")
            )
    return True


def _combine_kernels():
    """``cute_dsl_kernels.fa4_combine_mxfp8``, or None where it cannot be imported."""
    if not _COMBINE:
        module = None
        try:
            from .kernels import fa4_combine_mxfp8 as module
        except (ImportError, OSError, AttributeError) as err:
            _log_once(f"DRAFT_COMBINE_MXFP8 unavailable ({type(err).__name__}: {err})")
        _COMBINE.append(module)
    return _COMBINE[0]


def _fused_combine(out: torch.Tensor, fwd):
    """(the combine to run in place of FlashAttention-4's ``_flash_attn_fwd_combine``, the split counts it took,
    (q8, sf, zero), FlashAttention-4's combine) for a call whose o_proj takes the hand-off, else None."""
    stock = fwd.__globals__.get(_COMBINE_NAME)
    if stock is None:
        return None
    kernels = _combine_kernels()
    if kernels is None:
        return None
    rows, width = int(out.shape[0]) * int(out.shape[1]), int(out.shape[2]) * int(out.shape[3])
    buffers = drafter_mxfp8.combine_buffers(rows, width, out.device)
    if buffers is None:
        return None
    taken: list = []

    def combine(
        out_partial, lse_partial, o, lse=None, cu_seqlens=None, seqused=None, *rest, **kwargs
    ):
        if (
            lse is None
            and cu_seqlens is None
            and seqused is None
            and not rest
            and not kwargs
            and o.data_ptr() == out.data_ptr()
            and kernels.supported(out_partial, lse_partial, o)
        ):
            q8, sf, zero = buffers
            kernels.combine_mxfp8(
                out_partial, lse_partial, o, q8, sf, enable_pdl=get_env_enable_pdl(), zero=zero
            )
            taken.append(int(out_partial.shape[0]))
            return None
        # FlashAttention-4's combine looks itself up by its module-level name: run it with that name restored.
        fwd.__globals__[_COMBINE_NAME] = stock
        try:
            return stock(out_partial, lse_partial, o, lse, cu_seqlens, seqused, *rest, **kwargs)
        finally:
            fwd.__globals__[_COMBINE_NAME] = combine

    return combine, taken, buffers, stock


def install(draft_model: _dflash.DFlashForCausalLM) -> bool:
    """Install the hook on ``draft_model`` when FlashAttention-4 is importable; returns whether it is installed."""
    if fa4_forward() is None:
        return False
    _dflash.install_block_attention(draft_model, block_attention)
    return True


def engagement(installed: bool) -> str:
    """The install line's state."""
    if not installed:
        return "not installed (flash_attn.cute unavailable)"
    pdl = get_env_enable_pdl()
    return (
        f"on: FlashAttention-4 window attention, {MIN_REQUESTS}..{MAX_REQUESTS} requests, KV splits heuristic, "
        "KV tile page"
        + ("; DRAFT_FA4_PDL (the forward is a PDL dependent)" if pdl else "")
        + (
            f"; DRAFT_FA4_TRIGGER_BAND (at {sorted(TRIGGER_REQUESTS)} requests the load warp releases the combine)"
            if pdl
            else ""
        )
        + "; DRAFT_COMBINE_MXFP8 (the split-KV combine writes the o_proj's MXFP8 rows)"
    )
