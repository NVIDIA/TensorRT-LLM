# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serving-path JIT of the Kimi K3.1 NVFP4 DEP target: compile at warmup what the serving path would compile
lazily, and report every compile after warmup.

Under attention DP the ranks run in lockstep, so one rank compiling a CuTe DSL kernel on the host (about 0.5-1 s)
stalls every other rank at the next collective. Several kernels of the context path compile one variant per
runtime shape class, on first use:

- the packed KDA prefill convolution (``kernels/ssm/kda_packed_prefill_conv``): eight variants for one to five
  requests and one or two warps. Each is launched on short inputs to initialize its device library;
- the native MXFP8 low-M / mid-M GEMM (``kernels/gemm/mxfp8_lowm_gemm``): per projection (N, K), one kernel per
  tactic that ``select_lowm_tactic`` / ``select_preq_tactic`` picks for M = 1..256, plus the mid-M activation quant
  per (K, scale blocks). Skipped when ``TRTLLM_K31_MXFP8_LOWM=0``;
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
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch

    from ...modeling import K31MLA, DepIndexer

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

#: Maximum request count served by the packed KDA prefill convolution.
PACKED_CONV_MAX_REQUESTS = 5
#: Largest context step (tokens per rank) the R128c4 activation quant configs are enumerated for.
QUANT_MAX_ROWS = 16384


def packed_conv_variants() -> List[Tuple[int, int]]:
    """Every (requests, warps) specialization of the packed KDA convolution."""
    return [
        (requests, warps)
        for requests in range(1, PACKED_CONV_MAX_REQUESTS + 1)
        for warps in ((1, 2) if requests >= 3 else (1,))
    ]


def prewarm_pp_kda_reset(
    state: torch.Tensor, slots: torch.Tensor, has_initial_states: torch.Tensor
) -> None:
    """Load the recurrent reset kernels for PP4 pools with a multiple of 16 slots."""
    from ....kernels.ssm.reset_recurrent_state_rows import _reset_recurrent_state_rows_kernel

    # Zero valid slots has the serving pool's Triton alignment and masks every store.
    # A single tile loads each binary without allocating a full aligned pool at startup.
    for tile in (256, 8192):
        _reset_recurrent_state_rows_kernel[(1, 1)](
            state,
            state,
            slots,
            has_initial_states,
            state.stride(0),
            0,
            0,
            state[0].numel(),
            0,
            False,
            tile,
        )


def prewarm_pp_retained_conv(device: torch.device) -> None:
    """Load both retained convolution programs for wide PP4 context chunks."""
    import torch

    from ....ops.ssm.kda_prefill_conv import kda_retained_prefill_conv

    # The boundary and interior programs are selected only for full-width context chunks.
    rows, width = 8192, 96 * 128
    packed = torch.zeros((rows, 4 * width), dtype=torch.bfloat16, device=device)
    weight = packed.new_zeros((3 * width, 4))
    state = packed.new_zeros((1, 3 * width, 3))
    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    has_init = torch.zeros(1, dtype=torch.bool, device=device)
    kda_retained_prefill_conv(packed, weight, state, starts, slots, has_init, rows)


def prewarm_pp_kda_gnq(device: torch.device, packed_gnq: bool) -> None:
    """Load the scalar GNQ and the eligible packed 8K PP4 specialization."""
    import torch

    from ....kernels.ssm.gated_rmsnorm_mxfp8 import gated_rmsnorm_mxfp8

    # Match the packed gate stride and the non-PDL grid used by the 8K context step.
    x = torch.zeros((256 * 96, 128), dtype=torch.bfloat16, device=device)
    packed = x.new_zeros((256, 4 * 96, 128))
    gate = packed[:, 3 * 96 :]
    weight = x.new_ones(128)
    gated_rmsnorm_mxfp8(x, gate, weight, 1e-5)
    if packed_gnq:
        gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)


def prewarm_pp_kda_output_norm(device: torch.device, max_rows: int) -> None:
    """Load the BF16 gated RMSNorm kernels used by small and large PP4 context steps."""
    import torch

    from ....kernels.ssm.rms_norm_gated import rms_norm_gated_token_major

    heads, head_dim = 96, 128
    # Seven tokens need 168 four-row CTAs. This grid disables PDL on 152 SMs.
    variants = [(1, False)]
    if max_rows >= 7:
        variants.append((7, False))
    if max_rows >= 4096:
        variants.append((32, True))
    weight = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    for tokens, large_context in variants:
        core = weight.new_zeros((tokens * heads, head_dim))
        gate = weight.new_zeros((tokens, 4, heads, head_dim))[:, 3]
        rms_norm_gated_token_major(
            core, gate, weight, 1e-5, gate_activation="sigmoid", large_context=large_context
        )


def prewarm_pp_attn_res(
    layer_indices: list[int], block_size: int, *, warm_coefficients: bool = False
) -> None:
    """Load the local PP stage's small-row BF16 AttnRes kernels before peer communication."""
    import torch

    from ....kernels.norm.attn_res import run_attn_res

    # A new block snapshots the incoming residual after mixing the first layer's input.
    first, last = layer_indices[0], layer_indices[-1]
    incoming = 1 + (first + block_size - 1) // block_size
    final = min(9, 2 + last // block_size)
    if final < max(2, incoming):
        return

    device = torch.device("cuda", torch.cuda.current_device())
    # At an incoming block boundary only the read-only mix uses the old snapshot count.
    local_modes = {
        count: (0,) if count == incoming and first % block_size == 0 else (0, 1, 2)
        for count in range(max(2, incoming), final + 1)
    }
    # Up to sixteen rows use eight CTAs per token; the next row uses four.
    launches = [
        (rows, count, mode)
        for rows in (1, 17)
        for count, modes in local_modes.items()
        for mode in modes
    ]
    if warm_coefficients:
        from ....kernels.norm.attn_res import (
            REG_CAP_MIN_TOKENS,
            _default_pdl,
            _supports_verify_register_cap,
        )

        if (
            REG_CAP_MIN_TOKENS is None
            and _default_pdl()
            and _supports_verify_register_cap(device.index)
        ):
            # Prefix coefficients become active at 120 rows. Above 148, the five- and
            # six-candidate read-only mixes and all five-candidate add modes use the register cap.
            coefficient_launches = (
                (120, 4, 1),
                (120, 5, 1),
                (120, 6, 1),
                (120, 6, 2),
                (149, 5, 0),
                (149, 5, 1),
                (149, 5, 2),
                (149, 6, 0),
                (185, 6, 1),
            )
            launches.extend(
                (rows, count, mode)
                for rows, count, mode in coefficient_launches
                if mode in local_modes.get(count, ())
            )

    max_rows = max(rows for rows, _, _ in launches)
    prefix = torch.zeros((max_rows, 7168), dtype=torch.bfloat16, device=device)
    bank_rows = max((count - 1) * rows for rows, count, _ in launches)
    bank = prefix.new_zeros((bank_rows * 7168,))
    weight = prefix.new_ones(7168)
    output, updated = torch.empty_like(prefix), torch.empty_like(prefix)
    for rows, count, mode in launches:
        x = prefix[:rows]
        block = bank[: (count - 1) * x.numel()].view(count - 1, rows, 7168)
        run_attn_res(
            x,
            (x,) * mode,
            block,
            weight,
            weight,
            weight,
            1e-5,
            1e-5,
            output[:rows],
            updated[:rows] if mode else None,
        )


def prewarm_pp_persistent_post_add(layer_indices: list[int], block_size: int) -> None:
    """Load the stage's BF16 post-add variants without enrolling a shape for CUDA graph capture."""
    import torch

    from ....kernels.norm import rubin_attn_res_persistent_x as kernel

    device = torch.cuda.current_device()
    if not kernel._default_pdl() or not kernel._full_sm103(device):
        return
    first = max(3, 2 + layer_indices[0] // block_size)
    last = min(9, 2 + layer_indices[-1] // block_size)
    if first > last:
        return
    prefix = torch.zeros((1, 7168), device=device, dtype=torch.bfloat16)
    addend = torch.zeros_like(prefix)
    bank = prefix.new_zeros((last - 1, 1, 7168))
    weight = prefix.new_ones(7168)
    output, updated = torch.empty_like(prefix), torch.empty_like(prefix)
    for count in range(first, last + 1):
        kernel.run_persistent_x(
            prefix,
            addend,
            None,
            bank[: count - 1],
            weight,
            weight,
            weight,
            1e-5,
            1e-5,
            output=output,
            updated=updated,
            use_pdl=True,
            release_after_inputs=True,
        )


def prewarm_pp_single_row_mla(attn: K31MLA) -> None:
    """Load the contiguous Q/KV norm and output-gate variants used by one-row PP context."""
    import torch

    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from ....kernels.activation.sigmoid_gate_mul import k31_sigmoid_gate_mul
    from ....kernels.norm import q_norm_release

    q_norm = attn.q_a_layernorm
    kv_norm = attn.kv_a_layernorm
    if (
        attn._k31_low_m_plan is None
        or not get_env_enable_pdl()
        or q_norm.weight.dtype != torch.bfloat16
        or kv_norm.weight.dtype != torch.bfloat16
    ):
        return
    with torch.inference_mode():
        # A one-row slice of the packed projection is contiguous even when its row stride is wider.
        q = q_norm.weight.new_zeros((1, attn.q_lora_rank))
        if q_norm_release.can_use(q, q_norm.weight):
            q_norm_release.k31_rmsnorm_release(q, q_norm.weight, q_norm.variance_epsilon)
        kv = kv_norm.weight.new_zeros((1, attn.kv_lora_rank))
        attn._kv_a_layernorm(kv)
        if attn.use_output_gate:
            output = kv.new_zeros((1, attn.attention_output_hidden_size))
            k31_sigmoid_gate_mul(output, output)


def prewarm_pp_indexer_topk(indexers: Iterable[DepIndexer]) -> None:
    """Load the FP8 indexer page gather and the native Top-K function for one-key DSA windows."""
    import torch

    from ....ops.attention.gather_k_cache_paged import k31_gather_k_cache_paged
    from ....ops.attention.indexer_topk_prefill import INDEX_TOPK, indexer_topk_prefill

    for indexer in indexers:
        if not indexer.use_fp4 and indexer.index_topk == INDEX_TOPK:
            device = indexer.weights_proj.weight.device
            if device.type == "cuda":
                break
    else:
        return
    # Token count and layer stride are dynamic. One key in a 64-token page fixes the layout.
    page = torch.zeros((1, 64, 1, 132), dtype=torch.uint8, device=device)
    key = torch.zeros(1, dtype=torch.int64, device=device)
    scale = torch.full_like(key, 64 * 128)
    k31_gather_k_cache_paged(page, key, scale, 0, 1, 128)

    logits = torch.zeros((1, 512), dtype=torch.float32, device=device)[:, :1]
    starts = torch.zeros(1, dtype=torch.int32, device=device)
    ends = torch.ones_like(starts)
    indices = starts.new_empty((1, INDEX_TOPK))
    indexer_topk_prefill(logits, starts, ends, indices, INDEX_TOPK)


def prewarm_pp_mla_query() -> None:
    """Load the aligned and ragged FP8 query launches before PP peers start exchanging packets."""
    import torch

    from ...kernels.attention.prefill_mla_query import write_prefill_mla_query

    device = torch.device("cuda", torch.cuda.current_device())
    source = torch.zeros((16, 96, 192), dtype=torch.bfloat16, device=device)
    weight = source.new_zeros((96, 512, 128))
    positions = source.new_empty((16, 128, 576))
    query = torch.empty_like(positions, dtype=torch.float8_e4m3fn)
    for rows in (15, 16):
        nope, pe = source[:rows].split((128, 64), dim=-1)
        write_prefill_mla_query(nope, weight, pe, query[:rows], positions[:rows, :, 512:])


def prewarm_pp_shared_situ(table: torch.Tensor | None, *, warm_bf16: bool) -> None:
    """Load the shared experts' SiTU kernels, including direct evaluation without cuBLASLt."""
    import torch

    from ....kernels.activation.situ_and_mul import situ_and_mul
    from ....kernels.activation.situ_and_mul_mxfp8 import situ_and_mul_mxfp8

    device = table.device if table is not None else torch.device("cuda")
    gate_up = torch.zeros((144, 2 * 6144), dtype=torch.bfloat16, device=device)
    # Triton specializes on one row, 16-row alignment and the optional lookup table.
    situ_and_mul_mxfp8(gate_up[:1], 4.0, 25.0)
    if table is not None:
        for rows in (16, 17):
            situ_and_mul_mxfp8(gate_up[:rows], 4.0, 25.0, table=table)
    # Only the 120–192 row kernel specializes on scale padding. It always disables PDL.
    for rows in (64, 65, 128, 129):
        situ_and_mul_mxfp8(gate_up[:rows], 4.0, 25.0, zero_padding=False)
    for rows in (129, 144):
        situ_and_mul_mxfp8(gate_up[:rows], 4.0, 25.0)
    if warm_bf16:
        situ_and_mul(gate_up[:1], 4.0, 25.0)


def prewarm_pp_flat_situ(table: torch.Tensor) -> None:
    """Load both row alignments of the flat lookup grid with a small input."""
    import torch

    from ....kernels.activation.situ_and_mul_mxfp8 import situ_and_mul_mxfp8

    gate_up = table.new_zeros((17, 2 * 6144), dtype=torch.bfloat16)
    for rows in (16, 17):
        situ_and_mul_mxfp8(gate_up[:rows], 4.0, 25.0, table=table, flat_grid=True)


def prewarm_dep_markov(max_batch_size: Optional[int]) -> None:
    """Load DSpark k5 sampler variants across reachable wide and partial batches."""
    if max_batch_size is not None and max_batch_size < 23:
        return

    import torch

    from ...kernels.spec.masked_markov import (
        _LOCAL_BLOCK_V,
        GREEDY_TEMPERATURE_THRESHOLD,
        _masked_markov_local,
        _PairExchange,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    vocab = 163840
    upper = min(max_batch_size, 36) if max_batch_size is not None else 36
    # Use a 2-element int64 buffer so step offsets cover both 16B-aligned
    # (even batch / even step) and 8B-aligned (odd batch at odd step) pointers.
    off_buf = torch.empty(2, dtype=torch.int64, device=device)
    off_ptrs = (off_buf[:1], off_buf[1:2])

    seen = set()
    for batch in range(23, upper + 1):
        layout = _PairExchange(None, 1, 0).layout(batch, vocab, device)
        splits, chunk = layout.splits, layout.chunk
        stats_stride = 4 * splits
        # Only the full k5 batch specializes the loop stride. Other batches
        # share a kernel when their alignment classes match.
        fixed_chunk = chunk if batch == 32 else 0
        for off_idx, offsets in enumerate(off_ptrs if batch % 2 else off_ptrs[:1]):
            for dummy_slot in (32, 33):
                sig = (
                    fixed_chunk,
                    chunk % 16 == 0,
                    stats_stride % 16 == 0,
                    off_idx,
                    dummy_slot % 16 == 0,
                )
                if sig in seen:
                    continue
                seen.add(sig)
                _masked_markov_local.warmup(
                    torch.float32,
                    5 * vocab,
                    torch.bfloat16,
                    vocab,
                    torch.float32,
                    5 * vocab,
                    torch.int64,
                    vocab,
                    chunk,
                    torch.float32,
                    torch.int64,
                    offsets,
                    GREEDY_TEMPERATURE_THRESHOLD,
                    torch.float32,
                    stats_stride,
                    torch.float32,
                    dummy_slot,
                    BLOCK=_LOCAL_BLOCK_V,
                    FIXED_CHUNK=fixed_chunk,
                    num_warps=8,
                    maxnreg=128 if fixed_chunk else 80,
                    grid=(batch, splits),
                )


def prewarm_dep24_verify(max_batch_size: Optional[int]) -> None:
    """Load the native-order K5 reductions for the reachable wide DEP24 batches."""
    if max_batch_size is not None and max_batch_size < 34:
        return

    import torch

    from ....ops.spec import exact_block_verify

    device = torch.device("cuda", torch.cuda.current_device())
    drafts, vocab = 5, 163840
    upper = min(max_batch_size, 36) if max_batch_size is not None else 36
    slices = {
        exact_block_verify._row_sum_slices(batch, drafts, vocab, device, wide_k5=True)
        for batch in range(34, upper + 1)
    }
    slices.discard(0)
    if not slices:
        return

    # Batch is a launch-grid dimension. One real row loads the same variants with
    # the production probability strides and a small temporary allocation.
    target = torch.full((1, drafts + 1, vocab), 1.0 / vocab, dtype=torch.float32, device=device)
    draft = target.new_full((1, drafts, vocab), 1.0 / vocab)
    tokens = torch.zeros((1, drafts), dtype=torch.int32, device=device)
    # Native rejection sampling slices its int64 seed buffer at the first
    # generation request and allocates a fresh, aligned int64 offset tensor.
    seeds = torch.zeros(2, dtype=torch.int64, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)
    for count in sorted(slices):
        for start in (0, 1):
            exact_block_verify._prepare_from_partials(
                tokens, draft, target, seeds[start : start + 1], offset, count
            )


def prewarm_packed_conv() -> int:
    """Compile and load the request-count specializations on the current device."""
    import cuda.bindings.driver as cuda
    import torch

    from ....kernels.ssm import kda_packed_prefill_conv as conv

    device = torch.device("cuda", torch.cuda.current_device())
    current_stream = torch.cuda.current_stream(device)
    stream = cuda.CUstream(current_stream.cuda_stream)
    count = 0
    with torch.cuda.device(device):
        variants = packed_conv_variants()
        for requests, warps in variants:
            key = (device, requests, warps)
            if key not in conv._kernels:
                conv._kernels[key] = conv._compile(requests, warps, stream)
                count += 1
        # TVM FFI initializes the device library on the first invocation. Use one
        # live row per request before PP sends/receives can be in flight on this device.
        n = PACKED_CONV_MAX_REQUESTS
        src = torch.zeros((n, 4 * conv._DIM), dtype=torch.bfloat16, device=device)
        weight = src.new_zeros((3 * conv._DIM, 4))
        state = src.new_zeros((1, 3 * conv._DIM, 3))
        starts = torch.arange(n + 1, dtype=torch.int32, device=device)
        slots = torch.full((n,), -1, dtype=torch.int32, device=device)
        has_init = torch.zeros(n, dtype=torch.bool, device=device)
        outputs = [src.new_empty((n, conv._HEADS, 128)) for _ in range(3)]
        for requests, warps in variants:
            kernel = conv._kernels[(device, requests, warps)]
            q, k, v = (out[:requests].unsqueeze(0) for out in outputs)
            kernel(
                src[:requests],
                weight,
                state,
                starts[: requests + 1],
                slots[:requests],
                has_init[:requests],
                q,
                k,
                v,
                1,
                stream,
            )
        current_stream.synchronize()
    return count


def _cache_size(fn) -> int:
    return fn.cache_info().currsize


def _mxfp8_variant_rows(
    shapes: Set[Tuple[int, int]], prequantized: Set[Tuple[int, int]]
) -> Dict[Tuple[str, tuple], int]:
    """Map each distinct ``(builder, args)`` compiled for M = 1..MAX_M to a valid representative M."""
    from ....kernels.gemm import mxfp8_lowm_gemm as mx

    pdl = mx.get_env_enable_pdl()
    out: Dict[Tuple[str, tuple], int] = {}
    panels = mx.recorded_panel_shapes()
    # When shared gate_up (12288, 7168) is panel-packed while KDA QKVG (49152, 7168) stays
    # row-major, the four-peer KDA verify group still launches row-major (12288, 7168) shards.
    keep_row_major_qkvg_shard = (49152, 7168) in shapes and (49152, 7168) not in panels
    for n, k in sorted(shapes | panels):
        for m in range(1, mx.MAX_M + 1):
            base_tactic = mx.select_lowm_tactic(m, n, k)
            tactics = [base_tactic]
            sv_tactic = mx.select_shared_verify_tactic(m, n, k)
            if sv_tactic is not None:
                tactics.append(sv_tactic)
            candidates = []
            if (n, k) in panels:
                candidates.extend(mx.panel_tactic(t, n, k) for t in tactics)
                if (n, k) == (12288, 7168) and keep_row_major_qkvg_shard:
                    candidates.append(base_tactic)
            else:
                candidates.extend(tactics)
            for tactic in candidates:
                if isinstance(tactic, mx.Mxfp8MidMTactic):
                    out.setdefault(
                        ("mid_quant", (k, mx._sf_blocks(tactic.mma_n) * tactic.m_tiles, pdl)), m
                    )
                    out.setdefault(("mid", (n, k, tactic, pdl, False)), m)
                else:
                    out.setdefault(("low", (n, k, tactic, pdl, False)), m)
    preq_shapes = set(prequantized)
    if (7168, 6144) in shapes or (7168, 6144) in panels:
        preq_shapes.add((7168, 6144))
    for n, k in sorted(preq_shapes):
        for m in range(1, mx.MAX_M + 1):
            tactic = mx.select_preq_tactic(m, n, k)
            if (n, k) in panels:
                tactic = mx.panel_tactic(tactic, n, k)
            if isinstance(tactic, mx.Mxfp8MidMTactic):
                out.setdefault(("mid", (n, k, tactic, pdl, True)), m)
            else:
                out.setdefault(("low", (n, k, tactic, pdl, True)), m)
            sv_tactic = mx.select_shared_verify_preq_tactic(m, n, k)
            if sv_tactic is not None:
                if (n, k) in panels:
                    sv_tactic = mx.panel_tactic(sv_tactic, n, k)
                out.setdefault(("low", (n, k, sv_tactic, pdl, True)), m)
    return out


def mxfp8_variants(
    shapes: Set[Tuple[int, int]], prequantized: Set[Tuple[int, int]]
) -> List[Tuple[str, tuple]]:
    """The distinct (builder, args) the low-M / mid-M GEMM entry points compile for M = 1..MAX_M: per (N, K) of
    ``run_mxfp8_lowm_gemm`` (``shapes``) and of ``run_mxfp8_lowm_prequantized`` (``prequantized``)."""
    return list(_mxfp8_variant_rows(shapes, prequantized))


def prewarm_mxfp8(
    shapes: Set[Tuple[int, int]], prequantized: Set[Tuple[int, int]], *, launch: bool = False
) -> Tuple[int, int]:
    """Compile (and optionally device-load) the low-M / mid-M GEMM variants and R128c4 quant configs.

    Honors ``TRTLLM_K31_MXFP8_LOWM``: when ``mx.mxfp8_lowm_enabled()`` is False, skips compiling and
    launching all low-M / mid-M GEMM variants (returning ``gemm = 0``) while still prewarming the
    R128c4 activation-quantize configs.
    """
    import torch

    from ....kernels.gemm import mxfp8_lowm_gemm as mx
    from ....kernels.gemm import mxfp8_quantize_r128c4 as q

    lowm_enabled = mx.mxfp8_lowm_enabled()
    builders = {
        "low": mx._compiled_low_kernel,
        "mid": mx._compiled_mid_kernel,
        "mid_quant": mx._compiled_mid_quant,
    }
    if lowm_enabled:
        variants = _mxfp8_variant_rows(shapes, prequantized)
        before = sum(_cache_size(b) for b in builders.values())
        for kind, args in variants:
            builders[kind](*args)
        gemm = sum(_cache_size(b) for b in builders.values()) - before
    else:
        variants = {}
        gemm = 0
    pdl = q.get_env_enable_pdl()
    before = _cache_size(q._compiled)
    quant_variants: List[Tuple[int, Tuple[int, int, int], int]] = []
    for k in sorted({k for _, k in shapes | prequantized}):
        if k % q.SF_VEC:
            continue
        seen_cfg: Dict[Tuple[int, int, int], int] = {}
        for m in range(1, QUANT_MAX_ROWS + 1):
            seen_cfg.setdefault(q.default_config(m, k), m)
        for config, m in sorted(seen_cfg.items()):
            q._compiled(k, *config, pdl)
            quant_variants.append((k, config, m))
    quant = _cache_size(q._compiled) - before
    if launch:
        device = torch.device("cuda", torch.cuda.current_device())
        stream = torch.cuda.current_stream(device)
        with torch.cuda.device(device):
            weights: Dict[Tuple[int, int, bool], Tuple[torch.Tensor, torch.Tensor]] = {}
            for (kind, args), m in variants.items():
                if kind == "mid_quant":
                    # Launched via its owning non-prequantized mid-M GEMM below.
                    continue
                n, k, tactic, use_pdl, preq = args
                w_key = (n, k, bool(tactic.weight_panels))
                pair = weights.get(w_key)
                if pair is None:
                    try:
                        w = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=device)
                        ws = torch.full(
                            (-(-n // mx.MMA_M) * (k // mx.CTA_K) * 512,),
                            127,
                            dtype=torch.uint8,
                            device=device,
                        )
                        if tactic.weight_panels:
                            w = mx.pack_mxfp8_weight_panels_inplace(w)
                    except Exception as error:  # noqa: BLE001 (isolate prewarm launch per variant)
                        logger.warning(
                            f"[K31 prewarm] mxfp8 {kind} {(n, k, m)!r} weight prep failed ({error!r})"
                        )
                        continue
                    pair = weights[w_key] = (w, ws)
                w, ws = pair
                try:
                    if preq:
                        xq = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device=device)
                        xs = torch.full(
                            (-(-m // mx.MMA_M) * (k // mx.CTA_K) * 512,),
                            127,
                            dtype=torch.uint8,
                            device=device,
                        )
                        mx.run_mxfp8_lowm_prequantized(
                            xq, xs, w, ws, tactic=tactic, use_pdl=use_pdl
                        )
                    else:
                        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                        mx.run_mxfp8_lowm_gemm(x, w, ws, tactic=tactic, use_pdl=use_pdl)
                except Exception as error:  # noqa: BLE001 (isolate prewarm launch per variant)
                    logger.warning(
                        f"[K31 prewarm] mxfp8 {kind} {(n, k, m)!r} launch failed ({error!r})"
                    )
            del weights
            for k, config, m in quant_variants:
                try:
                    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                    q.mxfp8_quantize_r128c4(x, config=config)
                except Exception as error:  # noqa: BLE001 (isolate prewarm launch per variant)
                    logger.warning(
                        f"[K31 prewarm] mxfp8_quantize_r128c4 {(k, config, m)!r} launch failed ({error!r})"
                    )
            stream.synchronize()
    return gemm, quant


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


def prewarm_pp_dspark_accept(draft_len: int, forced: float | None) -> None:
    """Load both token dtypes for PP context DSpark with fractional forced acceptance."""
    if draft_len not in (5, 7) or forced is None or not 0.0 < forced < draft_len:
        return
    whole = int(forced)
    if forced == whole:
        return

    import torch

    from tensorrt_llm._torch.speculative.fused_accept import fused_strict_accept
    from tensorrt_llm._torch.speculative.interface import (
        _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
        _FORCE_ACCEPT_RNG_POOL_SIZE,
        _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    draft = torch.empty((0, draft_len), dtype=torch.int32, device=device)
    # The fractional kernel increments its counter even on a context-only invocation.
    pool = torch.zeros(_FORCE_ACCEPT_RNG_POOL_SIZE, dtype=torch.float32, device=device)
    counter = torch.zeros(1, dtype=torch.int64, device=device)
    force = (
        whole + 1,
        draft_len + 1,
        forced - whole,
        pool,
        counter,
        _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
        _FORCE_ACCEPT_RNG_SLOT_STRIDE,
        pool.numel(),
    )
    # The sampler returns int32 tokens for sampled rows and int64 for a gathered greedy argmax.
    for dtype in (torch.int32, torch.int64):
        target = torch.zeros(1, dtype=dtype, device=device)
        fused_strict_accept(target, draft, num_contexts=1, batch_size=1, force=force)


def prewarm_dep28_latent_up(device_index: int) -> None:
    """Build the per-device weight prefetch kernel before B32 graph capture."""
    from ...kernels.moe.latent_up_prefetch import compile_latent_up_prefetch

    compile_latent_up_prefetch(device_index)


def prewarm_dep28_attn_res(layer: int, block_size: int) -> bool:
    """Compile the DEP28 k5 mix for this layer's snapshot count and residual inputs."""
    import torch

    from ....kernels.norm import rubin_attn_res_persistent_x as kernel

    if (
        not torch.cuda.is_available()
        or not kernel._default_pdl()
        or not kernel._full_sm103(torch.cuda.current_device())
    ):
        return False
    if layer > 0:
        # The pre-attention fold sees the previous layer's bank. The post-attention
        # router sees the new snapshot and has no prefix addend at a block boundary.
        before = 2 + (layer - 1) // block_size
        after = 2 + layer // block_size
        has_addend = layer % block_size != 0
        kernel._compiled(before, True, True, False, False, True, True)
        kernel._compiled(after, has_addend, False, True, False, True, True)
        # Partial batches use the original grid for both persistent mixes at these depths.
        if before >= 7:
            kernel._compiled(before, True, True, False, False, True, False)
        if after >= 7:
            kernel._compiled(after, has_addend, False, True, False, True, False)
    return True


def prewarm_dep28_staged_gvr() -> None:
    """Warm the shared DEP28 B28..B32 kernel even when full JIT prewarm is off."""
    from ....kernels.attention.guarded_paged_topk import prewarm_staged_final_bin

    prewarm_staged_final_bin()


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


def prewarm_qkvg_row_owners(min_rows: int, max_rows: int, *, panels: bool, group) -> None:
    """Precompile the direct four-peer stores, whose output pitch is part of the key."""
    from ....kernels.gemm import mxfp8_lowm_gemm as mx
    from ...kernels.kda_verify_exchange import (
        _compiled_projection_publication,
        _compiled_quantized_broadcast,
        _compiled_tray_projection,
    )
    from ..gemm.kda_verify_group import (
        GROUP_SIZE,
        QKVG_BROADCAST_BLOCKS,
        QKVG_BROADCAST_TILE,
        QKVG_OWNER_ROWS,
    )

    n, k = 12288, 7168
    for rows in QKVG_OWNER_ROWS:
        if not min_rows <= rows <= max_rows:
            continue
        if group.quantized_qkvg(rows, panels):
            _compiled_projection_publication(group.gathered.device)
            _compiled_quantized_broadcast(
                group.gathered.device,
                k,
                QKVG_BROADCAST_BLOCKS,
                bool(group.input_handle.multicast_ptr),
            )
            _compiled_tray_projection(GROUP_SIZE * rows, n, k, 1, QKVG_BROADCAST_TILE, panels, rows)
            continue
        tactic = mx.select_lowm_tactic(GROUP_SIZE * rows, n, k)
        if panels:
            tactic = mx.panel_tactic(tactic, n, k)
        assert isinstance(tactic, mx.Mxfp8MidMTactic) and tactic.split_k == 1
        mx._compiled_mid_kernel(n, k, tactic, True, False, rows)


def prewarm_narrow_dspark_swa(draft_model, page_size: int = 64) -> None:
    """Compile the six-head (HPC=6, M=32) B5/B6 DSpark SWA Triton specialization at startup."""
    import torch

    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from ....ops.spec.k31_dspark_gqa_ops import (
        DSPARK_SWA_MAX_WINDOW,
        K31DSparkSwaScratch,
        k31_dspark_swa_attn,
        resolve_swa_tactic,
    )

    if (
        draft_model is None
        or not getattr(draft_model, "_k31_swa_attn_enabled", False)
        or getattr(draft_model, "_swa_hpc_override", False)
        or page_size <= 0
        or (page_size & (page_size - 1)) != 0
    ):
        return
    layers = getattr(getattr(draft_model, "model", None), "layers", None)
    if not layers or len(layers) != 5:
        return
    attn = layers[0].self_attn
    num_heads = getattr(attn, "num_heads", 0)
    num_kv_heads = getattr(attn, "num_key_value_heads", 0)
    head_dim = getattr(attn, "head_dim", 0)
    if (num_heads, num_kv_heads, head_dim) != (96, 16, 64):
        return
    windows = []
    for layer_idx in range(len(layers)):
        _, window_size = draft_model._resolve_block_attention(layer_idx)
        window_left = int(window_size[0])
        if 0 <= window_left < DSPARK_SWA_MAX_WINDOW and window_left not in windows:
            windows.append(window_left)
    qualified = []
    for window_left in windows:
        hpc_v, m_pad, _, bn_v, tiles_v, nsplit, warps_v = resolve_swa_tactic(
            num_heads, num_kv_heads, head_dim, 5, 5, window_left + 1
        )
        if (hpc_v, m_pad, bn_v, tiles_v, nsplit, warps_v) == (3, 16, 256, 1, 8, 4):
            qualified.append((window_left, bn_v, tiles_v, nsplit, warps_v))
    if not qualified:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    has_qk_norm = bool(getattr(draft_model, "_has_qk_norm", False)) or all(
        hasattr(layer.self_attn, "q_norm") and hasattr(layer.self_attn, "k_norm")
        for layer in layers
    )
    norm_w = torch.ones((head_dim,), dtype=torch.bfloat16, device=device) if has_qk_norm else None
    qkv = torch.zeros(
        (5, (num_heads + 2 * num_kv_heads) * head_dim), dtype=torch.bfloat16, device=device
    )
    cos_sin = torch.zeros((16, head_dim), dtype=torch.float32, device=device)
    positions = torch.arange(5, dtype=torch.int32, device=device)
    kv_cache = torch.zeros(
        (1, 2, num_kv_heads, page_size, head_dim), dtype=torch.bfloat16, device=device
    )
    seq_lens = torch.tensor([5], dtype=torch.int32, device=device)
    block_pages = torch.full((5,), -1, dtype=torch.int32, device=device)
    block_offsets = torch.arange(5, dtype=torch.int32, device=device)
    out = torch.empty((5, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    max_nsplit = max(nsplit for _, _, _, nsplit, _ in qualified)
    scratch = K31DSparkSwaScratch(1, num_heads, head_dim, max_nsplit, device, max_m=32)
    use_pdl = get_env_enable_pdl()
    # Cover both 16-aligned and non-16-aligned block_tables stride(0) / max_pages specializations.
    for window_left, bn_v, tiles_v, _nsplit, warps_v in qualified:
        for max_pages in (16, 2):
            block_tables = torch.zeros((1, max_pages), dtype=torch.int32, device=device)
            k31_dspark_swa_attn(
                qkv,
                norm_w,
                norm_w,
                cos_sin,
                positions,
                kv_cache,
                block_tables,
                seq_lens,
                block_pages,
                block_offsets,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=5,
                window_left=window_left,
                eps=1e-6,
                k_eps=1e-6,
                scale=head_dim**-0.5,
                out=out,
                scratch=scratch,
                use_pdl=use_pdl,
                block_n=bn_v,
                tiles=tiles_v,
                hpc=6,
                num_warps=warps_v,
            )


def prewarm_dep24_wide_shared_verify(workspace, experts) -> None:
    """Compile the guarded E4 expert and both local stage producers when frozen weights are ready."""
    import torch

    from ...kernels.moe import dep_nvfp4_stage as stage
    from ...kernels.moe.dep_nvfp4_megamoe import precompile_workspace

    bucket = workspace.wide_shared_bucket
    buckets = (bucket,)
    if workspace.wide_full_shared_bucket is not None:
        buckets += (workspace.wide_full_shared_bucket,)
    precompile_workspace(
        workspace._replace(buckets=buckets, full_decode_bucket=None),
        experts.mega_fc1_weight,
        experts.mega_fc1_weight_sf,
        experts.mega_fc2_weight,
        experts.mega_fc2_weight_sf,
        experts.fc1_alpha,
        experts.fc2_alpha,
        experts.fc1_norm_const,
    )
    id_type = stage.Int32 if bucket.topk_idx.dtype == torch.int32 else stage.Int64
    for part in (stage._ROUTE_ONLY, stage._QUANT_ONLY):
        stage._compiled_stage(3584, stage._QUANT_ROWS, True, id_type, experts._padded_ep_size, part)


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
                    try:
                        builder(*args)
                    except (RuntimeError, ValueError, TypeError) as error:
                        logger.warning(f"[K31 prewarm] {target} key {args!r} failed ({error!r})")
                        continue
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
