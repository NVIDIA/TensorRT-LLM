# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP2CTX_IDX_SCORER (CTX, exact, default on) on the sm_107 dep2ctx target: the prefill indexer scores from the Q8KV8
prefill scorer (MiniMax msa_dev 25c1447, vendored by MSA) at the generic F8F6F4 MMA (K = 32), in place of the
fmha_sm100 OnlyScore proxy pass and its single-CTA plan.

The scorer's raw page maxima equal the proxy's on every historical page bit for bit, and the top-16 tables
the select builds from them are identical: it never writes a row's local page, which the select forces anyway
(register() requires local_blocks >= 1).

Registered on every layer's MSA indexer ``prefill_scorer_hook`` when the MSA backend exposes one (it calls the hook on
pure-prefill steps ahead of any read of the step's proxy plan); a backend without the hook keeps the proxy pass and
register() registers nothing. ``accepts`` tells whether a step's host lengths admit the scorer and ``prewarm``
compiles or loads the scorer's kernels before the server is ready. Per step:

- the lengths are read once (the same host length objects, which prepare() stages anew every step, skip the
  ``.tolist()`` and the eligibility checks on the later layers);
- the plan reads only the lengths and is kept for the next step with equal lengths; its device metadata is staged
  through pinned memory without a host sync;
- the block table is gathered from the page table once per step (the same page table object with the same length
  objects: within a step prepare() is the only writer of either) and again on every new step;
- the scores go to the select as a zero-copy view of the scorer's row-major [T * H, pitch] buffer, [H, pages, T] with
  unit block stride, which the tile select's row-major op reads (tile_select.select_rows, registered as the indexer's
  ``prefill_scorer_selector``, so only these steps reach it; DEP2CTX_TSEL_ROWS); b22's amax / permute / contiguous
  copy (two full fp32 matrices per layer) remains only for more than one index head per KV head;
- a decline releases the kept plan (its [T * H, pitch] score buffer), so it is not alive beside the proxy's.

Declines (the proxy runs) under CUDA-graph capture, for non-FP8 operands, for a page / head size other than 128, for an
index-Q that is not contiguous or not 16-byte aligned, for rows whose causal offset is not bottom-right aligned, past
8192 pages per row, and when the scorer is not the exact K = 32 build. ``TRTLLM_M31_DISABLE_DEP2CTX_TSEL_ROWS=1``
turns it off.
Registration: ``IDX_SCORER_REGISTERED:`` (vs
``IDX_SCORER_OFF:``); engagement (a step taken): ``IDX_SCORER_ON:`` and the family's ``MSA_PREFILL_SCORER taken``.

Select (``select_split``, the indexer's ``prefill_scorer_selector``), every table the one-launch row-major table bit
for bit:

- TSEL_SPLIT: a step whose requests' page counts fall in different launch classes of the row-major select (its
  register rungs of 128, 256, 512, 768, 1024, 1280 and 1536 blocks, streaming past them) selects each run of requests
  of one class with its own launch, over that run's rows and its longest request's pages, so short requests no longer
  pay the longest one's rung. Every row's count is at most its request's pages (bottom-right causal rows: the
  scorer's own precondition). Requests whose classes are neighbouring rungs (e.g. 1024 and 1280 blocks) stay in one
  launch, which is faster than two there; a run spans at most two neighbouring rungs. One class: one launch.
- TSEL_GKEY: when the scorer build writes group keys (``run_scores_group_keys``), steps whose longest row has more
  than ``GKEY_MIN_PAGES`` pages also get, per row and 8-page group, the smallest ordered key of the row's scored pages
  (the plan rounds its page chunk to a multiple of 8, which moves no page's score), and the select takes
  ``minimax_m31_select_prefill_gkey_rows`` (init_blocks 0, local_blocks 1; one index head per KV head), reading the
  keys and only the groups that can hold a pick instead of every score.

DEP2CTX_IDX_SCORER_K64 (not bitwise): the scorer is built with the sm_107 FP8 MMA at K = 64
(``TRTLLM_M31_IDX_SCORER_MMA_K=64``, part of its compile key) unless the process set another value; the exact K = 32
build is taken too. Same FP8 inputs, another accumulation order: page maxima differ by 1-3 ulp on 0.01-0.08 % of the
pages, so a top-16 table may differ (on a 196-position check the top-20 logprobs stayed bitwise identical).
"""

import functools
import importlib
import os
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
    install_msa_cutlass_compatibility,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

# TRTLLM_M31_IDX_SCORER_MMA_K (DEP2CTX_IDX_SCORER_K64, see the header): the scorer reads its MMA K once, when it is
# first imported (lazily, after this module); request the K = 64 build unless the process already set a value.
# Why: K = 64 accumulates the FP8 page scores in another order (page maxima 1-3 ulp off on 0.01-0.08 % of the pages,
#   so a top-16 table may differ); it is part of the DEP2 prefill speed.
# Default: 64.
# Turn off when: an accuracy or acceptance-length regression points at the prefill block selection; set the variable
#   to 32 before load for the exact K = 32 build.
os.environ.setdefault("TRTLLM_M31_IDX_SCORER_MMA_K", "64")
# The scorer's interface module (MSA's Q8KV8 indexer package, fetched as the msa_vllm dependency).
SCORER_MODULE = "fmha_sm100_q8kv8.q8_indexer_interface"
PAGE = 128  # capacity: fixed: the index-K cache page size the scorer is built for
HEAD_DIM = 128  # capacity: fixed: the index head size the scorer is built for
MAX_PAGES = 8192  # capacity: fixed: the scorer's block-table width bound (it raises past it)
Q_ALIGN = 16  # capacity: fixed: the scorer's TMA alignment of index-Q (it raises below it)
# TSEL_GKEY takes steps whose longest row is past the row-major select's register rungs (1536 blocks, its streaming
# kernel): below them the register select reads every score in one round and stays faster (microbenchmark at
# 128K: +60 %).
GKEY_MIN_PAGES = 1536
# The row-major select's register rungs (float4s per lane; 128 blocks each), smallest first (TSEL_SPLIT).
_RUNGS = (1, 2, 4, 6, 8, 10, 12)

_STATE: dict = {}


def _log_once(key: str, msg: str) -> None:
    if key not in _STATE:
        _STATE[key] = True
        logger.info(msg)


def _release_plan() -> None:
    """Drop the kept plan (its [T * H, pitch] score buffer and block table); the next taken step plans anew."""
    _STATE["wrapper"] = _STATE["key"] = _STATE["gather"] = _STATE["table_src"] = _STATE["gkey"] = (
        None
    )


def _decline(reason: str) -> None:
    """Release the kept plan (the proxy scores this step, with its own buffer) and report the reason once per process
    (the indexer counts every decline)."""
    _release_plan()
    key = f"declined_{reason}"
    if key not in _STATE:
        _STATE[key] = True
        logger.warning(f"[M3.1 dep2ctx] IDX_SCORER declined: {reason}; the proxy scores this step")


def _module():
    """The vendored interface module when it is importable and its sm_107 build is K = 32 (exact) or K = 64, else None.
    Decided once."""
    if "module" in _STATE:
        return _STATE["module"]
    mod = None
    try:
        # The scorer is a CuTe DSL kernel: the image's cutlass DSL needs the MSA compatibility shim first.
        install_msa_cutlass_compatibility()
        # A literal name, so the CI test selection sees this import.
        mod = importlib.import_module("fmha_sm100_q8kv8.q8_indexer_interface")
        prefill = mod.Q8KV8PrefillIndexerSm100
        mma_k = prefill.mma_inst_k((10, 7))
        exact = not prefill.uses_sm107_fp8_mma((10, 7)) and mma_k == 32
        _STATE["mma_k"] = mma_k
        if not exact and mma_k != 64:
            _log_once(
                "not_exact",
                f"[M3.1 dep2ctx] IDX_SCORER_OFF: the scorer is neither the exact K=32 build nor the K=64 build "
                f"(K={mma_k}) (proxy kept)",
            )
            mod = None
        elif not exact:
            _log_once(
                "k64",
                "[M3.1 dep2ctx] IDX_SCORER K=64 (DEP2CTX_IDX_SCORER_K64, NOT bitwise: page maxima may differ by "
                "1-3 ulp)",
            )
    except (ImportError, AttributeError) as err:
        _log_once(
            "no_module", f"[M3.1 dep2ctx] IDX_SCORER_OFF: {SCORER_MODULE} unavailable ({err})"
        )
        mod = None
    _STATE["module"] = mod
    return mod


def _gkey_op():
    """``family_ops().minimax_m31_select_prefill_gkey_rows`` on sm_107 when the scorer build writes group keys, else
    None. Decided once."""
    if "gkey_op" not in _STATE:
        op = None
        mod = _module()
        wrapper = getattr(mod, "BatchPrefillIndexerQ8KV8Wrapper", None) if mod is not None else None
        if hasattr(wrapper, "run_scores_group_keys") and torch.cuda.get_device_capability() == (
            10,
            7,
        ):
            op = getattr(family_ops(), "minimax_m31_select_prefill_gkey_rows", None)
        _STATE["gkey_op"] = op
        logger.info(
            "[M3.1 dep2ctx] TSEL_GKEY group-key select: "
            + (
                "engaged"
                if op is not None
                else "not taken: no group-key scorer, not sm_107 or no op"
            )
        )
    return _STATE["gkey_op"]


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``host`` on ``device`` without a host sync: a pageable copy waits for the stream to drain, which costs the
    host its run-ahead (a re-plan would sync several times per layer). Pinned and
    non-blocking (maybe_pin_memory: the repo's pinning policy); the caching host allocator keeps the pinned block
    until the copy has run."""
    if device.type != "cuda":
        return host.to(device)
    return maybe_pin_memory(host).to(device, non_blocking=True)


def _step_lengths(qo_lens_cpu, kv_lens_cpu, qo_offset_cpu):
    """(qo list, kv list, plan key, decline reason or None) for this step's host lengths, computed on the first layer
    and kept for the same three objects (prepare() stages new ones every step; held here, so their ids are not reused
    while cached)."""
    cached = _STATE.get("lens")
    if (
        cached is not None
        and cached[0] is qo_lens_cpu
        and cached[1] is kv_lens_cpu
        and cached[2] is qo_offset_cpu
    ):
        return cached[3]
    qo = [int(x) for x in qo_lens_cpu.tolist()]
    kv = [int(x) for x in kv_lens_cpu.tolist()]
    reason = None
    if not qo or min(qo) <= 0:
        reason = "an empty row"
    elif qo_offset_cpu is not None and [int(x) for x in qo_offset_cpu.tolist()] != [
        k - q for k, q in zip(kv, qo)
    ]:
        reason = "rows not aligned bottom-right"  # the scorer aligns queries at kv_len - qo_len + i
    elif max(-(-k // PAGE) for k in kv) > MAX_PAGES:
        reason = f"more than {MAX_PAGES} pages in a row"
    info = (qo, kv, (tuple(qo), tuple(kv)), reason)
    _STATE["lens"] = (qo_lens_cpu, kv_lens_cpu, qo_offset_cpu, info)
    return info


def _wrapper(
    mod,
    num_heads: int,
    key: tuple,
    qo,
    kv,
    kv_indices: torch.Tensor,
    step,
    group_keys: bool = False,
):
    """The planned wrapper for these lengths (the plan reads only the lengths; reused for the same ``key``), with its
    block table gathered from ``kv_indices`` once per step (``step`` is the step's length-objects tuple): the scorer
    kernel reads it at run time."""
    w = _STATE.get("wrapper")
    if w is not None and _STATE.get("key") == key:
        src = _STATE.get("table_src")
        if src is not None and src[0] is kv_indices and src[1] is step:
            return w  # same step, same page table object: its pages are already gathered
        gather, valid, block_table = _STATE["gather"]
        block_table.copy_(
            torch.where(
                valid,
                kv_indices[gather],
                torch.zeros((), dtype=kv_indices.dtype, device=valid.device),
            )
        )
        _STATE["table_src"] = (kv_indices, step)
        return w
    # Free the old plan's [T * H, pitch] score buffer before the new plan allocates its own (peak memory): drop the
    # local reference too.
    w = None
    _release_plan()
    device = kv_indices.device
    pages = [-(-k // PAGE) for k in kv]
    max_pages = max(pages)
    starts, acc = [], 0
    for n in pages:
        starts.append(acc)
        acc += n
    cols = torch.arange(max_pages)
    gather = torch.tensor(starts)[:, None] + cols[None, :]
    valid = cols[None, :] < torch.tensor(pages)[:, None]
    gather = _to_device(torch.where(valid, gather, torch.zeros_like(gather)), device)
    valid = _to_device(valid, device)
    # A normal tensor, so the in-place re-gather works in and out of inference mode.
    with torch.inference_mode(False):
        block_table = torch.empty(gather.shape, dtype=torch.int32, device=device)
    block_table.copy_(
        torch.where(
            valid, kv_indices[gather], torch.zeros((), dtype=kv_indices.dtype, device=device)
        )
    )
    cu_q = _to_device(
        torch.tensor([0] + list(torch.tensor(qo).cumsum(0).tolist()), dtype=torch.int32), device
    )
    seq_lens = _to_device(torch.tensor(kv, dtype=torch.int32), device)
    w = mod.BatchPrefillIndexerQ8KV8Wrapper(num_heads=num_heads)
    w.plan(
        cu_q,
        seq_lens,
        block_table,
        total_q=int(sum(qo)),
        max_seqlen_q=max(qo),
        max_seqlen_k=max(kv),
        **({"group_keys": True} if group_keys else {}),
    )
    _STATE["wrapper"], _STATE["key"], _STATE["gather"] = w, key, (gather, valid, block_table)
    _STATE["table_src"] = (kv_indices, step)
    return w


def score(
    idx_q,
    idx_k_paged,
    qo_lens_cpu,
    kv_lens_cpu,
    qo_offset_cpu,
    kv_indices,
    *,
    num_kv_heads: int = 1,
) -> Optional[torch.Tensor]:
    """The per-KV-head prefill block scores [num_kv_heads, n_blocks, total_q] fp32 (the amax over each KV head's
    contiguous group of this rank's index heads, as _group_max_reduce), or None to keep the proxy. With one index head
    per KV head (dep2ctx: 4 and 4 per rank) a zero-copy view of the scorer's buffer: strides (pitch, 1, H * pitch)."""
    if torch.cuda.is_current_stream_capturing():
        return None
    if num_kv_heads <= 0 or idx_q.dim() != 3 or idx_q.shape[1] % num_kv_heads:
        return None
    if (
        idx_q.dtype != torch.float8_e4m3fn
        or idx_k_paged.dtype != torch.float8_e4m3fn
        or idx_q.shape[-1] != HEAD_DIM
        or idx_k_paged.dim() != 4
        or idx_k_paged.shape[1] != 1
        or idx_k_paged.shape[2] != PAGE
        or idx_k_paged.shape[3] != HEAD_DIM
    ):
        return None
    if not idx_q.is_contiguous() or idx_q.data_ptr() % Q_ALIGN:
        _decline(
            "index-Q not contiguous or not 16-byte aligned"
        )  # the scorer would raise, not decline
        return None
    step = _step_lengths(qo_lens_cpu, kv_lens_cpu, qo_offset_cpu)
    qo, kv, lens_key, reason = step
    if reason is None and sum(qo) != idx_q.shape[0]:
        reason = "the lengths do not cover index-Q"
    if reason is not None:
        _decline(reason)
        return None
    mod = _module()
    if mod is None:
        return None
    num_heads = int(idx_q.shape[1])
    group = num_heads // num_kv_heads
    gkey = group == 1 and max(-(-k // PAGE) for k in kv) > GKEY_MIN_PAGES and _gkey_op() is not None
    w = _wrapper(mod, num_heads, (*lens_key, num_heads, gkey), qo, kv, kv_indices, step, gkey)
    k_pages = idx_k_paged.view(idx_k_paged.shape[0], PAGE, HEAD_DIM)
    total_q = idx_q.shape[0]
    _STATE["gkey"] = None
    if gkey:
        # TSEL_GKEY: scores [T * H, pages] and keys [T * H, groups], row t * H + h; select_split reads the keys.
        scores, keys = w.run_scores_group_keys(idx_q, k_pages)
        view = scores.view(total_q, num_heads, -1).permute(1, 2, 0)
        _STATE["gkey"] = (view, keys.view(total_q, num_heads, -1).permute(1, 2, 0))
        return view
    scores = w.run_scores(idx_q, k_pages)  # [T * H, pages], row t * H + h
    _log_once(
        f"taken_{num_heads}",
        f"[M3.1 dep2ctx] IDX_SCORER_ON: "
        f"{'exact K=32' if _STATE.get('mma_k', 32) == 32 else 'K=64 (NOT bitwise)'} prefill scorer "
        f"({total_q} rows x {num_heads} index heads)",
    )
    # Index head h belongs to KV head h // group (contiguous groups, as _group_max_reduce): dep2ctx has 4 index heads
    # and 4 KV heads per rank (group 1), so an amax over all the rank's heads would merge KV heads.
    if group == 1:
        # Zero copy: [T, H, pages] -> [H, pages, T], unit block stride; tile_select's row-major op reads it as is.
        return scores.view(total_q, num_heads, -1).permute(1, 2, 0)
    return scores.view(total_q, num_kv_heads, group, -1).amax(dim=2).permute(1, 2, 0).contiguous()


def _launch_class(pages: int) -> int:
    """The row-major select's launch class for rows of ``pages`` blocks: its register rung (float4s per lane) up to
    1536 blocks, else 0 (streaming)."""
    v = -(-pages // 128)
    for rung in _RUNGS:
        if v <= rung:
            return rung
    return 0


def _adjacent(a: int, b: int) -> bool:
    """Whether launch classes a and b are the same or neighbouring register rungs."""
    return a != 0 and b != 0 and abs(_RUNGS.index(a) - _RUNGS.index(b)) <= 1


def split_runs(qo, kv, num_blocks: int):
    """TSEL_SPLIT: [first query, end query, pages, smallest class] per launch of a step with query lengths ``qo`` and
    KV lengths ``kv``: consecutive requests of one launch class, or of two neighbouring register rungs, share one."""
    runs = []
    t0 = 0
    for q_len, kv_len in zip(qo, kv):
        pages = min(-(-kv_len // PAGE), num_blocks)
        cls = _launch_class(pages)
        last = runs[-1] if runs else None
        if last is not None and (
            _launch_class(last[2]) == cls
            or (_adjacent(last[3], cls) and _adjacent(last[3], _launch_class(max(last[2], pages))))
        ):
            last[1] += q_len
            last[2] = max(last[2], pages)
            last[3] = min(last[3], cls, key=_RUNGS.index) if cls and last[3] else 0
        else:
            runs.append([t0, t0 + q_len, pages, cls])
        t0 += q_len
    return runs


def select_split(tile_select, max_score_kv, n_valid_blocks, init_blocks, local_blocks):
    """The indexer's prefill_scorer_selector: ``tile_select.select_rows``' table, from the group-key select when this
    layer's scorer wrote group keys (TSEL_GKEY), else with one launch per run of requests in one launch class when the
    step's requests span several (TSEL_SPLIT), else ``tile_select.select_rows`` itself."""
    if not tile_select._in_range(max_score_kv) or max_score_kv.stride(1) != 1:
        return tile_select.select_rows(max_score_kv, n_valid_blocks, init_blocks, local_blocks)
    num_kv_heads, num_blocks, total_q = max_score_kv.shape
    gk = _STATE.get("gkey")
    gkey = (
        gk is not None
        and gk[0] is max_score_kv
        and int(init_blocks) == 0
        and int(local_blocks) == 1
    )
    lens = _STATE.get("lens")
    runs = None
    if not gkey and lens is not None:
        qo, kv = lens[3][0], lens[3][1]
        if len(qo) >= 2 and sum(qo) == total_q:
            runs = split_runs(qo, kv, num_blocks)
    op = tile_select.rows_op()
    if not gkey and (op is None or runs is None or len(runs) < 2):
        return tile_select.select_rows(max_score_kv, n_valid_blocks, init_blocks, local_blocks)
    out = torch.empty(
        (num_kv_heads, total_q, MSA_REQUIRED_TOPK), dtype=torch.int32, device=max_score_kv.device
    ).permute(1, 0, 2)
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    if gkey:
        _gkey_op()(max_score_kv, gk[1], nvb, out, 0, 1)
        _log_once("tsel_gkey", "[M3.1 dep2ctx] TSEL_GKEY taken")
        return out
    narrow = tile_select.settings.narrow
    for begin, end, pages, _ in runs:
        op(
            max_score_kv[:, :pages, begin:end],
            nvb[begin:end],
            out[begin:end],
            int(init_blocks),
            int(local_blocks),
            narrow=narrow,
        )
    _log_once("tsel_split", f"[M3.1 dep2ctx] TSEL_SPLIT taken ({len(runs)} launches)")
    return out


def accepts(qo_lens_cpu, kv_lens_cpu, qo_offset_cpu) -> bool:
    """msa_indexer's host-length predicate for prepare(): False for a step ``score`` declines on its lengths alone
    (an empty row, rows off bottom-right, past 8192 pages). Computed once per step's length objects and kept, so the
    forward's layers reuse it."""
    return _step_lengths(qo_lens_cpu, kv_lens_cpu, qo_offset_cpu)[3] is None


def prewarm(num_heads: int, device: Optional[torch.device] = None) -> None:
    """Compile or load the scorer's kernels (plan reset, plan build, scorer: their keys do not depend on the shapes)
    with one small step on ``device`` (default: the current CUDA device), before the server is ready. Leaves the kept
    plan alone."""
    mod = _module()
    if mod is None:
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    qo, kv = PAGE, 2 * PAGE  # two pages: every row scores its historical page 0
    w = mod.BatchPrefillIndexerQ8KV8Wrapper(num_heads=int(num_heads))
    w.plan(
        torch.tensor([0, qo], dtype=torch.int32, device=device),
        torch.tensor([kv], dtype=torch.int32, device=device),
        torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        total_q=qo,
        max_seqlen_q=qo,
        max_seqlen_k=kv,
    )
    w.run_scores(
        torch.zeros((qo, int(num_heads), HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        torch.zeros((2, PAGE, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
    )
    logger.info(
        f"[M3.1 dep2ctx] IDX_SCORER prewarm: scorer kernels ready ({int(num_heads)} index heads)"
    )


def _off_reason(model, tile_select) -> Optional[str]:
    """Why the scorer must not register on this model, or None."""
    if not tile_select.settings.enabled or tile_select.rows_op() is None:
        # Without the row-major tile select the zero-copy view would go to the one-CTA-per-row built-in select.
        return "the row-major tile select is off or not built (DEP2CTX_TSEL / DEP2CTX_TSEL_ROWS)"
    for layer in model.model.layers:
        indexer = getattr(layer.self_attn.attn, "indexer", None)
        if indexer is not None and int(indexer.config.local_blocks) < 1:
            # The scorer leaves a row's local page unwritten; only a forced local page keeps that cell unread.
            return f"local_blocks {int(indexer.config.local_blocks)} < 1"
    if _module() is None:
        return "the exact scorer module is unavailable"
    return None


def register(model, tile_select) -> int:
    """Register ``score`` (bound to the indexer's per-rank KV head count) on every layer's MSA indexer that has an
    unset scorer hook, with ``select_split`` over ``tile_select`` (the target's ``TileSelect``) as its
    ``prefill_scorer_selector`` when that is unset, and arm the family's lazy proxy plan (with ``accepts`` and
    ``prewarm``); the number registered."""
    reason = _off_reason(model, tile_select)
    if reason is not None:
        logger.info(f"[M3.1 dep2ctx] IDX_SCORER_OFF: {reason}; the proxy scores")
        return 0
    registered = 0
    for layer in model.model.layers:
        indexer = getattr(layer.self_attn.attn, "indexer", None)  # only the MSA backend has one
        if indexer is not None and getattr(indexer, "prefill_scorer_hook", False) is None:
            indexer.prefill_scorer_hook = functools.partial(
                score, num_kv_heads=int(indexer.config.num_kv_heads)
            )
            if getattr(indexer, "prefill_scorer_selector", False) is None:
                indexer.prefill_scorer_selector = functools.partial(select_split, tile_select)
            registered += 1
    if not registered:
        logger.info(
            "[M3.1 dep2ctx] IDX_SCORER_OFF: no MSA indexer exposes prefill_scorer_hook; the proxy scores"
        )
        return 0
    # The family MSA indexer plans the step's proxy lazily while a scorer is armed (msa_indexer).
    from ..msa import msa_indexer

    msa_indexer.arm_prefill_context_scorer(registered, accepts=accepts, prewarm=prewarm)
    logger.info(f"[M3.1 dep2ctx] IDX_SCORER_REGISTERED: prefill scorer on {registered} layers")
    return registered
