# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode attention of a DEP rank: the pre-attention prep as one op, and the full-attention
decode FMHA on flashinfer's trtllm-gen FMHA and ``multi_request_split_kv`` over groups of four
KV heads.

``dep_preattn_prep`` (``install_preattn_prep``, on only by its knob): every layer's attention is
re-classed as the TEP target's ``MuseSparkOpenTepAttention``, and ``modeling.DecodeTarget`` hands
each layer call a ``DecodePrep``. On a decode step it replaces the built-in prep between the QKV
projection and the attention op (two split copies, a key copy, the two weightless per-head
RMSNorms on two streams, the query pre-scale, the interleaved RoPE on the sliding-window layers
and the fused-QKV concat: six or seven launches) with one launch of the TEP target's
``preattn_prep`` arithmetic. The TEP op's kernels take any head counts (a DEP rank runs all 128
query and 16 KV heads) and are bit-identical to that chain: they reproduce the CuTe-DSL
RMSNorm's summation order and the cos/sin-cache RoPE's rounding; the install refuses where the
built-in prep runs other kernels (``_builtin_prep_kernel_mismatch``). ``DecodePrep`` launches the
op's vectorized rows kernel (``DECODE_PREP_BLOCK`` rows of one head per program): at a DEP rank's
144 heads and a decode step's 128 to 256 rows the op's own choice there, one single-warp program
per row and head, is about six times slower, and every kernel of the op computes the same bits.
Steps with context rows keep the built-in prep. The re-class happens before
``dep_full_attention_mr``'s, whose mixin goes in front of it.

A DEP rank runs all 16 KV heads (128 query heads) of every layer on its own requests. On the
built-in path its full-attention decode launch gives each sequence about ``SMs / (batch x 16)``
CTAs, which is one at a batch of 14 or more, so the launch lasts as long as one CTA streaming
the longest context of the batch. Two levers, each on only by its knob (``dispatch.KNOB_ONLY``):

* ``dep_decode_fmha`` (``install_decode_fmha``): the full-attention layers' FMHA manager gets
  the TEP target's ``DecodeTrtllmGenFmha`` in front of its libraries (the TEP target's
  ``attention.select_decode_fmha`` over those layers only), so their decode steps run
  flashinfer's trtllm-gen decode FMHA through ``FlashInferTrtllmGenFmha.run_generation``. That
  path splits each sequence's KV further (``TRTLLM_GEN_DECODE_SM_SCALE``, ``auto`` by default:
  k x the SM count reported to the kernel). The sliding-window layers keep the built-in
  selection (``prep_fold.select_sliding_fmha`` changes theirs under ``dep_prep_append_swa``);
  prefill and mixed steps keep it on every layer.
* ``dep_full_attention_mr`` (``install_full_attention_mr``, on top of ``dep_decode_fmha``): on a
  decode step of 2 to ``MAX_GROUPED_REQUESTS`` sequences, the full-attention layers' decode FMHA
  call is intercepted (the TEP target's ``attention_forward.intercepting``) and runs the TEP
  target's ``multi_request_split_kv`` kernel, which is built for 4 KV heads per rank (a TEP4
  rank). The rank's 16 KV heads run as ``GROUPS`` = 4 head groups, each a pseudo-request of 4
  KV heads: pseudo-request ``p = g * n + r`` is request ``r``'s KV heads ``4g .. 4g + 3`` (query
  heads ``32g .. 32g + 31``). Its pages are the pool's pages read as ``GROUPS`` times as many
  pages of 4 heads each (``group_pool``, a view: page ``t`` of the 16-head pool is pages
  ``4t .. 4t + 3`` of the view), so its block-table entries are ``4t + g``
  (``group_block_tables``) and its length is request ``r``'s (``group_seq_lens``). The query is
  permuted into that order before the launch (``group_query``) and the output permuted back
  after it (``ungroup_output``). The kernel cuts the attended pages of all pseudo-requests into
  equal shares per CTA, so the launch time follows the batch's total context and not its
  longest one.

Numerics: neither lever is bit-identical to the built-in FMHA. ``dep_decode_fmha`` merges the
KV splits' partial results; ``dep_full_attention_mr`` has ``multi_request_split_kv``'s numerics
(the same E4M3 Q, K and V as the built-in, P rounded to E4M3, FP16 partials, a deterministic
merge), the TEP4 GEN's. A call the grouped path does not take (more than
``MAX_GROUPED_REQUESTS`` sequences, another cache view, a build not compiled before a CUDA-graph
capture, ...) runs the FMHA it would have run without the intercept and is recorded with its
reason (``MultiRequestCensus``, logged once per captured graph).

The TEP target's modules are read through ``tep`` only (``TEP_MODULES``), imported on first use.
"""

from __future__ import annotations

import dataclasses
import functools
from importlib import import_module
from types import ModuleType
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

from . import _tep

#: The log tag of this module.
TAG = "[musespark_open dep] attention:"

#: The TEP target modules this module reads (relative to ``_tep.TEP_PACKAGE``), and what for.
TEP_MODULES: Mapping[str, str] = {
    "attention": "the decode FMHA selection (DecodeTrtllmGenFmha) and the FMHA library lookup",
    "attention_forward": "the decode FMHA intercept and its reachability check",
    "kernels.multi_request_split_kv.attention": "the decode call checks, the step filter and "
    "the per-capture census",
    "ops.attention.multi_request_split_kv": "the split-KV kernel, its builds and constants",
    "ops.attention.preattn_prep": "the one-launch pre-attention prep kernels (dep_preattn_prep)",
    "kernels.multi_request_prep_append.attention": "the folded decode preprocess mixin, its "
    "census and its step filter (dep_prep_append, prep_fold.py)",
}


def tep(name: str) -> ModuleType:
    """The TEP target's module ``name`` (a key of ``TEP_MODULES``), imported on first use.

    Raises:
        KeyError: for a module this target does not declare it reads.
    """
    if name not in TEP_MODULES:
        raise KeyError(f"{TAG} the dep target does not read the TEP module {name!r}")
    return import_module(f"{_tep.TEP_PACKAGE}.{name}")


#: KV heads of one pseudo-request: the 4-KV-head (TEP4 rank) build of ``multi_request_split_kv``.
GROUP_KV_HEADS = 4
#: KV heads of a DEP rank (every KV head of the model) and its head groups.
RANK_KV_HEADS = 16
GROUPS = RANK_KV_HEADS // GROUP_KV_HEADS
#: Query heads per KV head, tokens per page, head width (``multi_request_split_kv``'s).
Q_PER_KV = 8
PAGE = 32
HEAD_DIM = 64
#: Pseudo-requests one launch takes (``multi_request_split_kv.MAX_REQUESTS``), and so the
#: sequences of a decode step the grouped path takes: 128 / 4.
KERNEL_MAX_REQUESTS = 128
MAX_GROUPED_REQUESTS = KERNEL_MAX_REQUESTS // GROUPS
#: The kernel's request builds (``multi_request_split_kv.REQUEST_BUILDS``): steps of up to 16
#: sequences launch the 64-pseudo-request build, 17..32 the 128 one.
KERNEL_REQUEST_BUILDS = (64, 128)
#: The softmax scale of the layers: 1 / sqrt(64).
SOFTMAX_SCALE = 0.125
#: The largest page id the kernel's int32 block table holds.
_MAX_PAGE_ID = 2**31 - 1

#: ``MultiRequestCensus`` outcome kinds (the TEP census's, by value).
SERVED = "multi_request_split_kv"
BUILTIN = "built-in FMHA"


# ---- the head-group remap (pure tensor statements; host or device) ------------------------


def group_pool(pool: torch.Tensor, groups: int = GROUPS) -> torch.Tensor:
    """The ``[pages, G, 32, 64]`` pool read as ``[pages * groups, G / groups, 32, 64]``.

    A view of a contiguous pool: page ``t``'s heads ``(G / groups) g .. (G / groups)(g + 1) - 1``
    are page ``groups * t + g`` of the view.
    """
    pages, heads = pool.shape[0], pool.shape[1]
    return pool.view(pages * groups, heads // groups, *pool.shape[2:])


def group_offsets(device, groups: int = GROUPS) -> torch.Tensor:
    """``[groups, 1, 1, 1]`` int32 ``0 .. groups - 1`` on ``device`` (one tensor per device)."""
    return _group_offsets(str(torch.device(device)), groups)


@functools.lru_cache(maxsize=None)
def _group_offsets(device: str, groups: int) -> torch.Tensor:
    return torch.arange(groups, dtype=torch.int32, device=device).view(groups, 1, 1, 1)


def group_block_tables(
    tables: torch.Tensor, requests: int, groups: int = GROUPS, offsets=None
) -> torch.Tensor:
    """The pseudo-requests' ``[groups * requests, 2, pages]`` table: entry ``groups * t + g`` for
    request ``r``'s entry ``t``, at pseudo-request ``g * requests + r`` (K and V alike)."""
    if offsets is None:
        offsets = group_offsets(tables.device, groups)
    grouped = tables[:requests].unsqueeze(0) * groups + offsets
    return grouped.reshape(groups * requests, *tables.shape[1:])


def group_seq_lens(seq_lens: torch.Tensor, groups: int = GROUPS) -> torch.Tensor:
    """The pseudo-requests' lengths: ``seq_lens`` once per head group, group-major."""
    return seq_lens.repeat(groups)


def group_query(query: torch.Tensor, requests: int, rows: int, groups: int = GROUPS):
    """The query ``[requests * rows, H, 64]`` as the pseudo-requests' ``[groups * requests *
    rows, H / groups, 64]`` (a copy): row ``(g * requests + r) * rows + t`` holds request ``r``'s
    row ``t``, query heads ``(H / groups) g ..``."""
    heads = query.shape[-2] if query.dim() == 3 else query.shape[-1] // HEAD_DIM
    per_group = heads // groups
    grouped = query.reshape(requests, rows, groups, per_group * HEAD_DIM).permute(2, 0, 1, 3)
    return grouped.contiguous().view(groups * requests * rows, per_group, HEAD_DIM)


def ungroup_output(
    grouped: torch.Tensor, out: torch.Tensor, requests: int, rows: int, groups: int = GROUPS
) -> torch.Tensor:
    """Write the pseudo-requests' output ``[groups * requests * rows, ...]`` into ``out``
    ``[requests * rows, ...]`` in the request's head order (the inverse of ``group_query``)."""
    width = grouped.numel() // (groups * requests * rows)
    out.view(requests, rows, groups, width).copy_(
        grouped.view(groups, requests, rows, width).permute(1, 2, 0, 3)
    )
    return out


# ---- the per-forward state of the grouped path ---------------------------------------------


class GroupedStep:
    """What the full-attention layers of one forward share: the pseudo-requests' block table
    and lengths, made by the first layer that needs them and read by the others.

    Keyed on the tables' and lengths' storage and shape; cleared when the forward's first
    full-attention layer starts (``begin``), so a captured graph recomputes them on replay at
    its first layer and an eager step at its own.
    """

    #: The DEP attention region build the layers of this step launch (``mk_attn.py``): None for
    #: the grouped TEP call; 0 for the region kernels (``mk/attn/attn_mk.decode``) on the
    #: full-attention layers (``dep_mk_attn``). Set by ``mk_attn.install`` only.
    mk_window: Optional[int] = None

    def __init__(self) -> None:
        self._cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def begin(self) -> None:
        self._cache = {}

    def grouped(
        self, tables: torch.Tensor, seq_lens: torch.Tensor, requests: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (
            tables.data_ptr(),
            tuple(tables.shape),
            tuple(tables.stride()),
            seq_lens.data_ptr(),
            int(requests),
        )
        hit = self._cache.get(key)
        if hit is None:
            hit = (group_block_tables(tables, requests), group_seq_lens(seq_lens[:requests]))
            self._cache[key] = hit
        return hit


# ---- the decode call ------------------------------------------------------------------------


def _precheck(kwargs: dict) -> Optional[str]:
    """Why a decode FMHA call is not one the head-group remap takes, or None.

    The facts the remap itself reads (16 KV heads, the batch size, contiguous query, output and
    pool); the TEP call's checks on the remapped call follow (``GroupedMultiRequestCall``).
    Host-side reads only.
    """
    decode_kwargs = tep("kernels.multi_request_split_kv.attention").DECODE_KWARGS
    if set(kwargs) != decode_kwargs:
        return f"the FMHA was called with {sorted(kwargs)}"
    kv_cache = kwargs["kv_cache"]
    pool = kv_cache[0] if isinstance(kv_cache, tuple) and len(kv_cache) == 2 else None
    query, out = kwargs["query"], kwargs["out"]
    seq_lens, tables, q_len = kwargs["seq_lens"], kwargs["block_tables"], kwargs["q_len_per_req"]
    requests = seq_lens.numel() if isinstance(seq_lens, torch.Tensor) else 0
    checks = (
        (pool is None or kv_cache[1] is not pool, "not one K/V pool"),
        (
            pool is not None
            and (
                pool.dtype != torch.float8_e4m3fn
                or pool.dim() != 4
                or tuple(pool.shape[1:]) != (RANK_KV_HEADS, PAGE, HEAD_DIM)
                or not pool.is_contiguous()
                or pool.shape[0] * GROUPS > _MAX_PAGE_ID
            ),
            "another cache view",
        ),
        (
            not isinstance(seq_lens, torch.Tensor)
            or seq_lens.dtype != torch.int32
            or seq_lens.dim() != 1
            or not seq_lens.is_contiguous()
            or not 2 <= requests <= MAX_GROUPED_REQUESTS,
            f"{requests} sequences",
        ),
        (not isinstance(q_len, int) or not 1 <= q_len <= 8, f"q_len {q_len}"),
        (
            not isinstance(query, torch.Tensor)
            or query.dim() != 3
            or tuple(query.shape[1:]) != (Q_PER_KV * RANK_KV_HEADS, HEAD_DIM)
            or not query.is_contiguous()
            or not isinstance(q_len, int)
            or query.shape[0] != q_len * requests,
            "another query",
        ),
        (
            not isinstance(out, torch.Tensor)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or isinstance(query, torch.Tensor)
            and out.numel() != query.numel(),
            "another output",
        ),
        (
            not isinstance(tables, torch.Tensor)
            or tables.dtype != torch.int32
            or tables.dim() != 3
            or tables.shape[0] < requests
            or tables.shape[1] != 2
            or tables.stride(-1) != 1,
            "another block table",
        ),
    )
    for failed, reason in checks:
        if failed:
            return reason
    return None


@dataclasses.dataclass
class GroupedMultiRequestCall:
    """One full-attention layer's decode call on the grouped path: what the TEP stand-in needs
    (``decline``, ``launch``, ``launched``, ``fallback``), and what it did.

    ``decline`` checks the call (``_precheck``), forms the pseudo-requests' block table and
    lengths (``GroupedStep``, once per forward) and runs the TEP call's own checks on the
    remapped call (4 KV heads, ``GROUPS`` x the sequences); ``launch`` permutes the query,
    launches ``multi_request_split_kv`` into a pseudo-request output and permutes it into the
    call's ``out``.
    """

    PATH = "dep_full_attention_mr"
    step: GroupedStep
    launched: bool = False
    fallback: Optional[str] = None
    _grouped: Optional[dict] = None

    def decline(self, kwargs: dict) -> Optional[str]:
        reason = _precheck(kwargs)
        if reason is not None:
            return reason
        if self.step.mk_window is not None:
            from . import mk_attn

            return mk_attn.decline(self.step.mk_window, kwargs)
        requests = kwargs["seq_lens"].numel()
        rows = kwargs["q_len_per_req"]
        tables, seq_lens = self.step.grouped(kwargs["block_tables"], kwargs["seq_lens"], requests)
        pool = group_pool(kwargs["kv_cache"][0])
        query, out = kwargs["query"], kwargs["out"]
        per_group = Q_PER_KV * GROUP_KV_HEADS
        grouped = dict(
            kwargs,
            kv_cache=(pool, pool),
            block_tables=tables,
            seq_lens=seq_lens,
            # Shapes only: the TEP checks read the remapped call's shapes and dtypes.
            query=query.view(GROUPS * requests * rows, per_group, HEAD_DIM),
            out=out.view(GROUPS * requests * rows, per_group, HEAD_DIM),
        )
        mr_attention = tep("kernels.multi_request_split_kv.attention")
        reason = mr_attention.MultiRequestCall(kv_heads=GROUP_KV_HEADS, window=0).decline(grouped)
        if reason is not None:
            return f"head groups: {reason}"
        self._grouped = grouped
        return None

    def launch(self, kwargs: dict) -> None:
        if self.step.mk_window is not None:
            from . import mk_attn

            mk_attn.launch(self.step.mk_window, kwargs)
            self.launched = True
            return
        grouped = self._grouped
        requests = kwargs["seq_lens"].numel()
        rows = kwargs["q_len_per_req"]
        query = group_query(kwargs["query"], requests, rows)
        out = torch.empty(
            query.shape[0], query.shape[1] * HEAD_DIM, dtype=torch.bfloat16, device=query.device
        )
        tep("ops.attention.multi_request_split_kv").multi_request_split_kv(
            query.view(query.shape[0], -1),
            grouped["kv_cache"][0],
            grouped["block_tables"],
            grouped["seq_lens"],
            kwargs["bmm1_scale"],
            kwargs["bmm2_scale"],
            out,
            window=0,
            enable_pdl=bool(kwargs["enable_pdl"]),
        )
        ungroup_output(out, kwargs["out"], requests, rows)
        self.launched = True
        self._grouped = None


class GroupedMultiRequestAttention:
    """Mixin re-classed in front of a full-attention layer's attention class.

    A call on a step the TEP filter takes (``takes_step``: no context rows, two or more
    sequences) of at most ``MAX_GROUPED_REQUESTS`` sequences runs the class behind it with the
    decode FMHA call intercepted, on a ``GroupedMultiRequestCall``; any other call is exactly
    the class behind it. Adds plain attributes only.
    """

    _dep_mr_step: Optional[GroupedStep] = None
    _dep_mr_census: Any = None
    _dep_mr_first: bool = False
    _dep_mr_last: bool = False

    def forward(self, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        census = self._dep_mr_census
        if self._dep_mr_first:
            self._dep_mr_step.begin()
            if census is not None:
                census.begin()
        result = super().forward(position_ids, hidden_states, attn_metadata, *args, **kwargs)
        if self._dep_mr_last and census is not None:
            census.end()
        return result

    def _attn_impl(self, q, k, v, attn_metadata, *args, **kwargs):
        mr_attention = tep("kernels.multi_request_split_kv.attention")
        if (
            not mr_attention.takes_step(attn_metadata, 2)
            or getattr(attn_metadata, "num_seqs", 0) > MAX_GROUPED_REQUESTS
        ):
            # Larger steps keep dep_decode_fmha's split launch (an intercepted call that
            # declines would run the stand-in's real FMHA, without the split).
            return super()._attn_impl(q, k, v, attn_metadata, *args, **kwargs)
        call = GroupedMultiRequestCall(step=self._dep_mr_step)
        with tep("attention_forward").intercepting(call):
            result = super()._attn_impl(q, k, v, attn_metadata, *args, **kwargs)
        census = self._dep_mr_census
        if census is not None:
            if call.launched:
                census.record(self.layer_idx, SERVED)
            else:
                census.record(self.layer_idx, BUILTIN, call.fallback or "the FMHA was not called")
        return result


@functools.lru_cache(maxsize=None)
def _grouped_class(base: type) -> type:
    """``base`` with ``GroupedMultiRequestAttention`` in front, one class per base."""
    return type(f"{base.__name__}DepMR", (GroupedMultiRequestAttention, base), {})


# ---- the installers ---------------------------------------------------------------------------


def full_attention_layers(model) -> List[Any]:
    """The decoder layers of ``model`` whose attention is full (not sliding-window)."""
    return [layer for layer in model.layers if not layer.self_attn.is_sliding]


#: Rows of one head per program of the decode prep launch (``DecodePrep``), and its warps.
DECODE_PREP_BLOCK = 16
DECODE_PREP_WARPS = 4
#: The prep's head width (the TEP kernels' norm lanes: 8 x 8 elements).
PREP_HEAD_DIM = 64


class DecodePrep:
    """The TEP target's ``preattn_prep`` (``PreattnPrep.__call__``'s signature and outputs) on a
    decode step, launched as its vectorized rows kernel at ``DECODE_PREP_BLOCK`` rows per program.

    ``module`` is the TEP op module (``ops/attention/preattn_prep.py``). The preconditions are the
    op's: a BF16 projection with unit last stride and width ``2 * (H + G) * 64``; with RoPE one
    position per row and a contiguous fp32 ``[positions, 2, 32]`` table. ``trigger_at_entry`` and
    ``row_vec`` change no value and are not used here.

    Raises:
        ValueError: before any launch, for a call outside the preconditions.
    """

    def __init__(self, module) -> None:
        self.module = module

    def __call__(
        self,
        qkv: torch.Tensor,
        cos_sin: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        q_scale: float,
        qkv_permuted: bool,
        enable_pdl: bool = False,
        trigger_at_entry: bool = False,
        row_vec: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del trigger_at_entry, row_vec
        rows, width = qkv.shape
        heads = num_q_heads + num_kv_heads
        if qkv.dtype != torch.bfloat16 or qkv.stride(-1) != 1 or width != 2 * heads * PREP_HEAD_DIM:
            raise ValueError(
                f"{TAG} decode prep takes a BF16 [rows, {2 * heads * PREP_HEAD_DIM}] projection "
                f"with unit last stride, got {qkv.dtype} {tuple(qkv.shape)} strides {qkv.stride()}"
            )
        positions = None
        if cos_sin is not None:
            positions = position_ids.reshape(-1)
            if positions.numel() != rows or not self.module.is_rope_table(cos_sin):
                raise ValueError(
                    f"{TAG} decode prep RoPE needs one position per row and a contiguous fp32 "
                    f"[max_positions, 2, {PREP_HEAD_DIM // 2}] table, got {positions.numel()} "
                    f"positions for {rows} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        elif position_ids is not None:
            raise ValueError(f"{TAG} decode prep: position_ids without a cos/sin table")
        qkv_out = torch.empty(
            (rows, (num_q_heads + 2 * num_kv_heads) * PREP_HEAD_DIM),
            dtype=qkv.dtype,
            device=qkv.device,
        )
        gate_out = torch.empty(
            (rows, num_q_heads * PREP_HEAD_DIM), dtype=qkv.dtype, device=qkv.device
        )
        if rows == 0:
            return qkv_out, gate_out
        self.module._preattn_prep_rows_vec_kernel[(-(-rows // DECODE_PREP_BLOCK), heads)](
            qkv,
            qkv_out,
            gate_out,
            cos_sin,
            positions,
            rows,
            qkv.stride(0),
            qkv_out.stride(0),
            gate_out.stride(0),
            eps,
            q_scale,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            QKV_PERMUTED=qkv_permuted,
            APPLY_ROPE=cos_sin is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            BLOCK=DECODE_PREP_BLOCK,
            num_warps=DECODE_PREP_WARPS,
            launch_pdl=enable_pdl,
        )
        return qkv_out, gate_out


def install_preattn_prep(model) -> DecodePrep:
    """``dep_preattn_prep``: re-class every layer's attention as the TEP target's
    ``MuseSparkOpenTepAttention``; returns the ``DecodePrep`` the decode steps hand it.

    Every layer is checked before any is re-classed, so a refusal changes nothing. Run before
    ``install_full_attention_mr`` (its mixin goes in front of the class chosen here).

    Raises:
        ValueError: if the built-in prep does not run the kernels the op reproduces (no
            flashinfer, or its CUDA-JIT RMSNorm), or a layer's prep is not the chain the op
            replaces (``MuseSparkOpenTepAttention.check``).
    """
    tep_attention = tep("attention")
    mismatch = tep_attention._builtin_prep_kernel_mismatch()
    if mismatch is not None:
        raise ValueError(
            f"{TAG} dep_preattn_prep reproduces flashinfer's CuTe-DSL RMSNorm and cos/sin-cache "
            f"RoPE, which the built-in prep does not run here: {mismatch}"
        )
    attention_class = tep_attention.MuseSparkOpenTepAttention
    for layer in model.layers:
        attention_class.check(layer.self_attn)
    for layer in model.layers:
        attention_class.adopt(layer.self_attn)
    return DecodePrep(tep("ops.attention.preattn_prep"))


def install_decode_fmha(model, compute_capability) -> int:
    """``dep_decode_fmha``: flashinfer's trtllm-gen FMHA in front of the full-attention layers'
    FMHA libraries (the TEP target's ``select_decode_fmha`` over those layers).

    Returns the number of layers whose manager changed.

    Raises:
        ValueError: as ``select_decode_fmha`` (another architecture than sm_107, no device, a
            layer the library cannot serve); nothing changes then.
    """
    return tep("attention").select_decode_fmha(full_attention_layers(model), compute_capability)


def check_full_attention_mr(attention, trtllm_gen_fmha, get_bmm1_scale) -> List[str]:
    """Why ``dep_full_attention_mr`` cannot serve one full-attention layer (empty: it can)."""
    return [
        why
        for failed, why in (
            (
                attention.num_key_value_heads != RANK_KV_HEADS
                or attention.num_heads != Q_PER_KV * RANK_KV_HEADS,
                f"{attention.num_heads} query / {attention.num_key_value_heads} KV heads",
            ),
            (attention.head_dim != HEAD_DIM, f"head_dim is not {HEAD_DIM}"),
            (
                get_bmm1_scale(attention.attn) != SOFTMAX_SCALE,
                "its softmax scale is not 1 / sqrt(64)",
            ),
            (
                trtllm_gen_fmha(attention.attn) is None,
                "no trtllm-gen FMHA library in its FMHA manager (dep_decode_fmha)",
            ),
        )
        if failed
    ]


def adopt_full_attention_mr(attentions) -> Tuple[GroupedStep, Any]:
    """Re-class ``attentions`` (the full-attention layers' attention modules, in layer order)
    with ``GroupedMultiRequestAttention``, sharing one ``GroupedStep`` and one census."""
    census = tep("kernels.multi_request_split_kv.attention").MultiRequestCensus(
        tuple(attention.layer_idx for attention in attentions)
    )
    step = GroupedStep()
    for index, attention in enumerate(attentions):
        attention.__class__ = _grouped_class(type(attention))
        attention._dep_mr_step = step
        attention._dep_mr_census = census
        attention._dep_mr_first = index == 0
        attention._dep_mr_last = index == len(attentions) - 1
    return step, census


def precompile_full_attention_mr(device_index: int, pdl: Tuple[bool, ...]) -> None:
    """Compile every ``multi_request_split_kv`` build the grouped calls launch (outside any
    CUDA-graph capture): 4 KV heads, no window, E4M3 query with device scales, both request
    builds, per PDL setting; and make the device's group offsets (``group_offsets``).

    Raises:
        ValueError: if the kernel's request limits are not the ones the head groups are
            written for.
    """
    mr = tep("ops.attention.multi_request_split_kv")
    if (mr.MAX_REQUESTS, tuple(mr.REQUEST_BUILDS)) != (KERNEL_MAX_REQUESTS, KERNEL_REQUEST_BUILDS):
        raise ValueError(
            f"{TAG} multi_request_split_kv takes {mr.MAX_REQUESTS} requests in builds "
            f"{mr.REQUEST_BUILDS}; the head groups are written for {KERNEL_MAX_REQUESTS} in "
            f"{KERNEL_REQUEST_BUILDS}"
        )
    # The pseudo-request table's group offsets, made outside any capture.
    group_offsets(torch.device("cuda", device_index))
    for enable_pdl in sorted(set(pdl)):
        for requests in KERNEL_REQUEST_BUILDS:
            mr.precompile(
                device_index,
                enable_pdl,
                GROUP_KV_HEADS,
                0,
                q_fp8=True,
                device_scale=True,
                requests=requests,
            )


def install_full_attention_mr(model) -> int:
    """``dep_full_attention_mr``: re-class every full-attention layer's attention with
    ``GroupedMultiRequestAttention`` and compile the kernel builds its calls launch.

    Run after ``install_decode_fmha``. Every layer is checked before any is re-classed. Returns
    the number of layers re-classed.

    Raises:
        ValueError: if the intercept would not reach the decode FMHA, the device is not sm_107,
            or a full-attention layer is not 128 query / 16 KV heads of width 64 with the plain
            softmax scale and the trtllm-gen FMHA library in its manager.
    """
    from tensorrt_llm._torch.attention.backends.fmha.utils import get_bmm1_scale

    reason = tep("attention_forward").decode_reachable()
    if reason is not None:
        raise ValueError(f"{TAG} dep_full_attention_mr cannot replace the decode FMHA: {reason}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise ValueError(f"{TAG} the multi_request_split_kv kernel is built for sm_107 only")
    trtllm_gen_fmha = tep("attention").trtllm_gen_fmha
    chosen = [layer.self_attn for layer in full_attention_layers(model)]
    refused = [
        f"layer {attention.layer_idx}: " + "; ".join(reasons)
        for attention in chosen
        for reasons in [check_full_attention_mr(attention, trtllm_gen_fmha, get_bmm1_scale)]
        if reasons
    ]
    if refused:
        raise ValueError(
            f"{TAG} dep_full_attention_mr cannot replace the decode FMHA: " + " | ".join(refused)
        )
    if not chosen:
        return 0
    pdl = tuple(bool(trtllm_gen_fmha(attention.attn)._enable_pdl) for attention in chosen)
    precompile_full_attention_mr(torch.cuda.current_device(), pdl)
    adopt_full_attention_mr(chosen)
    return len(chosen)
