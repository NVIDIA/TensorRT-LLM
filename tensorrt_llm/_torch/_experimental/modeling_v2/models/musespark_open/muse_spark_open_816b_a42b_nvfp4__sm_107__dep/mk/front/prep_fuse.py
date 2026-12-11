# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_mk_front_prep`` (on under ``MUSESPARK_OPEN_DEP_FAST_PATHS``): the QKV projection and the
folded decode prep of a layer in one kernel.

Under ``dep_prep_append`` (with ``_swa``: on every layer) a decode step of a DEP rank runs, per
layer, the QKV projection ``[18432 <- 8192]`` and then the TEP op ``multi_request_prep_append``
(q / k weightless RMSNorm, RoPE on the sliding-window layers, the gate split, E4M3 Q, the FP8
K / V page append, the FMHA's scale words and cumulative query lengths). This lever runs both
as the elected 2-CTA pair GEMM ``dep_mk_gemm_core2e`` (``gemm_core.cuh``) at 192 columns per CTA
pair (three whole heads per tile) with its prep epilogue (``DEP_MK_FRONT_PREP``): the epilogue
writes the op's outputs straight from the accumulator, so the projection is never stored.

Values: bitwise the unfused path's. The pair GEMM is split-K-1 with K in order, which on sm_107 equals
``F.linear`` bit for bit at the decode rows it takes (``ROWS``; below 64 rows cuBLAS's
``F.linear`` takes another K order); the epilogue rounds the accumulator to BF16 as the GEMM's
store does and then runs the op's per-head arithmetic in the op's order (``gemm_core.cuh``).
``check`` proves both on the device after the weights load, at every taken row count, RoPE on
and off, against ``F.linear`` -> the op on a seeded weight and against the class behind's
projection on one loaded weight, and refuses the install otherwise (on every rank alike).

How a call is taken. ``FrontPrepAttention`` (in front of each layer's folded attention class)
arms its projection for the duration of a decode forward the fold takes (``preattn_prep``
call, ``takes_step``). The projection (``FrontPrepLinear``, in front of the ``qkv_proj``
class) then keeps its input and returns an unwritten buffer of the projection's shape. At
``preprocess_qkv`` the attention re-runs the fold's own checks (``_fits_preattn_prep``,
``_mr_append_decline``) plus this lever's (the row band, an int32 position per row on RoPE
layers); if any fails, the projection is computed into that buffer by the class behind
(``materialize``) and the call is exactly the unfused one. Otherwise the fold's ``_mr_append_prep`` runs
with the fused launch in place of the op's (the same metadata, workspace views and folded
preprocess record), so the built-in preprocess stands down as it does without this lever.

The o_proj L2 prefetch the op can carry (``_batch_dense_gemms``) is not issued by the fused
kernel; it moves no value.

Knob off: nothing here is imported or installed.
"""

from __future__ import annotations

import functools
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm.logger import logger

from ... import attention as _attention
from . import gemm_core as _gc

#: The log tag of this lever.
TAG = "[musespark_open dep] dep_mk_front_prep:"

#: The decode rows the fused kernel takes (multiples of 8, inclusive), all proven at arm. Its one
#: M 256 pair tile does the same work at every row count, so smaller batches keep the unfused
#: projection (on ``dep_dense_gemm_pin``'s pinned algorithm at 96..128 rows) plus the op.
ROWS = (136, 256)
ROW_STEP = 8
#: The epilogue form ``dep_mk_front_prep_x2`` installs: (``GemmCore`` ``x2``, ``stg``) = paired
#: instructions and staged BF16 / E4M3 Q stores (the same bytes as form (0, 0)). The kernel also
#: builds stg 2 (the paged K / V copies staged too); no lever selects it.
X2_FORM = (2, 1)
#: Query rows per sequence of a call the fused kernel takes (the proof's; DFlash2 k = 7 drafts).
ROWS_PER_SEQ = 8
#: The pair tile: 192 columns (three heads) per CTA pair, four stages of two 64-wide k-blocks.
NT, STAGES, KS = 192, 4, 2
#: The projection this lever takes: ``[2 (H + G) 64, hidden]`` at H = 128, G = 16, hidden a multiple of
#: two 64-wide k-blocks (8192 for this model).
HEADS = (128, 16)
N = 2 * (HEADS[0] + HEADS[1]) * 64
K_STEP = 64 * KS


def _fold():
    return _attention.tep("kernels.multi_request_prep_append.attention")


class FusedPrep:
    """The two compiled variants (no RoPE / RoPE) of one projection layout."""

    def __init__(self, permuted: bool, x2: int = 0, stg: int = 0) -> None:
        """``x2`` / ``stg``: the epilogue's instruction form and store form (``GemmCore``)."""
        self.permuted, self.x2, self.stg = permuted, x2, stg
        self.cores = {
            rope: _gc.GemmCore(
                NT,
                pair=True,
                stages=STAGES,
                ks=KS,
                elect=True,
                prep=2 if rope else 1,
                permuted=permuted,
                heads=HEADS,
                x2=x2,
                stg=stg,
            )
            for rope in (False, True)
        }

    def launch(self, rope: bool, x: torch.Tensor, w: torch.Tensor, param) -> None:
        core = self.cores[rope]
        core.launch(core.plan(x, w, None, prep=param))

    def describe(self) -> str:
        return ", ".join(
            f"{'RoPE' if r else 'NoPE'} {c.name} ({c.attrs['regs']} regs)"
            for r, c in self.cores.items()
        )


def _proof_case(rows: int, rope: bool, gen: torch.Generator, dev):
    """One seeded decode step's prep arguments (``rows / 8`` sequences of 8 rows) and two output sets."""
    b, pages_per_seq, page = rows // ROWS_PER_SEQ, 6, 32
    pages = 2 * b * pages_per_seq + 3
    case = {
        "b": b,
        "bt": torch.randperm(pages, generator=gen, device=dev)
        .to(torch.int32)[: 2 * b * pages_per_seq]
        .view(b, 2, pages_per_seq)
        .contiguous(),
        "seq_lens": torch.randint(8, page * pages_per_seq + 1, (b,), generator=gen, device=dev).to(
            torch.int32
        ),
        "oq": torch.tensor([1.0 / 0.0371], device=dev),
        "qo": torch.tensor([0.0371], device=dev),
        "cos_sin": None,
        "positions": None,
    }
    if rope:
        maxpos = 4096
        inv = 1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=dev).double() / 64))
        ang = torch.arange(maxpos, device=dev).double()[:, None] * inv[None, :]
        case["cos_sin"] = torch.stack([ang.cos(), ang.sin()], 1).float().contiguous()
        case["positions"] = torch.randint(0, maxpos, (rows,), generator=gen, device=dev).to(
            torch.int32
        )

    def outs():
        h, g = HEADS
        return {
            "qkv_out": torch.full((rows, (h + 2 * g) * 64), -7, dtype=torch.bfloat16, device=dev),
            "gate": torch.full((rows, h * 64), -7, dtype=torch.bfloat16, device=dev),
            "q8": torch.zeros(rows, h, 64, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
            "pool": torch.zeros(pages, g, page, 64, dtype=torch.uint8, device=dev).view(
                torch.float8_e4m3fn
            ),
            "bmm1": torch.zeros(2, device=dev),
            "bmm2": torch.zeros(1, device=dev),
            "cu": torch.zeros(b + 1, dtype=torch.int32, device=dev),
        }

    case["outs"] = (outs(), outs())
    return case


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def prove(fused: FusedPrep, w: torch.Tensor, project, seed: int = 0) -> List[str]:
    """Every taken row count, RoPE on and off, a normal and a heavy-tailed input: the fused kernel's
    bytes against ``project(x)`` (the projection) -> the TEP op. Returns the cases that differ."""
    op = _fold().multi_request_prep_append
    dev = w.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eps, q_scale, bmm1_host = 1e-5, 43.7840518911 / 8.0, 0.125
    differ = []
    for rope in (False, True):
        for rows in range(ROWS[0], ROWS[1] + 1, ROW_STEP):
            for kind in ("normal", "heavy"):
                case = _proof_case(rows, rope, gen, dev)
                x = torch.randn(rows, w.shape[1], generator=gen, device=dev).to(torch.bfloat16)
                if kind == "heavy":
                    cols = torch.randint(0, x.shape[1], (8,), generator=gen, device=dev)
                    x[:, cols] = (x[:, cols].float() * 300.0).to(x.dtype)
                    x[0] = 0
                ref, fus = case["outs"]
                h, g = HEADS
                qkv_out, gate = op(
                    project(x),
                    case["cos_sin"],
                    case["positions"],
                    h,
                    g,
                    eps,
                    q_scale,
                    fused.permuted,
                    case["b"],
                    ref["pool"],
                    case["bt"],
                    case["seq_lens"],
                    case["oq"],
                    case["qo"],
                    ref["q8"],
                    ref["bmm1"],
                    ref["bmm2"],
                    ref["cu"],
                    bmm1_host,
                    1.0,
                    False,
                    packed_min_rows=33,
                )
                ref["qkv_out"].copy_(qkv_out)
                ref["gate"].copy_(gate)
                param = _gc.prep_param(
                    fus["qkv_out"],
                    fus["gate"],
                    fus["q8"],
                    fus["pool"],
                    case["bt"],
                    case["seq_lens"],
                    case["positions"],
                    case["cos_sin"],
                    case["oq"],
                    case["qo"],
                    fus["bmm1"],
                    fus["bmm2"],
                    fus["cu"],
                    eps,
                    q_scale,
                    bmm1_host,
                    1.0,
                    case["b"],
                    ROWS_PER_SEQ,
                )
                fused.launch(rope, x, w, param)
                torch.cuda.synchronize(dev)
                bad = [t for t in ref if not _same(ref[t], fus[t])]
                if bad:
                    differ.append(
                        f"{'RoPE' if rope else 'NoPE'} {rows} rows {kind}: {'/'.join(bad)}"
                    )
    return differ


class FrontPrepLinear:
    """Mixin re-classed in front of a layer's ``qkv_proj`` class: with its attention armed, a call
    it takes keeps its input and returns an unwritten buffer (the fused kernel writes the prep's
    outputs instead); ``materialize`` computes the projection into that buffer by the class behind."""

    def _dep_front_prep_owner(self):
        return self.__dict__.get("_dep_front_prep_attention")

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        owner = self._dep_front_prep_owner()
        if (
            owner is not None
            and owner._dep_front_prep_armed
            and self._dep_front_prep_takes(input, bias, lora_params)
        ):
            owner._dep_front_prep_x = input
            return torch.empty(
                input.shape[0], self.weight.shape[0], dtype=input.dtype, device=input.device
            )
        return super().apply_linear(input, bias, lora_params, layer_idx)

    def _dep_front_prep_takes(self, x, bias, lora_params) -> bool:
        w = self.weight
        rows = x.shape[0] if x.dim() == 2 else 0
        return (
            bias is None
            and not lora_params
            and x.dim() == 2
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and ROWS[0] <= rows <= ROWS[1]
            and rows % ROW_STEP == 0
            and w.dim() == 2
            and w.shape[0] == N
            and w.shape[1] == x.shape[1]
            and w.shape[1] % K_STEP == 0
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.device == x.device
            and not torch.compiler.is_compiling()
        )

    def _dep_front_prep_materialize(self, x: torch.Tensor, out: torch.Tensor) -> None:
        out.copy_(super().apply_linear(x, None))


class FrontPrepAttention:
    """Mixin re-classed in front of a layer's folded attention class (``dep_prep_append``)."""

    _dep_front_prep: Optional[FusedPrep] = None
    _dep_front_prep_rope: bool = False
    _dep_front_prep_armed: bool = False
    _dep_front_prep_x: Optional[torch.Tensor] = None
    _dep_front_prep_go: Optional[torch.Tensor] = None
    _dep_front_prep_stats: Optional[Dict[str, int]] = None

    def forward(self, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        self._dep_front_prep_x = None
        self._dep_front_prep_go = None
        self._dep_front_prep_armed = (
            self._dep_front_prep is not None
            and kwargs.get("preattn_prep") is not None
            and _fold().takes_step(attn_metadata, self._mr_append_min_seqs)
        )
        try:
            return super().forward(position_ids, hidden_states, attn_metadata, *args, **kwargs)
        finally:
            self._dep_front_prep_armed = False
            self._dep_front_prep_x = None
            self._dep_front_prep_go = None

    def _dep_front_prep_decline(self, qkv, position_ids) -> Optional[str]:
        """Why the fold will not run ``_mr_append_prep`` for this call, or why the fused kernel
        cannot stand in for the op; ``None``: it will and it can. The fold's own checks, in its order."""
        md = self._mr_append_metadata
        if md is None or getattr(self, "_preattn_prep", None) is None:
            return "not a folded decode call"
        if not self._fits_preattn_prep(qkv, position_ids):
            return "the projection does not fit preattn_prep"
        decline = self._mr_append_decline(qkv, md)
        if decline is not None:
            return decline
        if qkv.shape[0] != ROWS_PER_SEQ * int(md.num_seqs):
            return f"not {ROWS_PER_SEQ} rows per sequence"
        if self._dep_front_prep_rope != (not self.skip_rope):
            return "the layer's RoPE differs from its armed variant"
        if not self.skip_rope and (
            position_ids is None
            or position_ids.dtype != torch.int32
            or position_ids.numel() != qkv.shape[0]
            or not position_ids.is_contiguous()
        ):
            return "RoPE positions that are not one contiguous int32 per row"
        return None

    def preprocess_qkv(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]):
        x, self._dep_front_prep_x = self._dep_front_prep_x, None
        if x is not None:
            why = self._dep_front_prep_decline(qkv, position_ids)
            if why is None:
                self._dep_front_prep_go = x
            else:
                self.qkv_proj._dep_front_prep_materialize(x, qkv)
                self._dep_front_prep_count("materialized")
                self._dep_front_prep_count(f"materialized: {why}")
                logger.warning_once(
                    f"{TAG} a decode projection ran on the unfused path ({why})",
                    key=f"dep_mk_front_prep.{why}",
                )
        result = super().preprocess_qkv(qkv, position_ids)
        if self._dep_front_prep_go is not None:
            # The fold's checks were re-run above, so its prep must have taken the call.
            raise RuntimeError(f"{TAG} layer {self.layer_idx}: the fold did not take a fused call")
        return result

    def _dep_front_prep_count(self, key: str) -> None:
        stats = self._dep_front_prep_stats
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    def _mr_append_prep(self, qkv, position_ids, md):
        x, self._dep_front_prep_go = self._dep_front_prep_go, None
        if x is None:
            return super()._mr_append_prep(qkv, position_ids, md)
        mr = _fold()
        attn = self.attn
        rows = qkv.shape[0]
        seqs = int(md.num_seqs)
        layer_idx = attn.get_local_layer_idx(md)
        total_num_blocks = self._mr_append_fmha_lib()._get_total_num_blocks(md)
        kv_pool, block_tables, _ = mr.thop.build_trtllm_gen_kv_cache_metadata(
            md.host_kv_cache_pool_pointers,
            md.host_kv_cache_pool_mapping,
            md.kv_cache_block_offsets,
            layer_idx,
            self.num_key_value_heads,
            md.tokens_per_block,
            self.head_dim,
            2,
            total_num_blocks,
            attn.quant_mode,
            0,
            seqs,
            qkv.dtype,
        )
        workspace = md.effective_workspace
        layout = mr.generation_layout(
            qkv.dtype, seqs, rows, self.num_heads, self.num_key_value_heads, attn.rope_params.dim
        )
        q_buf = mr._workspace_view(
            workspace, layout["q_buf_offset"], layout["q_buf_size"], qkv.dtype
        )
        bmm1 = mr._workspace_view(
            workspace, layout["bmm1_scale_offset"], layout["bmm1_scale_size"], torch.float32
        )
        bmm2 = mr._workspace_view(
            workspace, layout["bmm2_scale_offset"], layout["bmm2_scale_size"], torch.float32
        )
        cu_seqlens = mr._workspace_view(
            workspace, layout["cu_seqlens_offset"], layout["cu_seqlens_size"], torch.int32
        )
        seq_lens = md.kv_lens_cuda_runtime
        bmm1_host = mr.get_bmm1_scale(attn)
        rope = not self.skip_rope
        h, g = self.num_heads, self.num_key_value_heads
        qkv_out = torch.empty((rows, (h + 2 * g) * 64), dtype=qkv.dtype, device=qkv.device)
        gate = torch.empty((rows, h * 64), dtype=qkv.dtype, device=qkv.device)
        param = _gc.prep_param(
            qkv_out,
            gate,
            q_buf,
            kv_pool,
            block_tables,
            seq_lens,
            position_ids.reshape(-1) if rope else None,
            self.rotary_emb.rotary_cos_sin if rope else None,
            attn.kv_scale_orig_quant,
            attn.kv_scale_quant_orig,
            bmm1,
            bmm2,
            cu_seqlens,
            self.q_norm.variance_epsilon,
            self.scale_query_by,
            bmm1_host,
            1.0,
            seqs,
            rows // seqs,
        )
        self._dep_front_prep.launch(rope, x, self.qkv_proj.weight, param)
        self._dep_front_prep_count("fused")
        folded = mr.MultiRequestFoldedPreprocess(
            qkv_out=qkv_out,
            rows=rows,
            num_seqs=seqs,
            rows_per_seq=rows // seqs,
            num_heads=self.num_heads,
            num_kv_heads=self.num_key_value_heads,
            workspace_ptr=workspace.data_ptr(),
            layout=layout,
            seq_lens_ptr=seq_lens.data_ptr(),
            block_offsets_ptr=md.kv_cache_block_offsets.data_ptr(),
            pool_pointers=md.host_kv_cache_pool_pointers,
            pool_mapping=md.host_kv_cache_pool_mapping,
            orig_quant_ptr=attn.kv_scale_orig_quant.data_ptr(),
            quant_orig_ptr=attn.kv_scale_quant_orig.data_ptr(),
            layer_idx=layer_idx,
            tokens_per_block=md.tokens_per_block,
            total_num_blocks=total_num_blocks,
            quant_mode=int(attn.quant_mode),
            bmm1_host=bmm1_host,
        )
        return qkv_out, gate, folded


@functools.lru_cache(maxsize=None)
def _linear_class(base: type) -> type:
    return type(f"{base.__name__}DepFrontPrep", (FrontPrepLinear, base), {})


@functools.lru_cache(maxsize=None)
def _attention_class(base: type) -> type:
    return type(f"{base.__name__}DepFrontPrep", (FrontPrepAttention, base), {})


def folded_attentions(model) -> List[torch.nn.Module]:
    """The decoder layers' attentions the fold (``dep_prep_append``) re-classed, in layer order."""
    mixin = _fold().MultiRequestPrepAppendAttention
    return [layer.self_attn for layer in model.layers if isinstance(layer.self_attn, mixin)]


def _is_rope_table(t) -> bool:
    """A contiguous fp32 ``[positions, 2, 32]`` (cos | sin) RoPE table on the device, as the epilogue reads it."""
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype == torch.float32
        and t.dim() == 3
        and tuple(t.shape[1:]) == (2, 32)
        and t.is_contiguous()
    )


def check_layer(attention) -> List[str]:
    """Why the fused kernel cannot serve one folded attention (empty: it can)."""
    w = getattr(getattr(attention, "qkv_proj", None), "weight", None)
    return [
        why
        for failed, why in (
            (
                w is None
                or w.dim() != 2
                or w.shape[0] != N
                or w.shape[1] % K_STEP
                or w.dtype != torch.bfloat16,
                f"the projection is not BF16 [{N}, a multiple of {K_STEP}]",
            ),
            (getattr(attention, "head_dim", None) != 64, "head_dim is not 64"),
            (
                (attention.num_heads, attention.num_key_value_heads) != HEADS,
                f"heads are not {HEADS}",
            ),
            (
                not attention.skip_rope
                and not _is_rope_table(
                    getattr(getattr(attention, "rotary_emb", None), "rotary_cos_sin", None)
                ),
                "no fp32 [positions, 2, 32] RoPE table",
            ),
        )
        if failed
    ]


def install(model, rank0: bool = False, form: Tuple[int, int] = (0, 0)) -> Dict[str, int]:
    """After the weights load: compile, prove and arm the fused kernel on every folded layer
    (``form``: the epilogue's (instruction, store) form, ``FusedPrep``).

    Raises:
        ValueError: off sm_107, without a folded layer, for a layer the kernel cannot serve, or a
            proof that is not bit for bit the unfused path's (every rank alike).
    """
    attentions = folded_attentions(model)
    if not attentions:
        raise ValueError(f"{TAG} no layer is folded (dep_prep_append)")
    refused = [
        f"layer {a.layer_idx}: " + "; ".join(r) for a in attentions for r in [check_layer(a)] if r
    ]
    if refused:
        raise ValueError(f"{TAG} cannot serve: " + " | ".join(refused))
    permuted = {a._qkv_layout_inverse is not None for a in attentions}
    if len(permuted) != 1:
        raise ValueError(f"{TAG} the folded layers mix projection layouts")
    fused = FusedPrep(permuted.pop(), *form)
    dev = attentions[0].qkv_proj.weight.device
    gen = torch.Generator(device=dev).manual_seed(0)
    w = (
        torch.randn(N, attentions[0].qkv_proj.weight.shape[1], generator=gen, device=dev) * 0.02
    ).to(torch.bfloat16)
    differ = prove(fused, w, lambda x, w=w: F.linear(x, w))
    del w
    # Against the class behind on one loaded weight (the projection the module runs without this lever).
    probe = attentions[0].qkv_proj
    w0 = probe.weight
    differ += prove(fused, w0, lambda x, m=probe: type(m).apply_linear(m, x, None), seed=1)
    torch.cuda.empty_cache()
    if differ:
        raise ValueError(f"{TAG} not bitwise the unfused path's: {', '.join(differ[:8])}")
    stats: Dict[str, int] = {}
    for a in attentions:
        if not isinstance(a.qkv_proj, FrontPrepLinear):
            a.qkv_proj.__class__ = _linear_class(type(a.qkv_proj))
        if not isinstance(a, FrontPrepAttention):
            a.__class__ = _attention_class(type(a))
        object.__setattr__(a.qkv_proj, "_dep_front_prep_attention", a)
        a._dep_front_prep = fused
        a._dep_front_prep_rope = not a.skip_rope
        a._dep_front_prep_stats = stats
    model._dep_front_prep_stats = stats
    if rank0:
        logger.info(
            f"{TAG} {fused.describe()}; proven bitwise vs F.linear -> multi_request_prep_append at "
            f"{ROWS[0]}..{ROWS[1]} rows; armed {len(attentions)} layers"
        )
    return {"layers": len(attentions)}
