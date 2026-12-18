# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention class ``layers.adopt_model`` re-classes every built-in attention as.

``Dep8Attention`` is the built-in ``MuseSparkOpenAttention`` with one plain attribute per
attention fast path, set by that fast path's installer (``layers``) on the layers it
applies to. The attribute is a construction fact; nothing is armed per step and no target
passes anything. Each method decides from what it is handed:

* ``preprocess_qkv`` (``preattn_prep``) from the rows of the projection it is given --
  under breakable prefill CUDA graphs the bucket's rows, a constant of the capture -- and
  runs the catalog ``preattn_prep``, bitwise the built-in prep at every row count;
* ``apply_output_gate`` (``attention_norm_gate``) from the rows of the attention output --
  the bucket's under a prefill graph -- and runs ``norm_gate_retiled`` at 1..128 rows and
  ``rmsnorm_gate`` above, bitwise the built-in model's two bands (its one-row Triton
  kernel, its torch composition), so a row's result differs between the bands on exactly
  the elements where the built-in model's does;
* ``_attn_impl`` (``global_decode_splitkv``, the 16 global layers only) from the live
  attention metadata -- it runs eagerly between the segments of a breakable prefill graph,
  so a decode-only rank whose rows ride a prefill bucket is served as in its decode graph
  -- and runs the K/V append and the split-KV CuTe decode kernel on a pure decode step
  (``kernels/global_decode_splitkv``); with ``global_decode_dielocal`` the attribute holds the
  die-local path (``kernels/global_decode_dielocal``), which runs the die-local kernel where it
  engages and the layer's split-KV path everywhere else;
* ``_attn_impl`` (``global_verify_split_kv``, a gen lever (``gen_levers``) on the 16 global layers of a
  DFlash deployment that names it), when
  no context route armed the call: on a pure decode step of six or more sequences the built-in method
  runs with its decode FMHA call intercepted (``kernels/global_verify_split_kv``: the TEP target's
  ``multi_request_split_kv`` kernel at 16 KV heads on the call's own operands);
* ``_attn_impl`` (``context_gen_fmha``, the 16 global layers only), when the decode path
  declined, from the same live metadata: a pure context step the cost model predicts faster
  on the trtllm-gen generation kernel runs the built-in method with the layer's FMHA
  manager armed to hand that one call to the target's context library
  (``kernels/context_gen_fmha``); with ``context_fuse_fmha`` the same route first asks the
  owned FUSE kernel's cost model (``kernels/context_fuse_fmha``: the route re-classed, the
  same arming); any other call runs the built-in method unchanged;
* ``forward`` (``swa_persist``, the 46 sliding-window layers only) from the live attention
  metadata of the call, outside a breakable prefill CUDA graph only (inside one the layer
  always runs the three methods above, bucket-pure): on a pure decode step it plans one
  ``k_swaf`` launch (``kernels/swa_persist``), and for that call ``preprocess_qkv`` hands
  the raw projection through, ``_attn_impl`` runs the kernel (prep, K/V append, window
  attention, norm-gate) and no output gate runs after it. The plan is host state of the
  one call, set and cleared inside ``forward``.

A call a fast path does not take runs the built-in method and is logged once.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from typing import Any, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
from tensorrt_llm.logger import logger

from .dispatch import TAG

#: Head width the catalog ``preattn_prep`` is written for (its ``HEAD_DIM``).
PREP_HEAD_DIM = 64
#: The output norm-gate's band split (the built-in model's): up to this many rows
#: ``norm_gate_retiled``, above it ``rmsnorm_gate``.
NORM_GATE_SPLIT = 128

#: Most rows a projection may carry for ``preattn_prep`` to run. A DWDP TP1 instance runs 16-22K-token passes
#: (chunk sized to hide the weight pull), so the cap covers a 32K chunk; the op is a per-row kernel (the dep8
#: target capped it at its 8,192-token ``max_num_tokens``). Above this the built-in prep runs.
PREP_MAX_ROWS = 32768

#: ctx_prep_fold (``MUSESPARK_OPEN_CTX_PREP_FOLD=1`` folds, ``=shadow`` compares; default off): a context
#: call's prep and context-preprocess writes in one launch (``ops/attention/ctx_prep_fold``). Read once at import.
_CF_MODE = {"1": "fold", "fold": "fold", "shadow": "shadow"}.get(
    os.environ.get("MUSESPARK_OPEN_CTX_PREP_FOLD", "0").strip().lower(), "off"
)
_CF_SHARED: list = []


def _ctx_prep_fold_shared():
    if not _CF_SHARED:
        from .ops.attention.ctx_prep_fold import CtxPrepFold

        _CF_SHARED.append(CtxPrepFold(_CF_MODE))
    return _CF_SHARED[0]


def builtin_prep_kernel_mismatch() -> Optional[str]:
    """Why the built-in prep would not run the kernels ``preattn_prep`` reproduces, or None.

    ``preattn_prep`` reproduces flashinfer's CuTe-DSL RMSNorm (its summation order) and
    flashinfer's cos/sin-cache RoPE. Without flashinfer the built-in norm and RoPE take
    torch fallbacks; with flashinfer's CUDA-JIT norm kernel the sum runs in another order.
    Either way the bits would differ. Which norm kernel runs is read from flashinfer's
    ``_use_cuda_norm``; when that is absent the answer is unknown, which counts as a
    mismatch.
    """
    from tensorrt_llm._torch import flashinfer_utils

    if not flashinfer_utils.IS_FLASHINFER_AVAILABLE:
        return "flashinfer is not available, so the built-in norm and RoPE run torch fallbacks"
    try:
        flashinfer_norm = importlib.import_module("flashinfer.norm")
    except ImportError as error:
        return f"flashinfer.norm does not import ({error})"
    uses_cuda_norm = getattr(flashinfer_norm, "_use_cuda_norm", None)
    if uses_cuda_norm is None:
        return "flashinfer.norm has no _use_cuda_norm, so its RMSNorm kernel is unknown"
    if not torch.cuda.is_available():
        return "no CUDA device to ask which RMSNorm kernel flashinfer runs"
    if uses_cuda_norm(torch.device("cuda", torch.cuda.current_device())):
        return (
            "the built-in RMSNorm runs flashinfer's CUDA-JIT kernel, not the CuTe-DSL one "
            "(FLASHINFER_USE_CUDA_NORM=1 or an arch the CuTe DSL cannot target)"
        )
    return None


class Dep8Attention(MuseSparkOpenAttention):
    """The built-in attention with the dep8 attention fast paths a plan installs.

    Never constructed directly: ``adopt`` re-classes a built-in ``MuseSparkOpenAttention``
    in place; the installers set the class attributes below on the instance. With every
    attribute at its default the class runs the built-in methods.
    """

    #: ``preattn_prep``: the catalog op the pre-attention prep runs as (``preprocess_qkv``).
    _d8_prep: Any = None

    @classmethod
    def adopt(cls, attention: MuseSparkOpenAttention) -> "Dep8Attention":
        """Re-class one built-in attention module (idempotent).

        Raises:
            TypeError: if ``attention`` is neither the built-in ``MuseSparkOpenAttention``
                nor already this class.
        """
        if type(attention) is cls:
            return attention
        if type(attention) is not MuseSparkOpenAttention:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenAttention, "
                f"got {type(attention).__name__}"
            )
        attention.__class__ = cls
        return attention

    @staticmethod
    def type_refusal(attention: Any) -> Optional[str]:
        """Why ``adopt`` would refuse this module, or None."""
        if type(attention) in (MuseSparkOpenAttention, Dep8Attention):
            return None
        return f"not the built-in MuseSparkOpenAttention ({type(attention).__name__})"

    # ------------------------------------------------------------------
    # preattn_prep
    # ------------------------------------------------------------------

    @staticmethod
    def prep_refusal(attention: MuseSparkOpenAttention) -> Optional[str]:
        """Why ``preattn_prep`` cannot replace this module's prep, or None. Changes nothing.

        The op is the built-in unfused chain, bitwise, only for the chain it was written
        against: weightless per-head RMSNorms on Q and K at one epsilon, the query
        pre-scale, the plain interleaved (GPT-J) cos/sin-cache rotation on the
        sliding-window layers and none on the NoPE layers, the fused-QKV operand, head
        width 64, the checkpoint's QKV weight layout and the built-in fused prep off.
        """
        if type(attention) not in (MuseSparkOpenAttention, Dep8Attention):
            return f"not the built-in MuseSparkOpenAttention ({type(attention).__name__})"
        rotary = attention.rotary_emb
        norms = (attention.q_norm, attention.k_norm)
        gptj = (
            type(rotary) is RotaryEmbedding
            and not getattr(rotary, "is_neox", True)
            and not getattr(rotary, "inverse", False)
        )
        reasons = [
            reason
            for failed, reason in (
                (
                    attention._fuse_qk_norm_rope_gate,
                    "MUSESPARK_OPEN_FUSED_PREATTN selects a prep with other rounding",
                ),
                (
                    getattr(attention, "_qkv_weight_layout", False)
                    or getattr(attention, "_qkv_layout_inverse", None) is not None,
                    "the QKV weights are in the low-latency layout",
                ),
                (attention.fuse_qk_norm_rope, "the C++ fused qk-norm+RoPE op is selected"),
                (attention.is_qk_norm, "the Q/K norms carry weights"),
                (any(norm.use_gemma for norm in norms), "Gemma-style norm"),
                (
                    any(norm.use_cuda_tile or norm.is_nvfp4 for norm in norms),
                    "the Q/K norms run a cuda-tile or NVFP4 kernel",
                ),
                (
                    attention.q_norm.variance_epsilon != attention.k_norm.variance_epsilon,
                    "the Q and K norms use different epsilons",
                ),
                (attention.rope_fusion, "RoPE runs inside the attention op"),
                (not attention.support_fused_qkv, "the attention backend takes split Q/K/V"),
                (attention.head_dim != PREP_HEAD_DIM, f"head_dim is not {PREP_HEAD_DIM}"),
                (
                    not attention.skip_rope and not gptj,
                    "RoPE is not the plain interleaved (GPT-J) cos/sin-cache rotation",
                ),
                (
                    not attention.skip_rope and gptj and not _is_rope_table(rotary.rotary_cos_sin),
                    f"the RoPE table is not a contiguous fp32 [positions, 2, {PREP_HEAD_DIM // 2}]"
                    " tensor",
                ),
            )
            if failed
        ]
        return "; ".join(reasons) if reasons else None

    def preprocess_qkv(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]):
        if self._d8_swaf_call is not None:  # swa_persist: k_swaf preps the raw projection itself
            return qkv, None, None, None
        op = self._d8_prep
        if op is None or not self._fits_prep(qkv, position_ids):
            return super().preprocess_qkv(qkv, position_ids)
        md = self._d8_fold_md
        if md is not None:
            folded = self._d8_fold_prep(qkv, position_ids, md)
            if folded is not None:
                return folded
        cmd = self._d8_cf_md
        if cmd is not None:  # ctx_prep_fold: the prep is folded into the context preprocess's call
            cf = self._d8_cf
            why = cf.decline(self, qkv, position_ids, cmd)
            if why is None:
                placeholder, gate, cfolded = cf.prep(self, qkv, position_ids)
                self._d8_cf_folded = cfolded
                return placeholder, None, None, gate
            cf.declined(why)
        return self._d8_prep_call(qkv, position_ids)

    #: ctx_prep_fold (``_CF_MODE``): the shared ``CtxPrepFold`` (set at the first forward of a module whose prep is
    #: ``preattn_prep_vec`` with the gate in place); the metadata of the call in progress; the call's folded state.
    _d8_cf: Any = None
    _d8_cf_md: Any = None
    _d8_cf_folded: Any = None

    def _d8_prep_call(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]):
        """The catalog ``preattn_prep`` on a projection ``_fits_prep`` took."""
        op = self._d8_prep
        rope = not self.skip_rope
        qkv_out, gate = op(
            qkv,
            self.rotary_emb.rotary_cos_sin if rope else None,
            position_ids if rope else None,
            self.num_heads,
            self.num_key_value_heads,
            self.q_norm.variance_epsilon,
            self.scale_query_by,
            False,
            self._d8_pdl,
            **(
                {}
                if self._d8_prep_min_rows is None
                else {"row_kernel_min_rows": self._d8_prep_min_rows}
            ),
            **({"gate_inplace": True} if self._d8_prep_gate_inplace else {}),
        )
        return qkv_out, None, None, gate

    # ------------------------------------------------------------------
    # prep_append_fold (gen lever; ``kernels.prep_append_fold.layer``)
    # ------------------------------------------------------------------

    #: The model's ``PrepAppendFold`` (shared by every layer), else None.
    _d8_fold: Any = None
    #: Set by ``forward`` for one call: the metadata of a step the fold takes; the folded call ``preprocess_qkv`` ran
    #: (for ``_attn_impl``).
    _d8_fold_md: Any = None
    _d8_folded: Any = None

    def _d8_fold_prep(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor], md):
        """The fold's ``(qkv, None, None, gate)`` for this call, or None (served on the built-in path)."""
        fold = self._d8_fold
        reason = fold.decline(self, qkv, md)
        if reason is None:
            try:
                qkv_out, gate, folded = fold.prep(self, qkv, position_ids, md)
            except ValueError as error:  # the op refuses the operands before launching anything
                reason = f"the op refused the operands ({str(error)[:60]})"
            else:
                self._d8_folded = folded
                return qkv_out, None, None, gate
        if not fold.mr._is_shape_decline(reason):
            fold.declined(reason)
        return None

    #: ``preattn_prep``'s launch with programmatic dependent launch (``TRTLLM_ENABLE_PDL``,
    #: read once by the installer, as the built-in flashinfer kernels follow it).
    _d8_pdl: bool = False
    #: The catalog op's kernel switch (``row_kernel_min_rows``) under the gen lever ``prep_rows``
    #: (``gen_levers``); None: the op's default (the per-(row, head) kernel up to 512 rows).
    _d8_prep_min_rows: Optional[int] = None
    #: ctx lever ``prep_gate_inplace``: ``preattn_prep_vec`` returns the gate as a view of the projection above its
    #: kernel switch (no gate copy); ``apply_output_gate``'s large band reads it by its strides. Set only on modules
    #: whose ``_d8_prep`` is ``preattn_prep_vec`` (``ctx_levers.install_prep_gate_inplace``).
    _d8_prep_gate_inplace: bool = False

    def _fits_prep(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]) -> bool:
        """Whether this projection is one the op takes; a pure function of its shape.

        Under a prefill CUDA graph the rows are the bucket's, so the decision is a
        constant of the capture.
        """
        rows = qkv.shape[0] if qkv.dim() == 2 else -1
        if rows < 1 or rows > PREP_MAX_ROWS or torch.compiler.is_compiling():
            fits = False
        else:
            fits = (
                qkv.is_cuda
                and qkv.dtype == torch.bfloat16
                and qkv.stride(-1) == 1
                and qkv.shape[1] == 2 * (self.q_size + self.kv_size)
                and (self.skip_rope or (position_ids is not None and position_ids.numel() == rows))
            )
        if not fits:
            logger.warning_once(
                f"{TAG} dep8 preattn_prep: a projection the op does not take "
                f"(layer {self.layer_idx}, {qkv.dtype} {tuple(qkv.shape)}); running the "
                "built-in prep (the same bits)",
                key="musespark_open.dep8.preattn_prep.decline",
            )
        return fits

    # ------------------------------------------------------------------
    # attention_norm_gate
    # ------------------------------------------------------------------

    #: ``attention_norm_gate``: the ops of the two bands, ``(1..128 rows, above)``.
    _d8_norm_gate: Any = None

    @staticmethod
    def norm_gate_refusal(attention: MuseSparkOpenAttention) -> Optional[str]:
        """Why ``attention_norm_gate`` cannot replace this module's output gate, or None."""
        if type(attention) not in (MuseSparkOpenAttention, Dep8Attention):
            return f"not the built-in MuseSparkOpenAttention ({type(attention).__name__})"
        reasons = [
            reason
            for failed, reason in (
                (not attention.attn_output_gate, "the attention has no output gate"),
                (
                    attention._fuse_qk_norm_rope_gate,
                    "MUSESPARK_OPEN_FUSED_PREATTN selects another gate arithmetic above 128 rows",
                ),
                (attention.head_dim != 64, "head_dim is not 64"),
                (attention.num_heads % 16, "the head count is not a multiple of 16"),
                (
                    any(True for _ in attention.o_head_norm.parameters()),
                    "the output norm carries weights",
                ),
            )
            if failed
        ]
        return "; ".join(reasons) if reasons else None

    def apply_output_gate(self, attention_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        ops = self._d8_norm_gate
        if ops is None or not self._fits_norm_gate(attention_output, gate):
            return super().apply_output_gate(attention_output, gate)
        retiled, large = ops
        eps = self.o_head_norm.variance_epsilon
        if attention_output.shape[0] <= NORM_GATE_SPLIT:
            return retiled(attention_output, gate, eps, attention_output.shape[1] // self.head_dim)
        return large(attention_output, gate, eps)

    def _fits_norm_gate(self, attention_output: torch.Tensor, gate: torch.Tensor) -> bool:
        """The built-in ``apply_output_gate``'s own conditions for its two fused kernels,
        with the large band always on; a pure function of shapes, strides and alignment
        (constants of a CUDA-graph capture)."""
        fits = (
            isinstance(attention_output, torch.Tensor)
            and isinstance(gate, torch.Tensor)
            and attention_output.is_cuda
            and attention_output.dtype == torch.bfloat16
            and attention_output.ndim == 2
            and attention_output.stride(-1) == 1
            and attention_output.shape[0] > 0
            and (
                attention_output.shape[0] <= NORM_GATE_SPLIT
                or (
                    not torch.compiler.is_compiling()
                    and attention_output.stride(0) % 8 == 0
                    and attention_output.data_ptr() % 16 == 0
                    and gate.data_ptr() % 16 == 0
                    and gate.stride(0) % 8 == 0
                    and (gate.ndim != 3 or gate.stride(1) % 8 == 0)
                )
            )
            and self.head_dim == 64
            and attention_output.shape[1] % 64 == 0
            and (attention_output.shape[1] // 64) % 16 == 0
            and gate.is_cuda
            and gate.dtype == torch.bfloat16
            and gate.ndim in (2, 3)
            and gate.stride(-1) == 1
            and gate.shape[0] == attention_output.shape[0]
            and gate.numel() == attention_output.numel()
            and (gate.ndim == 2 or gate.shape[-1] == 64)
        )
        if not fits:
            logger.warning_once(
                f"{TAG} dep8 attention_norm_gate: an attention output the ops do not take "
                f"(layer {self.layer_idx}); running the built-in output gate (the same bits)",
                key="musespark_open.dep8.attention_norm_gate.decline",
            )
        return fits

    # ------------------------------------------------------------------
    # swa_persist
    # ------------------------------------------------------------------

    #: ``swa_persist``: the layer's fused decode path (``kernels.swa_persist.layer.LayerSwaf``); set
    #: on the sliding-window layers only.
    _d8_swaf: Any = None
    #: The fused call ``forward`` planned for the call in progress (``LayerSwaf.plan``), else None.
    _d8_swaf_call: Any = None

    def forward(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        overlap_sp_output_projection: bool = False,
        pad_sp_output_projection: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        swaf = self._d8_swaf
        call = None
        if swaf is not None and not overlap_sp_output_projection and not pad_sp_output_projection:
            call = swaf.plan(self, position_ids, hidden_states, attn_metadata, kwargs)
        fold = self._d8_fold
        if call is None and fold is not None and fold.takes(attn_metadata):
            self._d8_fold_md = attn_metadata
            try:
                return super().forward(
                    position_ids,
                    hidden_states,
                    attn_metadata,
                    overlap_sp_output_projection=overlap_sp_output_projection,
                    pad_sp_output_projection=pad_sp_output_projection,
                    **kwargs,
                )
            finally:
                self._d8_fold_md = self._d8_folded = None
        if call is None:
            if _CF_MODE != "off" and self._d8_prep_gate_inplace:
                if self._d8_cf is None:
                    self._d8_cf = _ctx_prep_fold_shared()
                self._d8_cf_md = attn_metadata
                try:
                    return super().forward(
                        position_ids,
                        hidden_states,
                        attn_metadata,
                        overlap_sp_output_projection=overlap_sp_output_projection,
                        pad_sp_output_projection=pad_sp_output_projection,
                        **kwargs,
                    )
                finally:
                    self._d8_cf_md = self._d8_cf_folded = None
            return super().forward(
                position_ids,
                hidden_states,
                attn_metadata,
                overlap_sp_output_projection=overlap_sp_output_projection,
                pad_sp_output_projection=pad_sp_output_projection,
                **kwargs,
            )
        self._d8_swaf_call = call
        try:
            return super().forward(position_ids, hidden_states, attn_metadata, **kwargs)
        finally:
            self._d8_swaf_call = None

    # ------------------------------------------------------------------
    # global_decode_splitkv, context_gen_fmha (``_attn_impl``)
    # ------------------------------------------------------------------

    #: ``global_decode_splitkv``: the layer's decode path (``kernels.global_decode_splitkv``
    #: ``LayerDecode``); set on the global layers only.
    _d8_decode: Any = None
    #: ``context_gen_fmha``: the layer's context route (``kernels.context_gen_fmha.route``
    #: ``LayerContextFmha``; re-classed ``LayerContextFmhaFuse`` by ``context_fuse_fmha``); set on
    #: the global layers only.
    _d8_ctx_fmha: Any = None
    #: The layer's verify-step decode FMHA: ``global_verify_split_kv``'s ``LayerVerify`` on the global layers,
    #: ``swa_tc_decode``'s ``LayerSwaDecode`` on the sliding-window layers (DFlash compositions only).
    _d8_verify: Any = None
    #: ctx lever ``ctx_head_split``: the rank's ``kernels.head_split.runtime.HeadSplitRuntime``; set on the global
    #: layers.
    _d8_head_split: Any = None
    _d8_hs_inside: bool = False

    def _attn_impl(self, q, k, v, attn_metadata, *args, **kwargs):
        """``ctx_head_split`` around the layer's attention on a step with an accepted plan (else the layer's own path):
        the owner's split chunk is found in the call (its FUSE call pushes / filters / collects), the helper runs its
        received shares after the layer's own attention, every rank frees its receive parity, the last global layer
        closes the step (``kernels/head_split/runtime``)."""
        hs = self._d8_head_split
        role = hs.sink.role if hs is not None and not self._d8_hs_inside else None
        if role is None:
            return self._d8_attn_impl(q, k, v, attn_metadata, *args, **kwargs)
        gidx = hs.gidx[self.layer_idx]
        if gidx == 0:
            hs.log_digest(role)
        call, why = None, ""
        if role.chunk is not None:
            try:
                call = hs.owner_call_for(role, attn_metadata, gidx)
            except (
                RuntimeError
            ) as exc:  # a plan / batch mismatch: run unsplit and release the helpers (no hang)
                why = str(exc)
        hs.set_owner_call(call)
        hs._local.pushed = False
        self._d8_hs_inside = True
        try:
            result = self._d8_attn_impl(q, k, v, attn_metadata, *args, **kwargs)
        finally:
            self._d8_hs_inside = False
            hs.set_owner_call(None)
        if role.chunk is not None and not hs._local.pushed:
            # the plan's fuse_takes verdict and the live route disagreed (or the chunk was not in the call)
            hs.owner_degrade(role, gidx, why or "the call did not run FUSE")
        if role.incoming:
            hs.helper_run(role, gidx)
        hs.parity_free(role, gidx)
        if gidx == len(hs.gidx) - 1:
            hs.end_step()
        return result

    def _d8_attn_impl(
        self,
        q,
        k,
        v,
        attn_metadata,
        attention_mask,
        mrope_rotary_cos_sin,
        mrope_position_deltas,
        attention_window_size,
        attention_mask_data,
        output=None,
        output_sf=None,
        attention_sinks=None,
        relative_attention_bias=None,
        relative_attention_max_distance=0,
        has_lora=False,
    ):
        folded = self._d8_folded
        if folded is not None:
            # prep_append_fold: the call below runs with the built-in preprocess standing down for the folded prep
            self._d8_folded = None
            fold = self._d8_fold
            with fold.scope(folded):
                result = self._attn_impl(
                    q,
                    k,
                    v,
                    attn_metadata,
                    attention_mask,
                    mrope_rotary_cos_sin,
                    mrope_position_deltas,
                    attention_window_size,
                    attention_mask_data,
                    output=output,
                    output_sf=output_sf,
                    attention_sinks=attention_sinks,
                    relative_attention_bias=relative_attention_bias,
                    relative_attention_max_distance=relative_attention_max_distance,
                    has_lora=has_lora,
                )
            fold.after(self.layer_idx, folded)
            return result
        call = self._d8_swaf_call
        if (
            call is not None
        ):  # swa_persist planned this call in forward (never under a breakable graph)
            return self._d8_swaf.run(self, q, call), None
        cfolded = self._d8_cf_folded
        if cfolded is not None:
            # ctx_prep_fold: the call below runs with the context preprocess answered by the fold (q is its placeholder)
            self._d8_cf_folded = None
            cf = self._d8_cf
            rest = (
                attn_metadata,
                attention_mask,
                mrope_rotary_cos_sin,
                mrope_position_deltas,
                attention_window_size,
                attention_mask_data,
            )
            kw = dict(
                output=output,
                output_sf=output_sf,
                attention_sinks=attention_sinks,
                relative_attention_bias=relative_attention_bias,
                relative_attention_max_distance=relative_attention_max_distance,
                has_lora=has_lora,
            )
            with cf.scope(cfolded):
                result = self._d8_attn_impl(q, k, v, *rest, **kw)
            if not cfolded.consumed:
                # another FMHA path read the placeholder: run the call again on the real prep (rewrites K / V / output)
                cf.unconsumed(cfolded)
                result = self._d8_attn_impl(cf.real_prep(cfolded), k, v, *rest, **kw)
            cf.after(cfolded)
            return result
        decode, context = self._d8_decode, self._d8_ctx_fmha
        plain = (
            (decode is not None or context is not None)
            and k is None
            and v is None
            and output_sf is None
            and not has_lora
            and mrope_rotary_cos_sin is None
            and mrope_position_deltas is None
            and attention_window_size is None
            and attention_mask_data is None
            and attention_sinks is None
            and relative_attention_bias is None
            and attention_mask == PredefinedAttentionMask.CAUSAL
        )
        if plain and decode is not None:
            out = decode.forward(self, q, attn_metadata, output)
            if out is not None:
                return out, None
        kernel = (
            context.choose(self, q, attn_metadata, output)
            if plain and context is not None
            else None
        )
        # context_gen_fmha: the built-in method with the layer's FMHA manager armed for this one
        # call when the route chose the generation kernel; global_verify_split_kv / swa_tc_decode:
        # else, on a pure decode (verify) step, the built-in method with its decode FMHA call
        # intercepted; the built-in method unchanged otherwise.
        verify = self._d8_verify if kernel is None else None
        if kernel is not None:
            scope = context.armed(self, kernel)
        elif verify is not None:
            scope = verify.around(self, attn_metadata)
        else:
            scope = contextlib.nullcontext()
        with scope:
            return super()._attn_impl(
                q,
                k,
                v,
                attn_metadata,
                attention_mask,
                mrope_rotary_cos_sin,
                mrope_position_deltas,
                attention_window_size,
                attention_mask_data,
                output=output,
                output_sf=output_sf,
                attention_sinks=attention_sinks,
                relative_attention_bias=relative_attention_bias,
                relative_attention_max_distance=relative_attention_max_distance,
                has_lora=has_lora,
            )


def cute_dsl_available() -> bool:
    """Whether the CuTe DSL (``cutlass``, ``cuda.bindings``) imports here: the kernels of the
    output norm-gate above 128 rows and of the global decode attention are CuTe-DSL."""
    for name in ("cutlass", "cutlass.cute", "cuda.bindings.driver"):
        try:
            importlib.import_module(name)
        except Exception:  # an import error or a broken toolchain alike
            return False
    return True


def _is_rope_table(cos_sin: Optional[torch.Tensor]) -> bool:
    """Whether ``cos_sin`` is a contiguous fp32 ``[positions, 2, 32]`` table (the op's check)."""
    return (
        cos_sin is not None
        and cos_sin.dtype == torch.float32
        and cos_sin.dim() == 3
        and tuple(cos_sin.shape[1:]) == (2, PREP_HEAD_DIM // 2)
        and cos_sin.is_contiguous()
    )
