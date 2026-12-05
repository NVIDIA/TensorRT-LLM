# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 specialization of the shared PyTorch-backend MLA module.

The base ``MLA`` class owns context attention, cached/chunked prefill,
absorbed generation, and paged-cache handling. This module only supplies the
K3 projection topology, NoPE identity table, KV-B checkpoint layout, and
gated output projection.
"""

from __future__ import annotations

import copy
import os
from typing import Callable, Optional

import torch

from ....functional import PositionEmbeddingType
from ....mapping import Mapping
from ....quantization import QuantAlgo
from ...attention.backends import AttentionMetadata, TrtllmAttention
from ...attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ...attention.mla import MLA
from ...distributed import AllReduceParams
from ...distributed.ops import push_bf16_projection, push_fp8_projection
from ...flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from ...model_config import ModelConfig
from ...pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from ...utils import AuxStreamType
from ..fp8_packed_rows import Fp8PackedRows
from ..linear import Linear, TensorParallelMode
from ..low_m_gemm import planned_low_m_linear
from ..low_m_gemm_plans import KIMI_K31_DECODE_PLAN
from ..rms_norm import RMSNorm
from .helix_fused_value import get_helix_fused_value, helix_fused_value_rows
from .output_gate import sigmoid_gate_mul
from .vup_gate import VUP_GATE_MAX_ROWS, vup_gate

#: Opt-in switch of the q_a norm's release at launch for FP8 block-scale [q_b | wq_b] rows
#: (``KimiK3MLAAttention._k31_q_norm_release_fp8``).
Q_NORM_RELEASE_FP8_ENV = "TRTLLM_KIMI_K31_Q_NORM_RELEASE_FP8"


def _make_pos_embd_params(
    *,
    qk_rope_head_dim: int,
    max_position_embeddings: int,
) -> PositionalEmbeddingParams:
    """Build a valid rope config so the backend allocates a real cache.

    We use rope_gpt_neox with default theta=10000 and ``duplicate_data
    =True`` (the same convention DeepSeek-V3-style MLA uses when
    ``qk_rope_head_dim`` is present). The resulting ``rotary_cos_sin``
    has the exact shape the C++ MLA rope kernel indexes. Immediately
    after backend construction we overwrite the tensor values with
    ``(cos=1, sin=0)`` — an identity rotation, matching K3's NoPE.
    """
    rope_params = RopeParams(
        dim=qk_rope_head_dim,
        theta=10000.0,
        max_positions=max_position_embeddings,
        original_max_positions=max_position_embeddings,
        duplicate_data=True,
    )
    return PositionalEmbeddingParams(
        type=PositionEmbeddingType.rope_gpt_neox,
        rope=rope_params,
        # Match the working DeepSeek-V3-style MLA reference test
        # (tests/unittest/_torch/attention/test_attention_mla.py) which
        # sets ``is_neox=False``. The MLA fused rope kernel is GPT-J
        # style regardless of this flag, but the C++ FMHA reads this bit
        # elsewhere and stability under identity-cos-sin depends on the
        # standard non-neox layout.
        is_neox=False,
    )


def _write_identity_rope_values(cos_sin: torch.Tensor) -> None:
    """Overwrite a rotary cos/sin table with identity values in place.

    Interleaved (cos, sin) pairs: index [::2] = cos, [1::2] = sin.
    Setting cos=1 and sin=0 per position makes the rotation the
    identity — a mathematical no-op — which preserves K3's NoPE
    semantics without patching the backend.
    """
    flat = cos_sin.reshape(-1)
    with torch.no_grad():
        flat[0::2] = 1.0
        flat[1::2] = 0.0
    # Ensure the identity write reaches CUDA memory before any kernel
    # launched from a different stream can read the table.
    if cos_sin.is_cuda:
        torch.cuda.synchronize(cos_sin.device)


def _install_identity_rope_table(backend: TrtllmAttention) -> None:
    """Install an identity rotary cos/sin table on ``backend``.

    The C++ MLA rope kernels (``mla_rope_generation`` and the context
    preprocess) read this table and apply the rotation; identity values
    make that a copy, preserving K3's NoPE.

    The tensor SHAPE produced by ``create_rope_const_params`` is kept
    intact so the C++ ``float2`` indexing stays valid. Only the values
    are overwritten in place. ``_ensure_rope_table_size`` is replaced
    with an identity-preserving resize: the table may GROW (so the
    fused rope-generation op can never index out of bounds for long
    sequences) but its values are always rewritten to identity right
    after a regeneration, so the real sinusoids never leak in.
    """
    cos_sin = backend.rotary_cos_sin
    if cos_sin is None:
        raise RuntimeError(
            "backend.rotary_cos_sin is None after construction; check "
            "pos_embd_params has a valid RopeParams with dim > 0."
        )
    _write_identity_rope_values(cos_sin)
    # Read by attention paths that rotate on the Python side (nvfp4_ds_mla): an identity table is a copy.
    backend.rope_is_identity = True

    orig_resize = backend._ensure_rope_table_size  # bound method

    def _identity_preserving_resize(required_max_positions: int) -> None:
        if required_max_positions <= backend.rope_params.max_positions:
            return
        orig_resize(required_max_positions)
        _write_identity_rope_values(backend.rotary_cos_sin)

    backend._ensure_rope_table_size = _identity_preserving_resize


# ---------------------------------------------------------------------------
# KimiK3MLAAttention.
# ---------------------------------------------------------------------------


def _take_helix_combined(attn, attn_output: torch.Tensor) -> torch.Tensor:
    """The attention output ``attn``'s output gate reads: the Helix combine result pending on ``attn``
    (``KimiK3MLAAttention._helix_combined_output_override``) when it stands for all of ``attn_output``, else
    ``attn_output``, after the copy the combine skipped."""
    pending = getattr(attn, "_helix_combined_pending", None)
    if pending is None:
        return attn_output
    attn._helix_combined_pending = None
    output, combined = pending
    if (
        output.data_ptr() == attn_output.data_ptr()
        and output.shape == attn_output.shape
        and combined.numel() == attn_output.numel()
        and combined.is_contiguous()
    ):
        return combined.view(attn_output.shape)
    output.view(combined.shape).copy_(combined)
    return attn_output


class KimiK3MLAAttention(MLA):
    """Kimi K3 MLA implemented as a thin specialization of :class:`MLA`.

    K3 keeps the standard dense MLA attention/cache flow and only changes the
    checkpoint projection topology, positional encoding, KV-B runtime layout,
    and gated output projection.
    """

    # TRTLLM_K3_L2PF_V2: set by the model to its prefetch controller's "attention_moe" fork of this
    # layer, called with the token count once the decode core (and the Helix exchange) is issued,
    # before the output gate and o_proj.
    l2pf_attention_hook: Optional[Callable[[int], None]] = None
    # Whether a DSA layer with FP8 block-scale projections packs them with its indexer's projections, which
    # it then converts to FP8 (_pack_dsa_fp8_projections). Set by a load option that converts those
    # projections for it (TLLM_K31_LOAD_QUANTIZE=kda+mla); a layer that got its FP8 projections otherwise
    # keeps its indexer in BF16 and stays unpacked.
    dsa_pack_fp8_projections: bool = False
    # Whether the DSA q_a_layernorm also releases, at launch, the FP8 block-scale GEMM for few rows that runs on
    # its output where the layer's [q_b | wq_b] rows are FP8 block-scale rows (_packed_q_b_runs_fp8_low_m). Opt-in:
    # TRTLLM_KIMI_K31_Q_NORM_RELEASE_FP8=1; set in __init__ beside _k31_q_norm_release.
    _k31_q_norm_release_fp8: bool = False

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rms_norm_eps: Optional[float] = None,
        dtype: Optional[torch.dtype] = None,
        layer_idx: int = 0,
        use_output_gate: bool = True,
        max_position_embeddings: int = 8192,
        model_config: ModelConfig,
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream],
        mapping_with_cp: Optional[Mapping] = None,
    ) -> None:
        sparse_config = model_config.sparse_attention_config
        role = ""
        if sparse_config is not None and getattr(sparse_config, "algorithm", None) == "dsa":
            from ...attention.backends.sparse.dsa.params import disagg_role, mark_kimi_k31_dsa

            # Kimi K3.1: the MLA layers carry a DSA indexer (K3's dense MLA does not).
            mark_kimi_k31_dsa()
            role = disagg_role()
        projection_configs = model_config.quant_config_dict or {}
        q_a_config = projection_configs.get("q_a_proj", model_config.quant_config)
        kv_a_config = projection_configs.get("kv_a_proj_with_mqa", model_config.quant_config)
        q_a_algo = q_a_config.quant_algo if q_a_config else None
        kv_a_algo = kv_a_config.quant_algo if kv_a_config else None
        fuse_qkv_a_proj = q_a_algo == kv_a_algo and (
            q_a_algo is None or (q_a_algo == QuantAlgo.FP8_BLOCK_SCALES and q_lora_rank % 128 == 0)
        )
        # Resolve each Linear's recipe before allocating weights, as in the
        # model's layerwise quantization post-init. Shared MLA stays generic.
        deferred_config = copy.copy(model_config)
        deferred_config._frozen = False
        deferred_config.skip_create_weights_in_init = True
        deferred_config._frozen = model_config._frozen
        pos_embd_params = _make_pos_embd_params(
            qk_rope_head_dim=qk_rope_head_dim,
            max_position_embeddings=max_position_embeddings,
        )
        super().__init__(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            predicted_tokens_per_seq=1,
            max_position_embeddings=max_position_embeddings,
            bias=False,
            pos_embd_params=pos_embd_params,
            layer_idx=layer_idx,
            dtype=dtype,
            dense_bias=False,
            config=deferred_config,
            aux_stream_dict=aux_stream_dict,
            mapping_with_cp=mapping_with_cp,
            reduce_output=False,
            fuse_qkv_a_proj=fuse_qkv_a_proj,
            rms_norm_eps=rms_norm_eps,
        )
        # Keep the base MLA registration enabled so breakable CUDA graphs use
        # the shared custom op. The output gate is a base hook and runs on both
        # the registered and eager paths before the row-parallel o_proj.
        # Prefill-graph padding rows leave the core zero, so the gate, o_proj and
        # the MoE router after them only ever see finite rows.
        self.zero_padding_output_rows = True

        self.use_output_gate = use_output_gate

        if use_output_gate:
            # The gate must match o_proj's input sharding (under helix the
            # post-all-to-all 1/cp head chunk); outside helix this equals
            # q_b_proj's head sharding, replicated under attention-DP.
            self.g_proj = Linear(
                hidden_size,
                num_heads * v_head_dim,
                bias=False,
                dtype=dtype,
                mapping=self.o_proj.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                quant_config=(model_config.quant_config_dict or {}).get(
                    "g_proj", model_config.quant_config
                ),
                skip_create_weights_in_init=True,
                allreduce_strategy=model_config.allreduce_strategy,
                force_dynamic_quantization=model_config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
            )

        for name, module in self.named_children():
            if isinstance(module, Linear):
                module.quant_config = projection_configs.get(name, model_config.quant_config)
        if not model_config.skip_create_weights_in_init:
            self.create_weights()
            # modules() also reaches the projections of a sparse indexer
            # owned by the MQA backend.
            for module in self.modules():
                if isinstance(module, Linear):
                    module.create_weights()

        # K3 is NoPE. The base MLA backends still require real RoPE tables, so
        # retain their expected shape and replace every rotation with identity.
        # Sparse MLA (K3.1 DSA) builds no dense MHA backend.
        for backend in (self.mha, self.mqa):
            if backend is not None:
                assert isinstance(backend, TrtllmAttention)
                _install_identity_rope_table(backend)
        self.rotary_emb = None
        self.apply_rotary_emb = False
        # Set by the Kimi K3.1 MLA runtime for one forward (the BF16 o_proj push GEMM): the deferred
        # all-reduce push target a BF16 o_proj may store its output into.
        self.bf16_ar_push = None
        # Helix generation: (output buffer, combined attention output) of the running forward, when the output
        # gate takes the combine's result as it is instead of a copy into the buffer
        # (_helix_combined_output_override). Only set and read inside forward.
        self._helix_combined_pending = None
        self._helix_combined_armed = False
        attention_dp = self.mapping.enable_attention_dp
        # Kimi K3.1 packed DSA projections (see _pack_dsa_projections), on a generation server and on an
        # attention-DP context server: the output gate's g_proj rows join the packed hidden-state GEMM
        # [kv_a_proj_with_mqa | wk | weights_proj | g_proj] (same input), so the gate needs no GEMM of its own after
        # the attention, and sigmoid(gate) * attn_output runs as one kernel on the packed output's column slice.
        # The gate values come from another GEMM kernel than g_proj's own (FP32 accumulation in another order), so
        # they can differ from the separate projection in the last BF16 bit.
        self._k31_packed_gate = role == "generation" or (role == "context" and attention_dp)
        # Generation server without attention DP: a generation step of at most this many query rows whose output
        # gate is a slice of the packed projection GEMM runs the V up-projection and the sigmoid gate as one kernel
        # (vup_gate.vup_gate) instead of the BMM and the gate kernel.
        self._k31_vup_gate_max_rows = (
            VUP_GATE_MAX_ROWS if role == "generation" and not attention_dp else 0
        )
        # Kimi K3.1, not on a context server: the q_a_layernorm whose output feeds the packed DSA [q_b | wq_b]
        # projection through the decode plan's TGV GEMM (it loads the weights before its griddepcontrol.wait, the
        # activation after) releases that GEMM at launch (q_norm_pdl, the same bits), so its weight stages fill while
        # the norm runs.
        self._k31_q_norm_release = sparse_config is not None and role != "context"
        # Opt-in (TRTLLM_KIMI_K31_Q_NORM_RELEASE_FP8=1, off by default): the same release where the [q_b | wq_b]
        # rows are FP8 block-scale rows. The GEMM behind the norm is then the FP8 block-scale GEMM for few rows,
        # which also streams its weight before its griddepcontrol.wait and reads the activation after it; without
        # the release it launches only when the norm has finished. The norm's output keeps its bits.
        self._k31_q_norm_release_fp8 = (
            self._k31_q_norm_release and os.environ.get(Q_NORM_RELEASE_FP8_ENV, "0") == "1"
        )
        # Generation server under Helix (every head on every rank, the MNNVL exchange, no attention DP): a
        # generation step of at most this many query rows exchanges its latent partials, combines them, applies the
        # V up-projection and the packed output gate as one kernel (_helix_fused_value_override) instead of the V
        # BMM, the all-to-all, the combine and the gate kernel. 0 (TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M unset) keeps
        # the generic path.
        self._k31_helix_fused_rows = (
            helix_fused_value_rows(self.mapping) if role == "generation" else 0
        )
        # The CP group's workspace, which the ranks create together in their first such step outside CUDA graph
        # capture, and the V weight of this rank's heads with the full weight it was taken from.
        self._helix_fused_value = None
        self._helix_fused_v_weight = None
        self._helix_fused_v_source = None

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        self._pack_dsa_projections()

    def _pack_dsa_projections(self) -> None:
        """Pack a DSA layer's indexer projections under the MLA projections that share their input.

        Kimi K3.1 only: its MLA layers carry a DSA indexer, K3's dense MLA does not. The hidden-state GEMM becomes
        [kv_a_proj_with_mqa | wk | weights_proj] and the normed-q_a GEMM [q_b_proj | wq_b], one launch per input
        instead of two, with wk / weights_proj in BF16 like the reference implementation. The module weights become
        row views of the packed tensors, so no memory is added. Plain BF16 weights, or with
        ``dsa_pack_fp8_projections`` FP8 block-scale weights (``_pack_dsa_fp8_projections``).
        """
        self.dsa_packed_hidden_weight = None
        self.dsa_packed_q_weight = None
        self.dsa_packed_gemm_plan = None
        # Rows of g_proj at the end of dsa_packed_hidden_weight (_k31_packed_gate), and the
        # (layer input, gate slice) the last packed GEMM produced, which _apply_output_gate consumes.
        self.dsa_packed_gate_rows = 0
        self.dsa_packed_gate_out = None
        indexer = getattr(self.mqa, "indexer", None) if self.mqa is not None else None
        if indexer is None or getattr(indexer, "projection_free", False):
            return
        kv_a, q_b = self.kv_a_proj_with_mqa, getattr(self, "q_b_proj", None)

        def plain_bf16(linear) -> bool:
            return (
                linear is not None
                and linear.weight.dtype == torch.bfloat16
                and linear.bias is None
                and not linear.has_any_quant
                and getattr(linear, "lora", None) is None
            )

        if not plain_bf16(kv_a):
            if self.dsa_pack_fp8_projections:
                self._pack_dsa_fp8_projections(indexer, plain_bf16)
            return
        if self._resolve_qa_fused_scale() is not None:
            return
        dtype = kv_a.weight.dtype
        g_proj = getattr(self, "g_proj", None) if getattr(self, "use_output_gate", False) else None
        pack_gate = (
            self._k31_packed_gate
            and plain_bf16(g_proj)
            and g_proj.weight.shape[1] == kv_a.weight.shape[1]
        )
        rows = [
            kv_a.weight.data,
            indexer.wk.weight.data.to(dtype),
            indexer.weights_proj.weight.data.to(dtype),
        ]
        if pack_gate:
            rows.append(g_proj.weight.data)
        packed = torch.cat(rows, dim=0)
        n = kv_a.weight.shape[0]
        kv_a.weight.data = packed[:n]
        if pack_gate:
            # g_proj keeps working on its own (paths that bypass the packed GEMM): its weight is a row view.
            g_proj.weight.data = packed[packed.shape[0] - g_proj.weight.shape[0] :]
            self.dsa_packed_gate_rows = g_proj.weight.shape[0]
        self.dsa_packed_hidden_weight = packed
        if os.environ.get("TRTLLM_KIMI_K31_LOW_M_PLAN", "1") != "0":
            self.dsa_packed_gemm_plan = KIMI_K31_DECODE_PLAN
        if (
            plain_bf16(q_b)
            and plain_bf16(indexer.wq_b)
            and q_b.weight.shape[1] == indexer.wq_b.weight.shape[1]
        ):
            packed_q = torch.cat([q_b.weight.data, indexer.wq_b.weight.data], dim=0)
            m = q_b.weight.shape[0]
            q_b.weight.data = packed_q[:m]
            indexer.wq_b.weight.data = packed_q[m:]
            self.dsa_packed_q_weight = packed_q

    def _pack_dsa_fp8_projections(self, indexer, plain_bf16: Callable) -> None:
        """``_pack_dsa_projections`` for a layer whose kv_a_proj_with_mqa is an FP8 block-scale projection.

        The packed weights are ``Fp8PackedRows``, which keep the values of the layer's FP8 projections: each
        packed GEMM column has the values of its own projection's FP8 GEMM. The indexer's rows (wk / weights_proj
        behind kv_a, wq_b behind q_b_proj) are plain BF16 in the checkpoint and are converted here, in the
        128x128 blocks of the packed rows: one GEMM kernel reads one weight format. The gate's rows lie behind
        them from a 128-row boundary, so the packed GEMM has zero columns in front of the gate's. The projections'
        operands become row views of the packed ones, so no memory is added; the indexer's modules keep their
        BF16 weights. No BF16 kernel plan applies; the decode steps run the FP8 low-M GEMM on the packed rows.
        """

        def operands(linear):
            get = getattr(linear, "fp8_block_scale_operands", None)
            if get is None or getattr(linear, "bias", None) is not None:
                return None
            return get()

        def adopt(linear, part: Fp8PackedRows) -> None:
            linear.weight, linear.weight_scale = part.weight, part.weight_scale

        kv_a_linear, q_b_linear = self.kv_a_proj_with_mqa, getattr(self, "q_b_proj", None)
        kv_a = operands(kv_a_linear)
        if kv_a is None or kv_a[0].shape[0] % 16 or self._resolve_qa_fused_scale() is not None:
            return
        columns = kv_a[0].shape[1]
        g_linear = (
            getattr(self, "g_proj", None) if getattr(self, "use_output_gate", False) else None
        )
        gate = operands(g_linear) if self._k31_packed_gate else None
        if gate is not None and (gate[0].shape[1] != columns or gate[0].shape[0] % 16):
            gate = None
        indexer_rows = torch.cat(
            [
                indexer.wk.weight.data.to(torch.bfloat16),
                indexer.weights_proj.weight.data.to(torch.bfloat16),
            ],
            dim=0,
        )
        if indexer_rows.shape[1] != columns or (kv_a[0].shape[0] + indexer_rows.shape[0]) % 16:
            return
        packed = Fp8PackedRows.pack([kv_a, indexer_rows] + ([gate] if gate is not None else []))
        adopt(kv_a_linear, packed[slice(*packed.ranges[0])])
        if gate is not None:
            # g_proj keeps working on its own (paths that bypass the packed GEMM).
            start, stop = packed.ranges[2]
            adopt(g_linear, packed[start:stop])
            self.dsa_packed_gate_rows = stop - start
        self.dsa_packed_hidden_weight = packed
        q_b = operands(q_b_linear)
        wq_b = indexer.wq_b
        if (
            q_b is not None
            and plain_bf16(wq_b)
            and q_b[0].shape[1] == wq_b.weight.shape[1]
            # The two row ranges are GEMM operands of their own (forward_dsa_proj).
            and q_b[0].shape[0] % 128 == 0
            and wq_b.weight.shape[0] % 16 == 0
        ):
            packed_q = Fp8PackedRows.pack([q_b, wq_b.weight.data])
            adopt(q_b_linear, packed_q[slice(*packed_q.ranges[0])])
            self.dsa_packed_q_weight = packed_q

    def forward(self, *args, **kwargs):
        # The Helix combine may hand its result to the output gate of this forward (see
        # _helix_combined_output_override); nothing of it outlives the call.
        self._helix_combined_pending = None
        self._helix_combined_armed = True
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._helix_combined_armed = False
            self._helix_combined_pending = None

    def _helix_fused_value_override(
        self,
        partial_o: torch.Tensor,
        softmax_stats: torch.Tensor,
        zero_kv_mask: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
    ) -> Optional[torch.Tensor]:
        """Up to ``_k31_helix_fused_rows`` rows: the exchange of a generation step's latent partials, their
        combine, the V up-projection and (when this layer has one) the packed output gate as one kernel
        (``kernels/blackwell/k31_helix_value``); ``_apply_output_gate`` then passes the gated output through.

        A rank whose peers run the exchange must run it too (their kernels wait for its partials), so every
        rank of the CP group decides alike: from the switch, from the step's row count and the types and
        shapes of its tensors, and from the group's workspace, which the ranks create together in their first
        such step outside CUDA graph capture and which hands out the slots. What only this rank knows (where
        its tensors lie in memory, its gate, its zero mask) never changes the decision: a tensor the kernel
        cannot read where it lies is copied, and a zero mask that does not cover the step's rows is an error.

        Not inside a breakable CUDA graph: there the attention op runs eagerly between captured ops, and a
        replay would not hand it the packed gate of the captured projection, nor tell the captured gate that
        this kernel applied it."""
        rows = partial_o.shape[0]
        heads = self.num_heads_tp
        if (
            not 0 < rows <= self._k31_helix_fused_rows
            or is_in_breakable_cuda_graph()
            or partial_o.dtype != torch.bfloat16
            or tuple(partial_o.shape) != (rows, heads * self.kv_lora_rank)
            or softmax_stats.dtype != torch.float32
            or tuple(softmax_stats.shape) != (rows, heads, 2)
        ):
            return None
        if zero_kv_mask is not None and zero_kv_mask.numel() < rows:
            # Only this rank sees its mask: turning the step down here would leave its peers' kernels waiting
            # for this rank's partials.
            raise ValueError(
                f"Helix generation step of {rows} rows with a zero-KV mask of {zero_kv_mask.numel()} rows"
            )
        workspace = self._helix_fused_value
        if workspace is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            workspace = get_helix_fused_value(
                self.mapping,
                self._k31_helix_fused_rows,
                heads,
                self.kv_lora_rank,
                self.v_head_dim,
            )
            if workspace is None:
                # The setup failed on a rank; every rank keeps the generic path from here on.
                self._k31_helix_fused_rows = 0
                return None
            self._helix_fused_value = workspace
        # Two consecutive exchanges of the group must differ in their slot: a step that holds one such layer
        # keeps the generic path after its first exchange. The last check, since it records the exchange.
        slot = workspace.next_slot(self.layer_idx) if rows <= workspace.rows_served else None
        if slot is None:
            return None
        # This rank's own layouts, as the kernel reads them.
        v_full = self.helix_v_b_proj_full
        if self._helix_fused_v_source is not v_full:
            # The V weight of this rank's heads, taken again whenever the module holds another full weight
            # (_bind_helix_v_up_weight), which is the one the generic path reads.
            start = self.mapping.cp_rank * self.num_heads_tp_cp
            v_weight = v_full[start : start + self.num_heads_tp_cp]
            if not v_weight.is_contiguous() or v_weight.data_ptr() % 16:
                v_weight = v_weight.clone(memory_format=torch.contiguous_format)
            self._helix_fused_v_weight, self._helix_fused_v_source = v_weight, v_full
        if partial_o.stride(1) != 1 or partial_o.stride(0) % 8 or partial_o.data_ptr() % 16:
            partial_o = partial_o.clone(memory_format=torch.contiguous_format)
        if not softmax_stats.is_contiguous() or softmax_stats.data_ptr() % 8:
            softmax_stats = softmax_stats.clone(memory_format=torch.contiguous_format)
        zero_rows = None
        if zero_kv_mask is not None:
            zero_rows = zero_kv_mask.reshape(-1)[:rows].to(torch.bool).contiguous()
        gate = None
        packed = getattr(self, "dsa_packed_gate_out", None)
        if (
            self.use_output_gate
            and packed is not None
            and packed[0].shape[0] == rows
            and tuple(packed[1].shape) == (rows, self.num_heads_tp_cp * self.v_head_dim)
            and packed[1].dtype == torch.bfloat16
            and packed[1].stride(1) == 1
            and packed[1].stride(0) % 2 == 0
            and packed[1].data_ptr() % 4 == 0
        ):
            gate = packed[1]
        combined = workspace.run(
            partial_o, softmax_stats, zero_rows, gate, self._helix_fused_v_weight, slot
        )
        if gate is not None:
            # The kernel applied the gate, so _apply_output_gate passes its output through; without it the
            # generic gate follows. Set once the launch is issued: a launch that failed gated nothing.
            self.dsa_packed_gate_out = None
            self._output_gate_fused = True
        return combined

    def _helix_combined_output_override(self, combined: torch.Tensor, output: torch.Tensor) -> bool:
        """Keep the Helix combine's result for ``_apply_output_gate`` instead of copying it into ``output``.

        ``_apply_output_gate`` reads it in place of the output buffer when ``output`` is the whole buffer of this
        forward (a generation-only step), and copies it into ``output`` otherwise.
        """
        if not self._helix_combined_armed or self._helix_combined_pending is not None:
            return False
        self._helix_combined_pending = (output, combined)
        return True

    def _apply_output_gate(
        self,
        hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
    ) -> torch.Tensor:
        # Sigmoid gate on o_proj's input. g_proj matches o_proj's input
        # sharding, so the multiply composes with the helix-CP output
        # projection.
        attn_output = _take_helix_combined(self, attn_output)
        if getattr(self, "_output_gate_fused", False):
            # The gate ran with the V up-projection (_absorption_v_up_override, _helix_fused_value_override).
            self._output_gate_fused = False
            return attn_output
        if self.use_output_gate:
            gate = None
            packed, self.dsa_packed_gate_out = getattr(self, "dsa_packed_gate_out", None), None
            if (
                packed is not None
                and packed[0].data_ptr() == hidden_states.data_ptr()
                and packed[1].shape[0] == hidden_states.shape[0] == attn_output.shape[0]
            ):
                # Packed gate: g_proj(x) is a column slice of this layer's packed GEMM.
                gate = packed[1]
                gated = sigmoid_gate_mul(attn_output, gate, min_tokens=1)
                if gated is not None:
                    return gated
                return attn_output * gate.sigmoid()
            plan = getattr(self, "dsa_packed_gemm_plan", None)
            if plan is not None and hidden_states.dim() == 2:
                gate = planned_low_m_linear(plan, hidden_states, self.g_proj.weight)
            if gate is None:
                gate = self.g_proj(hidden_states)
            gated = sigmoid_gate_mul(attn_output, gate)
            if gated is not None:
                return gated
            return attn_output * gate.sigmoid()
        return attn_output

    def _absorption_v_up_override(
        self, attn_out_latent: torch.Tensor, output: torch.Tensor
    ) -> bool:
        """Up to ``_k31_vup_gate_max_rows`` rows: the V up-projection and the packed output gate
        as one kernel; ``_apply_output_gate`` then passes the gated output through."""
        rows = attn_out_latent.shape[0]
        packed = getattr(self, "dsa_packed_gate_out", None)
        v_dim = self.num_heads_tp_cp * self.v_head_dim
        if (
            not 0 < rows <= self._k31_vup_gate_max_rows
            or not self.use_output_gate
            or packed is None
            or packed[0].shape[0] != rows
            or packed[1].shape != (rows, v_dim)
            or packed[1].stride(1) != 1
            or packed[1].dtype != torch.bfloat16
            or self.v_b_proj.dtype != torch.bfloat16
            or not self.v_b_proj.is_contiguous()
            or attn_out_latent.dtype != torch.bfloat16
            or attn_out_latent.dim() != 2
            or attn_out_latent.stride(1) != 1
            or not output.is_contiguous()
        ):
            return False
        self.dsa_packed_gate_out = None
        vup_gate(attn_out_latent, self.v_b_proj, packed[1], out=output.view(rows, v_dim))
        self._output_gate_fused = True
        return True

    @staticmethod
    def _runs_flashinfer_rmsnorm(norm) -> bool:
        """Whether ``norm(x)`` runs FlashInfer's BF16 RMSNorm (no residual, no fused quant)."""
        return (
            type(norm) is RMSNorm
            and not (norm.use_cuda_tile or norm.use_gemma or norm.is_nvfp4)
            and not norm.return_hp_output
            and IS_FLASHINFER_AVAILABLE
        )

    def _packed_q_b_runs_tgv(self, rows: int) -> bool:
        """Whether the packed DSA [q_b | wq_b] projection of ``rows`` rows is the decode plan's TGV GEMM."""
        packed_q = getattr(self, "dsa_packed_q_weight", None)
        plan = getattr(self, "dsa_packed_gemm_plan", None)
        if packed_q is None or not plan:
            return False
        bounds = plan.get((int(packed_q.shape[0]), int(packed_q.shape[1])))
        choice = next((c for bound, c in bounds if rows <= bound), None) if bounds else None
        return choice is not None and choice[0] == "tgv"

    def _packed_q_b_runs_fp8_low_m(self, rows: int) -> bool:
        """Whether the GEMMs on the DSA q_a norm of ``rows`` rows are the FP8 block-scale GEMM for few rows.

        FP8 block-scale [q_b | wq_b] rows run as two GEMMs on the norm's output, the MLA rows and the indexer
        rows; which of the two follows the norm depends on the path (``_project_packed_q``, ``forward_dsa_proj``).
        True, with the opt-in, when the GEMM for few rows is selected for both: its low-M kernel streams the
        weight before its ``griddepcontrol.wait`` and loads the activation after it, and its mid-M path starts
        with a quantization kernel that reads the activation after its own wait.
        """
        packed_q = getattr(self, "dsa_packed_q_weight", None)
        if not self._k31_q_norm_release_fp8 or not isinstance(packed_q, Fp8PackedRows):
            return False
        num_mla_q = packed_q.shape[0] - self.mqa.indexer.wq_b.weight.shape[0]
        parts = (packed_q[:num_mla_q], packed_q[num_mla_q:])
        return all(1 <= rows <= part.low_m.max_m for part in parts)

    def _q_a_layernorm_maybe_fused(self, q: torch.Tensor, return_norm_out: bool = False):
        norm = self.q_a_layernorm
        if (
            self._k31_q_norm_release
            and return_norm_out
            and self._runs_flashinfer_rmsnorm(norm)
            and get_env_enable_pdl()
            and self._resolve_qa_fused_scale() is None
            and (
                self._packed_q_b_runs_tgv(q.shape[0]) or self._packed_q_b_runs_fp8_low_m(q.shape[0])
            )
        ):
            # The DSA projection's norm: its only programmatic dependent is the packed q_b GEMM (the planned TGV
            # GEMM, or with the opt-in the FP8 block-scale GEMM for few rows).
            from .q_norm_pdl import can_use, rmsnorm_release_at_launch

            if can_use(q, norm.weight):
                out = rmsnorm_release_at_launch(q, norm.weight, norm.variance_epsilon)
                return out, out
        return super()._q_a_layernorm_maybe_fused(q, return_norm_out)

    def _project_output_impl(
        self,
        attn_output: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        all_reduce_params: Optional[AllReduceParams],
    ) -> torch.Tensor:
        target = self.bf16_ar_push
        # Under Helix the projection's input is the combined 1/cp head chunk, sharded like attention TP, and its
        # output is all-reduced over the CP group; with attention DP it is reduce-scattered instead, which the
        # push does not serve.
        helix_dp = self.mapping.has_cp_helix() and self.mapping.enable_attention_dp
        if (
            target is not None
            and not helix_dp
            and attn_output.dim() == 2
            and (
                push_bf16_projection(attn_output, self.o_proj.weight, target)
                or push_fp8_projection(attn_output, self.o_proj, target)
            )
        ):
            # BF16 (or FP8) o_proj push GEMM: o_proj stored its rows into the Lamport slots of the
            # all-reduce the runtime defers to A_mid; the runtime returns its LamportPending.
            return target.output
        return super()._project_output_impl(
            attn_output, position_ids, attn_metadata, all_reduce_params
        )
