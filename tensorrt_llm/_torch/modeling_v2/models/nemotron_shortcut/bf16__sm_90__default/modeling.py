# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 text-generation entry point for Hopper (SM90)."""

from __future__ import annotations

import os
from functools import partial
from typing import Any, ClassVar

from ..decoder import ShortcutSm90ForCausalLM, Sm90ShortcutDecoder
from ..moe import _ACT_ROWS
from ..ops.attention.index_topk_rows_sm90 import MAX_CONTEXT as INDEX_TOPK_MAX_CONTEXT
from ..ops.attention.index_topk_rows_sm90 import MAX_ROWS as INDEX_TOPK_MAX_ROWS
from ..ops.attention.index_topk_rows_sm90 import index_topk_rows_sm90
from ..ops.ssm.causal_conv_verify import MAX_REQUESTS, MAX_STEPS, causal_conv_verify
from ..ops.ssm.gdp_chunk_prefill import MAX_ROWS as CHUNK_PREFILL_MAX_ROWS
from ..ops.ssm.gdp_chunk_prefill import MAX_SEQUENCES, MIN_LOG_GATE, gdp_chunk_prefill
from .ops.gemm.small_m_projection import bf16_small_m_projection, prepare_small_m_projection
from .ops.moe.small_batch_experts import SMALL_BATCH_MAX_TOKENS, bf16_small_batch_experts
from .weights import load


class Bf16Sm90Decoder(Sm90ShortcutDecoder):
    """Hopper decoder of the BF16 target, with small-batch kernels for its projections and experts.

    When it builds its views at load, the decoder binds these ops:

    * Each BF16 projection matrix runs `bf16_small_m_projection`. The op has GEMV and tensor-core
      kernels for up to 16 rows when the weight shape fits their tiles. It calls cuBLAS for the
      other calls and for an FP32 output.
    * With an MoE expert-parallel size of 1, the routed experts run `bf16_small_batch_experts`.
      The op runs GEMV kernels for up to `SMALL_BATCH_MAX_TOKENS` tokens. They need an input
      width that is a multiple of 256 and a local intermediate width that is a multiple of 128.
      Otherwise the op runs the family grouped experts, with the bound `_ACT_ROWS` of the family
      view on their activation rows.

    The class also binds three family options:

    * `index_topk_op` is `index_topk_rows_sm90`. In its certified domain, which holds the
      checkpoint's top-k of 2048, the op gives the bits of `index_topk_rows`.
    * `gdp_verify_conv` is `causal_conv_verify`. In its certified domain, the op gives the bits
      of `gdp._verify_conv` in one launch, apart from the payloads of NaN inputs.
    * `gdp_prefill_recurrence` is `gdp_chunk_prefill`. A prefill step of more than
      `RECURRENT_ROWS` substep rows then runs the recurrence in chunked form, which rounds
      differently from `gdp_recurrent`.

    `ShortcutBf16Sm90Tp8ForCausalLM.serves` keeps the checkpoint geometry and the deployment limits
    inside the certified domains of these three ops. The limits are on requests, step tokens,
    sequence length and draft tokens.

    Under FORCE_DETERMINISTIC=1 the projections and experts keep the family views, because these
    ops change kernels, and so reduction order, at row-count bounds. In that mode the family
    constructor also keeps `gdp_recurrent`. The index top-k and verify convolution options stay;
    the bullets above state their equivalence to the family ops.
    """

    # Op instances, so that the decoder, its index state and the GDP mixer read them unbound.
    index_topk_op = index_topk_rows_sm90
    gdp_verify_conv = causal_conv_verify
    gdp_prefill_recurrence = gdp_chunk_prefill

    def _small_m_pdl(self) -> bool:
        """Whether this decoder's K-split kernels launch with PDL.

        With PDL (programmatic dependent launch), these kernels load their first weight tile
        before they wait for the previous kernel. TRTLLM_ENABLE_PDL defaults on ("1"). Set it to
        "0" to disable PDL for profiling or debugging. The decoder reads it once, when it builds
        its first view at load, and keeps the value. A later model in the same process that sets
        the variable differently binds its own value and does not change this one.
        """
        if "_small_m_use_pdl" not in self.__dict__:
            self._small_m_use_pdl = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
        return self._small_m_use_pdl

    def _matrix_view(self, name: str) -> Any:
        weight = self.w[name]
        if weight.ndim != 2 or self.batch_invariant:
            return super()._matrix_view(name)
        use_pdl = self._small_m_pdl()
        if weight.is_cuda:
            # Compile the kernels this weight can select at load, before graph capture.
            prepare_small_m_projection(*weight.shape, use_pdl=use_pdl)
        return partial(bf16_small_m_projection, weight=weight, use_pdl=use_pdl)

    def _moe_views(self, prefix: str) -> dict:
        views = super()._moe_views(prefix)
        if not self.batch_invariant and self.moe_ep_size == 1:
            views["expert_op"] = partial(
                bf16_small_batch_experts, max_tokens=SMALL_BATCH_MAX_TOKENS, act_rows=_ACT_ROWS
            )
        return views


class ShortcutBf16Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Sm90ShortcutDecoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        defaults = super().get_model_defaults(llm_args)
        if getattr(llm_args, "pipeline_parallel_size", 1) > 1:
            # 16-GPU SM90 BF16 PP2 x TP8 runs eagerly by default without decode CUDA graphs.
            defaults["cuda_graph_config"] = None
        return defaults


class ShortcutBf16Sm90Tp8ForCausalLM(ShortcutBf16Sm90ForCausalLM):
    """The BF16 Hopper (SM90) model with `Bf16Sm90Decoder`, for attention TP8 with MoE TP8.

    Routing returns this class, or its multimodal composite, for the deployments that `serves`
    accepts. The other deployments of this ModelCore run `ShortcutBf16Sm90ForCausalLM`, which
    keeps the family kernels.
    """

    decoder_cls = Bf16Sm90Decoder

    #: (world size, attention DP, MoE TP, MoE EP) of the layouts that this class serves.
    layouts: ClassVar[frozenset[tuple[int, bool, int, int]]] = frozenset({(8, False, 8, 1)})
    #: The GDP geometry of the checkpoint: Householder updates, key width, value width and heads.
    GDP_GEOMETRY: ClassVar[tuple[int, int, int, int]] = (3, 128, 64, 40)
    #: The index top-k of the checkpoint.
    INDEX_TOPK: ClassVar[int] = 2048
    #: The largest `max_batch_size`: the requests of a verify or prefill step that the bound ops
    #: take.
    MAX_BATCH_SIZE: ClassVar[int] = min(MAX_REQUESTS, MAX_SEQUENCES)
    #: The largest `max_num_tokens`. Each token of a step adds at most one row to a call of the
    #: index top-k. It adds one substep row of the chunked prefill for each Householder update.
    MAX_NUM_TOKENS: ClassVar[int] = min(
        INDEX_TOPK_MAX_ROWS, CHUNK_PREFILL_MAX_ROWS // GDP_GEOMETRY[0]
    )
    #: The most tokens that an MTP step verifies for one request: the token and its drafts.
    MAX_VERIFY_TOKENS: ClassVar[int] = MAX_STEPS
    #: The largest `max_seq_len`. A score row of the index top-k spans the KV capacity of a
    #: sequence. MTP adds fewer than three times `MAX_VERIFY_TOKENS` tokens to that capacity.
    MAX_SEQ_LEN: ClassVar[int] = INDEX_TOPK_MAX_CONTEXT - 3 * MAX_VERIFY_TOKENS

    @classmethod
    def serves(cls, model_config: Any, llm_args: Any) -> bool:
        """Whether this class serves a deployment that routing sends to this ModelCore.

        The class serves one pipeline stage in one of `layouts`, without LoRA adapters and
        without an encoder tower. A multimodal checkpoint with `disable_mm_encoder=True` has no
        encoder tower. Expert placement runs only with an MoE expert-parallel size above 1,
        which none of `layouts` has.

        The bound ops also limit the checkpoint and the deployment. The checkpoint has the
        `GDP_GEOMETRY`, the `INDEX_TOPK` and a GDP log-gate clamp of at most `-MIN_LOG_GATE`.
        The deployment sets `max_batch_size`, `max_num_tokens` and `max_seq_len` to at most
        `MAX_BATCH_SIZE`, `MAX_NUM_TOKENS` and `MAX_SEQ_LEN`. Its MTP steps verify at most
        `MAX_VERIFY_TOKENS` tokens a request.

        The engine routes once before it resolves the draft tokens of an MTP config. While
        `max_total_draft_tokens` is unknown, the class does not serve the deployment. That
        routing then returns the family class, which has the same model defaults as this class.
        """
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        spec = model_config.spec_config
        layout = (
            mapping.world_size,
            mapping.enable_attention_dp,
            mapping.moe_tp_size,
            mapping.moe_ep_size,
        )
        gdp = (
            cfg.gdp_num_householder,
            cfg.gdp_key_head_dim,
            cfg.gdp_head_dim,
            cfg.gdp_num_heads,
        )
        if spec is None:
            verify_tokens = 1
        elif spec.max_total_draft_tokens is None:
            verify_tokens = None
        else:
            verify_tokens = spec.tokens_per_gen_step
        media = bool(getattr(cfg, "media_config", None))
        return (
            layout in cls.layouts
            and mapping.pp_size == 1
            and model_config.lora_config is None
            and (not media or llm_args.disable_mm_encoder)
            and gdp == cls.GDP_GEOMETRY
            and cfg.index_topk == cls.INDEX_TOPK
            and cfg.gdp_g_clamp_value <= -MIN_LOG_GATE
            and llm_args.max_batch_size is not None
            and llm_args.max_batch_size <= cls.MAX_BATCH_SIZE
            and llm_args.max_num_tokens is not None
            and llm_args.max_num_tokens <= cls.MAX_NUM_TOKENS
            and llm_args.max_seq_len is not None
            and llm_args.max_seq_len <= cls.MAX_SEQ_LEN
            and verify_tokens is not None
            and verify_tokens <= cls.MAX_VERIFY_TOKENS
        )
