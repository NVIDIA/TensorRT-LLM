# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 text-generation ModelCore for Hopper (SM90): W8A8 on its validated layout, else W8A16."""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

import torch

from tensorrt_llm._torch.modeling_v2._router_index import engine_kv_cache_quant_algo
from tensorrt_llm.quantization.mode import QuantAlgo

from .. import archs
from ..decoder import (
    ShortcutSm90ForCausalLM,
    Sm90ShortcutDecoder,
    _quantized_projection,
    bind_projection,
)
from ..fp8_kv_variants_sm90 import SM90_FP8_KV_OPS_FAST
from ..moe import _ACT_ROWS
from ..ops.attention.index_key_store_fp8 import INDEX_DIM
from ..ops.attention.index_key_store_fp8 import MAX_ROWS as FP8_KV_MAX_ROWS
from ..ops.attention.index_topk_rows_sm90 import index_topk_rows_sm90
from ..ops.attention.qsa_paged_sparse_gqa_fp8 import MAX_HEADS as FP8_KV_MAX_HEADS
from ..ops.attention.qsa_paged_sparse_gqa_fp8 import MAX_TOPK as FP8_KV_MAX_TOPK
from ..ops.ssm.causal_conv_verify import causal_conv_verify
from ..ops.ssm.gdp_chunk_prefill import MIN_LOG_GATE, gdp_chunk_prefill
from ..ops.ssm.gdp_pack import MAX_HEADS as GDP_MAX_HEADS
from ..ops.ssm.gdp_pack import MAX_TOKENS as GDP_MAX_TOKENS
from ..ops.ssm.gdp_pack import gdp_pack
from .experts_bf16 import grouped_bf16_experts_sm90
from .mlp import fp8_rowwise_relu2_mlp
from .ops import (
    Fp8Block128ExpertBank,
    Fp8RowwiseProjection,
    Mxfp8W8A16Projection,
    grouped_fp8_block128_experts,
    grouped_mxfp8_w8a16_experts,
)
from .relu2 import relu2_table
from .w8a8 import rowwise_rows
from .weights import (
    BLOCK,
    W8A8_ENV,
    layout_of,
    load,
    plan_formats,
    plan_weights,
    rowwise_w8a16_small_m,
)

#: (substeps per token, key width, value width) of the GDP heads in the CELLS of `gdp_pack` and
#: `gdp_chunk_prefill`. The checkpoint has three Householder updates of 128-wide keys and
#: 64-wide values.
GDP_GEOMETRY = (3, 128, 64)


def rowwise_pair(up: Any, down: Any) -> tuple[Fp8RowwiseProjection, Fp8RowwiseProjection] | None:
    """The rowwise W8A8 weights behind two projections that ``bind_projection`` bound, or None.

    Both must be ``_quantized_projection`` partials over an ``Fp8RowwiseProjection``.

    Args:
        up: The up projection of an MLP, in any form that ``Mxfp8Sm90Decoder._mlp`` takes.
        down: The down projection of the same MLP.
    """
    views = []
    for projection in (up, down):
        if not (isinstance(projection, partial) and projection.func is _quantized_projection):
            return None
        weight = projection.keywords.get("weight")
        if not isinstance(weight, Fp8RowwiseProjection):
            return None
        views.append(weight)
    return views[0], views[1]


class Mxfp8Sm90Decoder(Sm90ShortcutDecoder):
    # Each op bound here gives every output the bits of the family default. FP8 KV pages take
    # the persistent index scoring and the pre-resolved sparse GQA. The index top-k of the
    # attention and MTP layers orders its rows in one launch. An MTP verify step convolves its
    # candidates in one launch.
    fp8_kv_ops = SM90_FP8_KV_OPS_FAST
    index_topk_op = index_topk_rows_sm90
    gdp_verify_conv = causal_conv_verify
    #: Whether the load runs the W8A8 recipe by default (`weights.W8A8_ENV`). The recipe changes
    #: the results, so only the decoder of the deployments with its accuracy evidence declares it
    #: (`Mxfp8Sm90Tp4Decoder`).
    w8a8_recipe: ClassVar[bool] = False
    # [65536] BF16 clamped relu2 of every BF16 code (relu2.relu2_table), which the fused
    # shared-expert MLP and the fused MTP experts look up. build_layer_views evaluates it on a
    # GPU; a host-side decoder holds None and runs the family ops.
    relu2: torch.Tensor | None = None

    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.weight_manifest, self.logical_shapes, self.mxfp8_shapes = plan_weights(
            model_config, self.w8a8_recipe
        )
        self.formats = plan_formats(self.logical_shapes, self.mxfp8_shapes, self.w8a8_recipe)
        self.small_m_w8a16 = rowwise_w8a16_small_m(self.w8a8_recipe)
        # The bound up projection and the rowwise W8A8 pair of each shared-expert MLP, by the id
        # of that projection (`_bind_rowwise_mlps`); empty without the W8A8 recipe and on a
        # host-side decoder.
        self._rowwise_pairs: dict[int, tuple[Any, tuple[Fp8RowwiseProjection, ...]]] = {}
        super().__init__(model_config)

    def build_layer_views(self) -> None:
        super().build_layer_views()
        device = next(iter(self.w.values())).device
        if device.type != "cuda":
            self.relu2 = None
            self._rowwise_pairs = {}
            return
        self.relu2 = relu2_table(device, self.clamp)
        self._bind_rowwise_mlps()
        # The MTP block's BF16 routed experts run their glue in the fused kernels of
        # experts_bf16.py around the family's GEMM calls, which gives the family's bits. The MoE
        # blocks of the target model keep their quantized expert ops. Under FORCE_DETERMINISTIC,
        # the MTP block keeps the family op with its grouped_mm_sm90.
        if (
            self.mtp_enabled
            and self.is_last_pp
            and not self.batch_invariant
            and isinstance(self.mtp["experts_up"], torch.Tensor)
        ):
            self.mtp["expert_op"] = partial(
                grouped_bf16_experts_sm90, table=self.relu2, act_rows=_ACT_ROWS
            )

    def _bind_rowwise_mlps(self) -> None:
        """Record the rowwise W8A8 pair of each shared-expert MLP, once at load.

        `_mlp` runs a recorded pair as `fp8_rowwise_relu2_mlp`, with the bits of the three ops.
        Only the shared experts of the target model's MoE blocks are stored rowwise
        (`weights.plan_formats`); the views of other MLPs record nothing.
        """
        views = list(self._layers)
        if self.mtp_enabled and self.is_last_pp:
            views.append(self.mtp)
        self._rowwise_pairs = {}
        for p in views:
            if "shared_up" not in p:
                continue
            pair = rowwise_pair(p["shared_up"], p["shared_down"])
            if pair is not None:
                self._rowwise_pairs[id(p["shared_up"])] = (p["shared_up"], pair)

    def _mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_q: Any = None,
        plan_down: Any = None,
    ) -> torch.Tensor:
        # SM90 binds no QuantPlan, so the Targets pass x_q and plan_down as None.
        bound, pair = self._rowwise_pairs.get(id(up), (None, None))
        # Rows that a view runs on its W8A16 kernels (weights.ROWWISE_W8A16_SMALL_M_ENV) take
        # the three ops, which call the views; the fused MLP is W8A8 only.
        if (
            bound is up
            and x_q is None
            and plan_down is None
            and not any(view.runs_w8a16(x.shape[0]) for view in pair)
        ):
            up_view, down_view = pair
            return tp_reduce(
                fp8_rowwise_relu2_mlp(
                    x,
                    up_view.weight,
                    up_view.row_scales,
                    up_view.out_features,
                    down_view.weight,
                    down_view.row_scales,
                    down_view.out_features,
                    self.clamp,
                    self.relu2,
                )
            )
        return super()._mlp(
            x, up, down, tp_reduce, layer, lora_params, x_q=x_q, plan_down=plan_down
        )

    def _declare_matrix(
        self,
        weights: dict[str, torch.nn.Parameter],
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        if shape != self.logical_shapes[name]:
            raise ValueError(f"{name}: declared shape {shape} differs from the weight plan")
        if name not in self.mxfp8_shapes:
            super()._declare_matrix(weights, name, shape, P)
            return
        *bank, rows, cols = shape
        if name in self.formats.rowwise:
            padded = rowwise_rows(rows)
            weights[name] = P(padded, cols, dtype=torch.float8_e4m3fn)
            weights[name + "_scale"] = P(1, padded, dtype=torch.float32)
        elif name in self.formats.block128:
            weights[name] = P(*bank, rows, cols, dtype=torch.float8_e4m3fn)
            weights[name + "_scale"] = P(*bank, rows // BLOCK, cols // BLOCK, dtype=torch.float32)
        else:
            # Store linear E4M3 weights and linear UE8M0 scales without 128x4 swizzle padding.
            weights[name] = P(*bank, rows, cols, dtype=torch.float8_e4m3fn)
            weights[name + "_scale"] = P(*bank, rows, cols // 32, dtype=torch.uint8)

    def _matrix_view(self, name: str) -> Any:
        if name in self.formats.rowwise:
            rows = self.mxfp8_shapes[name][0]
            return bind_projection(
                Fp8RowwiseProjection(
                    self.w[name], self.w[name + "_scale"], rows, self.small_m_w8a16
                )
            )
        if name in self.formats.block128:
            return Fp8Block128ExpertBank(self.w[name], self.w[name + "_scale"])
        if name in self.mxfp8_shapes:
            view = Mxfp8W8A16Projection(self.w[name], self.w[name + "_scale"])
            return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view
        return super()._matrix_view(name)

    def _moe_views(self, prefix: str) -> dict:
        views = super()._moe_views(prefix)
        # Bind the expert op of each layer once, from the format its banks were stored in.
        if isinstance(views["experts_up"], Fp8Block128ExpertBank):
            views["expert_op"] = grouped_fp8_block128_experts
        return views

    _grouped_experts = staticmethod(grouped_mxfp8_w8a16_experts)


class Mxfp8Sm90Tp4Decoder(Mxfp8Sm90Decoder):
    """`Mxfp8Sm90Decoder` with the recipe and the ops that round differently from the family.

    `ShortcutMxfp8Sm90Tp4ForCausalLM` binds it, for the deployments with the accuracy evidence
    of these bindings.
    """

    w8a8_recipe = True
    # GDP prefill packs its substeps in one launch, with the bits of the family layout, for the
    # chunked recurrence below. A layout bound without a recurrence changes no step.
    gdp_prefill_pack = gdp_pack
    # Prefill steps of more than RECURRENT_ROWS substep rows run the GDP recurrence in chunked
    # form, which rounds differently from gdp_recurrent (see GdpChunkPrefill.note). The accuracy
    # evidence of attention TP4 with MoE TP4 x EP1 covers it. Shorter steps run gdp_recurrent,
    # and so does every step under FORCE_DETERMINISTIC=1.
    gdp_prefill_recurrence = gdp_chunk_prefill


class ShortcutMxfp8Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Mxfp8Sm90Decoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        defaults = super().get_model_defaults(llm_args)
        if (
            getattr(llm_args, "enable_attention_dp", False)
            and getattr(llm_args, "tensor_parallel_size", 1) >= 8
            and (mem_gib := archs.device_memory_gib()) is not None
            and mem_gib < archs.MIN_SM90_FULL_LAYOUT_GIB
        ):
            # Replicated non-routed weights leave narrow HBM headroom on SM90 DP8 GPUs under 100 GiB.
            defaults["cuda_graph_config"] = None
        return defaults


class ShortcutMxfp8Sm90Tp4ForCausalLM(ShortcutMxfp8Sm90ForCausalLM):
    """The MXFP8 Hopper (SM90) model with `Mxfp8Sm90Tp4Decoder`, for attention TP4 with MoE TP4.

    Routing returns this class, or its multimodal composite, for the deployments that `serves`
    accepts. These deployments run the W8A8 recipe by default, can run FP8 KV pages and run the
    chunked GDP prefill. The other deployments of this ModelCore run
    `ShortcutMxfp8Sm90ForCausalLM`, which keeps W8A16, BF16 KV pages and the family GDP prefill.
    """

    decoder_cls = Mxfp8Sm90Tp4Decoder
    #: (world size, attention DP, MoE TP, MoE EP) of the layouts that this class serves.
    layouts: ClassVar[frozenset[tuple[int, bool, int, int]]] = frozenset({(4, False, 4, 1)})
    # FP8 KV pages, served by the bundle that Mxfp8Sm90Decoder binds (fp8_kv_ops).
    kv_cache_quant_algos = frozenset({QuantAlgo.FP8})

    @classmethod
    def unmet(cls, model_config: Any, llm_args: Any) -> list[str]:
        """The conditions of `serves` that a deployment does not meet, each with its value.

        The accuracy evidence of this class covers one pipeline stage in one of `layouts`, with
        no LoRA adapters, no encoder tower and a fixed MTP draft length. A multimodal checkpoint
        with `disable_mm_encoder=True` has no encoder tower. Expert placement runs only with an
        MoE expert-parallel size above 1, which none of `layouts` has.

        The other conditions keep the inputs of the bound ops in the domain of their CELLS.
        The GDP prefill ops take the checkpoint geometry and at most `GDP_MAX_HEADS` heads per
        rank. They take steps of at most `GDP_MAX_TOKENS` tokens and log gates of at least
        `MIN_LOG_GATE`. With FP8 KV pages, the FP8 ops also take 128-wide index keys, at most
        `FP8_KV_MAX_TOPK` selections and at most `FP8_KV_MAX_HEADS` query heads per rank.
        """
        mapping = model_config.mapping
        cfg = model_config.pretrained_config
        spec = model_config.spec_config
        media = bool(getattr(cfg, "media_config", None))
        tp = 1 if mapping.enable_attention_dp else mapping.tp_size
        unmet = []
        layout = layout_of(mapping)
        if layout not in cls.layouts:
            unmet.append(
                "the layout (world size, attention DP, MoE TP, MoE EP) is "
                f"{layout}, not one of {sorted(cls.layouts)}"
            )
        if mapping.pp_size != 1:
            unmet.append(f"pp_size is {mapping.pp_size}, not 1")
        if model_config.lora_config is not None:
            unmet.append("lora_config sets LoRA adapters")
        if media and not llm_args.disable_mm_encoder:
            unmet.append("the multimodal encoder tower runs (disable_mm_encoder is false)")
        if spec is not None and (
            spec.draft_len_schedule is not None or spec.max_concurrency is not None
        ):
            # A max_concurrency also sets a draft length schedule (MTPDecodingConfig).
            field = "max_concurrency" if spec.max_concurrency is not None else "draft_len_schedule"
            unmet.append(f"speculative_config.{field} changes the MTP draft length")
        clamp = cfg.gdp_g_clamp_value
        if clamp is None or clamp > -MIN_LOG_GATE:
            unmet.append(f"gdp_g_clamp_value is {clamp}, not at most {-MIN_LOG_GATE:g}")
        geometry = (cfg.gdp_num_householder, cfg.gdp_key_head_dim, cfg.gdp_head_dim)
        if geometry != GDP_GEOMETRY:
            unmet.append(
                "(gdp_num_householder, gdp_key_head_dim, gdp_head_dim) is "
                f"{geometry}, not {GDP_GEOMETRY}"
            )
        if cfg.gdp_num_heads // tp > GDP_MAX_HEADS:
            unmet.append(f"{cfg.gdp_num_heads // tp} GDP heads per rank exceed {GDP_MAX_HEADS}")
        fp8_kv = engine_kv_cache_quant_algo(model_config, llm_args) == QuantAlgo.FP8
        max_tokens = min(GDP_MAX_TOKENS, FP8_KV_MAX_ROWS) if fp8_kv else GDP_MAX_TOKENS
        if model_config.max_num_tokens is None or model_config.max_num_tokens > max_tokens:
            unmet.append(f"max_num_tokens is {model_config.max_num_tokens}, above {max_tokens}")
        if fp8_kv:
            if cfg.index_head_dim != INDEX_DIM:
                unmet.append(f"index_head_dim is {cfg.index_head_dim}, not {INDEX_DIM}")
            if cfg.index_topk is not None and cfg.index_topk > FP8_KV_MAX_TOPK:
                unmet.append(f"index_topk is {cfg.index_topk}, above {FP8_KV_MAX_TOPK}")
            if cfg.num_attention_heads // tp > FP8_KV_MAX_HEADS:
                unmet.append(
                    f"{cfg.num_attention_heads // tp} query heads per rank exceed "
                    f"{FP8_KV_MAX_HEADS}"
                )
        return unmet

    @classmethod
    def serves(cls, model_config: Any, llm_args: Any) -> bool:
        """Whether this class serves a deployment that routing sends to this ModelCore.

        It does when the deployment meets every condition of `unmet`.
        """
        return not cls.unmet(model_config, llm_args)

    @classmethod
    def admits(cls, model_config: Any, llm_args: Any) -> bool:
        """Return `serves` for routing, and refuse a request that only this class runs.

        Only this class runs FP8 KV pages and the W8A8 recipe. The other deployments of this
        ModelCore run `ShortcutMxfp8Sm90ForCausalLM`.

        Raises:
            ValueError: The deployment requests FP8 KV pages or `W8A8_ENV`=1 and misses a
                condition of `serves`. The message names each condition that it misses.
        """
        unmet = cls.unmet(model_config, llm_args)
        if not unmet:
            return True
        requests = []
        if engine_kv_cache_quant_algo(model_config, llm_args) == QuantAlgo.FP8:
            requests.append("FP8 KV pages (kv_cache_config.dtype fp8)")
        if os.getenv(W8A8_ENV) == "1":
            requests.append(f"the W8A8 recipe ({W8A8_ENV}=1)")
        if requests:
            raise ValueError(
                f"The SM90 MXFP8 decoder runs {' and '.join(requests)} only on the deployments "
                f"that {cls.__name__} serves. This deployment does not: {'; '.join(unmet)}."
            )
        return False

    @classmethod
    def cache_format_refusal(
        cls,
        kv_quant: QuantAlgo | None,
        cache: Any,
        *,
        mapping: Any,
        spec: Any,
        deterministic: bool,
    ) -> str | None:
        # Routing returns this class only for the deployments that `serves` accepts.
        refusal = super().cache_format_refusal(
            kv_quant, cache, mapping=mapping, spec=spec, deterministic=deterministic
        )
        if refusal is None and kv_quant == QuantAlgo.FP8 and deterministic:
            return "The SM90 MXFP8 decoder does not run FP8 KV pages under FORCE_DETERMINISTIC=1."
        return refusal
