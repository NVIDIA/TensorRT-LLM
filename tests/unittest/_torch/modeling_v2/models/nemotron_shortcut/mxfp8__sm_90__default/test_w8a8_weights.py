# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SM90 MXFP8 rank-local load under the W8A16 and the W8A8 recipes.

The configuration, mapping, EPLB placement and checkpoint patterns are the ones of
``test_sm90_quantized_weights.py``. The tests widen only the routed experts, to 128-aligned
sides, so that the W8A8 recipe converts them. Routing does not give that mapping (TP4, MoE
TP2 x EP2) the decoder that declares the recipe (``Mxfp8Sm90Tp4Decoder``): a test of the W8A8
load builds that decoder on it, so that the conversion meets non-zero row, column and
expert-slot windows.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import fp8_kv_variants_sm90
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import _verify_conv, pack_substeps
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import Fp8KvOps
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    modeling,
    ops,
    w8a8,
    weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    index_key_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores import (
    index_scores,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_fp8 import (
    index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows import (
    index_topk_rows,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_sm90 import (
    index_topk_rows_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_fp8 import (
    qsa_paged_kv_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_fp8 import (
    qsa_paged_sparse_gqa_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv_verify import (
    causal_conv_verify,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
    gdp_chunk_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import gdp_pack
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

__extra_import_path__ = [".."]
from test_sm90_quantized_weights import (  # noqa: E402
    _bf16_pattern,
    _expected_gdp_in_rows,
    _fp8_pattern,
    _full_unquantized_shape,
    _patch_cpu_init,
    _tiny_cfg,
    _tiny_eplb,
    _tiny_mapping,
    _u8_pattern,
)

pytestmark = pytest.mark.cpu_only

# Local slots on moe_ep_rank=1 under _tiny_eplb(): [3, 0, 3] in layer 0, [2, 0, 1] in layer 1.
_SLOTS = {0: [3, 0, 3], 1: [2, 0, 1]}


def _config() -> Any:
    cfg = _tiny_cfg()
    # moe_tp=2 leaves 128 intermediate columns per rank; the latent side is 128 as well.
    cfg.moe_intermediate_size, cfg.moe_latent_size = 256, 128
    return cfg


def _model_config(cfg: Any) -> ModelConfig:
    """MXFP8 on every single-source projection; multi-source projections and routers stay BF16."""
    probe = ModelConfig(
        pretrained_config=cfg,
        mapping=_tiny_mapping(),
        moe_load_balancer=_tiny_eplb(),
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8),
    )
    layout = WeightLayout.from_config(probe)
    manifest = build_manifest(layout)
    excluded = []
    for name in layout.matrix_shapes():
        sources = {key for key, *_ in manifest[name]}
        if len(sources) != 1 or name.endswith("_router"):
            excluded.extend(key.removesuffix(".weight") for key in sources)
    return ModelConfig(
        pretrained_config=cfg,
        mapping=_tiny_mapping(),
        moe_load_balancer=_tiny_eplb(),
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, exclude_modules=excluded),
    )


def _checkpoint(core: Any, cfg: Any) -> dict[str, torch.Tensor]:
    """Full checkpoint tensors, built as in test_mxfp8_sm90_load_end_to_end_segmented_and_eplb."""
    ckpt = {"lm_head.weight": _bf16_pattern((cfg.vocab_size, cfg.hidden_size), offset=101)}
    for idx, (name, entries) in enumerate(core.weight_manifest.items()):
        if name in core.mxfp8_shapes:
            key = entries[0][0]
            rows, cols = core.mxfp8_shapes[name]
            if core.w[name].ndim == 3:
                up = name.endswith("experts_up")
                full = (cfg.moe_intermediate_size, cfg.moe_latent_size)
                shape = (cfg.n_routed_experts, *(full if up else full[::-1]))
            elif len(entries) > 1:
                shape = (rows * core.tp_size, cols)
            else:
                window = entries[0][1]
                if not window:
                    shape = (rows, cols)
                elif len(window) == 1:
                    shape = (rows * core.tp_size, cols)
                else:
                    shape = (rows, cols * core.tp_size)
            ckpt[key] = _fp8_pattern(shape, offset=idx * 17 + 1)
            ckpt[key + "_scale"] = _u8_pattern((*shape[:-1], shape[-1] // 32), offset=idx)
            continue
        for entry_idx, (key, _, _, _) in enumerate(entries):
            if key in ckpt:
                continue
            if name.endswith("_qkv"):
                q_proj = key.endswith("q_proj.weight")
                heads = cfg.num_attention_heads if q_proj else cfg.num_key_value_heads
                shape = (heads * cfg.head_dim, cfg.hidden_size)
            elif name.endswith("_idx"):
                shape = (cfg.index_head_dim, cfg.hidden_size)
            else:
                shape = _full_unquantized_shape(core, name, entries)
            pattern = _bf16_pattern(shape, offset=idx * 13 + entry_idx * 5 + 2)
            ckpt[key] = pattern if name.endswith("_gdp_dt_bias") else pattern.to(core.w[name].dtype)
    return ckpt


def test_w8a8_load_keeps_rank_local_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The converted tensors hold this rank's rows, columns and expert slots of the checkpoint."""
    _patch_cpu_init(monkeypatch)
    monkeypatch.setenv(weights.W8A8_ENV, "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    cfg = _config()
    core = modeling.Mxfp8Sm90Tp4Decoder(_model_config(cfg))
    assert core.slices == {"tp_rank": 3, "moe_ep_rank": 1, "moe_tp_rank": 1}
    assert core.formats.rowwise == {
        f"l{i}_{name}" for i in (0, 1) for name in ("shared_up", "shared_down")
    } | {"l0_gdp_in"}
    assert core.formats.block128 == {f"l{i}_experts_{p}" for i in (0, 1) for p in ("up", "down")}
    # Projections outside the recipe keep linear UE8M0 scales.
    assert core.w["l1_o_scale"].dtype == torch.uint8

    ckpt = _checkpoint(core, cfg)
    lm_head = SimpleNamespace(weight=torch.empty((16, cfg.hidden_size), dtype=torch.bfloat16))
    weights.load(SimpleNamespace(model=core, lm_head=lm_head), ckpt)

    prefix = "model.language_model.layers"
    # GDP input: every section of the fused projection gives rank 3 its own slice of rows.
    rows = _expected_gdp_in_rows(cfg, tp_size=4, tp_rank=3)
    key = f"{prefix}.0.mixer.in_proj.weight"
    q, s = w8a8.fp8_rowwise_from_mxfp8(
        ckpt[key][rows], ckpt[key + "_scale"][rows], w8a8.rowwise_rows(len(rows))
    )
    assert torch.equal(core.w["l0_gdp_in"].view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(core.w["l0_gdp_in_scale"], s)

    # Shared experts: up takes rows 96:128, down takes columns 96:128 (scale columns 3:4).
    for layer in (0, 1):
        base = f"{prefix}.{layer}.moe.shared_experts"
        for plane, window, scale_window in (
            ("up", (slice(96, 128),), (slice(96, 128),)),
            ("down", (slice(None), slice(96, 128)), (slice(None), slice(3, 4))),
        ):
            key = f"{base}.{plane}_proj.weight"
            source = ckpt[key][window]
            q, s = w8a8.fp8_rowwise_from_mxfp8(
                source, ckpt[key + "_scale"][scale_window], w8a8.rowwise_rows(source.shape[0])
            )
            name = f"l{layer}_shared_{plane}"
            assert torch.equal(core.w[name].view(torch.uint8), q.view(torch.uint8))
            assert torch.equal(core.w[name + "_scale"], s)

    # Routed experts: physical slots hold their EPLB experts, including the repeated one;
    # moe_tp_rank=1 takes the second half of the intermediate dimension.
    for layer, slots in _SLOTS.items():
        for plane, window, scale_window in (
            ("up", (slice(128, 256),), (slice(128, 256),)),
            ("down", (slice(None), slice(128, 256)), (slice(None), slice(4, 8))),
        ):
            key = f"{prefix}.{layer}.moe.experts.{plane}_proj"
            for slot, expert in enumerate(slots):
                q, s = w8a8.fp8_block128_from_mxfp8(
                    ckpt[key][(expert, *window)], ckpt[key + "_scale"][(expert, *scale_window)]
                )
                name = f"l{layer}_experts_{plane}"
                assert torch.equal(core.w[name][slot].view(torch.uint8), q.view(torch.uint8))
                assert torch.equal(core.w[name + "_scale"][slot], s)

    # The layer views bind the W8A8 ops once, at load.
    core.build_layer_views()
    for layer in core._layers:
        assert layer["expert_op"] is ops.grouped_fp8_block128_experts
        assert isinstance(layer["experts_up"], ops.Fp8Block128ExpertBank)
        shared_up = layer["shared_up"].keywords["weight"]
        assert isinstance(shared_up, ops.Fp8RowwiseProjection)
        # The W8A16 path of the rowwise projections follows the recipe.
        assert shared_up.small_m_w8a16 is True
    assert isinstance(core._layers[1]["o"].keywords["weight"], ops.Mxfp8W8A16Projection)
    # A host-side decoder records no fused shared-expert MLP.
    assert core._rowwise_pairs == {} and core.relu2 is None


def test_other_layouts_keep_w8a16_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the switch unset, a decoder that does not declare the W8A8 recipe keeps linear E4M3
    weights and UE8M0 scales in every MXFP8 matrix."""
    _patch_cpu_init(monkeypatch)
    monkeypatch.delenv(weights.W8A8_ENV, raising=False)
    core = modeling.Mxfp8Sm90Decoder(_model_config(_config()))
    assert core.formats == weights.WeightFormats()
    for name, (rows, cols) in core.mxfp8_shapes.items():
        assert core.w[name].dtype == torch.float8_e4m3fn
        assert core.w[name + "_scale"].dtype == torch.uint8
        assert core.w[name + "_scale"].shape[-2:] == (rows, cols // 32)


def test_target_declares_fp8_kv_pages() -> None:
    """The family routing serves FP8 KV pages only to a target class that declares them.

    The TP4 class declares them; the family class of the ModelCore keeps the family default.
    """
    assert modeling.ShortcutMxfp8Sm90Tp4ForCausalLM.kv_cache_quant_algos == frozenset(
        {QuantAlgo.FP8}
    )
    assert modeling.ShortcutMxfp8Sm90ForCausalLM.kv_cache_quant_algos == frozenset()


def test_decoder_binds_only_bitwise_equal_shared_kernels() -> None:
    """The decoder binds shared kernel variants that keep the default bits.

    Of the bindings that round differently, only the TP4 decoder binds one: the chunked GDP
    prefill recurrence, with its prefill layout.
    """
    cls = modeling.Mxfp8Sm90Decoder
    assert cls.fp8_kv_ops is fp8_kv_variants_sm90.SM90_FP8_KV_OPS_FAST
    assert Sm90ShortcutDecoder.fp8_kv_ops is None
    # Each FP8 KV entry is the plain op, at most with the constants that keep its bits.
    plain = Fp8KvOps(
        kv_store=qsa_paged_kv_store_fp8,
        index_store=index_key_store_fp8,
        index_scores=index_scores_fp8,
        sparse_gqa=qsa_paged_sparse_gqa_fp8,
    )
    lossless = {"index_scores": {"persist": True}, "sparse_gqa": {"preresolve": True}}
    for field in dataclasses.fields(Fp8KvOps):
        entry = getattr(cls.fp8_kv_ops, field.name)
        default = getattr(plain, field.name)
        if field.name in lossless:
            assert isinstance(entry, partial) and entry.func is default, field.name
            assert not entry.args and entry.keywords == lossless[field.name], field.name
        else:
            assert entry is default, field.name
    # gdp_mixer reads the GDP bindings off the decoder instance.
    core = object.__new__(cls)
    assert core.gdp_prefill_pack is pack_substeps
    assert core.gdp_verify_conv is causal_conv_verify
    assert object.__new__(Sm90ShortcutDecoder).gdp_verify_conv is _verify_conv
    # BF16 index keys keep index_scores (index_scores_sm90 sums in another order). Prefill keeps
    # gdp_recurrent.
    assert cls.index_scores_op is index_scores
    assert core.gdp_prefill_recurrence is gdp_recurrent
    # The TP4 decoder runs gdp_chunk_prefill, which rounds differently from gdp_recurrent on
    # steps of more than RECURRENT_ROWS rows, on the layout of gdp_pack.
    tp4 = modeling.Mxfp8Sm90Tp4Decoder
    assert issubclass(tp4, cls) and tp4.fp8_kv_ops is cls.fp8_kv_ops
    assert object.__new__(tp4).gdp_prefill_pack is gdp_pack
    assert object.__new__(tp4).gdp_prefill_recurrence is gdp_chunk_prefill


def test_decoder_keeps_the_family_gdp_mixer_and_router() -> None:
    """GDP decode steps and the expert routing run the family's fused kernels."""
    cls = modeling.Mxfp8Sm90Decoder
    for name in ("_gdp_mixer", "_route", "_norm_reads_q", "moe"):
        assert getattr(cls, name) is getattr(Sm90ShortcutDecoder, name), name


@pytest.mark.parametrize("deterministic", ["0", "1"])
def test_force_deterministic_keeps_the_gdp_prefill_recurrence(
    monkeypatch: pytest.MonkeyPatch, deterministic: str
) -> None:
    """FORCE_DETERMINISTIC=1 rebinds the GDP prefill recurrence to gdp_recurrent.

    The result of gdp_recurrent does not depend on the requests batched with it. Otherwise
    prefill keeps the chunked form that the TP4 decoder binds.
    """
    _patch_cpu_init(monkeypatch)
    monkeypatch.delenv(weights.W8A8_ENV, raising=False)
    monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    core = modeling.Mxfp8Sm90Tp4Decoder(_model_config(_config()))
    bound = gdp_recurrent if deterministic == "1" else gdp_chunk_prefill
    assert core.gdp_prefill_recurrence is bound


def test_index_layers_select_with_the_sm90_top_k_of_the_default_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The attention layers and the MTP layer pick index top-k positions with index_topk_rows_sm90.

    index_topk_rows_sm90 gives the positions of index_topk_rows bit for bit. The family default
    stays index_topk_rows.
    """
    cls = modeling.Mxfp8Sm90Decoder
    assert cls.index_topk_op is index_topk_rows_sm90
    assert Sm90ShortcutDecoder.index_topk_op is index_topk_rows
    # The decoder hands the op to the one IndexState that its attention layers share.
    _patch_cpu_init(monkeypatch)
    monkeypatch.delenv(weights.W8A8_ENV, raising=False)
    core = cls(_model_config(_config()))
    assert core.index is not None
    assert core.index.index_topk_op is index_topk_rows_sm90
