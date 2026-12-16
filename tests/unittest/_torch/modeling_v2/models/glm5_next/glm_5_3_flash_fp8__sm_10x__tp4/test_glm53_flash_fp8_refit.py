# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for checkpoint-equivalent GLM-5.3-Flash FP8 refits on a nonzero TP rank."""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass, replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.dims import (  # noqa: E501
    TEXT_PREFIX,
    Dims,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.ffn import (  # noqa: E501
    MoeWeights,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.quantization.fp8_head import (  # noqa: E501
    dequantize_head,
    empty_head_copy,
    quantize_head_into,
    scale_bytes,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.quantization.refit import (  # noqa: E501
    quantize_into,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.refit import (  # noqa: E501
    WeightRefit,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.schedule import (  # noqa: E501
    DENSE_MLP,
    LINEAR_ATTENTION,
    SPARSE_ATTENTION,
    SPARSE_MLP,
    LayerSchedule,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.weights import (  # noqa: E501
    load_model_weights,
)

_DIMS = Dims(
    tp_size=4,
    tp_rank=2,
    hidden=128,
    vocab=16,
    num_layers=2,
    schedule=LayerSchedule((LINEAR_ATTENTION, SPARSE_ATTENTION), (DENSE_MLP, SPARSE_MLP)),
    rms_eps=1e-6,
    kda_heads=4,
    kda_head_dim=128,
    kda_conv_size=4,
    kda_gate_lower_bound=-5,
    mla_heads=4,
    q_lora=128,
    kv_lora=128,
    qk_nope=128,
    v_head=128,
    index_heads=2,
    index_head_dim=4,
    index_kpool=4,
    index_topk=8,
    index_always_select_tail=False,
    intermediate=512,
    moe_intermediate=512,
    num_experts=1,
    top_k=1,
    routed_scaling=1.0,
    swiglu_limit=10.0,
    hc_mult=4,
    hc_sinkhorn_iters=2,
    hc_eps=1e-6,
    mtp=False,
    max_num_tokens=8,
)


def _checkpoint(seed: int, num_experts: int = 1) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    weights = {}

    def add(name: str, *shape: int, fp8: bool = False) -> None:
        values = torch.randn(shape, generator=generator)
        if fp8:
            weights[name] = values.to(torch.float8_e4m3fn)
            weights[name + "_scale_inv"] = torch.rand(
                shape[0] // 128, shape[1] // 128, generator=generator
            )
        else:
            weights[name] = values.bfloat16()

    add(TEXT_PREFIX + "embed_tokens.weight", 16, 128)
    add(TEXT_PREFIX + "norm.weight", 128)
    add("lm_head.weight", 16, 128)
    for i in range(2):
        p = _DIMS.layer_prefix(i)
        for site in ("attn", "ffn"):
            for suffix in ("fn", "base", "scale"):
                add(f"{p}hc_{site}_{suffix}", 3)
        add(p + "input_layernorm.weight", 128)
        add(p + "post_attention_layernorm.weight", 128)
        experts = [f"experts.{j}." for j in range(num_experts)]
        for part in [""] if i == 0 else [*experts, "shared_experts."]:
            mlp = p + "mlp." + part
            add(mlp + "up_proj.weight", 512, 128, fp8=True)
            add(mlp + "gate_proj.weight", 512, 128, fp8=True)
            add(mlp + "down_proj.weight", 128, 512, fp8=True)
    add(_DIMS.layer_prefix(1) + "mlp.gate.weight", num_experts, 128)
    add(_DIMS.layer_prefix(1) + "mlp.gate.e_score_correction_bias", num_experts)
    kda = _DIMS.layer_prefix(0) + "self_attn."
    for part in "qkv":
        add(kda + part + "_proj.weight", 512, 128)
        add(kda + part + "_conv1d.weight", 512, 1, 4)
    for part in "fg":
        add(kda + part + "_a_proj.weight", 128, 128)
        add(kda + part + "_b_proj.weight", 512, 128)
    add(kda + "b_proj.weight", 4, 128)
    add(kda + "o_proj.weight", 128, 512)
    add(kda + "o_norm.weight", 128)
    add(kda + "A_log", 4)
    add(kda + "dt_bias", 512)
    mla = _DIMS.layer_prefix(1) + "self_attn."
    add(mla + "q_a_proj.weight", 128, 128, fp8=True)
    add(mla + "kv_a_proj_with_mqa.weight", 128, 128, fp8=True)
    add(mla + "q_b_proj.weight", 512, 128, fp8=True)
    add(mla + "kv_b_proj.weight", 1024, 128)
    add(mla + "o_proj.weight", 128, 512, fp8=True)
    add(mla + "q_a_layernorm.weight", 128)
    add(mla + "kv_a_layernorm.weight", 128)
    add(mla + "indexer.wk.weight", 4, 128)
    add(mla + "indexer.index_kpool_compress_gate", 4, 128)
    add(mla + "indexer.weights_proj.weight", 2, 128)
    add(mla + "indexer.wq_b.weight", 8, 128)
    add(mla + "indexer.k_norm.weight", 4)
    add(mla + "indexer.k_norm.bias", 4)
    add(mla + "indexer.index_kpool_compress_ape", 4, 4)
    return weights


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _tensors(getattr(value, field.name))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _tensors(v)


@pytest.mark.cpu_only
def test_refit_matches_fresh_load_and_keeps_graph_addresses() -> None:
    head = torch.empty((4, 128), dtype=torch.bfloat16)
    expected_head = torch.empty_like(head)
    model = load_model_weights(_checkpoint(0), _DIMS, head, head.device)
    new = _checkpoint(1)
    expected = load_model_weights(new, _DIMS, expected_head, head.device)
    pointers = [t.data_ptr() for t in _tensors(model)]
    refit = WeightRefit(model, _DIMS, head)
    # Split every weight/scale pair and reuse each receive buffer immediately.
    for i, name in enumerate(list(new)):
        if name.endswith("_scale_inv"):
            continue
        scale = name + "_scale_inv"
        keys = [name, scale] if scale in new else [name]
        for key in keys if i % 2 else reversed(keys):
            buffer = new.pop(key).clone()
            refit.load({key: buffer})
            buffer.zero_()
    refit.finalize()
    assert [t.data_ptr() for t in _tensors(model)] == pointers
    assert torch.equal(head, expected_head)
    for actual, want in zip(_tensors(model), _tensors(expected), strict=True):
        torch.testing.assert_close(actual.float(), want.float(), rtol=0, atol=0)


@pytest.mark.cpu_only
def test_ep4_load_and_refit_own_whole_experts_and_shard_the_shared_mlp() -> None:
    dims = replace(_DIMS, moe_ep_size=4, num_experts=8)
    assert dims.expert_ids == range(4, 6)
    prefix = dims.layer_prefix(1) + "mlp."
    src = _checkpoint(23, dims.num_experts)
    head = torch.empty((4, 128), dtype=torch.bfloat16)
    model = load_model_weights(src, dims, head, head.device)
    mlp = model.layers[1].mlp
    assert isinstance(mlp, MoeWeights)
    assert mlp.w31.shape == (2, 1024, 128)
    assert mlp.w2.shape == (2, 128, 512)
    assert mlp.shared.gate_up.shape == (256, 128)
    assert mlp.router.shape == (8, 128)
    own = prefix + "experts.5.down_proj.weight"
    remote = prefix + "experts.3.down_proj.weight"
    assert torch.equal(mlp.w2[1].float(), src[own].float())
    assert torch.equal(mlp.s2[1], src[own + "_scale_inv"])
    assert torch.equal(
        mlp.shared.down.float(), src[prefix + "shared_experts.down_proj.weight"][:, 256:384].float()
    )
    refit = WeightRefit(model, dims, head)
    ptrs = [t.data_ptr() for t in _tensors(model)]
    refit.load({remote: src[remote], remote + "_scale_inv": src[remote + "_scale_inv"]})
    refit.finalize()
    assert torch.equal(mlp.w2[1].float(), src[own].float())
    refit.load({own: torch.zeros_like(src[own], dtype=torch.bfloat16)})
    refit.finalize()
    assert not mlp.w2[1].float().any()
    refit.load({own + "_scale_inv": src[own + "_scale_inv"]})
    refit.load({own: src[own]})
    refit.finalize()
    assert torch.equal(mlp.w2[1].float(), src[own].float())
    assert torch.equal(mlp.s2[1], src[own + "_scale_inv"])
    refit.load(src, partial=False)
    refit.finalize()
    assert [t.data_ptr() for t in _tensors(model)] == ptrs
    for unknown in (remote + ".typo", remote.replace(".3.", ".8.")):
        with pytest.raises(ValueError, match="Unrecognized"):
            refit.load({unknown: src[remote]})
    with pytest.raises(ValueError, match="were not loaded"):
        load_model_weights({**src, remote + ".typo": src[remote]}, dims, head, head.device)
    with pytest.raises(KeyError, match="no tensor"):
        load_model_weights({k: v for k, v in src.items() if k != own}, dims, head, head.device)


@pytest.mark.cpu_only
def test_partial_bf16_refit_and_incomplete_pair() -> None:
    head = torch.empty((4, 128), dtype=torch.bfloat16)
    source = _checkpoint(0)
    model = load_model_weights(source, _DIMS, head, head.device)
    refit = WeightRefit(model, _DIMS, head)
    key = _DIMS.layer_prefix(1) + "mlp.experts.0.up_proj.weight"
    refit.load({key: source[key]})
    with pytest.raises(ValueError, match="Duplicate"):
        refit.load({key: source[key]})
    with pytest.raises(ValueError, match="Incomplete FP8"):
        refit.finalize()
    refit.begin()
    refit.load({key + "_scale_inv": source[key + "_scale_inv"]})
    refit.begin()
    expert = model.layers[1].mlp
    assert isinstance(expert, MoeWeights)
    before = expert.w31[0, 128:].float().clone()
    bf16 = torch.zeros((512, 128), dtype=torch.bfloat16)
    bf16[256, 0] = -224
    refit.load({key: bf16, "model.visual.unused": head, _DIMS.layer_prefix(2) + "unused": head})
    refit.finalize()
    assert expert.s31[0, 0, 0].item() == 0.5
    assert expert.w31[0, 0, 0].float().item() == -448
    assert torch.equal(before, expert.w31[0, 128:].float())
    with pytest.raises(ValueError, match="Unrecognized"):
        refit.load({key + ".typo": bf16})
    with pytest.raises(ValueError, match="expected"):
        refit.load({key: bf16[:128]})
    with pytest.raises(ValueError, match="Missing"):
        refit.load({key: bf16}, partial=False)

    with pytest.raises(ValueError, match="high-precision"):
        refit.load({key: bf16, key + "_scale_inv": source[key + "_scale_inv"]})


@pytest.mark.cpu_only
def test_refit_keeps_frozen_draft_and_accepts_explicit_draft_weights() -> None:
    dims = replace(_DIMS, mtp=True)
    src = _checkpoint(0)
    head = torch.empty((4, 128), dtype=torch.bfloat16)
    template = dims.layer_prefix(1)
    draft = dims.layer_prefix(2)
    src.update(
        {
            draft + k.removeprefix(template): v.clone()
            for k, v in src.items()
            if k.startswith(template) and not k.startswith(template + "hc_")
        }
    )
    for name in ("enorm", "hnorm", "shared_head.norm"):
        src[draft + name + ".weight"] = torch.ones(128, dtype=torch.bfloat16)
    src[draft + "eh_proj.weight"] = torch.zeros((128, 256), dtype=torch.bfloat16)
    model = load_model_weights(src, dims, head, head.device)
    assert model.mtp is not None
    refit = WeightRefit(model, dims, head)
    refit.load({TEXT_PREFIX + "norm.weight": torch.zeros_like(model.final_norm)})
    refit.finalize()
    assert torch.all(model.mtp.head_norm == 1)
    refit.begin()
    new = torch.arange(256, dtype=torch.bfloat16).expand(128, 256)
    refit.load({draft + "eh_proj.weight": new})
    refit.finalize()
    assert torch.equal(model.mtp.eh_proj, new[:, 128:192])


def _bytes(copy: tuple[torch.Tensor, torch.Tensor]) -> list[torch.Tensor]:
    codes, scales = copy
    return [codes.view(torch.uint8).clone(), scale_bytes(scales)]


@pytest.mark.cpu_only
def test_lm_head_refit_requantizes_the_fp8_draft_head_in_place() -> None:
    """The draft passes' FP8 copy of the head follows a refit of ``lm_head.weight``, in the storage
    CUDA graphs captured, and is left alone by a refit of other tensors."""
    head = torch.empty((4, 128), dtype=torch.bfloat16)
    model = load_model_weights(_checkpoint(0), _DIMS, head, head.device)
    copy = empty_head_copy(*head.shape, head.device)
    quantize_head_into(head, *copy)
    pointers = [t.data_ptr() for t in copy]
    refit = WeightRefit(model, _DIMS, head, copy)
    before = _bytes(copy)
    refit.load({TEXT_PREFIX + "norm.weight": torch.zeros_like(model.final_norm)})
    refit.finalize()
    assert all(torch.equal(a, b) for a, b in zip(_bytes(copy), before))
    new = (4 * torch.randn(16, 128, generator=torch.Generator().manual_seed(5))).bfloat16()
    refit.begin()
    refit.load({"lm_head.weight": new})
    refit.finalize()
    shard = new[8:12]
    assert torch.equal(head, shard)
    assert [t.data_ptr() for t in copy] == pointers
    expected = empty_head_copy(*head.shape, head.device)
    quantize_head_into(shard, *expected)
    assert all(torch.equal(a, b) for a, b in zip(_bytes(copy), _bytes(expected)))
    assert not all(torch.equal(a, b) for a, b in zip(_bytes(copy), before))
    torch.testing.assert_close(dequantize_head(*copy), shard.float(), rtol=2**-4, atol=2**-14)


@pytest.mark.cpu_only
def test_fp8_head_copy_takes_the_smallest_power_of_two_per_block() -> None:
    """Each 128 x 128 block is scaled by the smallest power of two s with amax <= 448 s, its codes
    are e4m3(w / s) without saturation, and the scale bytes repeat over the block's rows, four K
    blocks per word: a partial last row block, a fifth K block in a second word, an all-zero block,
    and block maxima at and just above 448 times a power of two."""
    g = torch.Generator().manual_seed(3)
    w = torch.randn(208, 640, generator=g).bfloat16()
    w[128:, 128:256] = 0
    w[0, 0] = 448 * 2.0**-3
    w[0, 300] = 448 * 2.0**-3 * (1 + 2.0**-7)
    codes, scales = empty_head_copy(208, 640, w.device)
    quantize_head_into(w, codes, scales)
    assert scales.shape == (208, 2) and scales.stride() == (1, 208)
    raw = scale_bytes(scales)
    assert not raw[:, 5:].any()
    exponents = raw[:, :5].to(torch.int32) - 127
    assert torch.equal(exponents, exponents[::128].repeat_interleave(128, dim=0)[:208])
    assert exponents[0, 0] == -3 and exponents[0, 2] == -2 and exponents[128, 1] == -127
    blocks = torch.nn.functional.pad(w.float(), (0, 0, 0, 48)).view(2, 128, 5, 128)
    amax = blocks.abs().amax(dim=(1, 3))
    scale = torch.pow(2.0, exponents[::128].double())
    live = amax > 0
    assert torch.all(amax.double() <= 448 * scale)
    assert torch.all(amax.double()[live] > 224 * scale[live])
    per_element = scale.float().repeat_interleave(128, 0)[:208].repeat_interleave(128, 1)
    expected = (w.float() / per_element).to(torch.float8_e4m3fn)
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
    assert codes.float().abs().max() <= 448
    # E4M3 rounds to 2^-4 relative; below its normal range to half a subnormal step, 2^-10 s with
    # s <= 2^-2 here.
    torch.testing.assert_close(dequantize_head(codes, scales), w.float(), rtol=2**-4, atol=2**-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
def test_refit_quantizes_strided_tp_columns_in_place() -> None:
    # Two local blocks, one of them all zero. Refit sees a narrow view of the broadcast.
    full = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16)
    x = full[:, 512:768]
    x[:, :128].zero_()
    dst = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    scales = torch.empty(1, 2, dtype=torch.float32, device="cuda")
    quantize_into(x, dst, scales)
    peak = x.float().reshape(128, 2, 128).abs().amax(dim=(0, 2))
    ref = torch.where(peak > 0, peak / 448.0, 1.0)
    expected = x.float() * ref.reciprocal().repeat_interleave(128)
    assert torch.equal(scales[0], ref)
    assert torch.equal(dst.view(torch.uint8), expected.to(dst.dtype).view(torch.uint8))
