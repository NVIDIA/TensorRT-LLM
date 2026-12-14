# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for skipping padded image crops in Phi-4-MM vision encoding."""

from types import MethodType

import pytest
import torch

from tensorrt_llm._torch.models.modeling_phi4mm import (
    _IMAGE_SPECIAL_TOKEN_ID,
    vision_encoder_forward,
)

pytestmark = pytest.mark.cpu_only


class _FakePhi4MMImageEmbed(torch.nn.Module):
    """Minimal stand-in for HF Phi4MMImageEmbedding exercising vision_encoder_forward."""

    def __init__(
        self,
        *,
        crop_size: int = 8,
        base_feat_height: int = 4,
        reduction: int = 2,
        image_dim_out: int = 3,
        hidden_size: int = 6,
        hd_transform_order: str = "glb_sub",
    ):
        super().__init__()
        self.crop_size = crop_size
        self.base_feat_height_target = base_feat_height
        self.base_feat_height_reduction = reduction
        self.image_dim_out = image_dim_out
        self.hd_transform_order = hd_transform_order
        fused_dim = reduction * reduction * image_dim_out
        self.sub_GN = torch.nn.Parameter(torch.full((1, 1, 1, fused_dim), 0.25))
        self.glb_GN = torch.nn.Parameter(torch.full((1, 1, fused_dim), 0.5))
        self.img_projection = torch.nn.Linear(fused_dim, hidden_size)
        self.drop = None
        self.recorded_crop_counts = []
        self.recorded_masks = []
        self.forward = MethodType(vision_encoder_forward, self)

    def get_img_features(
        self, input_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        self.recorded_crop_counts.append(input_embeds.shape[0])
        self.recorded_masks.append(attention_mask.clone())
        # Deterministic per-crop feature transform with zero cross-crop coupling,
        # preserving dependence on every crop's pixel values and attention mask.
        num_crops = input_embeds.shape[0]
        h = self.base_feat_height_target
        patch_vals = input_embeds.mean(dim=1)  # (N, crop_size, crop_size)
        pooled = torch.nn.functional.adaptive_avg_pool2d(
            patch_vals.unsqueeze(1), (h, h)
        ).squeeze(1)
        mask_scale = attention_mask.to(input_embeds.dtype).mean(dim=(1, 2)).view(
            num_crops, 1, 1
        )
        base = (pooled * (1.0 + mask_scale)).reshape(num_crops, h * h, 1)
        offsets = torch.arange(
            self.image_dim_out, dtype=input_embeds.dtype, device=input_embeds.device
        ).view(1, 1, self.image_dim_out)
        return base + 0.1 * offsets


def _reference_vision_encoder_forward(
    module: _FakePhi4MMImageEmbed,
    input_ids: torch.LongTensor,
    input_embeds: torch.FloatTensor,
    image_sizes: torch.Tensor,
    image_attention_mask: torch.Tensor,
    wte: torch.nn.Embedding,
) -> torch.FloatTensor:
    """Reference implementation encoding all padded crops then slicing per image."""
    image_sizes = image_sizes.view(-1, 2)
    input_ids = input_ids.view(-1, input_ids.size(-1))
    positions_tuple = torch.unbind(
        torch.nonzero(input_ids == _IMAGE_SPECIAL_TOKEN_ID, as_tuple=False), dim=1
    )
    target_device = module.img_projection.bias.device
    target_dtype = module.img_projection.bias.dtype

    batch_size = input_embeds.shape[0]
    img_features = module.get_img_features(
        input_embeds.flatten(0, 1),
        attention_mask=image_attention_mask.to(torch.bool).flatten(0, 1),
    )
    base_resolution = module.crop_size
    rh = module.base_feat_height_reduction
    H = module.base_feat_height_target
    C = module.image_dim_out
    _h1 = H // rh
    _fused_dim = rh * rh * C
    img_features = img_features.view(batch_size, -1, H * H, C)

    output_imgs = []
    for batch_idx in range(batch_size):
        h = int(image_sizes[batch_idx][0]) // base_resolution
        w = int(image_sizes[batch_idx][1]) // base_resolution
        B_ = h * w

        global_feat = img_features[batch_idx, :1].reshape(1, _h1, rh, _h1, rh, C)
        global_feat = global_feat.permute(0, 1, 3, 2, 4, 5).reshape(1, _h1, _h1, _fused_dim)
        global_feat = torch.cat(
            [global_feat, module.sub_GN.repeat(1, _h1, 1, 1)], dim=2
        ).reshape(1, -1, _fused_dim)

        sub_feat = img_features[batch_idx, 1 : (1 + B_)].reshape(B_, _h1, rh, _h1, rh, C)
        sub_feat = sub_feat.permute(0, 1, 3, 2, 4, 5).reshape(B_, -1, _fused_dim)
        sub_feat = sub_feat.reshape(1, h, w, _h1, _h1, -1).permute(0, 1, 3, 2, 4, 5)
        sub_feat = sub_feat.reshape(1, h * _h1, w * _h1, _fused_dim)

        ds_mask = image_attention_mask[batch_idx, 1 : B_ + 1, 0::2, 0::2]
        ds_mask = ds_mask.reshape(1, h, w, _h1, _h1).permute(0, 1, 3, 2, 4)
        ds_mask = ds_mask.reshape(1, h * _h1, w * _h1)
        useful_h = int(ds_mask[0, :, 0].sum())
        useful_w = int(ds_mask[0, 0, :].sum())
        sub_feat = sub_feat[:, :useful_h, :useful_w]
        sub_feat = torch.cat(
            [sub_feat, module.sub_GN.repeat(1, useful_h, 1, 1)], dim=2
        ).reshape(1, -1, _fused_dim)

        if module.hd_transform_order == "glb_sub":
            output_imgs.append(torch.cat([global_feat, module.glb_GN, sub_feat], dim=1))
        else:
            output_imgs.append(torch.cat([sub_feat, module.glb_GN, global_feat], dim=1))

    proj = [module.img_projection(x.to(target_device).to(target_dtype)) for x in output_imgs]
    hidden_states = wte(input_ids)
    merged = torch.cat(proj, dim=1).squeeze(0)
    return hidden_states.index_put(indices=positions_tuple, values=merged, accumulate=False)


def _build_mixed_batch(
    grids: list[tuple[int, int]],
    *,
    crop_size: int = 8,
    base_feat_height: int = 4,
    reduction: int = 2,
    partial_last_row_for_first: bool = False,
    poison_padded_with_nan: bool = False,
):
    torch.manual_seed(42)
    batch_size = len(grids)
    valid_counts = [1 + h * w for h, w in grids]
    max_crops = max(valid_counts)
    _h1 = base_feat_height // reduction

    input_embeds = torch.zeros((batch_size, max_crops, 3, crop_size, crop_size))
    attn_mask = torch.zeros((batch_size, max_crops, base_feat_height, base_feat_height))
    image_sizes = torch.tensor(
        [[h * crop_size, w * crop_size] for h, w in grids], dtype=torch.long
    )

    total_img_tokens = 0
    for i, ((h, w), n_crops) in enumerate(zip(grids, valid_counts)):
        input_embeds[i, :n_crops] = torch.randn((n_crops, 3, crop_size, crop_size))
        attn_mask[i, :n_crops] = 1.0
        if partial_last_row_for_first:
            if i == 0:
                # Simulate a non-square image (e.g. 384x303) whose bottom rows in the
                # bottom local crops are padded out in image_attention_mask.
                attn_mask[i, 1 + (h - 1) * w : 1 + h * w, -2:, :] = 0.0
            else:
                # Give later images distinct partially padded masks across crops (bottom
                # rows and right-edge columns) so crop-order swaps are caught.
                if h > 1:
                    attn_mask[i, 1 + (h - 1) * w : 1 + h * w, -2:, :] = 0.0
                for row in range(h):
                    attn_mask[i, 1 + row * w + (w - 1), :, -2:] = 0.0
        if poison_padded_with_nan and n_crops < max_crops:
            input_embeds[i, n_crops:] = float("nan")

        ds_mask = attn_mask[i, 1 : 1 + h * w, 0::2, 0::2]
        ds_mask = ds_mask.reshape(1, h, w, _h1, _h1).permute(0, 1, 3, 2, 4)
        ds_mask = ds_mask.reshape(1, h * _h1, w * _h1)
        useful_h = int(ds_mask[0, :, 0].sum())
        useful_w = int(ds_mask[0, 0, :].sum())
        global_tokens = _h1 * (_h1 + 1)
        sub_tokens = useful_h * (useful_w + 1)
        total_img_tokens += global_tokens + 1 + sub_tokens

    # Interleave text tokens around the image placeholder spans.
    input_ids = torch.tensor(
        [[5] + [_IMAGE_SPECIAL_TOKEN_ID] * total_img_tokens + [7, 9]],
        dtype=torch.long,
    )
    return input_ids, input_embeds, image_sizes, attn_mask, sum(valid_counts)


def _make_wte(embedding: torch.nn.Embedding):
    def _wte(ids: torch.Tensor) -> torch.Tensor:
        return embedding(torch.where(ids == _IMAGE_SPECIAL_TOKEN_ID, 0, ids))

    return _wte


@pytest.mark.parametrize("hd_transform_order", ["glb_sub", "sub_glb"])
@pytest.mark.parametrize(
    "grids",
    [
        [(1, 1), (2, 2)],  # Issue #23895 repro: 2 + 5 = 7 valid crops out of 10 padded
        [(2, 2), (1, 1)],  # Reversed order
        [(1, 1), (1, 2), (2, 2)],  # 2 + 3 + 5 = 10 valid crops out of 15 padded
        [(2, 2), (2, 2)],  # Uniform batch: zero padding fast path (10 of 10)
    ],
    ids=["2_then_5", "5_then_2", "2_3_5", "uniform_5_5"],
)
def test_phi4mm_vision_encoder_skips_padded_crops_and_preserves_order(
    hd_transform_order: str, grids: list[tuple[int, int]]
):
    """SigLIP receives only valid crops and produces identical decoder features."""
    torch.manual_seed(0)
    module = _FakePhi4MMImageEmbed(hd_transform_order=hd_transform_order)
    wte_fn = _make_wte(torch.nn.Embedding(32, 6))
    input_ids, input_embeds, image_sizes, attn_mask, expected_crops = _build_mixed_batch(
        grids, partial_last_row_for_first=True
    )

    ref_out = _reference_vision_encoder_forward(
        module, input_ids, input_embeds, image_sizes, attn_mask, wte_fn
    )
    module.recorded_crop_counts.clear()
    module.recorded_masks.clear()

    actual_out = module(
        input_ids=input_ids,
        input_embeds=input_embeds,
        image_sizes=image_sizes,
        image_attention_mask=attn_mask,
        wte=wte_fn,
    )

    assert module.recorded_crop_counts == [expected_crops]
    expected_mask = torch.cat(
        [attn_mask[i, : 1 + h * w] for i, (h, w) in enumerate(grids)], dim=0
    ).to(torch.bool)
    assert module.recorded_masks[0].dtype == torch.bool
    assert torch.equal(module.recorded_masks[0], expected_mask)
    assert torch.equal(actual_out, ref_out)


def test_phi4mm_vision_encoder_never_reads_padded_crop_slots():
    """NaN values in padded crop slots cannot reach SigLIP or the output embeddings."""
    torch.manual_seed(0)
    module = _FakePhi4MMImageEmbed()
    wte_fn = _make_wte(torch.nn.Embedding(32, 6))
    input_ids, input_embeds, image_sizes, attn_mask, expected_crops = _build_mixed_batch(
        [(1, 1), (2, 2)], poison_padded_with_nan=True
    )

    out = module(
        input_ids=input_ids,
        input_embeds=input_embeds,
        image_sizes=image_sizes,
        image_attention_mask=attn_mask,
        wte=wte_fn,
    )

    assert module.recorded_crop_counts == [expected_crops]
    assert torch.isfinite(out).all()


def test_phi4mm_vision_encoder_rejects_grid_exceeding_padded_crops():
    """Image sizes demanding more crops than input_embeds.shape[1] fail loudly."""
    module = _FakePhi4MMImageEmbed()
    wte_fn = _make_wte(torch.nn.Embedding(32, 6))
    input_ids, input_embeds, _, attn_mask, _ = _build_mixed_batch([(1, 1), (1, 1)])
    bad_sizes = torch.tensor([[8, 8], [16, 16]], dtype=torch.long)  # needs 5 > 2

    with pytest.raises(ValueError, match="exceeding padded crop dimension"):
        module(
            input_ids=input_ids,
            input_embeds=input_embeds,
            image_sizes=bad_sizes,
            image_attention_mask=attn_mask,
            wte=wte_fn,
        )
