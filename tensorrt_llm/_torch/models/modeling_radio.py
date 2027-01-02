# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
# Note: The code is to extract image embedding from RADIO model, to support Nano v2 VLM.
# TODO: Check and add more compatible logic for the full-series RADIO model.

import copy
import dataclasses
import math
from collections import namedtuple
from typing import (TYPE_CHECKING, Dict, Iterable, List, Literal, Mapping,
                    NamedTuple, Optional, Protocol, Sequence, Tuple, Type,
                    Union)

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import PretrainedConfig, PreTrainedModel

from tensorrt_llm._torch import model_config as model_config_lib
from tensorrt_llm._torch.attention import attention as trtllm_attention
from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends import \
    interface as attention_interface
from tensorrt_llm._torch.attention.backends import utils as attention_utils
from tensorrt_llm._torch.models import modeling_utils
from tensorrt_llm._torch.models.modeling_multimodal_encoder import \
    MultimodalEncoderMixin
from tensorrt_llm._torch.models.multimodal_encoder_graph import (
    EncoderGraphKey, EncoderGraphTensorSpec, EncoderMetadataProvider,
    MultimodalEncoderGraphRunner)
from tensorrt_llm._torch.modules import mlp as trtllm_mlp
from tensorrt_llm._torch.utils import torch_compiling
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.models.modeling_utils import QuantConfig

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import MultimodalEncoderCudaGraphConfig

    class _RadioArgs(Protocol):

        @property
        def cpe_max_size(self) -> int:
            ...

        @property
        def cls_token_per_teacher(self) -> bool:
            ...

        @property
        def teachers(self) -> Sequence[Mapping[str, object]]:
            ...


InputDimT = Union[int, Tuple[int, int]]


def calc_seq_len(size: Tuple[int, int], patch_size: int) -> int:
    """Calculate the number of patches for a given image size."""
    h, w = size
    return (h // patch_size) * (w // patch_size)


def calc_seq_lens(sizes: List[Tuple[int, int]], patch_size: int) -> List[int]:
    """Calculate per-image patch counts."""
    return [calc_seq_len(size, patch_size) for size in sizes]


def _register_token_count(num_tokens, num_registers, register_multiple):
    if num_registers or not register_multiple:
        return num_registers or 0
    return register_multiple - num_tokens % register_multiple


def radio_prefix_token_counts(args: "_RadioArgs") -> tuple[int, int]:
    """Return the CLS and register token counts prepended to RADIO image patches."""
    cls_tokens = (len({t['name']
                       for t in args.teachers})
                  if args.cls_token_per_teacher else 1)
    return cls_tokens, _register_token_count(
        cls_tokens, getattr(args, 'cpe_num_registers', None),
        getattr(args, 'register_multiple', None))


class VITTIMMConfig(NamedTuple):
    embed_dim: int
    depth: int
    num_attention_heads: int
    intermediate_size: int
    img_size: int


class Resolution(NamedTuple):
    height: int
    width: int


# Modified from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/extra_timm_models.py
VIT_TIMM_CONFIG_BY_NAME: dict[str, VITTIMMConfig] = {
    "vit_huge_patch16_224": VITTIMMConfig(1280, 32, 16, 5120, 224),
    # Add more configs here if needed.
}


class ClsToken(nn.Module):
    """Modified from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/cls_token.py."""

    def __init__(
        self,
        ndim: int,
        num_tokens: int = 1,
        enabled: bool = True,
        register_multiple: Optional[int] = None,
        num_registers: Optional[int] = None,
    ):
        super().__init__()

        self.ndim = ndim
        self.enabled = enabled
        self.num_registers = 0
        self.num_tokens = num_tokens
        if enabled:
            self.num_registers = _register_token_count(num_tokens,
                                                       num_registers,
                                                       register_multiple)
            scale = ndim**-0.5
            self.token = nn.Parameter(
                torch.randn(num_tokens + self.num_registers, ndim) * scale)
        else:
            self.token = None
        self.num_patches = self.num_tokens + self.num_registers

    def forward(self, x: torch.Tensor):
        if self.token is None:
            return x
        token = self.token.unsqueeze(0).expand(x.shape[0], -1, -1)
        x = torch.cat([token, x], dim=1)
        return x


class ViTPatchGenerator(nn.Module):
    """Modified from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/vit_patch_generator.py."""

    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        input_dims: InputDimT,
        abs_pos: bool = True,
        normalize_patches: bool = False,
        cls_token: bool = False,
        max_input_dims: Optional[InputDimT] = None,
        pos_dropout: float = 0.0,
        num_cls_tokens: int = 1,
        register_multiple: Optional[int] = None,
        num_registers: Optional[int] = None,
        patch_bias: bool = False,
        temporal_patch_size: int = 1,
        separate_video_embedder: bool = True,
    ):
        super().__init__()

        if isinstance(input_dims, int):
            input_dims = (input_dims, input_dims)

        if max_input_dims is None:
            max_input_dims = input_dims
        if isinstance(max_input_dims, int):
            max_input_dims = (max_input_dims, max_input_dims)

        max_input_dims = tuple(
            int(math.ceil(d / patch_size) * patch_size) for d in max_input_dims)

        self.cpe_mode = max_input_dims != input_dims
        self.pos_dropout = pos_dropout
        self.patch_size = patch_size
        self.abs_pos = abs_pos
        self.embed_dim = embed_dim
        self.temporal_patch_size = temporal_patch_size
        self.num_rows = max_input_dims[0] // patch_size
        self.num_cols = max_input_dims[1] // patch_size
        self.input_dims = tuple(d // patch_size for d in input_dims)
        self.num_patches = self.num_rows * self.num_cols
        self.max_input_dims = max_input_dims

        self.im_to_patches = Im2Patches(patch_size)
        self.embedder = ViTPatchLinear(patch_size, embed_dim, bias=patch_bias)

        if temporal_patch_size > 1:
            if not separate_video_embedder:
                raise NotImplementedError(
                    "Only separate_video_embedder=True is supported for "
                    "temporal compression (temporal_patch_size > 1).")
            self.video_embedder = ViTPatchLinear(
                patch_size,
                embed_dim,
                bias=patch_bias,
                temporal_patch_size=temporal_patch_size,
            )

        self.pos_embed = None
        if abs_pos:
            scale = embed_dim**-0.5
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.num_patches, embed_dim) * scale)
        self.cls_token = ClsToken(
            embed_dim,
            num_tokens=num_cls_tokens,
            enabled=cls_token,
            register_multiple=register_multiple,
            num_registers=num_registers,
        )
        self.patch_normalizer = nn.LayerNorm(
            embed_dim) if normalize_patches else nn.Identity()

    def forward(self,
                x: torch.Tensor,
                image_sizes: Optional[List[Tuple[int, int]]] = None,
                num_frames: Optional[int] = None) -> torch.Tensor:
        if num_frames is not None and self.temporal_patch_size > 1:
            return self.forward_video(x)
        return self.forward_image(x, image_sizes=image_sizes)

    def forward_image(
            self,
            x: torch.Tensor,
            image_sizes: Optional[List[Tuple[int,
                                             int]]] = None) -> torch.Tensor:
        if image_sizes is not None:
            # Dynamic resolution: x is pre-rearranged patches [1, total_patches, C*P*P]
            patches = self.embedder(x)
            patches, _ = self.apply_pos_enc_dynamic(patches, image_sizes)
            patches = self.cls_token_dynamic(patches, image_sizes)
        else:
            patches = self.embed_patches(x)
            patches, pos_enc = self.apply_pos_enc(patches,
                                                  input_size=x.shape[2:])
            patches = self.cls_token(patches)
        patches = self.patch_normalizer(patches)
        return patches

    def forward_video(self, x: torch.Tensor) -> torch.Tensor:
        """Process video frames with temporal compression.

        Groups T consecutive frames into tubelets before embedding.

        Args:
            x: [num_frames, 3, H, W] tensor of video frames.

        Returns:
            Embedded patches with temporal compression applied,
            shape [num_tubelets, seq_per_tubelet, embed_dim].
        """
        T = self.temporal_patch_size
        input_size = x.shape[2:]

        patches = self.im_to_patches(x)  # [N, num_patches, 3*P*P]
        num_frames, num_spatial, feat_dim = patches.shape

        # Pad to a multiple of T by repeating the last frame.
        num_pad_frames = (-num_frames) % T
        if num_pad_frames > 0:
            last_frame_dup = patches[-1:].expand(num_pad_frames, -1, -1)
            patches = torch.cat([patches, last_frame_dup], dim=0)

        # Group T frames per tubelet: concatenate features across T consecutive
        # frames for each spatial position (matches Megatron training order).
        num_frames_padded = patches.shape[0]
        num_tubelets = num_frames_padded // T
        patches = rearrange(
            patches,
            '(tubelets frames) spatial feat -> tubelets spatial (frames feat)',
            tubelets=num_tubelets,
            frames=T,
            spatial=num_spatial,
            feat=feat_dim,
        )

        patches = self.video_embedder(patches)
        patches, _ = self.apply_pos_enc(patches, input_size=input_size)
        patches = self.cls_token(patches)
        patches = self.patch_normalizer(patches)
        return patches

    def apply_pos_enc_dynamic(
        self, patches: torch.Tensor, image_sizes: List[Tuple[int, int]]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Add per-image position encodings for variable-size images."""
        if not self.abs_pos or not image_sizes:
            return patches, None

        pos_enc_by_size: dict[Tuple[int, int], torch.Tensor] = {}
        for size in image_sizes:
            key = (size[0], size[1])
            if key not in pos_enc_by_size:
                pos_enc_by_size[key] = self.get_pos_enc(input_size=key)
        full_pos_enc = torch.cat(
            [pos_enc_by_size[(size[0], size[1])] for size in image_sizes],
            dim=1,
        )
        pos_len = full_pos_enc.shape[1]
        if pos_len == patches.shape[1]:
            return patches + full_pos_enc, full_pos_enc

        updated = torch.cat([
            patches[:, :pos_len, :] + full_pos_enc,
            patches[:, pos_len:, :],
        ],
                            dim=1)
        return updated, full_pos_enc

    def cls_token_dynamic(self, patches: torch.Tensor,
                          image_sizes: List[Tuple[int, int]]) -> torch.Tensor:
        """Insert CLS + register tokens before each image's patches."""
        if not self.cls_token.enabled:
            return patches

        out = []
        current_length = 0

        for seq_len in calc_seq_lens(image_sizes, self.patch_size):
            class_token = self.cls_token.token.unsqueeze(0).expand(
                patches.shape[0], -1, -1)
            out.append(class_token)
            out.append(patches[:, current_length:current_length + seq_len, :])
            current_length += seq_len

        return torch.cat(out, dim=1)

    @property
    def num_cls_tokens(self):
        return self.cls_token.num_tokens

    @property
    def num_registers(self):
        return self.cls_token.num_registers

    @property
    def num_skip(self):
        return self.num_cls_tokens + self.num_registers

    def embed_patches(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.im_to_patches(x)
        patches = self.embedder(patches)
        return patches

    def apply_pos_enc(
        self,
        patches: torch.Tensor,
        patch_idxs: Optional[torch.Tensor] = None,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.abs_pos:
            return patches

        pos_enc = self.get_pos_enc(patch_idxs, input_size)
        return patches + pos_enc, pos_enc

    def get_pos_enc(
        self,
        patch_idxs: Optional[torch.Tensor] = None,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if input_size is None:
            input_dims = self.input_dims
        else:
            input_dims = tuple(d // self.patch_size for d in input_size)
        pos_embed = self._get_pos_embeddings(input_dims)
        if patch_idxs is None:
            return pos_embed

        exp_patch_idxs = patch_idxs.unsqueeze(-1).expand(
            -1, -1, pos_embed.shape[-1])
        pos_embed = torch.gather(pos_embed.expand(patch_idxs.shape[0], -1, -1),
                                 dim=1,
                                 index=exp_patch_idxs)
        return pos_embed

    def _get_pos_embeddings(self, input_dims: Tuple[int, int]):
        if (self.num_rows, self.num_cols) == input_dims:
            return self.pos_embed

        pos_embed = self.pos_embed.reshape(1, self.num_rows, self.num_cols,
                                           -1).permute(0, 3, 1, 2)

        def window_select(pos_embed):
            if input_dims[0] < pos_embed.shape[-2]:
                pos_embed = pos_embed[..., :input_dims[0], :]
            if input_dims[1] < pos_embed.shape[-1]:
                pos_embed = pos_embed[..., :, :input_dims[1]]
            return pos_embed

        if self.cpe_mode:
            max_dim = max(input_dims)
            pos_embed = F.interpolate(pos_embed.float(),
                                      size=(max_dim, max_dim),
                                      align_corners=False,
                                      mode='bilinear').to(pos_embed.dtype)
            pos_embed = window_select(pos_embed)
        else:
            pos_embed = window_select(pos_embed)

        if pos_embed.shape[-2:] != input_dims:
            pos_embed = F.interpolate(pos_embed.float(),
                                      size=input_dims,
                                      align_corners=False,
                                      mode='bilinear').to(pos_embed.dtype)

        pos_embed = pos_embed.flatten(2).permute(0, 2, 1)
        return pos_embed


class Im2Patches(nn.Module):
    """Modified from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/vit_patch_generator.py."""

    def __init__(self, patch_size: int):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.patch_size == 1:
            patches = x.flatten(2)
            patches = patches.permute(0, 2, 1)
            return patches

        py = x.shape[-2] // self.patch_size
        px = x.shape[-1] // self.patch_size
        patches = rearrange(
            x,
            'b c (py yy) (px xx) -> b (py px) (c yy xx)',
            py=py,
            yy=self.patch_size,
            px=px,
            xx=self.patch_size,
        )
        return patches


class ViTPatchLinear(nn.Linear):
    """Modified from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/vit_patch_generator.py."""

    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        bias: bool = False,
        temporal_patch_size: int = 1,
    ):
        super().__init__(3 * temporal_patch_size * (patch_size**2),
                         embed_dim,
                         bias=bias)
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size


class Block(nn.Module):
    """Transformer block with pre-normalization.

    Modified from https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
    Use trtllm_attn and trtllm_mlp to replace original attention and mlp layers.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        scale_attn_norm: bool = False,
        scale_mlp_norm: bool = False,
        proj_bias: bool = True,
        proj_drop: float = 0.,
        attn_drop: float = 0.,
        init_values: Optional[float] = None,
        drop_path: float = 0.,
        act_layer: Type[nn.Module] = nn.GELU,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        layer_idx: Optional[int] = None,
        model_config: model_config_lib.ModelConfig[PretrainedConfig] = None,
    ) -> None:
        """Initialize Block.

        Args:
            dim: Number of input channels.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: If True, add a learnable bias to query, key, value.
            qk_norm: If True, apply normalization to query and key.
            scale_attn_norm: Enable scaling for attention norm if True.
            scale_mlp_norm: Enable scaling for mlp norm if True.
            proj_bias: If True, add bias to output projection.
            proj_drop: Projection dropout rate.
            attn_drop: Attention dropout rate.
            init_values: Initial values for layer scale.
            drop_path: Stochastic depth rate.
            act_layer: Activation layer.
            norm_layer: Normalization layer.
            layer_idx: Layer index.
            model_config: Model configuration.
        """
        super().__init__()
        self.model_config = model_config
        self.norm1 = norm_layer(dim)

        if qk_norm:
            raise NotImplementedError(
                "Limited RADIO model support: Block does not support qk_norm for now."
            )

        self.attn = trtllm_attention.Attention(
            hidden_size=dim,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=None,
            bias=qkv_bias,
            pos_embd_params=None,
            rope_fusion=None,
            layer_idx=layer_idx,
            dtype=self.model_config.torch_dtype,
            dense_bias=proj_bias,
            config=self.model_config,
            q_scaling=1.0,
            attention_chunk_size=None,
            # Vision attention runs from the multimodal wrapper with tower-local
            # metadata. Unregistered, it never takes the custom-op path
            # (torch.compile or breakable CUDA graph), which reads the decoder's
            # metadata (same as Qwen2_5_VLVisionAttention).
            register_to_config=False,
        )
        if init_values:
            raise NotImplementedError(
                "Limited RADIO model support: Block does not support LayerScale for now."
            )
        self.ls1 = nn.Identity()
        if drop_path > 0.:
            raise NotImplementedError(
                "Limited RADIO model support: Block does not support DropPath for now."
            )
        self.drop_path1 = nn.Identity()
        if scale_mlp_norm:
            raise NotImplementedError(
                "Limited RADIO model support: Block does not support scale_mlp_norm for now."
            )
        if proj_drop > 0.:
            raise NotImplementedError(
                "Limited RADIO model support: Block does not support proj_drop for now."
            )
        self.norm2 = norm_layer(dim)

        self.mlp = trtllm_mlp.MLP(
            hidden_size=dim,
            intermediate_size=int(dim * mlp_ratio),
            bias=proj_bias,
            activation=nn.GELU(),
            dtype=self.model_config.torch_dtype,
            config=self.model_config,
            layer_idx=layer_idx,
        )
        self.ls2 = nn.Identity()
        self.drop_path2 = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        attn_metadata: Optional[attention_interface.AttentionMetadata] = None
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.attn(
            position_ids=None,
            hidden_states=x,
            attn_metadata=attn_metadata,
            attention_mask=attention_interface.PredefinedAttentionMask.FULL,
        )
        x = self.ls1(x)
        x = self.drop_path1(x)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.ls2(x)
        x = self.drop_path2(x)
        x = residual + x
        return x


class VisionTransformer(nn.Module, MultimodalEncoderMixin):
    """ Vision Transformer.

    Modified from https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py.
    """

    encoder_cuda_graph_modality = "vision"

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 1000,
        global_pool: Literal['', 'avg', 'avgmax', 'max', 'token',
                             'map'] = 'token',
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        scale_attn_norm: bool = False,
        scale_mlp_norm: bool = False,
        proj_bias: bool = True,
        init_values: Optional[float] = None,
        class_token: bool = True,
        pos_embed: str = 'learn',
        no_embed_class: bool = False,
        reg_tokens: int = 0,
        pre_norm: bool = False,
        final_norm: bool = True,
        fc_norm: Optional[bool] = None,
        drop_rate: float = 0.,
        proj_drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        norm_layer: Optional[nn.Module] = None,
        act_layer: Optional[nn.Module] = None,
        cpe_max_size: Optional[int] = None,
        special_args: Optional["_RadioArgs"] = None,
        model_config: model_config_lib.ModelConfig[PretrainedConfig] = None,
        **kwargs,
    ) -> None:
        """
        Args:
            img_size: Input image size.
            patch_size: Patch size.
            in_chans: Number of image input channels.
            num_classes: Number of classes for classification head.
            global_pool: Type of global pooling for final sequence (default: 'token').
            embed_dim: Transformer embedding dimension.
            depth: Depth of transformer.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: Enable bias for qkv projections if True.
            qk_norm: Enable normalization for qk projections if True.
            scale_attn_norm: Enable scaling for attention norm if True.
            scale_mlp_norm: Enable scaling for mlp norm if True.
            proj_bias: Enable bias for projection.
            init_values: Layer-scale init values (layer-scale enabled if not None).
            class_token: Use class token.
            no_embed_class: Don't include position embeddings for class (or reg) tokens.
            reg_tokens: Number of register tokens.
            pre_norm: Enable norm after embeddings, before transformer blocks (standard in CLIP ViT).
            final_norm: Enable norm after transformer blocks, before head (standard in most ViT).
            fc_norm: Move final norm after pool (instead of before), if None, enabled when global_pool == 'avg'.
            drop_rate: Head dropout rate.
            proj_drop_rate: Projection dropout rate.
            attn_drop_rate: Attention dropout rate.
            drop_path_rate: Stochastic depth rate.
            norm_layer: Normalization layer.
            act_layer: MLP activation layer.
            cpe_max_size: Maximum size for CPE.
            special_args: Special arguments in PretrainedConfig.
            model_config: Model configuration.
            **kwargs: Additional keyword arguments, to store unused arguments.
        """
        super().__init__()
        if not (class_token or global_pool != 'token'):
            raise ValueError(
                "Class token must be used with global_pool == 'token'")
        if pos_embed not in ('', 'none', 'learn'):
            raise ValueError(
                f"Invalid pos_embed: {pos_embed} while the accepted values are '', 'none', 'learn'."
            )
        use_fc_norm = global_pool in ('avg', 'avgmax',
                                      'max') if fc_norm is None else fc_norm

        if norm_layer is not None or act_layer is not None:
            raise ValueError(
                f"We assume to use default norm_layer and act_layer, while getting {norm_layer=} {act_layer=}."
            )
        norm_layer = nn.LayerNorm
        act_layer = nn.GELU

        self.model_config = model_config
        self.config = model_config.pretrained_config
        setattr(self.config, "num_key_value_heads", num_heads)

        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.head_hidden_size = self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 if class_token else 0
        self.num_prefix_tokens += reg_tokens
        self.num_reg_tokens = reg_tokens
        self.has_class_token = class_token
        self.no_embed_class = no_embed_class

        self.patch_drop = nn.Identity()
        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        # Stochastic depth decay rule.
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                scale_attn_norm=scale_attn_norm,
                scale_mlp_norm=scale_mlp_norm,
                proj_bias=proj_bias,
                init_values=init_values,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                model_config=model_config,
                layer_idx=i,
            ) for i in range(depth)
        ])
        self.norm = norm_layer(
            embed_dim) if final_norm and not use_fc_norm else nn.Identity()

        # Initialize classifier head but not used for RADIO embedding models.
        self.attn_pool = None
        self.fc_norm = norm_layer(
            embed_dim) if final_norm and use_fc_norm else nn.Identity()
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(
            self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        patch_size = patch_size
        embed_dim = self.embed_dim
        input_dims = img_size
        normalize_patches = False

        if special_args is None:
            raise ValueError("RADIO requires the vision transformer arguments.")
        max_img_size = int(
            round(special_args.cpe_max_size / patch_size) * patch_size)
        pos_dropout = 0.1
        num_cls_tokens, num_registers = radio_prefix_token_counts(special_args)

        # Temporal compression config (for video).
        self.temporal_patch_size = getattr(self.config,
                                           'video_temporal_patch_size', 1)
        separate_video_embedder = getattr(self.config,
                                          'separate_video_embedder', True)

        self.patch_generator = ViTPatchGenerator(
            patch_size=patch_size,
            embed_dim=embed_dim,
            input_dims=input_dims,
            normalize_patches=normalize_patches,
            cls_token=class_token,
            max_input_dims=max_img_size,
            pos_dropout=pos_dropout,
            num_cls_tokens=num_cls_tokens,
            num_registers=num_registers,
            temporal_patch_size=self.temporal_patch_size,
            separate_video_embedder=separate_video_embedder,
        )
        self.patch_embed = None
        self.cls_token = None
        self.pos_embed = None
        self.pos_drop = None
        self.patch_size = patch_size
        self.num_cls_tokens = num_cls_tokens
        self.num_registers = self.patch_generator.num_registers

        # Compute the max possible per-image sequence length (patches + CLS/registers).
        # This is used as a fixed max_seq_len for attention metadata so the C++ attention
        # op cache key stays stable across forward passes with different image resolutions.
        # Without this, each unique max_seq_len creates a new AttentionOp (with its own
        # GPU semaphore allocation), causing a memory leak over many inference steps.
        max_patches_per_image = (max_img_size // patch_size)**2
        self._fixed_max_seq_len = max_patches_per_image + self.patch_generator.num_skip

        self.metadata_cls = attention_utils.get_attention_backend(
            model_config.attn_backend).Metadata
        self._attn_backend = model_config.attn_backend

        # Establish default encoder AttentionMetadata at construction (legacy
        # 8192 requests, `model_config.max_num_tokens`) so the CUDA-graph runner
        # / metadata provider can read `self.attn_metadata` before the engine
        # re-sizes it via `setup_attn_metadata`.
        self.setup_attn_metadata(max_num_tokens=model_config.max_num_tokens)

        # CUDA-graph runner for the block stack. None means graphs are off and
        # the eager path is always taken; the caller opts in via
        # `enable_blocks_cuda_graph`. Initialized here (not in
        # `setup_attn_metadata`) so it is always present regardless of call
        # order.
        self._blocks_graph_runner: Optional[MultimodalEncoderGraphRunner] = None

    def setup_attn_metadata(
        self,
        max_num_tokens: int,
        attention_metadata_capacity: Optional[Dict[str, int]] = None,
    ) -> None:
        # Override the default to add `kv_layout="NHD"` for FlashInfer.
        # FlashInfer's original default is "NHD"; TRT-LLM switched the default
        # to "HND" for paged KV cache paths (see PR #6917). Ragged prefill
        # (kv_cache_manager=None) computes k/v directly from input, which is
        # always in NHD format ([tokens, heads, dim]).
        # Floor the request capacity at the same legacy fallback as the mixin
        # default while allowing one attention segment per encoder token.
        capacities = (
            attention_metadata_capacity
            if attention_metadata_capacity is not None else
            self.get_encoder_attention_metadata_capacity(max_num_tokens))
        metadata_kwargs = dict(
            max_num_requests=capacities["attention"],
            max_num_tokens=max_num_tokens,
            kv_cache_manager=None,
        )
        if self._attn_backend == "FLASHINFER":
            metadata_kwargs["kv_layout"] = "NHD"
        self.attn_metadata = self.metadata_cls(**metadata_kwargs)

    def prepare_attn_metadata(
            self, batch_size: int, seq_lengths: List[int],
            attn_metadata: AttentionMetadata) -> AttentionMetadata:
        """
        To simplify the usage of the model, this function aims to fill the metadata for Attention
        Call this function before forward pass
        """
        prompt_lens = seq_lengths
        seq_lens = torch.tensor(seq_lengths,
                                dtype=torch.int32,
                                pin_memory=prefer_pinned())
        request_ids = list(range(1, batch_size + 1))

        attn_metadata.seq_lens = seq_lens
        attn_metadata.num_contexts = batch_size
        attn_metadata.request_ids = request_ids
        attn_metadata.prompt_lens = prompt_lens
        # Use fixed max_seq_len to keep the C++ attention op cache key stable.
        # The actual per-sequence lengths are passed separately and used for computation.
        attn_metadata.max_seq_len = self._fixed_max_seq_len

        attn_metadata.prepare()
        return attn_metadata

    def forward_features(self,
                         x: torch.Tensor,
                         image_sizes: Optional[List[Tuple[int, int]]] = None,
                         num_frames: Optional[int] = None) -> torch.Tensor:
        """Forward through embeddings, transformer blocks, and post-transformer norm.

        Args:
            x: Input pixel values.
            image_sizes: Per-image pixel sizes for dynamic resolution.
            num_frames: Number of video frames. When provided with
                temporal_patch_size > 1, enables temporal compression.
        """
        T = self.temporal_patch_size
        packed_shape = None

        x = self.patch_generator(x,
                                 image_sizes=image_sizes,
                                 num_frames=num_frames)

        if num_frames is not None and T > 1:
            packed_batch_size, seq_per_tubelet, hidden_size = x.shape
            packed_shape = (packed_batch_size, seq_per_tubelet, hidden_size)
            # Pack all tubelets into one sequence for attention.
            x = x.reshape(1, -1, hidden_size)
            seq_lengths = [seq_per_tubelet] * packed_batch_size
            batch_size = packed_batch_size
        elif image_sizes is not None:
            # Dynamic resolution: each image is a separate "context".
            num_skip = self.patch_generator.num_skip
            seq_lengths = [
                calc_seq_len(size, self.patch_size) + num_skip
                for size in image_sizes
            ]
            batch_size = len(image_sizes)
        else:
            batch_size, seq_len, _ = x.shape
            seq_lengths = [seq_len] * batch_size

        attn_metadata = self.prepare_attn_metadata(batch_size, seq_lengths,
                                                   self.attn_metadata)

        hidden_size = x.shape[-1]
        # Need flatten batch/seq_len for trtllm attention.
        x = x.reshape(-1, hidden_size)
        x = self._run_blocks(x, attn_metadata)

        # Reshape back from flattened.
        if packed_shape is not None:
            x = x.reshape(packed_shape)
        elif image_sizes is not None:
            x = x.reshape(1, -1, hidden_size)
        else:
            x = x.reshape(batch_size, seq_lengths[0], hidden_size)

        x = self.norm(x)
        return x

    def _build_blocks_graph_runner(
        self, config: "MultimodalEncoderCudaGraphConfig"
    ) -> MultimodalEncoderGraphRunner:
        input_specs = {
            "x":
            EncoderGraphTensorSpec(shape=(self.embed_dim, ),
                                   dtype=self.model_config.torch_dtype,
                                   token_dim=0),
        }
        output_specs = {"x": 0}
        return MultimodalEncoderGraphRunner(
            encoder_fn=self._encoder_graph_fn,
            metadata_provider=_VisionEncoderMetadataProvider(self),
            input_specs=input_specs,
            output_specs=output_specs,
            config=config,
        )

    # This is what gets passed to the `MultimodalEncoderGraphRunner`.
    def _encoder_graph_fn(
        self,
        inputs: Mapping[str, torch.Tensor],
        md: AttentionMetadata,
    ) -> Dict[str, torch.Tensor]:
        return {"x": self._run_blocks_eager(inputs["x"], md)}

    def _run_blocks(self, x: torch.Tensor,
                    attn_metadata: AttentionMetadata) -> torch.Tensor:
        # RADIO runs outside the compiled LM region and receives its vision
        # metadata explicitly. Keep both graph replay and eager fallback off
        # the custom-op path, which resolves the LM metadata from extra_attrs.
        with torch_compiling(False):
            if self._blocks_graph_runner is not None:
                seq_lengths = attn_metadata.seq_lens.tolist()
                output = self._blocks_graph_runner.maybe_run(
                    seq_lengths=seq_lengths,
                    inputs={"x": x},
                )
                if output is not None:
                    return output["x"]
            return self._run_blocks_eager(x, attn_metadata)

    def _run_blocks_eager(self, x: torch.Tensor,
                          attn_metadata: AttentionMetadata) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, attn_metadata=attn_metadata)
        return x


class _VisionEncoderMetadataProvider(EncoderMetadataProvider[AttentionMetadata]
                                     ):
    """Bridges the multimodal encoder graph runner to the model's eager metadata path.

    `build` returns a fresh `AttentionMetadata` with `is_cuda_graph=True`; that flag flips
    `AttentionMetadata.seq_lens`'s setter into the in-place `copy_` branch (see
    `attention/backends/interface.py`), which is what makes subsequent `refresh_in_place` calls safe
    to run against captured CUDA graphs.

    The runner double-checks via its `data_ptr` stability assertion against `graph_critical_attrs`.
    """

    # `_seq_lens_cuda` is the on-device buffer the captured attention kernels read sequence lengths
    # from; the `seq_lens` setter copies into it in place when `is_cuda_graph=True`.
    # FlashInfer also owns a persistent workspace buffer that backs its captured ragged-prefill run.
    graph_critical_attrs: Sequence[str]

    def __init__(self, vit: VisionTransformer) -> None:
        self._vit = vit
        self.graph_critical_attrs = ("_seq_lens_cuda", )
        if vit.model_config.attn_backend == "FLASHINFER":
            self.graph_critical_attrs += (
                "workspace_buffer",
                "_ragged_qo_indptr_buf",
                "_ragged_kv_indptr_buf",
            )

    def build(self, key: EncoderGraphKey) -> AttentionMetadata:
        vit = self._vit
        metadata_kwargs = dict(
            max_num_requests=max(vit.attn_metadata.max_num_requests,
                                 key.num_contexts),
            max_num_tokens=max(vit.attn_metadata.max_num_tokens,
                               key.total_tokens),
            kv_cache_manager=None,
        )
        if vit.model_config.attn_backend == "FLASHINFER":
            metadata_kwargs["kv_layout"] = "NHD"
        md = vit.metadata_cls(**metadata_kwargs)
        md.is_cuda_graph = True
        return md

    def refresh_in_place(self, metadata: AttentionMetadata,
                         padded_seq_lengths: Sequence[int]) -> None:
        # Reuse the eager path so both modes go through the same setter logic; the captured graph
        # holds the metadata's tensor addresses.
        self._vit.prepare_attn_metadata(len(padded_seq_lengths),
                                        list(padded_seq_lengths), metadata)


class RADIOVisionModelBase(nn.Module):
    """Modify from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/radio_model.py"""

    def __init__(
        self,
        model: nn.Module,
        input_conditioner: nn.Module,
        patch_size: int,
        max_resolution: int,
        preferred_resolution: Resolution,
        window_size: int = None,
        adaptors: Optional[Dict[str, nn.Module]] = None,
        feature_normalizer: Optional[nn.Module] = None,
        inter_feature_normalizer: Optional[nn.Module] = None,
        model_config: model_config_lib.ModelConfig[PretrainedConfig] = None,
    ):
        super().__init__()

        self.model = model
        self.input_conditioner = input_conditioner

        self._preferred_resolution = preferred_resolution
        self._patch_size = patch_size
        self._max_resolution = max_resolution
        self._window_size = window_size

        adaptors = adaptors or dict()
        self.adaptors = nn.ModuleDict(adaptors)

        if feature_normalizer is None:
            feature_normalizer = nn.Identity()
        self.feature_normalizer = feature_normalizer
        self.inter_feature_normalizer = inter_feature_normalizer
        self.model_config = model_config

    @property
    def num_cls_tokens(self) -> int:
        if hasattr(self.model, 'num_cls_tokens'):
            return self.model.num_cls_tokens

        patch_gen = getattr(self.model, 'patch_generator', None)
        if patch_gen is not None:
            return patch_gen.num_cls_tokens
        elif getattr(self.model, 'global_pool', None) == 'avg':
            return 0
        return 1

    @property
    def patch_size(self) -> int:
        if self._patch_size is not None:
            return self._patch_size
        if hasattr(self.model, "patch_size"):
            return self.model.patch_size
        patch_gen = getattr(self.model, "patch_generator", None)
        if patch_gen is not None:
            return patch_gen.patch_size
        return None

    @property
    def max_resolution(self) -> int:
        return self._max_resolution

    @property
    def preferred_resolution(self) -> Resolution:
        return self._preferred_resolution

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def min_resolution_step(self) -> int:
        res = self.patch_size
        if self.window_size is not None:
            res *= self.window_size
        return res

    @property
    def blocks(self) -> Iterable[nn.Module]:
        blocks = getattr(self.model, 'blocks', None)
        if blocks is not None:
            return blocks
        return None

    @property
    def embed_dim(self) -> int:
        return self.model.embed_dim

    def get_nearest_supported_resolution(self, height: int,
                                         width: int) -> Resolution:
        height = int(
            round(height / self.min_resolution_step) * self.min_resolution_step)
        width = int(
            round(width / self.min_resolution_step) * self.min_resolution_step)
        height = max(height, self.min_resolution_step)
        width = max(width, self.min_resolution_step)
        return Resolution(height=height, width=width)

    def forward(self,
                x: torch.Tensor,
                feature_fmt: str = 'NLC',
                image_sizes: Optional[List[Tuple[int, int]]] = None,
                num_frames: Optional[int] = None) -> torch.Tensor:
        if image_sizes is None:
            res_step = self.min_resolution_step
            if res_step is not None and (x.shape[-2] % res_step != 0
                                         or x.shape[-1] % res_step != 0):
                raise ValueError(
                    'The input resolution must be a multiple of `self.min_resolution_step`. '
                    '`self.get_nearest_supported_resolution(<height>, <width>) is provided as a convenience API. '
                    f'Input: {x.shape[-2:]}, Nearest: {self.get_nearest_supported_resolution(*x.shape[-2:])}'
                )
            x = self.input_conditioner(x)
        y = self.model.forward_features(x,
                                        image_sizes=image_sizes,
                                        num_frames=num_frames)
        ret = self._extract_final(x,
                                  y,
                                  feature_fmt=feature_fmt,
                                  image_sizes=image_sizes)
        return ret

    def _extract_final(self,
                       x: torch.Tensor,
                       y: torch.Tensor,
                       feature_fmt: str = 'NLC',
                       image_sizes: Optional[List[Tuple[int, int]]] = None):
        # TODO: remove dead `feature_fmt` code.
        if image_sizes is not None and feature_fmt == 'NCHW':
            raise ValueError(
                f"{feature_fmt=} is not supported when `image_sizes` is provided."
            )
        if isinstance(self.model, VisionTransformer):
            patch_gen = getattr(self.model, "patch_generator", None)
            if patch_gen is not None:
                if image_sizes is not None:
                    # Dynamic resolution: strip CLS/register per image
                    num_skip = patch_gen.num_skip
                    patch_size = patch_gen.patch_size
                    all_patches = []
                    current_pos = 0
                    for num_patches in calc_seq_lens(image_sizes, patch_size):
                        patches = y[:, current_pos + num_skip:current_pos +
                                    num_skip + num_patches, :]
                        all_patches.append(patches)
                        current_pos += num_skip + num_patches
                    all_feat = torch.cat(all_patches, dim=1)
                else:
                    all_feat = y[:, patch_gen.num_skip:]
            elif self.model.global_pool == "avg":
                all_feat = y
            else:
                all_feat = y[:, 1:]
        else:
            raise ValueError(f'Unsupported model type: {type(self.model)}')

        all_feat = self.feature_normalizer(all_feat)

        if feature_fmt == 'NCHW':
            fmt_feat = (all_feat.reshape(all_feat.shape[0],
                                         x.shape[-2] // self.patch_size,
                                         x.shape[-1] // self.patch_size,
                                         all_feat.shape[2]).permute(0, 3, 1, 2))
        elif feature_fmt == 'NLC':
            fmt_feat = all_feat
        else:
            raise ValueError(
                f'Unsupported feature_fmt: {feature_fmt}. Must be one of ["NLC", "NCHW"]'
            )
        return fmt_feat


def split_fused_qkv(name: str, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Split a fused ``attn.qkv`` weight or bias into its q/k/v projections.

    The row order here is the only place the fusion order is written down, so
    anything that builds an ``attn.qkv`` tensor for this loader has to match it.
    """
    dim_shape = tensor.shape[0] // 3
    return {
        name.replace('attn.qkv.', 'attn.q_proj.'): tensor[:dim_shape],
        name.replace('attn.qkv.', 'attn.k_proj.'):
        tensor[dim_shape:2 * dim_shape],
        name.replace('attn.qkv.', 'attn.v_proj.'): tensor[2 * dim_shape:],
    }


class RADIOVisionModel(PreTrainedModel):
    """Modify from https://huggingface.co/nvidia/C-RADIOv2-H/blob/main/hf_model.py."""

    # transformers>=5.5 strict-validates _attn_implementation in PreTrainedModel.__init__.
    # RADIO uses TRT-LLM's own vision attention backend (FLASHINFER by default),
    # not HF's flash_attention_2 path — declare both so super().__init__() accepts whatever
    # backend HF auto-selects.
    _supports_flash_attn = True
    _supports_sdpa = True

    def __init__(self,
                 model_config: model_config_lib.ModelConfig,
                 disable_quantization: bool = True,
                 vision_attn_backend: Optional[str] = "FLASHINFER",
                 encoder_cuda_graph_config: Optional[
                     "MultimodalEncoderCudaGraphConfig"] = None):
        """
        Args:
            model_config: Model configuration.
            disable_quantization: Disable quantization for RADIO model.
                Since the radio model is for vision only, we can disable quantization for it by default.
            vision_attn_backend: Attention backend to use for the vision tower. Defaults to "FLASHINFER".
            encoder_cuda_graph_config: Optional CUDA graph capture configuration for the vision tower.
        """
        config = model_config.pretrained_config
        super().__init__(config)
        self._encoder_cuda_graph_config = encoder_cuda_graph_config

        self.model_config = copy.deepcopy(model_config)
        if self.model_config.quant_config is not None:
            if disable_quantization:
                # Vision encoder runs with kv_cache_manager=None, so there is no KV cache to
                # quantize. Keeping kv_cache_quant_algo would make FlashInfer raise:
                # "FP8 KV cache is not supported without a KV cache manager" for FP8 LLM checkpoints
                # that specify FP8 KV Cache.
                self.model_config.quant_config = QuantConfig()

        self.model_config = dataclasses.replace(
            self.model_config, attn_backend=vision_attn_backend)

        self.config = config

        RADIOArgs = namedtuple("RADIOArgs", config.args.keys())
        args = RADIOArgs(**config.args)
        # Get ViT model config.
        model_name = args.model
        intermediate_size = VIT_TIMM_CONFIG_BY_NAME[
            model_name].intermediate_size
        embed_dim = VIT_TIMM_CONFIG_BY_NAME[model_name].embed_dim
        depth = VIT_TIMM_CONFIG_BY_NAME[model_name].depth
        num_attention_heads = VIT_TIMM_CONFIG_BY_NAME[
            model_name].num_attention_heads
        img_size = VIT_TIMM_CONFIG_BY_NAME[model_name].img_size
        mlp_ratio = intermediate_size / embed_dim

        # Build the model. C-RADIOv4-H omits `in_chans`, `input_size` and `drop`
        # from the RADIO argument bag, so these reads tolerate their absence.
        in_chans = 3
        if getattr(args, 'in_chans', None) is not None:
            in_chans = args.in_chans
        elif getattr(args, 'input_size', None) is not None:
            in_chans = args.input_size[0]
        vit_model = VisionTransformer(
            img_size=img_size,
            patch_size=config.patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_attention_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=getattr(args, 'drop', 0.0),
            special_args=args,
            model_config=self.model_config,
        )
        if hasattr(vit_model,
                   'norm') and not getattr(args, 'model_norm', False):
            vit_model.norm = nn.Identity()
        vit_model.head = nn.Identity()
        vit_model.to(dtype=config.torch_dtype)

        # Note: image normalization is in image_processor, so the input_conditioner is Identity.
        input_conditioner = nn.Identity()
        input_conditioner.dtype = config.torch_dtype

        # C-RADIOv4 configs omit these three fields; absent means "not configured",
        # which is the only case these guards accept anyway.
        adaptor_names = getattr(config, 'adaptor_names', None) or []
        if len(adaptor_names) > 0:
            raise ValueError(
                "Adaptor names are not supported for RADIO models.")
        adaptors = dict()

        feature_normalizer = None
        if getattr(config, 'feature_normalizer_config', None) is not None:
            raise ValueError(
                "Feature normalizer is not supported for RADIO models.")

        inter_feature_normalizer = None
        if getattr(config, 'inter_feature_normalizer_config', None) is not None:
            raise ValueError(
                "Intermediate feature normalizer is not supported for RADIO models."
            )

        # C-RADIOv4 renames both: `max_img_size` is `max_resolution`, and
        # `image_size` the preferred (square) resolution. `vitdet_window_size`
        # has no v4 counterpart; None is the constructor's own default.
        max_resolution = (config.max_resolution if hasattr(
            config, 'max_resolution') else config.max_img_size)
        preferred_resolution = (config.preferred_resolution if hasattr(
            config, 'preferred_resolution') else Resolution(
                config.image_size, config.image_size))

        self.radio_model = RADIOVisionModelBase(
            vit_model,
            input_conditioner,
            patch_size=config.patch_size,
            max_resolution=max_resolution,
            window_size=getattr(config, 'vitdet_window_size', None),
            preferred_resolution=preferred_resolution,
            adaptors=adaptors,
            feature_normalizer=feature_normalizer,
            inter_feature_normalizer=inter_feature_normalizer,
            model_config=self.model_config,
        )
        self.radio_model.model.encoder_cuda_graph_config = encoder_cuda_graph_config

    def load_weights(self, weights):
        # Load radio_model weights for pytorch modules.
        filter_weights = {
            k.replace('radio_model.', ''): v
            for k, v in weights.items() if k.startswith('radio_model.')
        }
        missing_keys, unexpected_keys = self.radio_model.load_state_dict(
            filter_weights, strict=False)
        # Check missing and unexpected keys.
        # The input conditioner is not initialized in current implementation.
        if "input_conditioner.norm_mean" in unexpected_keys:
            unexpected_keys.remove("input_conditioner.norm_mean")
        if "input_conditioner.norm_std" in unexpected_keys:
            unexpected_keys.remove("input_conditioner.norm_std")
        # Partial model.blocks weights will loaded in the following step.
        deferred_block_keys = []
        for m in missing_keys:
            if m.startswith('model.patch_generator.video_embedder.'):
                raise ValueError(
                    f"Missing key: {m}. Temporal compression "
                    "(video_temporal_patch_size > 1) requires video_embedder "
                    "weights. Ensure the checkpoint was trained with temporal "
                    "compression.")
            if m.startswith('model.blocks.'):
                deferred_block_keys.append(m)
            else:
                raise ValueError(f"Missing key: {m}")
        for u in unexpected_keys:
            # model.blocks weights are loaded separately below via
            # _load_weights_impl (to handle qkv splitting).
            # video_embedder is only unexpected when temporal_patch_size==1
            # (model doesn't have the submodule).
            if not u.startswith((
                    'model.blocks.',
                    'model.patch_generator.video_embedder',
            )):
                raise ValueError(f"Unexpected key: {u}")

        # Load weights for vision transformer module.
        model_weights = {
            k.replace('radio_model.model.', ''): v
            for k, v in weights.items() if k.startswith('radio_model.model.')
        }
        converted_weights = dict()
        for name in model_weights:
            # Handle with weights and bias for vision transformer's qkv projection.
            if "attn.qkv." in name:
                converted_weights.update(
                    split_fused_qkv(name, model_weights[name]))
            else:
                converted_weights[name] = model_weights[name]
        pattern_mapping = {
            r'(.*?)attn.proj.(.*)': r'\1attn.o_proj.\2',
            r'(.*?)mlp.fc1.(.*)': r'\1mlp.up_proj.\2',
            r'(.*?)mlp.fc2.(.*)': r'\1mlp.down_proj.\2',
        }
        renamed_weights = modeling_utils.rename_weights_with_regex(
            pattern_mapping, converted_weights)
        # FP8 linear layers register derived/optional input scales (computed or
        # cleared in Stage 2) and NVFP4 KV-cache scales unused by a ViT.
        optional_block_params = frozenset({
            "input_scale",
            "inv_input_scale",
            "kv_scales",
            "inv_kv_scales",
        })

        def _has_renamed_key(prefix: str, param_name: str) -> bool:
            candidates = (("weight_scale", "weight_scale_inv")
                          if param_name == "weight_scale" else (param_name, ))
            return any(f"{prefix}.{cand}" in renamed_weights
                       for cand in candidates)

        missing_block_keys = []
        for m in deferred_block_keys:
            rel_key = modeling_utils.strip_torch_compile_wrapper(
                m[len('model.'):])
            param_name = rel_key.rsplit('.', 1)[-1]
            if param_name in optional_block_params:
                continue
            parts = rel_key.rsplit('.', 2)
            if (len(parts) == 3
                    and parts[1] in modeling_utils.FUSED_MODULE_COMPONENTS):
                components = modeling_utils.FUSED_MODULE_COMPONENTS[parts[1]]
                if not all(
                        _has_renamed_key(f"{parts[0]}.{comp}", parts[2])
                        for comp in components):
                    missing_block_keys.append(m)
            elif '.' in rel_key:
                if not _has_renamed_key(rel_key.rsplit('.', 1)[0], param_name):
                    missing_block_keys.append(m)
            elif rel_key not in renamed_weights:
                missing_block_keys.append(m)
        if missing_block_keys:
            raise ValueError(
                f"Missing key(s): {', '.join(sorted(missing_block_keys))}")
        modeling_utils._load_weights_impl(self.radio_model.model,
                                          renamed_weights)

    def enable_blocks_cuda_graph(
        self,
        *,
        device: Optional[torch.device] = None,
    ) -> None:
        """Forward the configuration to the inner VisionTransformer."""
        if self._encoder_cuda_graph_config is None:
            return
        self.radio_model.model.enable_blocks_cuda_graph(
            self._encoder_cuda_graph_config, device=device)

    def forward(self,
                x: torch.Tensor,
                image_sizes: Optional[List[Tuple[int, int]]] = None,
                num_frames: Optional[int] = None):
        return self.radio_model.forward(x,
                                        image_sizes=image_sizes,
                                        num_frames=num_frames)
