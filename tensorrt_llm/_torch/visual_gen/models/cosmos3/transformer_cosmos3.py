# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Callable,
    ContextManager,
    Hashable,
    Iterator,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.distributed import all_to_all_4d
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear, WeightMode
from tensorrt_llm._torch.modules.mlp import MLP
from tensorrt_llm._torch.utils import relu2
from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
from tensorrt_llm._torch.visual_gen.attention.backends.parallel import UlyssesAttention
from tensorrt_llm._torch.visual_gen.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import get_quant_algorithm
from tensorrt_llm._torch.visual_gen.cache import ForwardPlan, PagedRolloutKVCache
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, resolved_extra_key
from tensorrt_llm._torch.visual_gen.kernels.fused_qk_norm import (
    cosmos3_qk_rms_norm,
    cosmos3_qk_rms_norm_supported,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.checkpoint_keys import (
    remap_cosmos3_checkpoint_key,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.frame_packing import FramePacking
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_joint import (
    Cosmos3LidarStreamConfig,
    embed_lidar_tokens,
    pack_lidar_latent,
    unpack_lidar_tokens,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import (
    Cosmos3MultiviewAttentionPolicy,
    Cosmos3MultiviewRigConfig,
    parse_multiview_rig_config,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    LSE_BACKENDS,
    AttentionWithLse,
    Cosmos3MultiviewAttentionPlan,
    Cosmos3RollingSegment,
    attention_with_lse,
    backend_attention_with_lse,
    build_multiview_attention_plan,
    build_rolling_attention_plan,
    flatten_per_view_captions,
    multiview_attention,
    multiview_attention_local_heads,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    MultiviewHostInputs,
    embed_multiview_vision_tokens,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_rolling import (
    Cosmos3RollingForward,
    Cosmos3RollingKVCache,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sim_auto import (
    SIM_AUTO_CONFIG_KEY,
    Cosmos3SimAutoConfig,
    parse_sim_auto_config,
    sim_auto_block,
    sim_auto_multiview_block,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.step_precision import (
    StepPrecisionController,
    install_step_precision,
    parse_diffusion_step_policy,
)
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
from tensorrt_llm._utils import async_tensor_h2d
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

from .parameter_resolver import SIM_CONFIG_KEY, fill_pretrained_config

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.attention.backends.interface import AttentionBackend
    from tensorrt_llm.visual_gen.args import AttentionConfig


def uses_static_fp8(model_config: DiffusionModelConfig) -> bool:
    """Whether this run consumes a statically quantized (calibrated) FP8 checkpoint.

    Such checkpoints store a separate calibrated scale per projection. Fusing
    q/k/v or gate/up into one Linear forces a single scale on the group and
    re-quantizes the other members onto it, discarding their calibration, so
    those groups are kept as separate projections here instead.

    Dynamic quantization derives scales at load or per call, so it has no
    calibration to preserve and keeps the fused topology.
    """
    quant_config = model_config.quant_config
    if quant_config is None or getattr(quant_config, "layer_quant_mode", None) is None:
        return False
    return (
        quant_config.layer_quant_mode.has_fp8_qdq()
        and not model_config.force_dynamic_quantization
        and not model_config.dynamic_weight_quant
    )


def _cosmos3_cute_dsl_backend(quant_attention_config: Optional[Any]) -> str:
    """Return CUTEDSL; DeCo-Attention with NVFP4 PV (SM120 only) raises."""
    if (
        get_quant_algorithm(quant_attention_config) == "deco_attention"
        and quant_attention_config.v_dtype == "nvfp4"
    ):
        raise ValueError(
            "Cosmos3 with DeCo-Attention does not support v_dtype nvfp4. Use v_dtype fp8 or "
            "attention backend VANILLA."
        )
    return "CUTEDSL"


def _resolve_cosmos3_cross_attention_backend(
    backend: str,
    visual_gen_mapping: Optional[Any],
    quant_attention_config: Optional[Any] = None,
) -> str:
    """Select a backend that preserves padded cross-attention semantics."""
    if backend == "TRTLLM":
        return "VANILLA"
    if backend != "CUTEDSL":
        return backend
    if visual_gen_mapping is None:
        return _cosmos3_cute_dsl_backend(quant_attention_config)

    attn2d_size = visual_gen_mapping.attn2d_row_size * visual_gen_mapping.attn2d_col_size
    if attn2d_size > 1:
        raise ValueError(
            "Cosmos3 cross-attention with Attention2D cannot use the CUTEDSL "
            "backend because request prompt lengths may differ. Use attention "
            "backend FA4."
        )
    if visual_gen_mapping.ulysses_size > 1:
        raise ValueError(
            "Cosmos3 cross-attention with Ulysses cannot use the CUTEDSL backend "
            "because request prompt lengths may differ. Use attention backend "
            "VANILLA or FA4."
        )
    return _cosmos3_cute_dsl_backend(quant_attention_config)


def validate_multiview_parallelism(
    visual_gen_mapping: Optional[Any], num_attention_heads: int, num_kv_heads: int
) -> None:
    """Reject the parallel layouts the multiview transformer does not run.

    Supported: CFG parallelism of degree 1 or 2 (one caption branch per CFG rank) and
    Ulysses sequence parallelism whose degree divides both head counts. A Ulysses degree
    above 2 is experimental and logs a warning once.

    Args:
        visual_gen_mapping: the pipeline's ``VisualGenMapping``; ``None`` runs on one GPU.
        num_attention_heads: the transformer's query head count.
        num_kv_heads: the transformer's key/value head count.

    Raises:
        ValueError: on a CFG degree above 2 or head counts not divisible by the Ulysses degree.
        NotImplementedError: on tensor parallelism or context parallelism (ring, Attention2D).
    """
    if visual_gen_mapping is None:
        return
    vgm = visual_gen_mapping
    if vgm.cfg_size > 2:
        raise ValueError(
            f"Cosmos3 multiview supports cfg_size 1 or 2 (conditional and unconditional "
            f"caption branch), got cfg_size={vgm.cfg_size}."
        )
    if vgm.tp_size > 1:
        raise NotImplementedError(
            f"Cosmos3 multiview does not support tensor parallelism (tp_size={vgm.tp_size}); "
            "use Ulysses and/or CFG parallelism."
        )
    if vgm.cp_size > 1:
        raise NotImplementedError(
            "Cosmos3 multiview does not support context parallelism (ring_size="
            f"{vgm.ring_size}, attn2d_size={vgm.attn2d_row_size}x{vgm.attn2d_col_size}); "
            "use Ulysses and/or CFG parallelism."
        )
    ulysses_size = vgm.ulysses_size
    if num_attention_heads % ulysses_size or num_kv_heads % ulysses_size:
        raise ValueError(
            f"Cosmos3 multiview Ulysses: num_attention_heads ({num_attention_heads}) and "
            f"num_kv_heads ({num_kv_heads}) must be divisible by ulysses_size ({ulysses_size})."
        )
    if ulysses_size > 2:
        logger.warning_once(
            f"Cosmos3 multiview with ulysses_size={ulysses_size} is experimental; the validated "
            "layouts are ulysses_size 1 or 2, each with cfg_size 1 or 2.",
            key=("cosmos3_multiview_ulysses_size", ulysses_size),
        )


def multiview_attention_kernel(
    backend_name: str, attn: "AttentionBackend", attention_config: "AttentionConfig"
) -> AttentionWithLse:
    """The attention that the decomposed multiview passes run on.

    The configured backend's ``forward_with_lse`` when that backend returns the LSE
    (``LSE_BACKENDS``) and no quantized or sparse attention recipe is set; otherwise
    ``attention_with_lse`` (ATen SDPA), the default, logged once for a backend other than
    VANILLA. Only requests with two or more cameras run these passes; a one-camera request
    runs the configured backend. Under Ulysses ``attn`` wraps the backend
    built for the rank's heads, which the multiview Ulysses path calls after its own
    all-to-all.

    Args:
        backend_name: the module's resolved attention backend (``Attention.attn_backend``).
        attn: the module's backend, possibly wrapped by ``UlyssesAttention``.
        attention_config: the ``AttentionConfig`` the module was built with.
    """
    if backend_name not in LSE_BACKENDS:
        if backend_name != "VANILLA":
            logger.warning_once(
                "Cosmos3 multiview attention of requests with two or more cameras runs on "
                f"ATen SDPA instead of {backend_name}; only {', '.join(LSE_BACKENDS)} "
                "run it on the configured backend. One-camera requests run the configured "
                "backend.",
                key=("cosmos3_multiview_attention_kernel", backend_name),
            )
        return attention_with_lse
    if attention_config.quant_attention_config is not None:
        recipe = "quantized"
    elif attention_config.sparse_attention_config is not None:
        recipe = "sparse"
    else:
        backend = attn.inner_backend if isinstance(attn, UlyssesAttention) else attn
        return backend_attention_with_lse(backend)
    logger.warning_once(
        "Cosmos3 multiview attention of requests with two or more cameras runs on ATen SDPA "
        f"instead of {backend_name}: its log-sum-exp merge is not validated with a {recipe} "
        "attention recipe. One-camera requests run the configured backend.",
        key=("cosmos3_multiview_attention_kernel", backend_name, recipe),
    )
    return attention_with_lse


def _noop_offload_context(_tower_name: str) -> ContextManager:
    """Default offload context: no staging, used when callers don't offload."""
    return nullcontext()


COSMOS3_EDGE_BACKBONE_TYPE = "cosmos3_edge_nemotron_dense"
COSMOS3_MULTIVIEW_BACKBONE_TYPE = "cosmos3_multiview"

# Multiview checkpoint tensors that are intentionally not loaded, with the reason. Every
# other tensor of a multiview checkpoint must map onto a constructed parameter.
COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS = {
    "lm_head.weight": "text-token head; generation never predicts text tokens",
    "norm.weight": (
        "und final norm; it only feeds lm_head, the generation path reads per-layer und K/V"
    ),
}
# LiDAR projection tensors: loaded strictly when the multiview config declares the LiDAR
# stream, otherwise skipped like the unused keys above.
COSMOS3_MULTIVIEW_LIDAR_PROJECTION_KEYS = {
    "lidar_proj_in.weight": "LiDAR input projection; the config declares no LiDAR stream",
    "lidar_proj_in.bias": "LiDAR input projection; the config declares no LiDAR stream",
    "lidar_proj_out.weight": "LiDAR output projection; the config declares no LiDAR stream",
    "lidar_proj_out.bias": "LiDAR output projection; the config declares no LiDAR stream",
}


def multiview_lidar_token_dim(multiview: Any) -> Optional[int]:
    """Width of one LiDAR token, or ``None`` when the multiview block declares no LiDAR stream.

    The stream is declared by ``multiview.lidar.latent_channels`` together with
    ``multiview.lidar_latent_patch_size_hw``; a token holds that many latent cells of that
    many channels. A block that leaves either field out declares no LiDAR stream.

    Raises:
        ValueError: if both fields are present but the channel count or patch size is invalid.
    """
    if not isinstance(multiview, Mapping):
        return None
    lidar = multiview.get("lidar")
    patch = multiview.get("lidar_latent_patch_size_hw")
    if not isinstance(lidar, Mapping) or lidar.get("latent_channels") is None or patch is None:
        return None
    channels = lidar["latent_channels"]
    values = [channels] + (list(patch) if isinstance(patch, (list, tuple)) else [])
    if len(values) != 3 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values
    ):
        raise ValueError(
            "Cosmos3 multiview config: a LiDAR stream needs a positive integer "
            f"lidar.latent_channels and two positive lidar_latent_patch_size_hw, got "
            f"{channels!r} and {patch!r}."
        )
    return channels * patch[0] * patch[1]


def resolve_rope_axes_dim(pretrained_config) -> list:
    """MRoPE axes: the explicit top-level ``rope_axes_dim`` wins (diffusers
    precedence); the legacy ``rope_scaling["mrope_section"]`` is the fallback.
    Both-declared-but-contradictory, wrong length, or a sum that does not
    cover half the head dim are config errors.
    """
    top_level = getattr(pretrained_config, "rope_axes_dim", None)
    rope_scaling = getattr(pretrained_config, "rope_scaling", None) or {}
    nested = rope_scaling.get("mrope_section")

    if top_level is not None and nested is not None and list(top_level) != list(nested):
        raise ValueError(
            f"Cosmos3 config declares contradictory MRoPE axes: rope_axes_dim="
            f"{list(top_level)} vs rope_scaling.mrope_section={list(nested)}."
        )
    axes = top_level if top_level is not None else nested
    if axes is None:
        raise ValueError(
            "Cosmos3 config declares neither rope_axes_dim nor rope_scaling.mrope_section."
        )
    axes = list(axes)
    half_head_dim = pretrained_config.head_dim // 2
    if len(axes) != 3 or sum(axes) != half_head_dim:
        raise ValueError(
            f"Cosmos3 MRoPE axes {axes} must have 3 entries summing to "
            f"head_dim/2 = {half_head_dim}."
        )
    return axes


@dataclass(frozen=True)
class Cosmos3ArchRecipe:
    """Complete architecture combination selected by ``backbone_type``.

    Module construction derives from the recipe, never from individual config
    flags, so a mixed config cannot half-apply.
    """

    name: str
    gated_mlp: bool
    und_qk_norm: bool
    use_und_k_norm_for_gen: bool
    nemotron_norms: bool
    # Camera-rig checkpoint: builds ``rig_view_embed`` and loads weights strictly.
    multiview: bool = False
    # Attention Q/K norms (und and gen) downcast the normalized activations to
    # bf16 before the weight multiply (``Cosmos3FusedQKRMSNorm``) instead of
    # multiplying by the weight in float32 (``NemotronRMSNorm``).
    qk_norm_downcast_before_weight: bool = False


QWEN3_RECIPE = Cosmos3ArchRecipe(
    name="qwen3",
    gated_mlp=True,
    und_qk_norm=True,
    use_und_k_norm_for_gen=False,
    nemotron_norms=False,
)

NEMOTRON_DENSE_RECIPE = Cosmos3ArchRecipe(
    name="nemotron_dense",
    gated_mlp=False,
    und_qk_norm=False,
    use_und_k_norm_for_gen=True,
    nemotron_norms=True,
)

# Qwen3 trunk (gated SiLU MLP, und QK norms) plus the camera rig.
MULTIVIEW_RECIPE = Cosmos3ArchRecipe(
    name="cosmos3_multiview",
    gated_mlp=True,
    und_qk_norm=True,
    use_und_k_norm_for_gen=False,
    nemotron_norms=False,
    multiview=True,
    qk_norm_downcast_before_weight=True,
)


def backbone_type_heuristic(pretrained_config: SimpleNamespace) -> str | None:
    """Infer Nemotron-dense for the initial Policy-DROID export that omitted the field."""
    if all(
        (
            getattr(pretrained_config, "hidden_act", None) == "relu2",
            getattr(pretrained_config, "qk_norm_for_text", None) is False,
            getattr(pretrained_config, "use_und_k_norm_for_gen", None) is True,
            getattr(pretrained_config, "sound_gen", None) is False,
            getattr(pretrained_config, "attention_bias", None) is False,
            getattr(pretrained_config, "rms_norm_eps", None) == 1e-5,
        )
    ):
        return COSMOS3_EDGE_BACKBONE_TYPE
    return None


def resolve_arch_recipe(pretrained_config: SimpleNamespace) -> Cosmos3ArchRecipe:
    """Select and validate the architecture recipe declared by the config."""
    backbone_type = getattr(pretrained_config, "backbone_type", None)
    if backbone_type is None:
        backbone_type = backbone_type_heuristic(pretrained_config)
        if backbone_type is not None:
            logger.warning(
                f"Cosmos3 config omits backbone_type; inferred {backbone_type!r} "
                "from the config signature."
            )
    if backbone_type is None:
        recipe = QWEN3_RECIPE
        expected_flags = {
            "hidden_act": (None, "silu"),
            "qk_norm_for_text": (None, True),
            "use_und_k_norm_for_gen": (None, False),
        }
    elif backbone_type == COSMOS3_EDGE_BACKBONE_TYPE:
        recipe = NEMOTRON_DENSE_RECIPE
        expected_flags = {
            "hidden_act": ("relu2",),
            "qk_norm_for_text": (False,),
            "use_und_k_norm_for_gen": (True,),
            "sound_gen": (False,),
            "attention_bias": (False,),
            "rms_norm_eps": (1e-5,),
        }
    elif backbone_type == COSMOS3_MULTIVIEW_BACKBONE_TYPE:
        recipe = MULTIVIEW_RECIPE
        expected_flags = {
            "hidden_act": ("silu",),
            "qk_norm_for_text": (True,),
            "use_und_k_norm_for_gen": (False,),
            "sound_gen": (False,),
            "action_gen": (False,),
            "attention_bias": (False,),
        }
    else:
        raise ValueError(
            f"Unsupported Cosmos3 transformer backbone_type={backbone_type!r}; "
            f"supported: absent (Qwen3 family), {COSMOS3_EDGE_BACKBONE_TYPE!r} or "
            f"{COSMOS3_MULTIVIEW_BACKBONE_TYPE!r}."
        )

    for key, allowed in expected_flags.items():
        actual = getattr(pretrained_config, key, None)
        if actual not in allowed:
            raise ValueError(
                f"Cosmos3 config contradicts the {recipe.name!r} recipe: "
                f"{key}={actual!r}, expected one of {allowed}."
            )

    # Latent-geometry invariants are validated for the Edge and multiview recipes:
    # every published checkpoint of those families declares 48/2, so a different
    # value means a wrong or corrupt config. The qwen3 recipe is left unchecked
    # because long-standing reduced-dimension test fixtures build it with tiny
    # latent channels; real qwen3 checkpoints are protected by weight-shape checks.
    if recipe is NEMOTRON_DENSE_RECIPE or recipe is MULTIVIEW_RECIPE:
        invariants = {"latent_channel": 48, "latent_patch_size": 2}
        family = "Edge" if recipe is NEMOTRON_DENSE_RECIPE else repr(recipe.name)
        for key, expected in invariants.items():
            actual = getattr(pretrained_config, key, None)
            if actual != expected:
                raise ValueError(
                    f"Unsupported Cosmos3 {family} transformer config: {key}={actual!r}, "
                    f"expected {expected}."
                )

    # A declared patch_latent_dim must agree with the latent geometry it is
    # derived from (the transformer recomputes it and would silently ignore an
    # inconsistent declaration).
    declared_patch_dim = getattr(pretrained_config, "patch_latent_dim", None)
    latent_channel = getattr(pretrained_config, "latent_channel", None)
    latent_patch_size = getattr(pretrained_config, "latent_patch_size", None)
    if None not in (declared_patch_dim, latent_channel, latent_patch_size):
        expected_patch_dim = (latent_patch_size**2) * latent_channel
        if declared_patch_dim != expected_patch_dim:
            raise ValueError(
                f"Inconsistent Cosmos3 transformer config: patch_latent_dim="
                f"{declared_patch_dim}, but latent_patch_size**2 * latent_channel = "
                f"{expected_patch_dim}."
            )

    return recipe


class Qwen3VLTextRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """
        Qwen3VLTextRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.dtype = dtype

    def post_load_weights(self):
        self.weight.data = self.weight.data.to(self.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        output = self.weight * hidden_states.to(input_dtype)
        return output

    def fused(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The norm of ``[N, D]`` rows as one kernel: a new tensor. The causal Sim
        forward's norm; a recipe whose norm the fused kernels do not compute overrides
        this and ``fused_add_``."""
        return torch.ops.trtllm.flashinfer_rmsnorm(
            hidden_states, self.weight, self.variance_epsilon
        )

    def fused_add_(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> None:
        """One kernel over ``[N, D]`` rows, in place: ``residual += hidden_states``, then
        ``hidden_states`` becomes the norm of that sum."""
        torch.ops.trtllm.flashinfer_fused_add_rmsnorm(
            hidden_states, residual, self.weight, self.variance_epsilon
        )


class NemotronRMSNorm(Qwen3VLTextRMSNorm):
    """RMSNorm with the weight multiply in float32 before downcast.

    ``F.rms_norm`` is bit-exact to this flavor for bf16 inputs, unlike the
    parent's post-downcast bf16 weight multiply.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states, (hidden_states.shape[-1],), self.weight, self.variance_epsilon
        )


class Cosmos3FusedQKRMSNorm(Qwen3VLTextRMSNorm):
    """``Qwen3VLTextRMSNorm`` rounding points in one fused kernel for CUDA bf16 inputs.

    Runs ``trtllm::cosmos3_qk_rms_norm`` (reads strided Q/K views in place) when the
    operands are supported and no autograd graph is needed; otherwise falls back to the
    parent's op-for-op forward. For supported operands the kernel output is bitwise equal
    to the parent's on CUDA because it matches torch's CUDA mean-reduction order for a
    128-wide stride-1 row, an ATen implementation detail guarded by the GPU unit tests
    of ``tensorrt_llm/_torch/visual_gen/kernels/fused_qk_norm.py``.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        needs_grad = torch.is_grad_enabled() and (
            hidden_states.requires_grad or self.weight.requires_grad
        )
        if not needs_grad and cosmos3_qk_rms_norm_supported(hidden_states, self.weight):
            return cosmos3_qk_rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return super().forward(hidden_states)


def _attention_qk_norm_cls(recipe: Cosmos3ArchRecipe) -> type[Qwen3VLTextRMSNorm]:
    return Cosmos3FusedQKRMSNorm if recipe.qk_norm_downcast_before_weight else NemotronRMSNorm


@dataclass
class TransformerOutput:
    """Velocity predictions from Cosmos3VFMTransformer.forward()."""

    video: torch.Tensor
    """[B, C, T, H, W] video (or image when T=1) velocity prediction."""

    image: torch.Tensor
    """[B, C, 1, H, W] alias of video for image generation (same tensor)."""

    audio: Optional[torch.Tensor] = None
    """[B, audio_dim, T_audio] audio velocity prediction, or None."""

    action: Optional[torch.Tensor] = None
    """[B, T_action, action_dim] action velocity prediction, or None."""

    lidar: Optional[torch.Tensor] = None
    """[B, C, S, h, w] velocity prediction of the LiDAR target item, or None."""


def compute_mrope_position_ids_text(
    num_tokens: int,
    temporal_offset: int,
) -> tuple[torch.Tensor, int]:
    """Generate 3D mRoPE position IDs for text tokens.

    Text tokens: all three axes (T, H, W) share the same monotonically
    increasing position IDs: (0,0,0), (1,1,1), (2,2,2), ...

    Returns:
        (position_ids [3, num_tokens], next_temporal_offset)
    """
    ids = torch.arange(num_tokens, dtype=torch.long) + temporal_offset
    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()
    return mrope_ids, temporal_offset + num_tokens


def compute_mrope_position_ids_vision(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    enable_fps_modulation: bool = False,
    start_frame_offset: int = 0,
    base_temporal_compression_factor: int | None = None,
    temporal_position_period: int | None = None,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for vision tokens.

    Creates a (T, H, W) position grid. Spatial indices reset to 0
    per vision segment (Qwen3VL-style, reset_spatial_indices=True).
    Flattened in T-major order.

    ``temporal_position_period`` wraps the latent frame index before it becomes a
    position: a camera-major multiview grid of ``V`` cameras passes its frames per
    camera, so every camera's frames take the same temporal positions.

    When ``enable_fps_modulation`` is ``True``, temporal positions are scaled
    to reflect real time so that videos at different frame rates get comparable
    temporal embeddings.

    ``base_temporal_compression_factor`` sets the temporal grid the scaled
    positions land on, and defaults to ``temporal_compression_factor``.  Action
    tokens run at frame rate (``temporal_compression_factor=1``) but must share
    the vision latent-frame grid, so they pass the vision VAE factor here.

    Returns:
        (position_ids [3, grid_t * grid_h * grid_w], next_temporal_offset)
    """
    if base_temporal_compression_factor is None:
        base_temporal_compression_factor = temporal_compression_factor
    if temporal_position_period is not None and temporal_position_period <= 0:
        raise ValueError(
            f"temporal_position_period must be positive, got {temporal_position_period}."
        )

    if enable_fps_modulation and fps is not None:
        tps = fps / temporal_compression_factor
        base_tps = base_fps / base_temporal_compression_factor
        frame_indices = torch.arange(grid_t, dtype=torch.float32)
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            ((frame_indices + start_frame_offset) / tps * base_tps + temporal_offset)
            .view(-1, 1)
            .expand(-1, grid_h * grid_w)
            .flatten()
        )
    else:
        frame_indices = torch.arange(grid_t, dtype=torch.long)
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            frame_indices.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            + int(temporal_offset)
            + start_frame_offset
        )

    h_index = (
        torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    )
    w_index = (
        torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
    )

    if enable_fps_modulation:
        mrope_ids = torch.stack(
            [t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0
        )
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)

    next_offset = math.ceil(mrope_ids.max().item()) + 1
    return mrope_ids, next_offset


def compute_mrope_position_ids_action(
    grid_t: int,
    temporal_offset: int | float,
    action_fps: float | None,
    base_fps: float = 24.0,
    base_temporal_compression_factor: int = 4,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 1,
) -> tuple[torch.Tensor, int | float]:
    """Generate mRoPE IDs for action tokens as a frame-rate (T, 1, 1) grid.

    Action tokens are uncompressed in time, so they advance one source frame per
    token while vision latent frames advance ``base_temporal_compression_factor``
    source frames.  Scaling against the vision base rate keeps both streams on
    one shared timeline.
    """
    return compute_mrope_position_ids_vision(
        grid_t=grid_t,
        grid_h=1,
        grid_w=1,
        temporal_offset=temporal_offset,
        fps=action_fps,
        base_fps=base_fps,
        temporal_compression_factor=1,
        enable_fps_modulation=enable_fps_modulation,
        start_frame_offset=start_frame_offset,
        base_temporal_compression_factor=base_temporal_compression_factor,
    )


def sim_rotary_positions(
    packing: FramePacking,
    *,
    first_frame: int,
    grid_h: int,
    grid_w: int,
    text_len: int,
    temporal_modality_margin: int,
    fps: float,
    action_fps: float,
    base_fps: float,
    temporal_compression_factor: int,
    enable_fps_modulation: bool,
) -> torch.Tensor:
    """3-D rotary position ids ``[3, packing.num_tokens]`` of a Sim chunk starting at
    latent frame ``first_frame``, in the packed token order.

    Time positions count from the start of the rollout: the chunk takes the positions
    its frames would have in one long clip, so evicting history renumbers nothing. The
    prompt keeps its own positions before them; its tokens are read from the K/V cache
    and are not part of the chunk.

    Both streams start at ``text_len + margin`` and keep their own clock:

    - the vision tokens of latent frame ``f`` sit at ``f * base_fps / fps`` with FPS
      modulation, at ``f`` without;
    - action row ``j`` (of ``A``) of frame ``f`` stands for source frame
      ``s = f * tcf - (A - 1) + j``, the rows that lead into ``f``, and sits at
      ``s * base_fps / (tcf * action_fps)`` with FPS modulation, at ``s`` without
      (``tcf`` is ``temporal_compression_factor``).

    With FPS modulation, ``fps == action_fps`` and ``A == tcf``, frame ``f``'s last row
    lands on its vision time, as the bidirectional model's actions for frames ``1 ..``
    do with ``action_start_frame_offset = 1``. Frame 0's rows are the null action and
    all sit at frame 0's vision time.
    """
    if grid_h * grid_w != packing.vision_tokens:
        raise ValueError(
            f"grid {grid_h}x{grid_w} has {grid_h * grid_w} tokens, packing expects "
            f"{packing.vision_tokens}"
        )
    n, a = packing.num_frames, packing.action_tokens
    if a != temporal_compression_factor:
        raise ValueError(
            f"{a} action rows per latent frame with a temporal compression of "
            f"{temporal_compression_factor}: a row stands for one source frame, so the two "
            "must be equal"
        )
    # The prompt's text positions run 0 .. text_len - 1 on every axis.
    media_offset = text_len + temporal_modality_margin
    vision, _ = compute_mrope_position_ids_vision(
        n,
        grid_h,
        grid_w,
        temporal_offset=media_offset,
        fps=fps,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
        start_frame_offset=first_frame,
    )
    # Action rows run at frame rate: row j of frame f is source frame
    # f*tcf - (tcf - 1 - j), i.e. the tcf rows that lead into f.
    action, _ = compute_mrope_position_ids_action(
        n * a,
        temporal_offset=media_offset,
        action_fps=action_fps,
        base_fps=base_fps,
        base_temporal_compression_factor=temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
        start_frame_offset=first_frame * temporal_compression_factor - (a - 1),
    )
    dtype = torch.promote_types(vision.dtype, action.dtype)
    action = action.to(dtype).view(3, n, a)
    vision = vision.to(dtype).view(3, n, packing.vision_tokens)
    if first_frame == 0:
        # Frame 0 has no action before it: its rows are the null action, which the
        # reference places at frame 0's own time rather than leading into it.
        action[0, 0] = vision[0, 0, 0]
    per_frame = torch.cat([action, vision], dim=2)
    return per_frame.reshape(3, packing.num_tokens)


def compute_mrope_position_ids_lidar(
    num_sweeps: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    lidar_fps: float,
    base_fps: float,
    temporal_compression_factor: int,
    base_temporal_compression_factor: int,
    enable_fps_modulation: bool,
    num_items: int = 1,
) -> torch.Tensor:
    """mRoPE IDs ``[3, num_items * num_sweeps * grid_h * grid_w]`` of a joint sample's LiDAR items.

    Every LiDAR item starts at the vision start offset ``temporal_offset`` (the camera items'
    offset), so all items take the same positions. A sweep's temporal position is its latent
    index scaled from the LiDAR clock (``lidar_fps / temporal_compression_factor`` latent
    sweeps per second) onto the camera latent clock (``base_fps /
    base_temporal_compression_factor``); rows and columns restart at 0 per item.
    """
    if num_items < 1:
        raise ValueError(f"num_items must be positive, got {num_items}.")
    position_ids, _ = compute_mrope_position_ids_vision(
        grid_t=num_sweeps,
        grid_h=grid_h,
        grid_w=grid_w,
        temporal_offset=temporal_offset,
        fps=lidar_fps,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
        base_temporal_compression_factor=base_temporal_compression_factor,
    )
    return torch.cat([position_ids] * num_items, dim=1)


class DomainAwareLinear(nn.Module):
    """Linear projection with one weight/bias pair per action embodiment domain."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_domains: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.num_domains = int(num_domains)
        self.dtype = dtype
        self.fc = nn.Embedding(self.num_domains, self.output_size * self.input_size, dtype=dtype)
        self.bias = nn.Embedding(self.num_domains, self.output_size, dtype=dtype)

    def post_load_weights(self) -> None:
        self.fc.to(self.dtype)
        self.bias.to(self.dtype)

    def validate_domain_ids(self, domain_id: torch.Tensor) -> None:
        """Range-check the ids. Reads a device tensor, so call once per request.

        Out-of-range ids index ``nn.Embedding`` out of bounds, which on GPU is a
        device-side assert with no useful message; this turns it into a real
        error. Kept out of forward() because the ``if`` on a device predicate is
        a blocking sync, and forward() runs twice on every denoise step.
        """
        if torch.any((domain_id < 0) | (domain_id >= self.num_domains)):
            raise ValueError(
                f"Cosmos3 action domain_id must be in [0, {self.num_domains}), "
                f"got {domain_id.tolist()}."
            )

    def project_domain(
        self, x: torch.Tensor, domain: int, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``x`` ``[N, input_size]`` through the weight and bias of one domain, read in
        place from the tables. ``domain`` is a host integer; a value outside
        ``[0, num_domains)`` raises ``ValueError``. Returns ``[N, output_size]``,
        written into ``out`` when given, which needs autograd off."""
        if not 0 <= domain < self.num_domains:
            raise ValueError(
                f"Cosmos3 action domain_id must be in [0, {self.num_domains}), got {domain}."
            )
        weight = self.fc.weight[domain].view(self.input_size, self.output_size)
        out = torch.mm(x, weight, out=out)
        return out.add_(self.bias.weight[domain])

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        if domain_id.ndim == 0:
            domain_id = domain_id.unsqueeze(0)
        domain_id = domain_id.to(device=x.device, dtype=torch.long).reshape(-1)
        if x.shape[0] != domain_id.shape[0]:
            raise ValueError(
                "Cosmos3 action domain_id batch size must match action batch: "
                f"tokens={x.shape[0]}, domain_id={domain_id.shape[0]}."
            )

        weight = self.fc(domain_id).view(domain_id.shape[0], self.input_size, self.output_size)
        bias = self.bias(domain_id).view(domain_id.shape[0], self.output_size)
        if x.ndim == 2:
            return torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        if x.ndim == 3:
            return torch.bmm(x, weight) + bias.unsqueeze(1)
        raise ValueError(
            f"Cosmos3 DomainAwareLinear expected rank-2 or rank-3 input, got {tuple(x.shape)}."
        )


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(
        self,
        hidden_size,
        frequency_embedding_size=256,
        max_period=10000,
        target_dtype=torch.bfloat16,
    ):
        super().__init__()
        self.mlp = TimestepEmbedding(
            in_channels=frequency_embedding_size, time_embed_dim=hidden_size, act_fn="silu"
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size

        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=target_dtype) / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def _init_weights(self):
        std = 1.0 / math.sqrt(self.frequency_embedding_size)
        torch.nn.init.trunc_normal_(self.mlp.linear_1.weight, std=std, a=-3 * std, b=3 * std)

        std = 1.0 / math.sqrt(self.hidden_size)
        torch.nn.init.trunc_normal_(self.mlp.linear_2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, t):
        # use .float() here if acc loss
        args = t[:, None] * self.freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        t_emb = self.mlp(t_freq)
        return t_emb


def qwen3_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Qwen3/Llama-style rotate_half: split first/second half of head_dim."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def qwen3_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-style RoPE: (x * cos) + (rotate_half(x) * sin).

    Args:
        q: [B, S, H, D]
        k: [B, S, H_kv, D]
        cos: [1, S, 1, D] or broadcastable
        sin: [1, S, 1, D] or broadcastable
    """
    q_embed = (q * cos) + (qwen3_rotate_half(q) * sin)
    k_embed = (k * cos) + (qwen3_rotate_half(k) * sin)
    return q_embed, k_embed


class Cosmos3CausalAttention(Attention):
    """Understanding pathway: causal self-attention on text tokens.

    Inherits from Attention for projections (SEPARATE_QKV), per-head QK norms,
    and backend. Overrides forward to:
    - Reshape to 4D before QK norm (per-head)
    - Apply Qwen3-style RoPE (rotate_half, not interleaved)
    - Pass causal mask to backend
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        model_config: DiffusionModelConfig,
        recipe: Cosmos3ArchRecipe,
        layer_idx: int = 0,
        module_name: Optional[str] = None,
    ):
        super().__init__(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qkv_mode=QKVMode.SEPARATE_QKV,
            separate_qkv_is_self_attention=True,
            qk_norm=False,
            qk_norm_mode="per_head",
            bias=False,
            config=model_config,
            layer_idx=layer_idx,
            module_name=module_name,
            enable_sequence_parallel=False,
        )
        # Q/K norm rounding is selected by the recipe (see
        # ``qk_norm_downcast_before_weight``); ``k_norm_und_for_gen`` always
        # multiplies by its weight in float32.
        eps = model_config.pretrained_config.rms_norm_eps
        if recipe.und_qk_norm:
            qk_norm_cls = _attention_qk_norm_cls(recipe)
            self.norm_q = qk_norm_cls(hidden_size=head_dim, eps=eps, dtype=torch.bfloat16)
            self.norm_k = qk_norm_cls(hidden_size=head_dim, eps=eps, dtype=torch.bfloat16)
        else:
            self.norm_q = None
            self.norm_k = None
        if recipe.use_und_k_norm_for_gen:
            self.k_norm_und_for_gen = NemotronRMSNorm(
                hidden_size=head_dim, eps=eps, dtype=torch.bfloat16
            )
        else:
            self.k_norm_und_for_gen = None

    def apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-head RMSNorm on 4D tensors [B, S, H, D]."""
        if self.norm_q is None:
            return q, k
        return self.norm_q(q), self.norm_k(k)

    def forward_with_kv(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        timestep=None,
    ) -> torch.Tensor:
        batch_size, seq_len = hidden_states.shape[:2]

        q, k, v = self.get_qkv(hidden_states)

        q = q.view(batch_size, seq_len, self.local_num_attention_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.local_num_key_value_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.local_num_key_value_heads, self.head_dim)

        # The gen tower consumes a separately normed view of the raw und keys;
        # the und self-attention below must not see that norm.
        k_for_gen = None
        if self.k_norm_und_for_gen is not None:
            k_for_gen = self.k_norm_und_for_gen(k)

        q, k = self.apply_qk_norm(q, k)
        q, k = qwen3_apply_rotary_pos_emb(q, k, freqs_cos, freqs_sin)

        if k_for_gen is not None:
            _, k_for_gen = qwen3_apply_rotary_pos_emb(q, k_for_gen, freqs_cos, freqs_sin)
        else:
            k_for_gen = k

        out = self._attn_impl(
            q,
            k,
            v,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            timestep=timestep,
        )

        return self.to_out[0](out), k_for_gen, v

    def forward(self):
        raise NotImplementedError(
            "forward method not implemented for Cosmos3CausalAttention. Use forward_with_kv instead."
        )


class Cosmos3CrossAttention(Attention):
    """Generation pathway: full attention where visual Q attends to all K/V.

    Inherits from Attention for gen-pathway projections, per-head QK norms,
    and backend. Overrides forward to:
    - Accept pre-computed und K/V for concatenation
    - Reshape to 4D before QK norm (per-head)
    - Apply Qwen3-style RoPE
    - Full (non-causal) attention with Q_gen attending to [K_und, K_gen]
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        model_config: DiffusionModelConfig,
        recipe: Cosmos3ArchRecipe,
        layer_idx: int = 0,
        module_name: Optional[str] = None,
    ):
        original_backend = model_config.attention.backend
        # The Sim path runs this attention over the K/V cache and keeps whatever
        # backend the config asks for; the bidirectional path needs one that keeps
        # padded cross-attention semantics.
        is_sim = getattr(model_config.pretrained_config, SIM_CONFIG_KEY, None) is not None
        resolved_backend = (
            original_backend
            if is_sim
            else _resolve_cosmos3_cross_attention_backend(
                original_backend,
                model_config.visual_gen_mapping,
                model_config.attention.quant_attention_config,
            )
        )
        if resolved_backend != original_backend:
            model_config.attention.backend = resolved_backend
            # Warn once per (module class, requested, resolved) triple so the
            # fallback is visible without per-module-instance log spam.
            logger.warning_once(
                f"{type(self).__name__}: requested attention backend {original_backend} "
                f"is not supported for Cosmos3 cross-attention; "
                f"falling back to {resolved_backend}.",
                key=(type(self).__name__, original_backend, resolved_backend),
            )

        static_fp8 = uses_static_fp8(model_config)

        try:
            super().__init__(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                qkv_mode=QKVMode.SEPARATE_QKV if static_fp8 else QKVMode.FUSE_QKV,
                # Q, K and V project the generated tokens; forward prepends the text K/V afterwards
                separate_qkv_is_self_attention=True,
                # Bidirectional generation prepends the understanding K/V after projection.
                fused_qkv_is_cross_attention=not is_sim,
                qk_norm=False,
                qk_norm_mode="per_head",
                bias=False,
                config=model_config,
                layer_idx=layer_idx,
                module_name=module_name,
                enable_sequence_parallel=True,
                cross_attention_layer=True,
            )
        finally:
            model_config.attention.backend = original_backend
        vgm = model_config.visual_gen_mapping
        self._sequence_parallel = vgm is not None and vgm.seq_size > 1
        self._visual_gen_mapping = vgm
        self._multiview_attend = (
            multiview_attention_kernel(self.attn_backend, self.attn, model_config.attention)
            if recipe.multiview
            else attention_with_lse
        )

        # Q/K norm rounding is selected by the recipe (see
        # ``qk_norm_downcast_before_weight``).
        eps = model_config.pretrained_config.rms_norm_eps
        qk_norm_cls = _attention_qk_norm_cls(recipe)
        self.norm_q = qk_norm_cls(hidden_size=head_dim, eps=eps, dtype=torch.bfloat16)
        self.norm_k = qk_norm_cls(hidden_size=head_dim, eps=eps, dtype=torch.bfloat16)
        # For the fused norm+RoPE kernel: these norms' eps, and rotate-half RoPE.
        self.eps = eps
        self.interleave = False
        # trtllm-gen serves this attention on the causal path only.
        self._runs_on_trtllm = isinstance(self.attn, TrtllmAttention) or isinstance(
            getattr(self.attn, "inner_backend", None), TrtllmAttention
        )

    def apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-head RMSNorm on 4D tensors [B, S, H, D]."""
        return self.norm_q(q), self.norm_k(k)

    def _multiview_ulysses_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        plan: Cosmos3MultiviewAttentionPlan,
        kv_destination: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Ulysses multiview attention: ``[1, S/P, H, D]`` local tokens -> ``[1, S/P, H*D]``.

        The sequence all-to-all gives every rank all tokens of its block of heads; the
        unchanged multiview attention runs there on the real tokens with the rank's slice of
        the caption K/V (replicated, or a causal rollout's memory that holds only the rank's
        heads), and the inverse all-to-all returns the local tokens.
        The sequence group is the Ulysses group (``validate_multiview_parallelism``).
        With ``kv_destination`` (the rank's ``[1, S_gen, H_kv / P, D]`` rows of a causal
        rollout's memory), the rank writes the keys and values of its block of heads.
        """
        group = self._visual_gen_mapping.ulysses_group
        q, k, v = (
            all_to_all_4d(x.contiguous(), scatter_dim=2, gather_dim=1, process_group=group)
            for x in (q, k, v)
        )
        out = multiview_attention_local_heads(
            q,
            k,
            v,
            k_und,
            v_und,
            plan,
            # The head block all_to_all_4d delivered: the rank within the process group.
            rank=torch.distributed.get_rank(group=group),
            world_size=torch.distributed.get_world_size(group=group),
            attend=self._multiview_attend,
        )
        if kv_destination is not None:
            # After the attention: the destination may lie inside the k_und/v_und buffer.
            num_gen = plan.num_gen_tokens
            k_destination, v_destination = kv_destination
            k_destination.copy_(k[:, :num_gen])
            v_destination.copy_(v[:, :num_gen])
        out = all_to_all_4d(out, scatter_dim=1, gather_dim=2, process_group=group)
        return out.flatten(-2)

    def _forward_with_text_prefixes(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        real_text_lens: list[int],
        timestep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run the unsharded batch with each sample's exact text prefix."""
        if len(real_text_lens) != q.shape[0]:
            raise ValueError(
                f"Expected {q.shape[0]} Cosmos3 text lengths, got {len(real_text_lens)}."
            )
        text_lens = [int(length) for length in real_text_lens]
        if any(not 0 <= length <= k_und.shape[1] for length in text_lens):
            raise ValueError(
                f"Cosmos3 text lengths must be in [0, {k_und.shape[1]}], got {text_lens}."
            )

        if all(length == text_lens[0] for length in text_lens):
            text_len = text_lens[0]
            return self._attn_impl(
                q,
                torch.cat([k_und[:, :text_len], k], dim=1),
                torch.cat([v_und[:, :text_len], v], dim=1),
                attention_mask=PredefinedAttentionMask.FULL,
                timestep=timestep,
            )

        outputs = []
        for batch_idx, text_len in enumerate(text_lens):
            timestep_batch = (
                timestep[batch_idx : batch_idx + 1]
                if torch.is_tensor(timestep)
                and timestep.ndim > 0
                and timestep.shape[0] == q.shape[0]
                else timestep
            )
            outputs.append(
                self._attn_impl(
                    q[batch_idx : batch_idx + 1],
                    torch.cat(
                        [
                            k_und[batch_idx : batch_idx + 1, :text_len],
                            k[batch_idx : batch_idx + 1],
                        ],
                        dim=1,
                    ),
                    torch.cat(
                        [
                            v_und[batch_idx : batch_idx + 1, :text_len],
                            v[batch_idx : batch_idx + 1],
                        ],
                        dim=1,
                    ),
                    attention_mask=PredefinedAttentionMask.FULL,
                    timestep=timestep_batch,
                )
            )
        return torch.cat(outputs, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        timestep=None,
        real_text_lens: Optional[torch.Tensor | list[int]] = None,
        global_generated_seq_len: Optional[int] = None,
        multiview_plan: Optional[Cosmos3MultiviewAttentionPlan] = None,
        kv_destination: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, S_gen, hidden_size] visual tokens
            k_und: [B, S_und, H_kv, D] pre-computed und keys (post-norm, post-RoPE)
            v_und: [B, S_und, H_kv, D] pre-computed und values
            freqs_cos: [B, S_gen, 1, D] cosine part of RoPE
            freqs_sin: [B, S_gen, 1, D] sine part of RoPE
            multiview_plan: multi-camera samples only: the decomposed attention plan. Then
                ``k_und``/``v_und`` are ``[1, N_captions, H_kv, D]``, every camera's caption
                in camera order, and each query reads only the keys the plan gives it.
            kv_destination: multi-camera causal rollouts only: ``[1, S_gen, H_kv, D]`` key and
                value buffers that receive this layer's generation keys (normed, rotated) and
                values after the attention has read ``k_und``/``v_und``.

        Returns:
            [B, S_gen, hidden_size] cross-attention output
        """
        batch_size, seq_len_gen = hidden_states.shape[:2]
        if self._runs_on_trtllm:
            raise NotImplementedError(
                "Cosmos3 bidirectional cross-attention does not run on the TRTLLM backend; "
                "a Sim checkpoint keeps it for the causal path (forward_causal) only."
            )

        q, k, v = self.get_qkv(hidden_states)

        q = q.view(batch_size, seq_len_gen, self.local_num_attention_heads, self.head_dim)
        k = k.view(batch_size, seq_len_gen, self.local_num_key_value_heads, self.head_dim)
        v = v.view(batch_size, seq_len_gen, self.local_num_key_value_heads, self.head_dim)

        q, k = self.apply_qk_norm(q, k)
        q, k = qwen3_apply_rotary_pos_emb(q, k, freqs_cos, freqs_sin)

        if multiview_plan is not None:
            # The passes are merged by log-sum-exp, so they run on the LSE-returning kernel
            # chosen at construction (multiview_attention_kernel).
            if self._sequence_parallel:
                out = self._multiview_ulysses_attention(
                    q, k, v, k_und, v_und, multiview_plan, kv_destination
                )
            else:
                out = multiview_attention(
                    q, k, v, k_und, v_und, multiview_plan, self._multiview_attend
                )
                if kv_destination is not None:
                    # After the attention: the destination may lie inside the k_und/v_und buffer.
                    k_destination, v_destination = kv_destination
                    k_destination.copy_(k)
                    v_destination.copy_(v)
            return self.to_out[0](out)
        if kv_destination is not None:
            raise ValueError("Cosmos3 kv_destination requires a multiview attention plan.")

        if self._sequence_parallel:
            if global_generated_seq_len is None:
                raise ValueError(
                    "Sequence-parallel Cosmos3 cross-attention requires the generated "
                    "sequence length."
                )
            out = self._attn_impl(
                q,
                k,
                v,
                attention_mask=PredefinedAttentionMask.FULL,
                timestep=timestep,
                replicated_k=k_und,
                replicated_v=v_und,
                replicated_k_lengths=real_text_lens,
                global_generated_seq_len=global_generated_seq_len,
            )
        elif real_text_lens is not None and batch_size > 1:
            out = self._forward_with_text_prefixes(
                q,
                k,
                v,
                k_und,
                v_und,
                real_text_lens,
                timestep,
            )
        else:
            k_all = torch.cat([k_und, k], dim=1).contiguous()
            v_all = torch.cat([v_und, v], dim=1).contiguous()

            out = self._attn_impl(
                q,
                k_all,
                v_all,
                attention_mask=PredefinedAttentionMask.FULL,
                timestep=timestep,
            )

        return self.to_out[0](out)

    def attend_causal(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        *,
        kv: ForwardPlan,
        null_action_rows: Optional[Tuple[FramePacking, int]] = None,
    ) -> torch.Tensor:
        """Attention over the K/V cache: the prompt and the history are read from it,
        the chunk's own K/V are written to it. ``hidden_states`` is ``[1, S_rows, D]``,
        this rank's shard with padding under sequence parallelism; ``kv`` carries the
        chunk's real token count and its causal blocks. ``null_action_rows``, the
        chunk's packing and the chunk token ``hidden_states`` starts at, says the
        chunk's action rows are the null action: they keep their keys and attend, and
        their values are zero, for this attention and in the cache. Returns the
        attention output before the output projection."""
        qkv = self.qkv_proj(hidden_states)  # [1, rows, (H + 2 H_kv) * D]
        # One kernel: per-head RMSNorm of Q and K and rotate-half RoPE, in place.
        self.apply_packed_qk_norm_rope(qkv, freqs_cos, freqs_sin)
        if null_action_rows is not None:
            packing, first = null_action_rows
            packing.zero_action_rows(qkv, first, slice(qkv.shape[-1] - self.local_kv_dim, None))
        # Views of the one projection output: a backend that takes packed QKV
        # (trtllm-gen) recognizes them and reads that buffer as it is.
        q, k, v = qkv.split([self.local_q_dim, self.local_kv_dim, self.local_kv_dim], dim=-1)
        return self._attn_impl(q, k, v, attention_mask=PredefinedAttentionMask.FULL, kv=kv)

    def forward_causal(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        *,
        kv: ForwardPlan,
        null_action_rows: Optional[Tuple[FramePacking, int]] = None,
    ) -> torch.Tensor:
        """``attend_causal`` through the output projection."""
        return self.to_out[0](
            self.attend_causal(
                hidden_states, freqs_cos, freqs_sin, kv=kv, null_action_rows=null_action_rows
            )
        )


def _build_cosmos3_mlp(
    model_config: DiffusionModelConfig, recipe: Cosmos3ArchRecipe, layer_idx: int
) -> nn.Module:
    hidden_size = model_config.pretrained_config.hidden_size
    intermediate_size = model_config.pretrained_config.intermediate_size
    if recipe.gated_mlp:
        return GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bias=False,
            dtype=torch.bfloat16,
            config=model_config,
            layer_idx=layer_idx,
            reduce_output=model_config.mapping.tp_size > 1,
            split_gate_up=uses_static_fp8(model_config),
        )
    return MLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        bias=False,
        activation=relu2,
        dtype=torch.bfloat16,
        config=model_config,
        layer_idx=layer_idx,
        reduce_output=model_config.mapping.tp_size > 1,
    )


def _layer_norm_cls(recipe: Cosmos3ArchRecipe):
    return NemotronRMSNorm if recipe.nemotron_norms else Qwen3VLTextRMSNorm


class Cosmos3UndDecoderLayer(nn.Module):
    """Understanding pathway decoder layer: causal self-attention + MLP."""

    def __init__(
        self, model_config: DiffusionModelConfig, layer_idx: int, recipe: Cosmos3ArchRecipe
    ):
        super().__init__()
        self.layer_idx = layer_idx
        hidden_size = model_config.pretrained_config.hidden_size

        self.self_attn = Cosmos3CausalAttention(
            hidden_size=hidden_size,
            num_attention_heads=model_config.pretrained_config.num_attention_heads,
            num_key_value_heads=model_config.pretrained_config.num_key_value_heads,
            head_dim=model_config.pretrained_config.head_dim,
            model_config=model_config,
            recipe=recipe,
            layer_idx=layer_idx,
            module_name=f"layers.{layer_idx}.self_attn",
        )
        norm_cls = _layer_norm_cls(recipe)
        self.input_layernorm = norm_cls(
            hidden_size=hidden_size,
            eps=model_config.pretrained_config.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.post_attention_layernorm = norm_cls(
            hidden_size=hidden_size,
            eps=model_config.pretrained_config.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.mlp = _build_cosmos3_mlp(model_config, recipe, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs: Tuple[torch.Tensor, torch.Tensor],
        timestep=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            (hidden_states, K, V) where K/V are post-QKnorm, post-RoPE
            for consumption by the GEN cross-attention.
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        cos, sin = freqs
        attn_out, k, v = self.self_attn.forward_with_kv(
            hidden_states,
            cos,
            sin,
            timestep=timestep,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        B, S, D = hidden_states.shape
        hidden_states = self.mlp(hidden_states.view(-1, D)).view(B, S, D)
        hidden_states = residual + hidden_states

        return hidden_states, k, v


class Cosmos3GenDecoderLayer(nn.Module):
    """Generation pathway decoder layer: cross-attention (to UND K/V) + MLP."""

    def __init__(
        self, model_config: DiffusionModelConfig, layer_idx: int, recipe: Cosmos3ArchRecipe
    ):
        super().__init__()
        self.layer_idx = layer_idx
        hidden_size = model_config.pretrained_config.hidden_size

        self.cross_attention = Cosmos3CrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=model_config.pretrained_config.num_attention_heads,
            num_key_value_heads=model_config.pretrained_config.num_key_value_heads,
            head_dim=model_config.pretrained_config.head_dim,
            model_config=model_config,
            recipe=recipe,
            layer_idx=layer_idx,
            module_name=f"layers.{layer_idx}.cross_attention",
        )
        norm_cls = _layer_norm_cls(recipe)
        self.input_layernorm = norm_cls(
            hidden_size=hidden_size,
            eps=model_config.pretrained_config.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.post_attention_layernorm = norm_cls(
            hidden_size=hidden_size,
            eps=model_config.pretrained_config.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.mlp = _build_cosmos3_mlp(model_config, recipe, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs: Tuple[torch.Tensor, torch.Tensor],
        timestep=None,
        real_text_lens: Optional[torch.Tensor | list[int]] = None,
        global_generated_seq_len: Optional[int] = None,
        multiview_plan: Optional[Cosmos3MultiviewAttentionPlan] = None,
        kv_destination: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        cos, sin = freqs
        hidden_states = self.cross_attention(
            hidden_states,
            k_und=k_und,
            v_und=v_und,
            freqs_cos=cos,
            freqs_sin=sin,
            timestep=timestep,
            real_text_lens=real_text_lens,
            global_generated_seq_len=global_generated_seq_len,
            multiview_plan=multiview_plan,
            kv_destination=kv_destination,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        B, S, D = hidden_states.shape
        hidden_states = self.mlp(hidden_states.view(-1, D)).view(B, S, D)
        hidden_states = residual + hidden_states

        return hidden_states

    def forward_causal(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        freqs: Tuple[torch.Tensor, torch.Tensor],
        *,
        kv: ForwardPlan,
        null_action_rows: Optional[Tuple[FramePacking, int]] = None,
    ) -> torch.Tensor:
        """``hidden_states`` is the layer's input already normalised by
        ``input_layernorm``; ``residual`` is the residual stream, updated in place.
        ``null_action_rows`` as in ``Cosmos3CrossAttention.attend_causal``. Returns the
        MLP output, not yet added: the caller fuses that add with the next norm."""
        cos, sin = freqs
        attn = self.cross_attention.forward_causal(
            hidden_states, cos, sin, kv=kv, null_action_rows=null_action_rows
        )
        B, S, D = attn.shape
        self.post_attention_layernorm.fused_add_(attn.view(-1, D), residual.view(-1, D))
        return self.mlp(attn.view(-1, D)).view(B, S, D)

    def stage_kv_causal(
        self,
        hidden_states: torch.Tensor,
        freqs: Tuple[torch.Tensor, torch.Tensor],
        *,
        kv: ForwardPlan,
        null_action_rows: Optional[Tuple[FramePacking, int]] = None,
    ) -> None:
        """Write this layer's K/V of the chunk into the cache, for a forward whose
        layer output nothing reads: no output projection, no MLP, no residual update.
        ``hidden_states`` and ``null_action_rows`` as in ``forward_causal``."""
        cos, sin = freqs
        self.cross_attention.attend_causal(
            hidden_states, cos, sin, kv=kv, null_action_rows=null_action_rows
        )


def _compute_default_rope_parameters(
    model_config: DiffusionModelConfig,
) -> tuple["torch.Tensor", float]:
    """
    Computes the inverse frequencies according to the original RoPE implementation
    Args:
        config ([`~transformers.PretrainedConfig`]):
            The model configuration. This function assumes that the config will provide at least the following
            properties:

            *   rope_theta (`float`): The base wavelength from which the inverse frequencies will be derived.
            *   hidden_size (`int`): The numerator when deriving a head_dim, if not provided directly.
            *   num_attention_heads (`int`): The denominator when deriving a head_dim, if not provided directly.

            Additionally, this function will make use of the following properties if they are found in the config:

            *   head_dim (`int`, *optional*): The size of the key-value heads in the model. If None, this value will be
                derived as hidden_size // num_attention_heads.
            *   partial_rotary_factor (`float`, *optional*): If less than 1.0, inverse frequencies will be returned for
                the first fraction of the head_dim. Defaults to 1.0.
        device (`torch.device`):
            The device to use for initialization of the inverse frequencies.
        seq_len (`int`, *optional*):
            The current sequence length. Unused for this type of RoPE.

    Returns:
        Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
        post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
    """
    base = model_config.pretrained_config.rope_theta
    partial_rotary_factor = 1
    head_dim = model_config.pretrained_config.head_dim
    dim = int(head_dim * partial_rotary_factor)

    attention_factor = 1.0  # Unused in this type of RoPE

    # Compute the inverse frequencies
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim)
    )
    return inv_freq, attention_factor


class Qwen3VLTextRotaryEmbedding(nn.Module):
    def __init__(self, model_config: DiffusionModelConfig):
        super().__init__()
        # Edge checkpoints omit rope_type from rope_scaling, and a checkpoint
        # declaring the axes via top-level ``rope_axes_dim`` may omit the block
        # entirely -- ``resolve_rope_axes_dim`` below supports that, so read it
        # with the same tolerance rather than failing before reaching it.
        rope_scaling = getattr(model_config.pretrained_config, "rope_scaling", None) or {}
        self.rope_type = rope_scaling.get("rope_type", "default")
        self.max_seq_len_cached = model_config.pretrained_config.max_position_embeddings
        self.original_max_seq_len = model_config.pretrained_config.max_position_embeddings

        self.mrope_section = resolve_rope_axes_dim(model_config.pretrained_config)

        inv_freq, self.attention_scaling = _compute_default_rope_parameters(model_config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, x, position_ids):
        assert self.inv_freq.dtype == torch.float32, (
            f"inv_freq must be float32, but got {self.inv_freq.dtype}"
        )

        # In contrast to other models, Qwen3VL has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :]  # shape (3, bs, 1, positions)

        # The diffusers/transformers reference writes this outer product as
        # `inv_freq @ position_ids`. That is a K=1 GEMM, and a GEMM may run in
        # TF32, which cannot represent positions above 2048 and skews the
        # rotary phase of late tokens. The broadcast multiply is the same
        # arithmetic with no GEMM dispatch, so no precision mode applies.
        freqs = (inv_freq_expanded * position_ids_expanded).transpose(2, 3)
        freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Cosmos3LanguageModel(nn.Module):
    """Understanding pathway: a standard causal LM that processes text tokens.

    Returns per-layer K/V tensors for the generation pathway's cross-attention.
    The UND pathway is independent of the denoising step, so its K/V can be
    computed once and reused across all sampling steps.
    """

    def __init__(self, model_config: DiffusionModelConfig, recipe: Cosmos3ArchRecipe):
        super().__init__()
        hidden_size = model_config.pretrained_config.hidden_size
        num_hidden_layers = model_config.pretrained_config.num_hidden_layers

        self.embed_tokens = Embedding(
            model_config.pretrained_config.vocab_size,
            hidden_size,
            dtype=torch.bfloat16,
            gather_output=True,
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(model_config)
        self.layers = nn.ModuleList(
            [
                Cosmos3UndDecoderLayer(model_config, layer_idx=i, recipe=recipe)
                for i in range(num_hidden_layers)
            ]
        )

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        freqs: Tuple[torch.Tensor, torch.Tensor],
        timestep=None,
    ) -> list[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            text_ids: [B, S] token IDs
            text_mask: [B, S] float mask (1=real, 0=pad)
            freqs: (cos, sin) each [B, S, 1, D] — precomputed UND RoPE

        Returns:
            List of (K, V) per layer. K/V are [B, S, H_kv, D], post-QKnorm
            and post-RoPE, ready for GEN cross-attention.
        """
        hidden = self.embed_tokens(text_ids)
        mask_3d = text_mask.unsqueeze(-1)  # [B, S, 1]

        cached_kv: list[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            hidden = hidden * mask_3d
            hidden, k, v = layer(hidden, freqs, timestep=timestep)
            cached_kv.append((k, v))

        return cached_kv


# Device read-backs of the multiview inputs that ``MultiviewHostInputs`` copies to the host.
def _read_back_view_ids(view_ids: torch.Tensor) -> Tuple[int, ...]:
    return tuple(int(i) for i in torch.as_tensor(view_ids).reshape(-1).tolist())


def _read_back_caption_lens(text_mask: torch.Tensor) -> Tuple[int, ...]:
    return tuple(int(length) for length in text_mask.sum(dim=1).tolist())


def _multiview_text_rope_freqs(
    rotary_emb: Callable[..., Tuple[torch.Tensor, torch.Tensor]],
    padded_len: int,
    lengths: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """mRoPE of per-camera captions ``[V, padded_len]``: each starts at position 0."""
    text_pos_list = []
    for length in lengths:
        t_pos, _ = compute_mrope_position_ids_text(length, temporal_offset=0)
        if length < padded_len:
            padding = torch.zeros(3, padded_len - length, dtype=t_pos.dtype)
            t_pos = torch.cat([t_pos, padding], dim=1)
        text_pos_list.append(t_pos)
    text_pos_ids = torch.stack(text_pos_list, dim=1).to(device)  # [3, V, S_text]
    _dummy = torch.tensor([], dtype=dtype, device=device)
    cos_und, sin_und = rotary_emb(_dummy, position_ids=text_pos_ids)
    return cos_und.unsqueeze(2), sin_und.unsqueeze(2)


def _vision_rope_freqs(
    rotary_emb: Callable[..., Tuple[torch.Tensor, torch.Tensor]],
    positions: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """mRoPE of one generation stream from its ``[3, S]`` position ids."""
    vis_pos_ids = positions.unsqueeze(1).to(device)  # [3, 1, S_vis]
    _dummy = torch.tensor([], dtype=dtype, device=device)
    cos_gen, sin_gen = rotary_emb(_dummy, position_ids=vis_pos_ids)
    return cos_gen.unsqueeze(2), sin_gen.unsqueeze(2)


def _read_back_noisy_frames(noisy_frame_mask: torch.Tensor) -> Tuple[bool, ...]:
    return tuple(bool(noisy) for noisy in (noisy_frame_mask.reshape(-1) != 0).tolist())


class Cosmos3VFMTransformer(BaseDiffusionModel):
    def __init__(self, model_config: DiffusionModelConfig):
        super().__init__(model_config)
        # Some exports omit a few schema fields; the checkpoint resolver's table fills them.
        pretrained_config = fill_pretrained_config(model_config.pretrained_config)
        self.recipe = resolve_arch_recipe(pretrained_config)
        # Installed in post_load_weights when the checkpoint is static FP8.
        self.step_precision_controller: Optional[StepPrecisionController] = None
        self.audio_gen = getattr(pretrained_config, "sound_gen", False)
        self.action_gen = getattr(pretrained_config, "action_gen", False)
        # Config-fact alias kept for callers that predate action support.
        self.has_action_weights = self.action_gen

        self.hidden_size = pretrained_config.hidden_size
        self.num_hidden_layers = pretrained_config.num_hidden_layers
        self.latent_patch_size = pretrained_config.latent_patch_size
        self.latent_channel_size = pretrained_config.latent_channel
        self.patch_latent_dim = (self.latent_patch_size**2) * self.latent_channel_size
        self.timestep_scale = pretrained_config.timestep_scale
        self.base_fps = pretrained_config.base_fps

        # Config-declared (compat default 4); cross-checked against the VAE
        # after component loading.
        self.temporal_compression_factor = pretrained_config.temporal_compression_factor

        self.unified_3d_mrope_temporal_modality_margin = (
            pretrained_config.unified_3d_mrope_temporal_modality_margin
        )
        self.num_attention_heads = pretrained_config.num_attention_heads
        self.num_kv_heads = pretrained_config.num_key_value_heads
        self.enable_fps_modulation = pretrained_config.enable_fps_modulation

        if self.audio_gen:
            self.audio_dim = pretrained_config.sound_dim
            self.audio_latent_fps = pretrained_config.sound_latent_fps
            self.temporal_compression_factor_audio = (
                pretrained_config.temporal_compression_factor_sound
            )

        if self.action_gen:
            action_dim_value = getattr(pretrained_config, "action_dim", None)
            if action_dim_value is None:
                action_dim_value = getattr(pretrained_config, "max_action_dim", 64)
            self.action_dim = int(action_dim_value)
            self.num_embodiment_domains = int(
                getattr(pretrained_config, "num_embodiment_domains", 32)
            )
            dtype = torch.bfloat16
            self.action_proj_in = DomainAwareLinear(
                self.action_dim,
                self.hidden_size,
                self.num_embodiment_domains,
                dtype=dtype,
            )
            self.action_proj_out = DomainAwareLinear(
                self.hidden_size,
                self.action_dim,
                self.num_embodiment_domains,
                dtype=dtype,
            )
            self.action_modality_embed = nn.Parameter(torch.zeros(self.hidden_size, dtype=dtype))

        if pretrained_config.position_embedding_type != "unified_3d_mrope":
            raise ValueError(
                f"Position embedding type {pretrained_config.position_embedding_type} not supported"
            )

        vgm = model_config.visual_gen_mapping
        if self.recipe.multiview:
            validate_multiview_parallelism(vgm, self.num_attention_heads, self.num_kv_heads)

        self.sharder = SequenceSharder.from_vgm(
            vgm,
            num_attention_heads=self.num_attention_heads,
            num_kv_heads=self.num_kv_heads,
        )
        tp_size = vgm.tp_size if vgm else 1
        ulysses_size = vgm.ulysses_size if vgm else 1
        ring_size = vgm.ring_size if vgm else 1
        head_divisibility_factor = tp_size * ulysses_size
        # K/V heads one rank's attention backend holds: tensor parallelism shards
        # the projections, Ulysses splits what is left across its ranks.
        self.cache_kv_heads = self.num_kv_heads // head_divisibility_factor
        self._sim_rope: Optional[tuple] = None  # (key, (cos, sin)) of the current chunk shape
        # (key, (cos, sin)) of the prompt tower's positions; the same for every prompt
        self._prompt_rope: Optional[tuple] = None

        if (ulysses_size > 1 or tp_size > 1) and (
            self.num_attention_heads % head_divisibility_factor != 0
            or self.num_kv_heads % head_divisibility_factor != 0
        ):
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) and "
                f"num_kv_heads ({self.num_kv_heads}) must be divisible by "
                f"TP * Ulysses size ({tp_size} * {ulysses_size})"
            )

        if ring_size > 1:
            # Ring parallelism is not compatible with Cosmos3 cross-attention.
            raise NotImplementedError(
                "Ring parallelism is not supported for Cosmos3 cross-attention."
            )

        if uses_static_fp8(model_config) and vgm is not None and vgm.cp_size > 1:
            # Static FP8 puts cross-attention on SEPARATE_QKV. TP, Ulysses,
            # CFG, and parallel VAE compose with that layout (per-tensor scales
            # are scalars and replicate across ranks), but the Attention2D
            # sequence-sharded path has not been validated with separate
            # projections. cp_size unifies ring and Attention2D; ring is
            # already rejected above.
            raise NotImplementedError(
                "Static FP8 Cosmos3 does not support context parallelism "
                f"(Attention2D/ring); got cp_size={vgm.cp_size}. Use TP, "
                "Ulysses, or cfg parallelism, or the BF16 checkpoint."
            )

        self.language_model = Cosmos3LanguageModel(model_config, self.recipe)

        self.vae2llm = nn.Linear(self.patch_latent_dim, self.hidden_size)
        self.llm2vae = nn.Linear(self.hidden_size, self.patch_latent_dim)

        self.multiview_rig: Optional[Cosmos3MultiviewRigConfig] = None
        # The checkpoint's root config.json declares the attention policy; the pipeline
        # validates it and sets it here before any weights are loaded.
        self.multiview_attention: Optional[Cosmos3MultiviewAttentionPolicy] = None
        # Causal (chunked) generation settings of a Sim-Auto checkpoint; None for every other
        # checkpoint.
        self.sim_auto: Optional[Cosmos3SimAutoConfig] = None
        if self.recipe.multiview:
            rig_block = getattr(pretrained_config, "multiview", None)
            causal_block = sim_auto_block(pretrained_config)
            if causal_block is not None:
                if rig_block is not None:
                    raise ValueError(
                        f"Cosmos3 multiview config declares both 'multiview' and "
                        f"{SIM_AUTO_CONFIG_KEY!r}; a checkpoint declares its rig once."
                    )
                self.sim_auto = parse_sim_auto_config(causal_block, pretrained_config)
                rig_block = sim_auto_multiview_block(causal_block)
            self.multiview_rig = parse_multiview_rig_config(rig_block)
            # One row per physical camera id, plus the final row reserved for LiDAR.
            self.rig_view_embed = nn.Embedding(self.multiview_rig.num_embeddings, self.hidden_size)

        if self.audio_gen:
            # Projections for audio modality (mirrors cosmos3-internal Cosmos3VFMNetwork)
            self.audio2llm = nn.Linear(self.audio_dim, self.hidden_size)
            self.llm2audio = nn.Linear(self.hidden_size, self.audio_dim)
            self.audio_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))

        # try timestep embedder in float32 if acc loss
        self.time_embedder = TimestepEmbedder(self.hidden_size, target_dtype=torch.bfloat16)

        self.gen_layers = nn.ModuleList(
            [
                Cosmos3GenDecoderLayer(model_config, layer_idx=i, recipe=self.recipe)
                for i in range(self.num_hidden_layers)
            ]
        )

        self.norm_moe_gen = _layer_norm_cls(self.recipe)(
            hidden_size=self.hidden_size,
            eps=pretrained_config.rms_norm_eps,
        )

        # LiDAR stream of joint camera + LiDAR checkpoints: its own input and output
        # projections, built after every camera module; the stream layout is parsed by the
        # first forward that carries LiDAR.
        self.lidar_proj_in: Optional[nn.Linear] = None
        self.lidar_proj_out: Optional[nn.Linear] = None
        self.lidar_stream: Optional[Cosmos3LidarStreamConfig] = None
        self._multiview_config = None
        if self.recipe.multiview:
            # A causal checkpoint declares its rig and LiDAR stream under its causal block.
            self._multiview_config = rig_block
            lidar_token_dim = multiview_lidar_token_dim(self._multiview_config)
            if lidar_token_dim is not None:
                self.lidar_proj_in = nn.Linear(lidar_token_dim, self.hidden_size)
                self.lidar_proj_out = nn.Linear(self.hidden_size, lidar_token_dim)

        self.cached_kv = None
        self.cached_real_text_lens = None
        self.cached_real_text_lens_host = None
        self.cached_text_lengths_uniform = None
        self.cached_freqs_gen = None
        self.cached_freqs_gen_combined = None
        self.cached_multiview_plan: Optional[Cosmos3MultiviewAttentionPlan] = None
        self.domain_ids_validated = False
        # Device constants built from host values (rotary tables, multiview attention plans)
        # for CUDA-graph capture, by the host values that determine them. A captured graph
        # reads them at their capture-time addresses on every replay, so reset_cache keeps
        # them; the graph runner releases them with the last graph that reads them
        # (record_cuda_graph_constants, release_cuda_graph_constants).
        self._cuda_graph_constants: dict = {}
        self._cuda_graph_constant_uses: Optional[Set[Hashable]] = None

        self.__post_init__()

    @property
    def device(self):
        return next(self.parameters()).device

    def __post_init__(self):
        # TODO: move this to pipeline loader under meta init so transformers' dont need to know about it here
        self.apply_quant_config_exclude_modules()

        for _, module in self.named_modules():
            if callable(getattr(module, "create_weights", None)):
                module.create_weights()

    def apply_quant_config_exclude_modules(self):
        quant_config = self.model_config.quant_config
        if quant_config is None or quant_config.exclude_modules is None:
            return

        kv_cache_quant_algo = quant_config.kv_cache_quant_algo if quant_config else None
        no_quant_config = QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)

        for name, module in self.named_modules():
            if isinstance(module, Linear):
                is_excluded = quant_config.is_module_excluded_from_quantization(name)
                if is_excluded and getattr(module, "quant_config", None) is not None:
                    module.quant_config = no_quant_config

    def _pad_to_patch_size(self, H: int, W: int) -> Tuple[int, int, int, int]:
        """Compute padded spatial dims aligned to patch_size.

        Returns (Hp, Wp, H_padded, W_padded) where Hp/Wp are the patch grid
        dimensions and H_padded/W_padded are the padded latent dimensions.
        """
        p = self.latent_patch_size
        H_padded = ((H + p - 1) // p) * p
        W_padded = ((W + p - 1) // p) * p
        return H_padded // p, W_padded // p, H_padded, W_padded

    def patchify(self, latents: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        """[B, C, T, H, W] -> [B, T*Hp*Wp, p*p*C], padding H/W if needed."""
        B = latents.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel_size
        Hp, Wp, H_padded, W_padded = self._pad_to_patch_size(H, W)

        if H_padded != H or W_padded != W:
            latents = F.pad(latents, (0, W_padded - W, 0, H_padded - H))

        x = latents.reshape(B, C, T, Hp, p, Wp, p)
        x = x.permute(0, 2, 3, 5, 4, 6, 1)  # [B, T, Hp, Wp, p, p, C]
        return x.reshape(B, T * Hp * Wp, p * p * C)

    def unpatchify(self, tokens: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        """[B, T*Hp*Wp, p*p*C], or the same tokens one frame per row
        [B, T, Hp*Wp, p*p*C], -> [B, C, T, H, W], cropping padding if needed."""
        B = tokens.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel_size
        Hp, Wp, H_padded, W_padded = self._pad_to_patch_size(H, W)

        x = tokens.reshape(B, T, Hp, Wp, p, p, C)
        x = x.permute(0, 6, 1, 2, 4, 3, 5)  # [B, C, T, Hp, p, Wp, p]
        x = x.reshape(B, C, T, H_padded, W_padded)

        if H_padded != H or W_padded != W:
            x = x[:, :, :, :H, :W]
        return x

    def _compute_rope_freqs(
        self,
        text_mask: torch.Tensor,
        T: int,
        Hp: int,
        Wp: int,
        fps: float | None,
        device: torch.device,
        dtype: torch.dtype,
        num_vision_items: int = 1,
        share_vision_temporal_positions: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """Compute mRoPE cos/sin for UND (text) and GEN (visual) pathways."""
        B = text_mask.shape[0]
        S_text = text_mask.shape[1]
        text_lengths = text_mask.sum(dim=1).long()
        effective_fps = fps if fps is not None and T > 1 else None

        text_pos_list = []
        vis_pos_list = []
        for b in range(B):
            real_len = int(text_lengths[b].item())
            t_pos, t_offset = compute_mrope_position_ids_text(real_len, temporal_offset=0)
            media_temporal_offset = t_offset + self.unified_3d_mrope_temporal_modality_margin
            gen_positions = []
            if num_vision_items == 1 or share_vision_temporal_positions:
                v_pos, _ = compute_mrope_position_ids_vision(
                    T,
                    Hp,
                    Wp,
                    temporal_offset=media_temporal_offset,
                    fps=effective_fps,
                    base_fps=self.base_fps,
                    temporal_compression_factor=self.temporal_compression_factor,
                    enable_fps_modulation=self.enable_fps_modulation,
                )
                gen_positions.extend([v_pos] * num_vision_items)
            else:
                vision_offset: int | float = media_temporal_offset
                for _ in range(num_vision_items):
                    v_pos, vision_offset = compute_mrope_position_ids_vision(
                        T,
                        Hp,
                        Wp,
                        temporal_offset=vision_offset,
                        fps=effective_fps,
                        base_fps=self.base_fps,
                        temporal_compression_factor=self.temporal_compression_factor,
                        enable_fps_modulation=self.enable_fps_modulation,
                    )
                    gen_positions.append(v_pos)

            pos_dtype = gen_positions[0].dtype
            for pos in gen_positions[1:]:
                pos_dtype = torch.promote_types(pos_dtype, pos.dtype)
            v_pos = torch.cat([pos.to(pos_dtype) for pos in gen_positions], dim=1)
            if real_len < S_text:
                t_pos = torch.cat(
                    [t_pos, torch.zeros(3, S_text - real_len, dtype=t_pos.dtype)], dim=1
                )
            text_pos_list.append(t_pos)
            vis_pos_list.append(v_pos)

        text_pos_ids = torch.stack(text_pos_list, dim=1).to(device)  # [3, B, S_text]
        vis_pos_ids = torch.stack(vis_pos_list, dim=1).to(device)  # [3, B, S_vis]

        freqs_und = self._rope_tables(text_pos_ids, dtype)  # (B, S, 1, 128)
        freqs_gen = self._rope_tables(vis_pos_ids, dtype)
        return freqs_und, freqs_gen

    def _rope_tables(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotary cos/sin ``[B, S, 1, D]`` in ``dtype`` of the positions ``[3, B, S]``
        (or ``[B, S]``: the same on the three axes), on the positions' device."""
        like = torch.empty(0, dtype=dtype, device=position_ids.device)
        cos, sin = self.language_model.rotary_emb(like, position_ids=position_ids)
        return cos.unsqueeze(2), sin.unsqueeze(2)

    # -------------------------------------------------------------------------
    # Audio helpers
    # -------------------------------------------------------------------------

    def _compute_audio_rope_freqs(
        self,
        T_audio: int,
        text_mask: torch.Tensor,
        fps_audio: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mRoPE cos/sin for audio tokens.

        Audio tokens use a 1×1 spatial grid (H=W=1) aligned with the vision
        temporal axis at the audio latent rate.  This mirrors the cosmos3-internal
        ``sequence_packing.py`` treatment where audio mRoPE uses
        ``get_3d_mrope_ids_vae_tokens(grid_h=1, grid_w=1, tcf=1)``.
        """
        B = text_mask.shape[0]
        text_lengths = text_mask.sum(dim=1).long()

        audio_pos_list = []
        for b in range(B):
            real_len = int(text_lengths[b].item())
            _, t_offset = compute_mrope_position_ids_text(real_len, temporal_offset=0)
            # Audio tokens share the vision temporal space; use modality margin offset.
            s_pos, _ = compute_mrope_position_ids_vision(
                T_audio,
                1,  # grid_h
                1,  # grid_w
                temporal_offset=t_offset + self.unified_3d_mrope_temporal_modality_margin,
                fps=fps_audio,
                base_fps=self.base_fps,
                temporal_compression_factor=1,  # audio latent is already at audio_latent_fps
                enable_fps_modulation=self.enable_fps_modulation,
            )
            audio_pos_list.append(s_pos)

        audio_pos_ids = torch.stack(audio_pos_list, dim=1).to(device)  # [3, B, T_audio]
        return self._rope_tables(audio_pos_ids, dtype)  # [B, T_audio, 1, head_dim]

    def pack_audio_latents(self, audio_latents: torch.Tensor) -> torch.Tensor:
        """[B, audio_dim, T_audio] → [B, T_audio, audio_dim]."""
        return audio_latents.permute(0, 2, 1)

    def unpack_audio_latents(self, hidden_audio: torch.Tensor) -> torch.Tensor:
        """[B, T_audio, audio_dim] → [B, audio_dim, T_audio]."""
        return hidden_audio.permute(0, 2, 1)

    # -------------------------------------------------------------------------
    # Action helpers
    # -------------------------------------------------------------------------

    def _compute_action_rope_freqs(
        self,
        T_action: int,
        text_mask: torch.Tensor,
        action_fps: float,
        action_start_frame_offset: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = text_mask.shape[0]
        text_lengths = text_mask.sum(dim=1).long()

        action_pos_list = []
        for b in range(B):
            real_len = int(text_lengths[b].item())
            _, t_offset = compute_mrope_position_ids_text(real_len, temporal_offset=0)
            a_pos, _ = compute_mrope_position_ids_action(
                T_action,
                temporal_offset=t_offset + self.unified_3d_mrope_temporal_modality_margin,
                action_fps=action_fps,
                base_fps=self.base_fps,
                base_temporal_compression_factor=self.temporal_compression_factor,
                enable_fps_modulation=self.enable_fps_modulation,
                start_frame_offset=action_start_frame_offset,
            )
            action_pos_list.append(a_pos)

        action_pos_ids = torch.stack(action_pos_list, dim=1).to(device)
        return self._rope_tables(action_pos_ids, dtype)

    def pack_action(self, action_latents: torch.Tensor) -> torch.Tensor:
        if action_latents.ndim != 3:
            raise ValueError(
                f"Cosmos3 action latents must have shape [B, T, D], got {tuple(action_latents.shape)}."
            )
        if action_latents.shape[-1] != self.action_dim:
            raise ValueError(
                f"Cosmos3 action latent dimension mismatch: expected {self.action_dim}, "
                f"got {action_latents.shape[-1]}."
            )
        return action_latents.contiguous()

    @staticmethod
    def unpack_action(tokens: torch.Tensor) -> torch.Tensor:
        return tokens

    def register_cuda_graph_extra_key_fns(self, runner) -> None:
        """Make the scalars that change the computation part of the graph key.

        The base key is tensor shapes only, but some inputs to the computation
        leave every shape unchanged. The rotary tables are built from Python
        scalars: the frame rate, the action clock, and the offset of the first
        action step. The step precision swaps each governed Linear's
        quantization method between FP8 and 16-bit. Without these in the key,
        one captured graph would be replayed for all of them.
        Each returns ``None`` when absent, which drops that part of the key --
        a video-only request without a step policy keys on tensor shapes alone.
        Multiview checkpoints also key on their camera inputs (registered below).
        """
        super().register_cuda_graph_extra_key_fns(runner)

        def _float_key(name):
            def fn(*args, **kwargs):
                value = kwargs.get(name)
                return None if value is None else float(value)

            return fn

        def _int_key(name):
            def fn(*args, **kwargs):
                value = kwargs.get(name)
                return None if value is None else int(value)

            return fn

        runner.register_extra_key_fn("fps", _float_key("fps"))
        runner.register_extra_key_fn("action_fps", _float_key("action_fps"))
        runner.register_extra_key_fn(
            "action_start_frame_offset", _int_key("action_start_frame_offset")
        )

        def _step_precision_key(*args, **kwargs):
            # Read at call time: the controller is installed after the runner.
            controller = self.step_precision_controller
            return None if controller is None else controller.high_precision

        runner.register_extra_key_fn("step_precision_a16", _step_precision_key)
        if self.recipe.multiview:
            self._register_multiview_cuda_graph_extra_key_fns(runner)

    def _register_multiview_cuda_graph_extra_key_fns(self, runner: CUDAGraphRunner) -> None:
        """Key multiview graphs on the host values of the multiview inputs (a safe superset).

        The key holds the camera rig ids in camera order, each camera's caption length, the
        noisy frames, whether a control item is given, whether it shares the target's temporal
        positions, the checkpoint's multiview attention policy and, in a joint camera + LiDAR
        forward, the clean sweeps of the LiDAR target (``None`` without LiDAR, so a
        camera-only key is unchanged). The caption lengths, the control item, the shared
        positions, the policy and the clean LiDAR sweeps change what a captured forward
        computes at equal tensor shapes (caption K/V layout, rotary table, attention plan);
        together with the tensor shapes and ``fps`` they determine the multiview attention
        plan. The rig ids and the noisy frames are keyed conservatively: the captured forward
        reads them from the device ``view_ids`` (rig rows) and ``noisy_frame_mask``
        (``torch.where``), which a replay refreshes, and the host rig ids are only
        range-checked. The forward reads these values through ``resolved_extra_key`` while it is
        captured, so a graph is captured for, and replays only, one set of them.

        The camera ids, caption lengths and noisy frames come from the ``multiview_host_inputs``
        kwarg when the caller passes it (no device read-back); otherwise they are read back
        from the tensors. A runner-driven call takes the control as one tensor: the runner
        refreshes tensor arguments only, so a list's contents would not be read at replay.
        """

        def _view_ids_key(*args: Any, **kwargs: Any) -> Optional[Tuple[int, ...]]:
            view_ids = kwargs.get("view_ids")
            if view_ids is None:
                return None
            host = kwargs.get("multiview_host_inputs")
            if host is not None:
                return tuple(int(i) for i in host.view_ids)
            return _read_back_view_ids(view_ids)

        def _caption_lens_key(*args: Any, **kwargs: Any) -> Optional[Tuple[int, ...]]:
            text_mask = kwargs.get("text_mask")
            if text_mask is None:
                return None
            host = kwargs.get("multiview_host_inputs")
            if host is not None:
                return tuple(int(length) for length in host.caption_lens)
            return _read_back_caption_lens(text_mask)

        def _noisy_frames_key(*args: Any, **kwargs: Any) -> Optional[Tuple[bool, ...]]:
            mask = kwargs.get("noisy_frame_mask")
            if mask is None:
                return None
            host = kwargs.get("multiview_host_inputs")
            if host is not None:
                return tuple(bool(noisy) for noisy in host.noisy_frames)
            return _read_back_noisy_frames(mask)

        def _control_items_key(*args: Any, **kwargs: Any) -> int:
            control = kwargs.get("control_latents")
            if control is None:
                return 0
            if not isinstance(control, torch.Tensor):
                raise TypeError(
                    "Cosmos3 multiview under CUDA graphs takes control_latents as one tensor, "
                    f"got {type(control).__name__}."
                )
            return 1

        def _share_positions_key(*args: Any, **kwargs: Any) -> Optional[bool]:
            value = kwargs.get("transfer_share_vision_temporal_positions")
            return None if value is None else bool(value)

        def _attention_policy_key(
            *args: Any, **kwargs: Any
        ) -> Optional[Cosmos3MultiviewAttentionPolicy]:
            # Read at call time: the policy is set when the checkpoint is loaded.
            return self.multiview_attention

        def _lidar_condition_sweeps_key(*args, **kwargs):
            # The LiDAR items' layout is in the shape of lidar_latents; the clean prefix of
            # the LiDAR target is not. None without LiDAR: a camera-only key is unchanged.
            if kwargs.get("lidar_latents") is None:
                return None
            value = kwargs.get("lidar_num_condition_sweeps", 0)
            # Checked here, before the key is hashed or a graph is captured for it.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    "Cosmos3 LiDAR: lidar_num_condition_sweeps must be an int, got "
                    f"{type(value).__name__}."
                )
            return value

        runner.register_extra_key_fn("multiview_view_ids", _view_ids_key)
        runner.register_extra_key_fn("multiview_caption_lens", _caption_lens_key)
        runner.register_extra_key_fn("multiview_noisy_frames", _noisy_frames_key)
        runner.register_extra_key_fn("multiview_control_items", _control_items_key)
        runner.register_extra_key_fn(
            "transfer_share_vision_temporal_positions", _share_positions_key
        )
        runner.register_extra_key_fn("multiview_attention_policy", _attention_policy_key)
        runner.register_extra_key_fn("lidar_num_condition_sweeps", _lidar_condition_sweeps_key)

    def _cuda_graph_constant(self, key: tuple, build: Callable[[], Any]) -> Any:
        """``build()`` for ``key``, built once (outside capture, in the runner's warmup)."""
        if key not in self._cuda_graph_constants:
            self._cuda_graph_constants[key] = build()
        if self._cuda_graph_constant_uses is not None:
            self._cuda_graph_constant_uses.add(key)
        return self._cuda_graph_constants[key]

    @contextmanager
    def record_cuda_graph_constants(self) -> Iterator[Set[Hashable]]:
        """Collect the keys of the CUDA-graph constants read inside the block."""
        uses: Set[Hashable] = set()
        self._cuda_graph_constant_uses = uses
        try:
            yield uses
        finally:
            self._cuda_graph_constant_uses = None

    def release_cuda_graph_constants(self, keep: AbstractSet[Hashable]) -> None:
        """Drop every CUDA-graph constant whose key is not in ``keep``.

        ``keep`` must hold every constant a live graph reads.
        """
        for key in [key for key in self._cuda_graph_constants if key not in keep]:
            del self._cuda_graph_constants[key]

    def reset_cache(self):
        self.cached_kv = None
        self.cached_real_text_lens = None
        self.cached_real_text_lens_host = None
        self.cached_text_lengths_uniform = None
        self.cached_freqs_gen = None
        self.cached_freqs_gen_combined = None
        self._sim_rope = None
        self.cached_multiview_plan = None
        self.domain_ids_validated = False

    def _check_multiview_forward(self, view_ids: Optional[torch.Tensor]) -> int:
        """Refuse multiview inputs this forward does not run exactly; returns the camera count."""
        if self.multiview_attention is None:
            raise RuntimeError(
                "Cosmos3 multiview transformer: the checkpoint's root config.json attention "
                "policy must be validated (set multiview_attention) before running forward."
            )
        if view_ids is None:
            raise ValueError(
                "Cosmos3 multiview transformer forward requires view_ids, the physical rig "
                "ids of the cameras."
            )
        num_views = torch.as_tensor(view_ids).numel()
        if num_views < 1:
            raise ValueError("Cosmos3 multiview transformer forward needs at least one camera.")
        return num_views

    @staticmethod
    def _check_resolved_multiview_inputs(
        view_ids: torch.Tensor,
        text_mask: Optional[torch.Tensor],
        noisy_frame_mask: Optional[torch.Tensor],
    ) -> None:
        """Refuse a CUDA-graph key whose host values are not the values of the inputs.

        Runs in the runner's warmup calls (outside capture), so a graph is never captured for
        ``multiview_host_inputs`` that differ from the tensors they copy.
        """
        actual = {
            "multiview_view_ids": _read_back_view_ids(view_ids),
            "multiview_caption_lens": (
                None if text_mask is None else _read_back_caption_lens(text_mask)
            ),
            "multiview_noisy_frames": (
                None if noisy_frame_mask is None else _read_back_noisy_frames(noisy_frame_mask)
            ),
        }
        for name, value in actual.items():
            resolved = resolved_extra_key(name)
            if resolved != value:
                raise RuntimeError(
                    f"Cosmos3 multiview CUDA graph: {name} {resolved} of multiview_host_inputs "
                    f"does not match the forward inputs {value}."
                )

    def _compute_multiview_rope_freqs(
        self,
        text_mask: torch.Tensor,
        num_views: int,
        T: int,
        Hp: int,
        Wp: int,
        fps: float | None,
        device: torch.device,
        dtype: torch.dtype,
        num_vision_items: int,
        caption_lens: Optional[Sequence[int]] = None,
        lidar_items: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """mRoPE of one multi-camera sample: ``text_mask`` has one row per camera caption.

        Every caption is its own sequence starting at temporal position 0; the vision stream
        starts after the longest caption plus the modality margin. ``T`` is the camera-major
        latent length; the frame index wraps every ``T // num_views`` frames, so every camera
        takes the same temporal positions, and all vision items share one grid.
        ``caption_lens`` are the host caption lengths (the row sums of ``text_mask``) when the
        caller already holds them; otherwise they are read from ``text_mask``.

        ``lidar_items`` ``(num_items, num_sweeps, rows, cols)`` appends the LiDAR items of a
        joint sample after the vision items: each starts at the vision start offset, on the
        LiDAR clock (:func:`compute_mrope_position_ids_lidar`).
        """
        if text_mask.shape[0] != num_views:
            raise ValueError(
                f"Cosmos3 multiview expects one caption row per camera: {num_views} cameras, "
                f"{text_mask.shape[0]} rows."
            )
        if T % num_views:
            raise ValueError(
                f"Cosmos3 multiview latent length {T} is not divisible by {num_views} cameras."
            )
        frames_per_view = T // num_views
        if caption_lens is None:
            caption_lens = text_mask.sum(dim=1).tolist()
        lengths = [int(length) for length in caption_lens]
        if len(lengths) != num_views:
            raise ValueError(
                f"Cosmos3 multiview expects one caption length per camera: {num_views} "
                f"cameras, {len(lengths)} lengths."
            )
        vision_start = max(lengths) + self.unified_3d_mrope_temporal_modality_margin
        v_pos, _ = compute_mrope_position_ids_vision(
            T,
            Hp,
            Wp,
            temporal_offset=vision_start,
            fps=fps if fps is not None and frames_per_view > 1 else None,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            enable_fps_modulation=self.enable_fps_modulation,
            temporal_position_period=frames_per_view,
        )
        v_pos = torch.cat([v_pos] * num_vision_items, dim=1)
        if lidar_items is not None:
            num_lidar_items, num_sweeps, rows, cols = lidar_items
            stream = self.lidar_stream
            lidar_pos = compute_mrope_position_ids_lidar(
                num_sweeps,
                rows,
                cols,
                temporal_offset=vision_start,
                lidar_fps=stream.fps,
                base_fps=self.base_fps,
                temporal_compression_factor=stream.temporal_compression_factor,
                base_temporal_compression_factor=self.temporal_compression_factor,
                enable_fps_modulation=self.enable_fps_modulation,
                num_items=num_lidar_items,
            )
            # Promotes integer camera positions to the LiDAR's float positions, never down.
            v_pos = torch.cat([v_pos, lidar_pos], dim=1)
        return (
            _multiview_text_rope_freqs(
                self.language_model.rotary_emb, text_mask.shape[1], lengths, device, dtype
            ),
            _vision_rope_freqs(self.language_model.rotary_emb, v_pos, device, dtype),
        )

    def begin_rolling(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        tokens_per_frame: int,
        timestep: torch.Tensor,
        dtype: torch.dtype,
        offload_context: Callable[[str], ContextManager] = _noop_offload_context,
        lidar_sweeps_per_chunk: int = 0,
    ) -> Cosmos3RollingKVCache:
        """Run the text tower once and allocate the memory of a causal multiview rollout.

        ``text_ids``/``text_mask`` hold one caption row per camera, camera order. Every media
        query of camera ``v`` reads that camera's first ``sim_auto.text_sink_tokens`` caption
        keys twice (the caption's sink, then the whole caption), as the checkpoint was trained.
        ``timestep`` is the normalized timestep of the rollout's first denoising step and
        ``dtype`` the generation dtype. A joint camera + LiDAR rollout passes the most LiDAR
        sweeps a chunk after the first holds (``lidar_sweeps_per_chunk``); its memory also holds
        the LiDAR tokens.

        Raises:
            ValueError: for a checkpoint without causal settings, inconsistent inputs or a
                caption shorter than the sink, or LiDAR sweeps on a checkpoint without the
                LiDAR stream.
        """
        if self.sim_auto is None:
            raise ValueError("Cosmos3 causal rollouts need a checkpoint with causal settings.")
        if text_ids.dim() != 2 or text_mask.shape != text_ids.shape:
            raise ValueError(
                f"Cosmos3 causal rollout expects [V, S] caption ids and mask, got "
                f"{tuple(text_ids.shape)} and {tuple(text_mask.shape)}."
            )
        lengths = [int(length) for length in text_mask.sum(dim=1).tolist()]
        sink = self.sim_auto.text_sink_tokens
        if any(length < max(sink, 1) for length in lengths):
            raise ValueError(
                f"Cosmos3 causal rollout: every caption needs at least {max(sink, 1)} tokens, "
                f"got {lengths}."
            )
        max_len = max(lengths)
        freqs_und = _multiview_text_rope_freqs(
            self.language_model.rotary_emb, max_len, lengths, text_ids.device, dtype
        )
        with offload_context("reasoner"):
            per_view_kv = self.language_model(
                text_ids[:, :max_len], text_mask[:, :max_len], freqs_und, timestep=timestep
            )
        sink_lens = [sink + length for length in lengths]

        def with_sink(per_view: torch.Tensor) -> torch.Tensor:
            rows = []
            for view, length in enumerate(lengths):
                rows.append(per_view[view, :sink])
                rows.append(per_view[view, :length])
            return torch.cat(rows, dim=0).unsqueeze(0)

        caption_kv = [(with_sink(k), with_sink(v)) for k, v in per_view_kv]
        if self.sharder.is_active:
            # Each Ulysses rank reads and writes only its block of key/value heads.
            group = self.model_config.visual_gen_mapping.ulysses_group
            rank = torch.distributed.get_rank(group=group)
            heads = caption_kv[0][0].shape[2] // torch.distributed.get_world_size(group=group)
            block = slice(rank * heads, (rank + 1) * heads)
            caption_kv = [(k[:, :, block], v[:, :, block]) for k, v in caption_kv]
        lidar_tokens_per_frame = 0
        if lidar_sweeps_per_chunk:
            lidar_tokens_per_frame = self.require_lidar_stream().tokens_per_frame
        cache = Cosmos3RollingKVCache(
            caption_kv,
            sink_lens,
            num_views=len(lengths),
            tokens_per_frame=tokens_per_frame,
            frames_per_chunk=self.sim_auto.frames_per_chunk,
            # Media positions start after the longest caption (its sink not counted).
            media_temporal_offset=max_len + self.unified_3d_mrope_temporal_modality_margin,
            lidar_tokens_per_frame=lidar_tokens_per_frame,
            lidar_sweeps_per_chunk=lidar_sweeps_per_chunk,
        )
        return cache

    def rolling_forward_inputs(
        self,
        cache: Cosmos3RollingKVCache,
        chunk: Cosmos3RollingSegment,
        *,
        Hp: int,
        Wp: int,
        fps: float,
        write_memory: bool,
        device: torch.device,
        dtype: torch.dtype,
        lidar_condition: bool = False,
    ) -> Cosmos3RollingForward:
        """Prefix keys, attention plan and rotary table of ``chunk``'s forwards.

        With ``write_memory`` the forward also writes the chunk into the memory; the caller
        commits it (``cache.commit(chunk)``) after that forward. In a joint camera + LiDAR
        rollout (a cache with the LiDAR stream) the chunk's LiDAR items follow the camera items;
        ``lidar_condition`` marks the first chunk's sweep as a measured condition sweep, which,
        like the conditioning camera frames, reads no other view.
        """
        if self.multiview_attention is None:
            raise RuntimeError(
                "Cosmos3 multiview transformer: the attention policy must be validated before "
                "a causal rollout."
            )
        num_views = cache.num_views
        if Hp * Wp != cache.tokens_per_frame:
            raise ValueError(
                f"Cosmos3 causal rollout: {Hp}x{Wp} patches per frame, the memory holds "
                f"{cache.tokens_per_frame}."
            )
        positions, _ = compute_mrope_position_ids_vision(
            num_views * chunk.num_frames,
            Hp,
            Wp,
            temporal_offset=cache.media_temporal_offset,
            fps=fps,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            enable_fps_modulation=self.enable_fps_modulation,
            start_frame_offset=chunk.start,
            temporal_position_period=chunk.num_frames,
        )
        # Controls share the target's positions.
        positions = torch.cat([positions, positions], dim=1)
        lidar_slot = None
        if cache.has_lidar:
            stream = self.require_lidar_stream()
            if stream.tokens_per_frame != cache.lidar_tokens_per_frame:
                raise ValueError(
                    f"Cosmos3 causal rollout: {stream.tokens_per_frame} tokens per LiDAR sweep, "
                    f"the memory holds {cache.lidar_tokens_per_frame}."
                )
            # Sweeps on the LiDAR clock at their absolute index, mapped onto the camera clock.
            lidar_positions, _ = compute_mrope_position_ids_vision(
                chunk.lidar_sweeps,
                stream.latent_height,
                stream.latent_width,
                temporal_offset=cache.media_temporal_offset,
                fps=stream.fps,
                base_fps=self.base_fps,
                temporal_compression_factor=stream.temporal_compression_factor,
                enable_fps_modulation=self.enable_fps_modulation,
                start_frame_offset=chunk.lidar_start,
                base_temporal_compression_factor=self.temporal_compression_factor,
            )
            positions = torch.cat([positions, lidar_positions, lidar_positions], dim=1)
            lidar_slot = stream.attention_slot(
                chunk.lidar_sweeps,
                num_control_items=1,
                attends_captions=self.multiview_attention.lidar_attends_captions,
            )
        elif chunk.lidar_sweeps:
            raise ValueError(
                f"Cosmos3 causal rollout: chunk {chunk} holds LiDAR sweeps, the memory none."
            )
        plan = build_rolling_attention_plan(
            num_views=num_views,
            tokens_per_frame=cache.tokens_per_frame,
            caption_lens=cache.caption_lens,
            chunk=chunk,
            memory=cache.memory,
            seconds_per_frame=self.temporal_compression_factor / float(fps),
            cross_view_window_bounds=self.multiview_attention.cross_view_window_bounds,
            # The conditioning frame of the first chunk reads only its own camera.
            cross_view=chunk.start > 0,
            device=device,
            lidar=lidar_slot,
            lidar_cross_view=not (lidar_condition and chunk.lidar_start == 0),
        )
        return Cosmos3RollingForward(
            chunk=chunk,
            prefix_kv=cache.prefix(),
            plan=plan,
            freqs_gen=_vision_rope_freqs(self.language_model.rotary_emb, positions, device, dtype),
            kv_destinations=cache.destinations(chunk) if write_memory else None,
        )

    def _cache_multiview_text(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        num_views: int,
        T: int,
        Hp: int,
        Wp: int,
        fps: float | None,
        num_control_items: int,
        share_vision_temporal_positions: bool,
        hidden_states: torch.Tensor,
        offload_context: Callable[[str], ContextManager],
        timestep: torch.Tensor,
        host_caption_lens: Optional[Tuple[int, ...]] = None,
        lidar_items: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Run the text tower on every camera's caption and build the attention plan.

        Each caption row is a separate causal sequence; the cached per-layer K/V are the real
        caption tokens of all cameras concatenated in camera order, ``[1, N_captions, H, D]``.
        ``lidar_items`` ``(num_items, num_sweeps, rows, cols)`` adds the LiDAR items of a joint
        sample (controls, then the target) after the camera items: their positions and their
        attention slot.

        ``host_caption_lens`` (set only in calls driven by the CUDA-graph runner: its eager
        warmup calls and the capture) are the caption lengths resolved on the host before the
        call. Then the lengths are not read from ``text_mask`` and the rotary table and plan are
        the ones built for these lengths in the runner's warmup.
        """
        if num_control_items > 0 and not share_vision_temporal_positions:
            raise NotImplementedError(
                "Cosmos3 multiview supports control and target items on one shared "
                "temporal grid only."
            )
        if hidden_states.shape[0] != 1:
            raise ValueError(
                "Cosmos3 multiview generates one sample per forward, got batch "
                f"{hidden_states.shape[0]}."
            )
        if text_ids.shape[0] != num_views or text_mask.shape != text_ids.shape:
            raise ValueError(
                f"Cosmos3 multiview expects [V={num_views}, S] caption ids and mask, got "
                f"{tuple(text_ids.shape)} and {tuple(text_mask.shape)}."
            )
        if fps is None:
            raise ValueError(
                "Cosmos3 multiview attention needs the frame rate (cross-view window)."
            )
        policy = self.multiview_attention
        if host_caption_lens is None:
            lengths = text_mask.sum(dim=1).to(device="cpu", dtype=torch.int32)
            caption_lens = [int(length) for length in lengths.tolist()]
        else:
            caption_lens = [int(length) for length in host_caption_lens]
        max_len = max(caption_lens)

        def build_freqs() -> Tuple[
            Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
        ]:
            return self._compute_multiview_rope_freqs(
                text_mask[:, :max_len],
                num_views,
                T,
                Hp,
                Wp,
                fps,
                hidden_states.device,
                hidden_states.dtype,
                num_vision_items=num_control_items + 1,
                caption_lens=caption_lens,
                lidar_items=lidar_items,
            )

        lidar_slot = None
        if lidar_items is not None:
            num_lidar_items, num_sweeps = lidar_items[:2]
            lidar_slot = self.lidar_stream.attention_slot(
                num_sweeps,
                num_control_items=num_lidar_items - 1,
                attends_captions=policy.lidar_attends_captions,
            )

        def build_plan() -> Cosmos3MultiviewAttentionPlan:
            return build_multiview_attention_plan(
                num_views=num_views,
                frames_per_view=T // num_views,
                tokens_per_frame=Hp * Wp,
                num_control_items=num_control_items,
                caption_lens=caption_lens,
                # Capture time between two latent frames of one camera.
                seconds_per_frame=self.temporal_compression_factor / float(fps),
                cross_view_window_bounds=policy.cross_view_window_bounds,
                control_attends_sensor=policy.control_attends_sensor,
                device=hidden_states.device,
                lidar=lidar_slot,
            )

        layout = (
            tuple(caption_lens),
            num_views,
            T,
            Hp,
            Wp,
            float(fps),
            num_control_items,
            policy,
            hidden_states.device,
            hidden_states.dtype,
            lidar_items,
        )
        if host_caption_lens is None:
            freqs_und, freqs_gen = build_freqs()
        else:
            freqs_und, freqs_gen = self._cuda_graph_constant(
                ("multiview_rope", *layout), build_freqs
            )
        with offload_context("reasoner"):
            per_view_kv = self.language_model(
                text_ids[:, :max_len], text_mask[:, :max_len], freqs_und, timestep=timestep
            )
        self.cached_kv = [
            (
                flatten_per_view_captions(k, caption_lens),
                flatten_per_view_captions(v, caption_lens),
            )
            for k, v in per_view_kv
        ]
        total = sum(caption_lens)
        self.cached_real_text_lens = torch.tensor([total], dtype=torch.int32)
        self.cached_real_text_lens_host = [total]
        self.cached_text_lengths_uniform = True
        self.cached_freqs_gen = freqs_gen
        if host_caption_lens is None:
            self.cached_multiview_plan = build_plan()
        else:
            self.cached_multiview_plan = self._cuda_graph_constant(
                ("multiview_plan", *layout), build_plan
            )

    def _install_rolling_forward(
        self,
        rolling: Cosmos3RollingForward,
        *,
        num_views: int,
        T: int,
        tokens_per_frame: int,
        has_control: bool,
        has_extra_modality: bool,
        fps: Optional[float],
        lidar_items: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Make one causal rollout chunk's caption/memory keys, plan and rotary table the
        forward's text cache."""
        if not self.recipe.multiview or self.sim_auto is None:
            raise ValueError("Cosmos3 rolling forward needs a causal multiview checkpoint.")
        if not has_control or has_extra_modality:
            raise ValueError(
                "Cosmos3 causal multiview rollouts take one control item and no audio or "
                "action latents."
            )
        if fps is None:
            raise ValueError("Cosmos3 causal multiview rollouts need the frame rate.")
        plan = rolling.plan
        if (
            plan.num_views != num_views
            or plan.frames_per_view * num_views != T
            or plan.tokens_per_frame != tokens_per_frame
        ):
            raise ValueError(
                f"Cosmos3 rolling forward: the plan covers {plan.num_views} cameras x "
                f"{plan.frames_per_view} frames x {plan.tokens_per_frame} tokens, the inputs "
                f"{num_views} cameras, {T} camera-major frames, {tokens_per_frame} tokens."
            )
        if plan.lidar is None and lidar_items is not None:
            raise ValueError(
                "Cosmos3 rolling forward: LiDAR latents for a chunk planned without LiDAR."
            )
        if plan.lidar is not None and (
            lidar_items is None
            or tuple(lidar_items[:2]) != (plan.lidar.num_items, plan.lidar.frames)
        ):
            raise ValueError(
                f"Cosmos3 rolling forward: the plan covers {plan.lidar.num_items} LiDAR items of "
                f"{plan.lidar.frames} sweeps, the inputs "
                f"{None if lidar_items is None else tuple(lidar_items[:2])}."
            )
        if len(rolling.prefix_kv) != len(self.gen_layers):
            raise ValueError(
                f"Cosmos3 rolling forward: {len(rolling.prefix_kv)} layers of caption and "
                f"memory keys for {len(self.gen_layers)} generation layers."
            )
        if torch.cuda.is_current_stream_capturing():
            raise NotImplementedError("Cosmos3 causal multiview rollouts run without CUDA graphs.")
        prefix_len = plan.num_prefix_tokens
        self.cached_kv = list(rolling.prefix_kv)
        self.cached_multiview_plan = plan
        self.cached_freqs_gen = rolling.freqs_gen
        self.cached_real_text_lens = torch.tensor([prefix_len], dtype=torch.int32)
        self.cached_real_text_lens_host = [prefix_len]
        self.cached_text_lengths_uniform = True

    @staticmethod
    def _multiview_noisy_frames(
        noisy_frame_mask: Optional[torch.Tensor], num_frames: int, tokens: torch.Tensor
    ) -> torch.Tensor:
        """``[T]`` bool: the latent frames being denoised (all frames without a mask)."""
        if noisy_frame_mask is None:
            return torch.ones(num_frames, dtype=torch.bool, device=tokens.device)
        if noisy_frame_mask.shape[0] != 1 or noisy_frame_mask.numel() != num_frames:
            raise ValueError(
                "Cosmos3 multiview noisy_frame_mask must be [1, 1, T, 1, 1] with "
                f"T={num_frames}, got {tuple(noisy_frame_mask.shape)}."
            )
        return noisy_frame_mask.reshape(num_frames) != 0

    def require_lidar_stream(self) -> Cosmos3LidarStreamConfig:
        """The LiDAR stream layout of the checkpoint (``multiview.lidar``).

        Raises:
            ValueError: if the checkpoint's multiview config declares no LiDAR stream.
        """
        if self.lidar_proj_in is None:
            raise ValueError(
                "Cosmos3 LiDAR latents need a checkpoint whose multiview config declares the "
                "LiDAR stream."
            )
        if self.lidar_stream is None:
            self.lidar_stream = Cosmos3LidarStreamConfig.from_multiview_config(
                self._multiview_config
            )
        return self.lidar_stream

    def _check_lidar_forward(
        self,
        lidar_latents: torch.Tensor,
        num_condition_sweeps: int,
        *,
        allow_all_clean: bool = False,
    ) -> Tuple[int, int, int, int]:
        """Validate the LiDAR items of a joint forward; ``(num_items, sweeps, rows, cols)``.

        ``allow_all_clean`` (a causal rollout's clean forward) accepts a target whose every sweep
        is clean.
        """
        stream = self.require_lidar_stream()
        if not isinstance(lidar_latents, torch.Tensor) or lidar_latents.ndim != 6:
            raise ValueError(
                "Cosmos3 LiDAR latents must be one [num_items, 1, C, S, h, w] tensor, got "
                f"{type(lidar_latents).__name__} of shape "
                f"{list(getattr(lidar_latents, 'shape', []))}."
            )
        if lidar_latents.shape[0] < 1:
            raise ValueError("Cosmos3 LiDAR: at least the LiDAR target item is required.")
        expected = (1, stream.latent_channels, lidar_latents.shape[3])
        expected += (stream.latent_height, stream.latent_width)
        if tuple(lidar_latents.shape[1:]) != expected:
            raise ValueError(
                f"Cosmos3 LiDAR items must all be [1, C, S, h, w] = {list(expected)} latents, "
                f"got {list(lidar_latents.shape[1:])}."
            )
        num_sweeps = expected[2]
        if (
            isinstance(num_condition_sweeps, bool)
            or not isinstance(num_condition_sweeps, int)
            or not 0 <= num_condition_sweeps <= num_sweeps
            or (num_condition_sweeps == num_sweeps and not allow_all_clean)
        ):
            raise ValueError(
                f"Cosmos3 LiDAR: {num_condition_sweeps!r} condition sweeps must leave at least one "
                f"of {num_sweeps} target sweeps to denoise."
            )
        return lidar_latents.shape[0], num_sweeps, stream.latent_height, stream.latent_width

    def _embed_lidar_items(
        self,
        lidar_latents: torch.Tensor,
        time_embed: torch.Tensor,
        num_condition_sweeps: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """``[1, N_lidar, D]`` tokens of the stacked LiDAR items, controls first, the target last.

        Every token gets the input projection, then the LiDAR rig row; the target's tokens
        after its ``num_condition_sweeps`` clean sweeps then get the timestep embedding.
        """
        tokens_per_frame = self.lidar_stream.tokens_per_frame
        items = []
        for index, latent in enumerate(lidar_latents):
            # The packed tokens are a strided view; contiguous so nn.Linear runs the fused-bias
            # GEMM of the reference's 2D projection and rounds like it.
            packed = pack_lidar_latent(latent.to(device=time_embed.device, dtype=dtype))
            tokens = self.lidar_proj_in(packed.contiguous())
            tokens = embed_lidar_tokens(
                tokens,
                self.rig_view_embed,
                self.multiview_rig.lidar_id,
                tokens_per_frame=tokens_per_frame,
            )
            if index == len(lidar_latents) - 1:
                # The noisy sweeps are the suffix after the clean prefix: a slice, no mask.
                tokens[:, num_condition_sweeps * tokens_per_frame :] += time_embed.to(dtype)[
                    :, None, :
                ]
            items.append(tokens)
        return torch.cat(items, dim=1)

    def _run_gen_stack(
        self,
        hidden_gen: torch.Tensor,
        freqs_gen: Tuple[torch.Tensor, torch.Tensor],
        *,
        timestep: torch.Tensor,
        layer_text_lens: Any,
        offload_context: Callable[[str], ContextManager],
        kv_destinations: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Run the generator decoder stack and its final norm on the packed sequence.

        Maps the full generation sequence ``[B, S_gen, D]`` (after the time
        embedding and any extra-modality tokens) to the normalized sequence of
        the same shape that the output projections read. Sequence-parallel
        sharding and gathering happen inside, so input and output are always
        the full sequence. Step-caching accelerators replace this method on the
        instance to skip the stack.

        A multi-camera sample runs the decomposed multiview attention plan that
        ``_cache_multiview_text`` cached with the caption K/V
        (``cached_multiview_plan``); every other sample has no plan.

        ``kv_destinations`` (a causal rollout's clean forward only) are per layer the key and
        value buffers that receive the layer's generation keys and values.
        """
        S_gen = hidden_gen.shape[1]
        hidden_gen = self.sharder.shard(hidden_gen, dim=1, pad_to_multiple=True)
        cos, sin = freqs_gen
        cos = self.sharder.shard(cos, dim=1, pad_to_multiple=True)
        sin = self.sharder.shard(sin, dim=1, pad_to_multiple=True)
        sharded_freqs_gen = (cos, sin)

        with offload_context("generator"):
            for i, layer in enumerate(self.gen_layers):
                k_und, v_und = self.cached_kv[i]
                if not self.sharder.is_active:
                    hidden_gen = layer(
                        hidden_gen,
                        k_und,
                        v_und,
                        sharded_freqs_gen,
                        timestep=timestep,
                        real_text_lens=layer_text_lens,
                        multiview_plan=self.cached_multiview_plan,
                        kv_destination=None if kv_destinations is None else kv_destinations[i],
                    )
                else:
                    hidden_gen = layer(
                        hidden_gen,
                        k_und,
                        v_und,
                        sharded_freqs_gen,
                        timestep=timestep,
                        real_text_lens=layer_text_lens,
                        global_generated_seq_len=S_gen,
                        multiview_plan=self.cached_multiview_plan,
                        kv_destination=None if kv_destinations is None else kv_destinations[i],
                    )

        hidden_gen = self.sharder.gather(hidden_gen, dim=1, unpad_to=S_gen)

        return self.norm_moe_gen(hidden_gen)

    # -------------------------------------------------------------------------
    # Sim: the chunked causal rollout
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def write_prompt_kv(
        self,
        kv_cache: PagedRolloutKVCache,
        text_ids: torch.Tensor,
        text_len: int,
        tower_len: int,
        offload_context: Callable[[str], ContextManager] = _noop_offload_context,
    ) -> None:
        """Run the reasoner tower and write every layer's K/V of the prompt at the start
        of ``kv_cache``: this rank's heads. ``text_ids`` ``[1, S]`` holds the prompt's
        ``text_len`` tokens first. The tower runs over ``tower_len`` positions, the
        prompt followed by masked padding, so it has one shape for every prompt; it is
        causal, so the padding does not change the prompt's rows, and only those are
        written. The caller opens the cache with at least ``text_len`` pinned tokens
        and commits them afterwards."""
        if text_ids.shape[0] != 1:
            raise ValueError("Cosmos3 Sim runs one video at a time.")
        if not 0 < text_len <= min(text_ids.shape[1], tower_len):
            raise ValueError(
                f"prompt length {text_len} is outside the {text_ids.shape[1]} positions given "
                f"or the {tower_len} the tower runs over"
            )
        if text_len > kv_cache.pin_tokens:
            raise ValueError(
                f"prompt of {text_len} tokens does not fit the {kv_cache.pin_tokens} pinned "
                "tokens the cache was opened with"
            )
        device, dtype = text_ids.device, self.vae2llm.weight.dtype
        ids = text_ids.new_zeros((1, tower_len))
        ids[:, :text_len] = text_ids[:, :text_len]
        mask = text_ids.new_zeros((1, tower_len))
        mask[:, :text_len] = 1
        key = (tower_len, device, dtype)
        if self._prompt_rope is None or self._prompt_rope[0] != key:
            # Text tokens count up from 0 on all three rotary axes.
            position_ids = torch.arange(tower_len, device=device).unsqueeze(0)
            self._prompt_rope = (key, self._rope_tables(position_ids, dtype))
        with offload_context("reasoner"):
            layers_kv = self.language_model(ids, mask, self._prompt_rope[1])
        # The tower computes every head; this rank's cache holds the ones its attention
        # keeps after the sequence-parallel exchange.
        backend = self.gen_layers[0].cross_attention.attn
        heads = backend.local_kv_heads if isinstance(backend, UlyssesAttention) else slice(None)
        for layer, (k, v) in enumerate(layers_kv):
            kv_cache.write_range(layer, 0, k[0, :text_len, heads], v[0, :text_len, heads])

    @torch.no_grad()
    def embed_action_rows(
        self, action_latents: torch.Tensor, domain_runs: Sequence[Tuple[int, int]]
    ) -> torch.Tensor:
        """Action rows ``[1, N, action_dim]`` as generator tokens ``[1, N, hidden_size]``:
        each row through the input projection of its embodiment, plus the action
        modality embedding, without a time embedding. ``domain_runs`` gives the
        embodiment of consecutive rows as ``(row_count, domain_id)`` pairs, in row
        order, adding up to ``N``."""
        if not self.action_gen:
            raise ValueError("Cosmos3 Sim needs the transformer's action modules.")
        rows = self.pack_action(action_latents)
        if rows.shape[0] != 1:
            raise ValueError("Cosmos3 Sim runs one video at a time.")
        if rows.dtype != self.action_proj_in.dtype:
            raise ValueError(
                "Cosmos3 action latents must match the action projection dtype: "
                f"latents={rows.dtype}, projection={self.action_proj_in.dtype}."
            )
        covered = sum(count for count, _ in domain_runs)
        if covered != rows.shape[1]:
            raise ValueError(f"embodiments given for {covered} of {rows.shape[1]} action rows")
        hidden = torch.empty(
            1, rows.shape[1], self.hidden_size, device=rows.device, dtype=rows.dtype
        )
        start = 0
        for count, domain in domain_runs:
            stop = start + count
            self.action_proj_in.project_domain(
                rows[0, start:stop], domain, out=hidden[0, start:stop]
            )
            start = stop
        return hidden.add_(self.action_modality_embed)

    def forward_causal(
        self,
        hidden_states: torch.Tensor,
        raw_timestep: Optional[torch.Tensor],
        *,
        kv_cache: PagedRolloutKVCache,
        first_frame: int,
        text_len: int,
        action_hidden: torch.Tensor,
        clean_pass: bool = False,
        null_actions: bool = False,
        fps: float | None = None,
        action_fps: float | None = None,
        offload_context: Callable[[str], ContextManager] = _noop_offload_context,
    ) -> Optional[TransformerOutput]:
        """One forward of a chunk over the K/V cache.

        ``hidden_states`` ``[1, C, n, H, W]`` are the chunk's ``n`` latent frames,
        starting at absolute latent frame ``first_frame``; ``action_hidden``
        ``[1, n * A, hidden_size]`` their action rows as tokens
        (``embed_action_rows``), frame-major. Each frame is packed as its ``A``
        action rows then its vision tokens.

        A denoising forward (``clean_pass=False``) takes the scheduler's
        ``raw_timestep`` ``[1]``, attends the whole chunk as one causal block over
        the prompt and the history and returns the video velocity. The clean pass
        runs the finished chunk without a time embedding (``raw_timestep`` is
        ``None``) as one causal block per frame, so each frame's stored K/V saw only
        frames up to itself, and returns ``None``: only the K/V it leaves in the
        cache matter. The caller commits the chunk afterwards.

        ``null_actions`` says the chunk's action rows are the null action: frame 0,
        which has no action before it, or any frame of a request without an action
        stream. In every layer such rows keep their keys and attend, and their values
        are zero, both for the chunk's own attention and in the cache, whatever
        ``action_hidden`` holds for them.
        """
        if hidden_states.shape[0] != 1:
            raise ValueError("Cosmos3 Sim runs one video at a time.")
        if not self.action_gen:
            raise ValueError("Cosmos3 Sim needs the transformer's action modules.")
        if clean_pass != (raw_timestep is None):
            raise ValueError(
                "Cosmos3 Sim: a denoising forward takes raw_timestep, a clean pass takes None."
            )
        T, H, W = hidden_states.shape[2:]
        Hp, Wp, _, _ = self._pad_to_patch_size(H, W)
        if action_hidden.shape[1] % T:
            raise ValueError(
                f"{action_hidden.shape[1]} action rows do not split over {T} latent frames"
            )
        if action_hidden.shape[2] != self.hidden_size or action_hidden.dtype != hidden_states.dtype:
            raise ValueError(
                f"Cosmos3 Sim action tokens must be [1, rows, {self.hidden_size}] in "
                f"{hidden_states.dtype}, got {tuple(action_hidden.shape)} in {action_hidden.dtype}."
            )
        packing = FramePacking(T, action_hidden.shape[1] // T, Hp * Wp)

        # fp32 tables: what the fused per-head norm+RoPE kernel reads.
        cos, sin = self._sim_rope_tables(
            packing,
            (Hp, Wp),
            first_frame,
            text_len,
            fps,
            action_fps,
            hidden_states.device,
            torch.float32,
        )
        # Denoising attends the chunk as one causal block; the clean pass as one per frame.
        kv = kv_cache.plan(packing.num_tokens, packing.tokens_per_frame if clean_pass else None)
        out = self._forward_causal_core(
            hidden_states,
            raw_timestep,
            cos,
            sin,
            action_hidden,
            kv=kv,
            packing=packing,
            clean_pass=clean_pass,
            null_actions=null_actions,
            offload_context=offload_context,
        )
        if out is None:
            return None
        return TransformerOutput(video=out, image=out)

    def _forward_causal_core(
        self,
        hidden_states: torch.Tensor,
        raw_timestep: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        action_hidden: torch.Tensor,
        *,
        kv: ForwardPlan,
        packing: FramePacking,
        clean_pass: bool,
        null_actions: bool = False,
        offload_context: Callable[[str], ContextManager] = _noop_offload_context,
    ) -> Optional[torch.Tensor]:
        """The device work of ``forward_causal``: everything after validation and the
        rotary tables. Tensors in, the video velocity out (``None`` for the clean
        pass), no host reads, so the pipeline can run it under a CUDA graph keyed on
        the tensor shapes, the packing, the pass, ``null_actions`` and
        ``kv.graph_key``."""
        T, H, W = hidden_states.shape[2:]
        hidden_vis = self.vae2llm(self.patchify(hidden_states, T, H, W))
        if not clean_pass:
            # Only noised tokens carry the timestep embedding. Action rows are
            # conditioning on this path and the clean pass holds finished frames,
            # so neither gets it.
            with torch.autocast("cuda", enabled=True, dtype=torch.float32):
                time_embed = self.time_embedder(raw_timestep * self.timestep_scale)
            hidden_vis.add_(time_embed.to(hidden_vis.dtype).unsqueeze(1))
        hidden = packing.interleave(hidden_vis, action_hidden)

        num_tokens = packing.num_tokens
        local = self.sharder.shard(hidden, dim=1, pad_to_multiple=True)
        cos = self.sharder.shard(cos, dim=1, pad_to_multiple=True)
        sin = self.sharder.shard(sin, dim=1, pad_to_multiple=True)
        assert local is not None
        # This rank's rows are the chunk's tokens from ``rank * rows`` on.
        null_action_rows = (packing, self.sharder.rank * local.shape[1]) if null_actions else None

        # The residual stream lives in ``residual``; ``x`` is the normalised input of
        # the next sub-block. Each layer's output add and the following norm are one
        # kernel, including the final norm.
        residual = local.contiguous()
        D = residual.shape[-1]
        last = len(self.gen_layers) - 1
        with offload_context("generator"):
            x = self.gen_layers[0].input_layernorm.fused(residual.view(-1, D)).view_as(residual)
            for i, layer in enumerate(self.gen_layers):
                if clean_pass and i == last:
                    # Nothing reads the last layer's output on a clean pass; the cache
                    # still needs its K/V.
                    layer.stage_kv_causal(x, (cos, sin), kv=kv, null_action_rows=null_action_rows)
                    return None
                x = layer.forward_causal(
                    x, residual, (cos, sin), kv=kv, null_action_rows=null_action_rows
                )
                next_norm = (
                    self.gen_layers[i + 1].input_layernorm if i < last else self.norm_moe_gen
                )
                next_norm.fused_add_(x.view(-1, D), residual.view(-1, D))
        hidden = x

        hidden = self.sharder.gather(hidden, dim=1, unpad_to=num_tokens)
        if packing.num_frames == 1:
            # One frame's vision rows are contiguous in the packed chunk.
            tokens = self.llm2vae(packing.vision(hidden).flatten(1, 2))
        else:
            # The vision rows of several frames are not: the output projection runs over
            # the packed chunk, action rows included (A of every A + P rows), and the
            # vision rows of its output are read as a view, so no hidden row is copied.
            tokens = packing.vision(self.llm2vae(hidden))
        return self.unpatchify(tokens, T, H, W)

    def _sim_rope_tables(
        self,
        packing: FramePacking,
        grid: Tuple[int, int],
        first_frame: int,
        text_len: int,
        fps: float | None,
        action_fps: float | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotary cos/sin ``[1, S, 1, D]`` of a chunk, built once per chunk shape and
        position: the denoising forwards and the clean pass share them."""
        fps = fps if fps is not None else self.base_fps
        action_fps = action_fps if action_fps is not None else fps
        key = (packing, grid, first_frame, text_len, fps, action_fps, device, dtype)
        if self._sim_rope is not None and self._sim_rope[0] == key:
            return self._sim_rope[1]
        ids = sim_rotary_positions(
            packing,
            first_frame=first_frame,
            grid_h=grid[0],
            grid_w=grid[1],
            text_len=text_len,
            temporal_modality_margin=self.unified_3d_mrope_temporal_modality_margin,
            fps=fps,
            action_fps=action_fps,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            enable_fps_modulation=self.enable_fps_modulation,
        )
        # Pinned, so the copy is queued behind the previous chunk's work instead of the
        # host waiting for it.
        tables = self._rope_tables(async_tensor_h2d(ids.unsqueeze(1), ids.dtype, device), dtype)
        self._sim_rope = (key, tables)
        return tables

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        raw_timestep: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        video_shape: Optional[Tuple[int, int, int]] = None,
        offload_context: Callable[[str], ContextManager] = _noop_offload_context,
        fps: float | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        audio_latents: Optional[torch.Tensor] = None,
        action_latents: Optional[torch.Tensor] = None,
        action_domain_ids: Optional[torch.Tensor] = None,
        action_noisy_mask: Optional[torch.Tensor] = None,
        action_start_frame_offset: int = 1,
        action_fps: float | None = None,
        control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        transfer_share_vision_temporal_positions: bool = True,
        view_ids: Optional[torch.Tensor] = None,
        multiview_host_inputs: Optional[MultiviewHostInputs] = None,
        lidar_latents: Optional[torch.Tensor] = None,
        lidar_num_condition_sweeps: int = 0,
        rolling: Optional[Cosmos3RollingForward] = None,
        **kwargs,
    ) -> "TransformerOutput":
        """
        Forward pass for parallel denoising.

        Args:
            hidden_states: [B, C, T, H, W] noisy latents
            timestep: Normalized diffusion timestep in [0, 1], shape [B].
            raw_timestep: Raw scheduler diffusion timestep, shape [B], used by
                the Cosmos3 time embedding path.
            text_ids: [B, S_text] tokenized text input
            text_mask: [B, S_text] attention mask for text (1=real, 0=pad)
            video_shape: (T, H, W) in latent space
            offload_context: Callable supplied by the pipeline that maps a tower
                name ("reasoner" for the understanding pathway, "generator" for
                the generation pathway) to a context manager staging that tower's
                weights onto the GPU for the duration of its execution. The
                pipeline returns a no-op context for towers that are not being
                offloaded, so the transformer itself stays offload-agnostic.
            fps: video frame rate; when provided, temporal mRoPE positions are
                 scaled to reflect real time (FPS modulation).
            noisy_frame_mask: Optional [B, 1, T, 1, 1] mask where 1=noisy (add
                timestep embedding, predict velocity) and 0=conditioned (clean
                context, skip timestep embedding).  None means all frames noisy
                (T2V mode).
            audio_latents: Optional [B, audio_dim, T_audio] noisy audio latents.
                When provided, audio tokens are appended to the generation
                sequence and an audio velocity is returned alongside the video
                velocity.  Requires ``audio_gen=True`` in the pretrained config.
            control_latents: Optional transfer-control latents. Controls are
                clean (un-noised) vision context and are packed before the
                noisy target; their outputs are discarded.
            transfer_share_vision_temporal_positions: When True (the default),
                control tokens reuse the target frames' mRoPE temporal
                coordinates, so a control patch sits at zero displacement from
                the output patch it governs and the shared coordinate carries
                the correspondence. When False they take their own positions.
            view_ids: Multiview checkpoints only: ``[V]`` physical rig ids of the cameras, in
                camera order (see ``multiview_inputs.rig_view_ids``). With one camera the
                multiview attention is plain bidirectional attention over the camera's
                caption, control and target tokens, which is the attention this forward runs
                for transfer. With ``V > 1`` cameras ``hidden_states`` and every control are
                camera-major ``[1, C, V*T, H, W]``, ``text_ids``/``text_mask`` hold one caption
                row per camera, and the generation attention is the decomposed multiview
                attention (``multiview_attention``).
            multiview_host_inputs: Multiview checkpoints only, optional: host copies of
                ``view_ids``, the caption lengths of ``text_mask`` and the noisy frames of
                ``noisy_frame_mask``. Used only to key CUDA graphs without reading the device;
                checked against the tensors when a graph is captured. Internal argument: it
                must describe the same request as the tensors (the multiview pipeline builds
                both from one request). A replay does not check it, so host values that match
                a captured graph but differ from the tensors replay that graph silently wrong.
            lidar_latents: Joint camera + LiDAR checkpoints only: the LiDAR items stacked on a
                leading dim, ``[num_items, 1, C, S, h, w]``, controls first and the target
                last. Their tokens follow the camera items in the generation stream and the
                generation attention is the decomposed multiview attention with the LiDAR
                slot, for any camera count. Supported under Ulysses sequence parallelism (the
                camera and LiDAR stream is sharded as one sequence) and under the multiview
                CUDA-graph runner (``lidar_num_condition_sweeps`` is part of its graph key).
            lidar_num_condition_sweeps: Clean leading sweeps ``P`` of the LiDAR target; its
                other sweeps get the timestep embedding. Every control sweep is clean.
            rolling: Multiview causal rollouts only: one chunk's caption and memory keys,
                attention plan and rotary table (``rolling_forward_inputs``). Then
                ``hidden_states`` and ``control_latents`` hold the chunk's frames of every
                camera, camera-major, and ``text_ids``/``text_mask`` are not read (the captions
                were encoded by ``begin_rolling``). With ``rolling.kv_destinations`` the forward
                also writes the chunk's keys and values into the rollout memory.

        Returns:
            TransformerOutput with video (and image alias) always set.
            audio is set to the predicted audio velocity when audio_latents is
            provided; otherwise None.  action is set when action_latents is provided.
            lidar is the LiDAR target's velocity when lidar_latents is provided.
        """
        del kwargs  # Kept for diffusers API compatibility.
        num_views = 1
        if self.recipe.multiview:
            num_views = self._check_multiview_forward(view_ids)
            if self.sim_auto is not None and rolling is None:
                raise ValueError(
                    "This Cosmos3 checkpoint is causal (it declares "
                    f"{SIM_AUTO_CONFIG_KEY!r}) and generates chunk by chunk: run it with "
                    "Cosmos3SimAutoPipeline."
                )
        elif view_ids is not None or multiview_host_inputs is not None:
            raise ValueError(
                "Cosmos3 view_ids and multiview_host_inputs are only accepted by multiview "
                "checkpoints."
            )
        lidar_items = None
        if lidar_latents is not None:
            if audio_latents is not None or action_latents is not None:
                raise ValueError(
                    "Cosmos3 LiDAR latents cannot be combined with audio or action latents."
                )
            lidar_items = self._check_lidar_forward(
                lidar_latents, lidar_num_condition_sweeps, allow_all_clean=rolling is not None
            )
        if timestep is None:
            raise ValueError("Cosmos3VFMTransformer.forward requires normalized timestep.")
        if raw_timestep is None:
            raise ValueError("Cosmos3VFMTransformer.forward requires raw_timestep.")

        if action_latents is not None and audio_latents is not None:
            raise ValueError(
                "Cosmos3 transformer does not support joint action and audio generation."
            )
        if action_latents is not None and not self.action_gen:
            raise ValueError(
                "Cosmos3 action generation was requested, but this transformer "
                "was initialized without action modules."
            )
        T, H, W = video_shape
        Hp, Wp, _, _ = self._pad_to_patch_size(H, W)

        hidden_gen = self.vae2llm(self.patchify(hidden_states, T, H, W))

        with torch.autocast("cuda", enabled=True, dtype=torch.float32):
            time_embed = self.time_embedder((raw_timestep * self.timestep_scale))
        time_embed = time_embed.to(hidden_states.dtype)

        if control_latents is None:
            control_lantent_list: list[torch.Tensor] = []
        elif isinstance(control_latents, torch.Tensor):
            control_lantent_list = [control_latents]
        else:
            control_lantent_list = list(control_latents)

        # In calls driven by the CUDA-graph runner (its eager warmup calls and the capture),
        # the runner has resolved the multiview host values before the call
        # (_register_multiview_cuda_graph_extra_key_fns); None in calls outside the runner.
        host_view_ids = host_caption_lens = None
        if self.recipe.multiview:
            host_view_ids = resolved_extra_key("multiview_view_ids")
            host_caption_lens = resolved_extra_key("multiview_caption_lens")
            if host_caption_lens is not None and not torch.cuda.is_current_stream_capturing():
                # The runner's warmup calls, where a device read-back is allowed.
                self._check_resolved_multiview_inputs(view_ids, text_mask, noisy_frame_mask)
        if host_caption_lens is not None:
            # A captured graph runs the text tower on its static caption inputs at every
            # replay, so a captured forward never reuses caption K/V of an earlier call.
            self.cached_kv = None

        if self.recipe.multiview:
            # Input projection, then the camera's rig row, then the timestep embedding on
            # the noisy frames only.
            hidden_gen = embed_multiview_vision_tokens(
                hidden_gen,
                view_ids,
                self.rig_view_embed,
                tokens_per_frame=Hp * Wp,
                timestep_embed=time_embed,
                noisy_frames=self._multiview_noisy_frames(noisy_frame_mask, T, hidden_gen),
                host_view_ids=host_view_ids,
            )
        elif noisy_frame_mask is not None:
            # Build per-token mask from per-frame mask.
            # noisy_frame_mask: [B, 1, T, 1, 1] → token mask: [B, T*Hp*Wp, 1]
            noisy_frame_mask = noisy_frame_mask.expand(hidden_gen.shape[0], -1, -1, -1, -1)
            token_noisy_mask = (
                noisy_frame_mask[:, 0, :, 0, 0]  # [B, T]
                .unsqueeze(-1)  # [B, T, 1]
                .expand(-1, -1, Hp * Wp)  # [B, T, Hp*Wp]
                .reshape(hidden_gen.shape[0], -1, 1)  # [B, T*Hp*Wp, 1]
            )
            hidden_gen = hidden_gen + time_embed.unsqueeze(1) * token_noisy_mask
        else:
            hidden_gen = hidden_gen + time_embed.unsqueeze(1)

        if rolling is not None:
            self._install_rolling_forward(
                rolling,
                num_views=num_views,
                T=T,
                tokens_per_frame=Hp * Wp,
                has_control=bool(control_lantent_list),
                has_extra_modality=audio_latents is not None or action_latents is not None,
                fps=fps,
                lidar_items=lidar_items,
            )
        if self.cached_kv is None and (num_views > 1 or lidar_items is not None):
            if audio_latents is not None or action_latents is not None:
                raise ValueError(
                    "Cosmos3 multiview transformer forward takes no audio or action latents."
                )
            self._cache_multiview_text(
                text_ids,
                text_mask,
                num_views=num_views,
                T=T,
                Hp=Hp,
                Wp=Wp,
                fps=fps,
                num_control_items=len(control_lantent_list),
                share_vision_temporal_positions=transfer_share_vision_temporal_positions,
                hidden_states=hidden_states,
                offload_context=offload_context,
                timestep=timestep,
                host_caption_lens=host_caption_lens,
                lidar_items=lidar_items,
            )
        if self.cached_kv is None:
            if host_caption_lens is None:
                self.cached_real_text_lens = text_mask.sum(dim=1).to(
                    device="cpu", dtype=torch.int32
                )
            else:
                self.cached_real_text_lens = torch.tensor(host_caption_lens, dtype=torch.int32)
            real_text_lens_host = [int(length) for length in self.cached_real_text_lens.tolist()]
            self.cached_real_text_lens_host = real_text_lens_host
            self.cached_text_lengths_uniform = bool(real_text_lens_host) and all(
                length == real_text_lens_host[0] for length in real_text_lens_host
            )
            max_real_len = int(self.cached_real_text_lens.max().item())
            # Trim the tower inputs as views so its per-layer K/V outputs have
            # the required length without copying every cached K/V tensor.
            text_ids_for_cache = text_ids[:, :max_real_len]
            text_mask_for_cache = text_mask[:, :max_real_len]

            def build_freqs() -> Tuple[
                Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
            ]:
                return self._compute_rope_freqs(
                    text_mask_for_cache,
                    T,
                    Hp,
                    Wp,
                    fps,
                    hidden_states.device,
                    hidden_states.dtype,
                    num_vision_items=len(control_lantent_list) + 1,
                    share_vision_temporal_positions=transfer_share_vision_temporal_positions,
                )

            if host_caption_lens is None:
                freqs_und, freqs_gen = build_freqs()
            else:
                # One camera: the rotary table is a function of the caption length, the
                # shapes, fps and the vision items, built once outside capture.
                freqs_und, freqs_gen = self._cuda_graph_constant(
                    (
                        "rope",
                        tuple(host_caption_lens),
                        T,
                        Hp,
                        Wp,
                        None if fps is None else float(fps),
                        len(control_lantent_list),
                        bool(transfer_share_vision_temporal_positions),
                        hidden_states.device,
                        hidden_states.dtype,
                    ),
                    build_freqs,
                )
            with offload_context("reasoner"):
                self.cached_kv = self.language_model(
                    text_ids_for_cache,
                    text_mask_for_cache,
                    freqs_und,
                    timestep=timestep,
                )
            self.cached_freqs_gen = freqs_gen
            # One camera runs no multiview attention plan; never one of an earlier call.
            self.cached_multiview_plan = None

        if self.cached_real_text_lens is None:
            raise RuntimeError("Cosmos3 text lengths are missing from the K/V cache.")
        if self.cached_real_text_lens_host is None:
            raise RuntimeError("Cosmos3 host text lengths are missing from the K/V cache.")
        if self.cached_text_lengths_uniform is None:
            raise RuntimeError("Cosmos3 text-length uniformity is missing from the K/V cache.")
        real_text_lens = self.cached_real_text_lens
        # The text cache is already trimmed to this shared length, so both
        # unsharded and sequence-parallel paths can stay fully compiled.
        if self.cached_text_lengths_uniform:
            layer_text_lens = None
        elif self.sharder.is_active:
            layer_text_lens = real_text_lens
        else:
            # Keep the unsharded per-sample loop traceable under fullgraph=True,
            # matching the pre-fix behavior without per-step device syncs.
            layer_text_lens = self.cached_real_text_lens_host

        # --- Extra modality token injection (mutually exclusive: action, audio or control) ---
        T_vid_tokens = hidden_gen.shape[1]  # T * Hp * Wp
        T_action = 0
        T_audio = 0
        T_control = 0
        hidden_controls: list[torch.Tensor] = []
        has_control = len(control_lantent_list) > 0

        if has_control and audio_latents is not None:
            raise ValueError(
                "Cosmos3 transfer control latents cannot be combined with sound latents"
            )
        if has_control and action_latents is not None:
            raise ValueError(
                "Cosmos3 transfer control latents cannot be combined with action latents"
            )

        action_domain_ids_tensor = action_domain_ids
        if action_latents is not None and self.action_gen:
            # FUTURE(action+audio): concat order is control|video|action|audio; adjust slices below.
            if action_domain_ids_tensor is None:
                action_domain_ids_tensor = torch.zeros(
                    action_latents.shape[0], dtype=torch.long, device=action_latents.device
                )
            if not self.domain_ids_validated:
                # Once per request, alongside the other first-step host work.
                self.action_proj_in.validate_domain_ids(
                    action_domain_ids_tensor.to(dtype=torch.long).reshape(-1)
                )
                self.domain_ids_validated = True
            T_action = action_latents.shape[1]
            # Checked, not cast: bmm in DomainAwareLinear needs the latents to
            # match the projection weights, and silently converting a whole
            # stream every step would hide the misconfiguration that produced
            # the mismatch.
            if action_latents.dtype != self.action_proj_in.dtype:
                raise ValueError(
                    "Cosmos3 action latents must match the action projection dtype: "
                    f"latents={action_latents.dtype}, projection={self.action_proj_in.dtype}."
                )
            hidden_action = self.action_proj_in(
                self.pack_action(action_latents), action_domain_ids_tensor
            )
            hidden_action = hidden_action + self.action_modality_embed.to(hidden_action.dtype)
            if action_noisy_mask is None:
                hidden_action = hidden_action + time_embed.unsqueeze(1)
            else:
                hidden_action = hidden_action + time_embed.unsqueeze(1) * action_noisy_mask.to(
                    hidden_action.dtype
                )
            hidden_gen = torch.cat([hidden_gen, hidden_action], dim=1)
            # The rotary table is request-invariant: chunk size, prompt lengths,
            # fps and the frame offset are all fixed once the request starts.
            # Recomputing it per step costs a device-to-host sync per batch
            # element (the prompt-length readback), an H2D copy of the position
            # ids, and two concatenations -- all for the same numbers.
            if self.cached_freqs_gen_combined is None:
                effective_action_fps = (
                    action_fps if action_fps is not None else (fps or self.base_fps)
                )
                cos_a, sin_a = self._compute_action_rope_freqs(
                    T_action,
                    text_mask,
                    float(effective_action_fps),
                    action_start_frame_offset,
                    hidden_states.device,
                    hidden_gen.dtype,
                )
                cos_v, sin_v = self.cached_freqs_gen
                self.cached_freqs_gen_combined = (
                    torch.cat([cos_v, cos_a], dim=1),
                    torch.cat([sin_v, sin_a], dim=1),
                )
            freqs_gen_combined = self.cached_freqs_gen_combined
        elif audio_latents is not None and self.audio_gen:
            T_audio = audio_latents.shape[2]
            hidden_audio = self.pack_audio_latents(audio_latents).to(hidden_gen.dtype)
            hidden_audio = self.audio2llm(hidden_audio) + self.audio_modality_embed
            hidden_audio = hidden_audio + time_embed.unsqueeze(1)
            hidden_gen = torch.cat([hidden_gen, hidden_audio], dim=1)
            if self.cached_freqs_gen_combined is None:
                cos_a, sin_a = self._compute_audio_rope_freqs(
                    T_audio,
                    text_mask,
                    float(self.audio_latent_fps),
                    hidden_states.device,
                    hidden_gen.dtype,
                )
                cos_v, sin_v = self.cached_freqs_gen
                self.cached_freqs_gen_combined = (
                    torch.cat([cos_v, cos_a], dim=1),
                    torch.cat([sin_v, sin_a], dim=1),
                )
            freqs_gen_combined = self.cached_freqs_gen_combined
        elif has_control:
            for idx, control in enumerate(control_lantent_list):
                if control.shape != hidden_states.shape:
                    raise ValueError(
                        "Cosmos3 transfer control latent shape must match target latent shape: "
                        f"control[{idx}]={tuple(control.shape)}, target={tuple(hidden_states.shape)}."
                    )
                hidden_control = self.vae2llm(
                    self.patchify(
                        control.to(device=hidden_gen.device, dtype=hidden_gen.dtype), T, H, W
                    )
                )
                if self.recipe.multiview:
                    # Controls carry their camera's rig row and no timestep embedding.
                    hidden_control = embed_multiview_vision_tokens(
                        hidden_control,
                        view_ids,
                        self.rig_view_embed,
                        tokens_per_frame=Hp * Wp,
                        host_view_ids=host_view_ids,
                    )
                hidden_controls.append(hidden_control)
                T_control += hidden_control.shape[1]
            hidden_gen = torch.cat([*hidden_controls, hidden_gen], dim=1)
            freqs_gen_combined = self.cached_freqs_gen
        else:
            freqs_gen_combined = self.cached_freqs_gen

        # LiDAR items follow the camera items; their positions are part of the cached table.
        # Under Ulysses the whole stream is sharded in _run_gen_stack and the plan stays global.
        T_lidar = 0
        if lidar_items is not None:
            hidden_lidar = self._embed_lidar_items(
                lidar_latents, time_embed, lidar_num_condition_sweeps, hidden_gen.dtype
            )
            T_lidar = hidden_lidar.shape[1]
            hidden_gen = torch.cat([hidden_gen, hidden_lidar], dim=1)
        # --------------------------------------------------------------------------

        gen_stack_kwargs = {}
        if rolling is not None and rolling.kv_destinations is not None:
            gen_stack_kwargs["kv_destinations"] = rolling.kv_destinations
        hidden_gen = self._run_gen_stack(
            hidden_gen,
            freqs_gen_combined,
            timestep=timestep,
            layer_text_lens=layer_text_lens,
            offload_context=offload_context,
            **gen_stack_kwargs,
        )

        # --- Decode video velocity ------------------------------------------------
        video_vel = self.unpatchify(
            self.llm2vae(hidden_gen[:, T_control : T_control + T_vid_tokens]), T, H, W
        )

        # --- Decode extra-modality velocity (action XOR audio; follows video) ---
        # Sequence layout is control|video|action-or-audio. Controls are prepended
        # and are mutually exclusive with both action and audio, so T_control is
        # zero whenever this span is non-empty; carrying it keeps the offset right
        # if that exclusion is ever relaxed.
        extra_start = T_control + T_vid_tokens
        audio_vel = None
        if T_audio > 0 and audio_latents is not None and self.audio_gen:
            audio_vel = self.unpack_audio_latents(
                self.llm2audio(hidden_gen[:, extra_start : extra_start + T_audio])
            )

        action_vel = None
        if T_action > 0 and action_latents is not None and self.action_gen:
            assert action_domain_ids_tensor is not None
            action_vel = self.unpack_action(
                self.action_proj_out(
                    hidden_gen[:, extra_start : extra_start + T_action],
                    action_domain_ids_tensor,
                )
            )

        lidar_vel = None
        if lidar_items is not None:
            # Only the target item is denoised; the controls' outputs are discarded. The
            # projection reads contiguous tokens, as the input projection does.
            target_len = T_lidar // lidar_items[0]
            target_start = T_control + T_vid_tokens + T_lidar - target_len
            target_tokens = hidden_gen[:, target_start : target_start + target_len].contiguous()
            lidar_vel = unpack_lidar_tokens(
                self.lidar_proj_out(target_tokens),
                lidar_latents[-1].shape,
            )

        return TransformerOutput(
            video=video_vel, image=video_vel, audio=audio_vel, action=action_vel, lidar=lidar_vel
        )

    def load_weights(self, weights: dict) -> None:
        """Load a Cosmos3 diffusion-transformer checkpoint, including Edge-FP8.

        Expects tensor names as in ``diffusion_pytorch_model.safetensors.index.json``
        (e.g. ``layers.{i}.self_attn.to_q.weight``, ``proj_in.weight``). A missing
        required weight raises ``ValueError``. An unrecognized key is logged and
        left unloaded.

        Multiview checkpoints load strictly: every tensor must either map onto a
        constructed parameter with its exact shape or be named in
        ``COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS``; anything else raises ``ValueError``.
        The ``lidar_proj_*`` tensors load when the multiview config declares the LiDAR
        stream and are skipped otherwise (``COSMOS3_MULTIVIEW_LIDAR_PROJECTION_KEYS``).
        """
        remapped = {}
        skipped_keys = []
        strict = self.recipe.multiview
        unused_keys = COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS
        if self.lidar_proj_in is None:
            unused_keys = {**unused_keys, **COSMOS3_MULTIVIEW_LIDAR_PROJECTION_KEYS}
        if strict and self.multiview_attention is None:
            raise RuntimeError(
                "Cosmos3 multiview transformer: the checkpoint's root config.json attention "
                "policy must be validated (set multiview_attention) before loading weights."
            )
        rejected_keys = []
        # Destination name -> checkpoint key it was mapped from.
        dest_sources = {}

        def _map(dest: str, src_key: str, value: torch.Tensor) -> None:
            # In strict mode two checkpoint tensors (e.g. "model.X" and "X") must
            # never land on one destination; otherwise the later one wins.
            if strict and dest in dest_sources:
                raise ValueError(
                    f"Cosmos3 multiview checkpoint: tensors {dest_sources[dest]!r} and "
                    f"{src_key!r} both map to {dest!r}"
                )
            dest_sources[dest] = src_key
            remapped[dest] = value

        for key, value in weights.items():
            action, mapped = remap_cosmos3_checkpoint_key(key)
            if strict:
                normalized = key[len("model.") :] if key.startswith("model.") else key
                if normalized in unused_keys:
                    skipped_keys.append(normalized)
                elif normalized.startswith(
                    ("rig_view_embed.", "lidar_proj_in.", "lidar_proj_out.")
                ):
                    _map(normalized, key, value)
                elif action == "remap":
                    _map(mapped, key, value)
                else:
                    # Quantizer buffers, other "skip" tensors and unmatched names are
                    # neither mapped nor allow-listed.
                    rejected_keys.append(key)
                continue
            if action == "quantizer":
                continue
            if action == "skip":
                skipped_keys.append(mapped)
                continue
            if action == "unmatched":
                if mapped.startswith("layers."):
                    logger.warning(f"Unmatched layer key: {key}")
                else:
                    logger.warning(f"Skipping unknown checkpoint key: {key}")
                continue
            remapped[mapped] = value

        if rejected_keys:
            preview = ", ".join(rejected_keys[:10])
            suffix = " ..." if len(rejected_keys) > 10 else ""
            raise ValueError(
                f"Cosmos3 multiview checkpoint has {len(rejected_keys)} unrecognized tensor(s) "
                f"that are neither mapped nor allow-listed: {preview}{suffix}"
            )

        # --- Load using DynamicLinearWeightLoader (handles QKV/gate_up fusion + quantization) ---
        params_map = {
            "qkv_proj": ["to_q", "to_k", "to_v"],
            "gate_up_proj": ["gate_proj", "up_proj"],
        }
        loader = DynamicLinearWeightLoader(self.model_config, params_map=params_map)

        # Coverage is default-fail in both directions: every parameter of every
        # constructed module must receive a checkpoint tensor, and every mapped
        # checkpoint tensor must land on a parameter. The remap-stage skip list
        # above is the only source of intentional omissions.
        missing = []
        consumed = set()

        def _check_shape(dest: str, expected: Tuple[int, ...], tensor: torch.Tensor) -> None:
            # Tensor.copy_ broadcasts, so in strict mode a tensor must match its
            # destination exactly (e.g. a [1, H] tensor must not fill a [12, H] table).
            if strict and tuple(tensor.shape) != tuple(expected):
                raise ValueError(
                    f"Cosmos3 multiview checkpoint: tensor {dest_sources.get(dest, dest)!r} "
                    f"(mapped to {dest!r}) has shape {tuple(tensor.shape)}, "
                    f"expected {tuple(expected)}"
                )

        def _check_linear_shapes(module: Linear, prefixes: list) -> None:
            # Checkpoint tensors are full-size; the expected per-source shape is
            # known only for an unsharded Linear (Linear.out_features/in_features
            # are per-rank sizes).
            if module.tp_size > 1 and module.tp_mode is not None:
                raise ValueError(
                    f"Cosmos3 multiview checkpoint: strict shape verification supports "
                    f"unsharded Linear modules only; {prefixes[0]!r} is tensor-parallel "
                    f"(tp_size={module.tp_size})"
                )
            if len(prefixes) == 1:
                out_sizes = [module.out_features]
            else:
                # Fused sources, in params_map order: q/k/v or gate/up.
                shard_keys = ("q", "k", "v") if len(prefixes) == 3 else ("gate", "up")
                mapping = module.fused_weight_shard_indices_mapping
                if mapping is None or any(s not in mapping for s in shard_keys):
                    raise ValueError(
                        f"Cosmos3 multiview checkpoint: fused Linear for {prefixes} has no "
                        f"per-source shard sizes to verify shapes against"
                    )
                out_sizes = [mapping[s][1] for s in shard_keys]
            has_bias = getattr(module, "bias", None) is not None
            leaves = ("weight", "bias") if has_bias else ("weight",)
            absent = [prefix + leaf for prefix in prefixes for leaf in leaves]
            absent = [key for key in absent if key not in remapped]
            if absent:
                raise ValueError(
                    f"Cosmos3 multiview checkpoint is missing {absent} for the Linear loaded "
                    f"from {[prefix.rstrip('.') for prefix in prefixes]}"
                )
            for prefix, out_size in zip(prefixes, out_sizes):
                weight_key = prefix + "weight"
                _check_shape(weight_key, (out_size, module.in_features), remapped[weight_key])
                if has_bias:
                    bias_key = prefix + "bias"
                    _check_shape(bias_key, (out_size,), remapped[bias_key])

        for param_name, param in self._parameters.items():
            if param is None:
                continue
            if param_name in remapped:
                _check_shape(param_name, param.shape, remapped[param_name])
                param.data.copy_(remapped[param_name].to(param.dtype))
                consumed.add(param_name)
            else:
                missing.append(param_name)

        def _linear_source_prefixes(module: Linear, name: str) -> list:
            weights_config = getattr(module, "weights_loading_config", None)
            weight_mode = getattr(weights_config, "weight_mode", None)
            if weight_mode in (WeightMode.FUSED_QKV_LINEAR, WeightMode.FUSED_GATE_UP_LINEAR):
                parent = name.rsplit(".", 1)[0]
                for suffix, sources in loader.params_map.items():
                    if name == suffix or name.endswith("." + suffix):
                        return [f"{parent}.{source}." for source in sources]
            return [f"{name}."]

        for name, module in self.named_modules():
            if not name or len(module._parameters) == 0:
                continue

            if isinstance(module, Linear):
                weight_dicts = loader.get_linear_weights(module, name, remapped)
                # Fused sources yield one dict each; an empty dict means that
                # source is absent, so a partially covered fusion also fails.
                if weight_dicts and all(weight_dicts):
                    prefixes = _linear_source_prefixes(module, name)
                    if strict:
                        _check_linear_shapes(module, prefixes)
                    loader.load_linear_weights(module, name, weight_dicts)
                    if strict:
                        # Only the tensors the Linear loader reads count as consumed:
                        # the weight, and the bias when the module has one. Anything
                        # else under the prefix (including pre-quantized scales, which
                        # no multiview checkpoint carries) stays unconsumed and raises.
                        has_bias = getattr(module, "bias", None) is not None
                        leaves = ("weight", "bias") if has_bias else ("weight",)
                        consumed.update(
                            p + leaf for p in prefixes for leaf in leaves if p + leaf in remapped
                        )
                    else:
                        consumed.update(
                            k for k in remapped if any(k.startswith(p) for p in prefixes)
                        )
                else:
                    missing.append(f"{name}(Linear)")
            else:
                module_weights = loader.filter_weights(name, remapped)
                for param_name, param in module._parameters.items():
                    if param is None:
                        continue
                    if param_name in module_weights:
                        _check_shape(
                            f"{name}.{param_name}", param.shape, module_weights[param_name]
                        )
                        param.data.copy_(module_weights[param_name].to(param.dtype))
                        consumed.add(f"{name}.{param_name}")
                    else:
                        missing.append(f"{name}.{param_name}")

        if missing:
            preview = ", ".join(missing[:10])
            suffix = " ..." if len(missing) > 10 else ""
            raise ValueError(
                f"Cosmos3 checkpoint is missing weights for {len(missing)} constructed "
                f"parameter(s)/module(s): {preview}{suffix}"
            )
        unconsumed = [k for k in remapped if k not in consumed]
        if unconsumed:
            preview = ", ".join(unconsumed[:10])
            suffix = " ..." if len(unconsumed) > 10 else ""
            message = (
                f"{len(unconsumed)} mapped checkpoint tensor(s) matched no constructed "
                f"parameter: {preview}{suffix}"
            )
            if strict:
                raise ValueError(f"Cosmos3 multiview checkpoint: {message}")
            logger.warning(message)
        if strict:
            for k in sorted(set(skipped_keys)):
                logger.info(f"Skipped intentionally unused checkpoint tensor {k}: {unused_keys[k]}")
        elif skipped_keys:
            logger.info(
                f"Skipped {len(skipped_keys)} intentionally unused checkpoint tensors "
                f"(lm_head / und final norm / action heads): "
                f"{', '.join(sorted(set(k.split('.')[0] for k in skipped_keys)))}"
            )

    def post_load_weights(self) -> None:
        """Post-load processing: dtype conversion and Linear finalization."""
        target_dtype = self.model_config.torch_dtype

        self.time_embedder.to(torch.float32)
        self.language_model.embed_tokens.to(target_dtype)
        self.vae2llm.to(target_dtype)
        self.llm2vae.to(target_dtype)
        if self.recipe.multiview:
            self.rig_view_embed.to(target_dtype)
        if self.lidar_proj_in is not None:
            self.lidar_proj_in.to(target_dtype)
            self.lidar_proj_out.to(target_dtype)

        if self.audio_gen:
            self.audio2llm.to(target_dtype)
            self.llm2audio.to(target_dtype)
            self.audio_modality_embed.data = self.audio_modality_embed.data.to(target_dtype)

        if self.action_gen:
            self.action_modality_embed.data = self.action_modality_embed.data.to(target_dtype)
            self.action_proj_in.post_load_weights()
            self.action_proj_out.post_load_weights()

        for _, module in self.named_modules():
            if isinstance(module, Linear) or isinstance(module, Qwen3VLTextRMSNorm):
                module.post_load_weights()

        # Second pass: GatedMLP and Attention validate invariants across their
        # own projections, so they must run after those projections finalize.
        # named_modules() yields parents before children, so folding this into
        # the loop above would check the scales too early.
        for _, module in self.named_modules():
            if isinstance(module, (GatedMLP, Attention)):
                module.post_load_weights()

        self._maybe_install_step_precision()

    def _maybe_install_step_precision(self) -> None:
        """Honor the checkpoint's ``diffusion_step_policy``, if it declares one.

        Runs last: the wrapper only ever needs to dispatch ``apply``, and the
        projections must already be finalized. The policy is the checkpoint's
        to state -- it ships only with the builds whose calibration needs it --
        so there is no default to apply when it is absent, and no knob here to
        turn it on for a checkpoint that did not ask.

        Only static FP8 qualifies: under dynamic quantization the scale is
        derived per call, so there is no calibration mismatch to avoid.
        """
        policy = parse_diffusion_step_policy(
            getattr(self.model_config.pretrained_config, "quantization_config", None)
        )
        if policy is None:
            return
        if not uses_static_fp8(self.model_config):
            logger.warning(
                "Checkpoint declares a diffusion_step_policy but this run is not static "
                "per-tensor FP8, so the policy does not apply and is ignored."
            )
            return

        self.step_precision_controller = StepPrecisionController(
            first_steps=policy.first_steps,
            last_steps=policy.last_steps,
        )
        # The generation tower follows the step windows. The reasoner's
        # precision is stated outright: it runs once per request, on whichever
        # transformer call builds its KV cache, so deriving it from a step index
        # would match the policy only by coincidence.
        wrapped = install_step_precision([self.gen_layers], self.step_precision_controller)
        if policy.reasoner_high_precision:
            wrapped += install_step_precision(
                [self.language_model.layers], self.step_precision_controller, always_high=True
            )
        if wrapped == 0:
            logger.warning(
                "Checkpoint declares a diffusion_step_policy, but no static-FP8 linears "
                "were found to wrap; every step will run fully quantized."
            )
            self.step_precision_controller = None
            return
        logger.info(
            f"Cosmos3 diffusion_step_policy: {wrapped} FP8 linears wrapped; first "
            f"{policy.first_steps} and last {policy.last_steps} denoising steps run with "
            f"BF16 activations, reasoner "
            f"{'always BF16' if policy.reasoner_high_precision else 'native'}."
        )

    def set_denoising_step(self, step_index: int, num_steps: int) -> None:
        """Select this step's activation precision, before any transformer call.

        Called once per denoising step so a step's conditional and
        unconditional CFG branches cannot disagree.
        """
        if self.step_precision_controller is not None:
            self.step_precision_controller.set_step(step_index, num_steps)

    def reset_denoising_step(self) -> None:
        """Drop per-request precision state so it cannot leak into the next request."""
        if self.step_precision_controller is not None:
            self.step_precision_controller.reset()
