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
"""Checkpoint-like random weights for the Cosmos3 multiview random-weight tests.

The random-weight tests build reduced multiview transformers. Their weights are drawn per
tensor group with the mean and standard deviation of that group in the released
``nvidia/Cosmos3-Nano-Transfer-Auto`` transformer, so that the test models see weight
magnitudes like the checkpoint's (norm weights far from 1, small projection weights).
"""

import re
from typing import Dict, Mapping, Sequence, Tuple

import torch

# Per tensor group of the nvidia/Cosmos3-Nano-Transfer-Auto transformer checkpoint (Hugging
# Face revision cac0f44fef169a4d2271c5a2008717c7913da041; 809
# tensors, 39 groups; ``layers.*`` groups one tensor of each of the 36 layers):
# ``(mean, std, checkpoint shape)``. mean and std are the per-tensor mean and standard
# deviation averaged over the tensors of the group, rounded to 4 significant digits. Derived
# offline from the checkpoint's safetensors shards; no checkpoint is read at test time.
COSMOS3_TRANSFER_AUTO_WEIGHT_STATS: Dict[str, Tuple[float, float, Tuple[int, ...]]] = {
    "embed_tokens.weight": (1.436e-05, 0.02109, (151936, 4096)),
    "layers.*.input_layernorm.weight": (0.8048, 0.3339, (4096,)),
    "layers.*.input_layernorm_moe_gen.weight": (0.08487, 0.03018, (4096,)),
    "layers.*.mlp.down_proj.weight": (1.204e-07, 0.02498, (4096, 12288)),
    "layers.*.mlp.gate_proj.weight": (1.137e-05, 0.02611, (12288, 4096)),
    "layers.*.mlp.up_proj.weight": (-1.82e-07, 0.0251, (12288, 4096)),
    "layers.*.mlp_moe_gen.down_proj.weight": (1.775e-07, 0.02202, (4096, 12288)),
    "layers.*.mlp_moe_gen.gate_proj.weight": (5.259e-05, 0.02241, (12288, 4096)),
    "layers.*.mlp_moe_gen.up_proj.weight": (-1.896e-06, 0.02133, (12288, 4096)),
    "layers.*.post_attention_layernorm.weight": (0.5647, 0.1209, (4096,)),
    "layers.*.post_attention_layernorm_moe_gen.weight": (0.2048, 0.07196, (4096,)),
    "layers.*.self_attn.add_k_proj.weight": (7.724e-07, 0.01872, (1024, 4096)),
    "layers.*.self_attn.add_q_proj.weight": (-5.118e-07, 0.02004, (4096, 4096)),
    "layers.*.self_attn.add_v_proj.weight": (-4.281e-06, 0.02498, (1024, 4096)),
    "layers.*.self_attn.norm_added_k.weight": (1.045, 0.5622, (128,)),
    "layers.*.self_attn.norm_added_q.weight": (1.083, 0.4997, (128,)),
    "layers.*.self_attn.norm_k.weight": (1.768, 0.8236, (128,)),
    "layers.*.self_attn.norm_q.weight": (1.661, 0.4802, (128,)),
    "layers.*.self_attn.to_add_out.weight": (-9.274e-07, 0.02312, (4096, 4096)),
    "layers.*.self_attn.to_k.weight": (2.113e-06, 0.02424, (1024, 4096)),
    "layers.*.self_attn.to_out.weight": (3.974e-08, 0.02512, (4096, 4096)),
    "layers.*.self_attn.to_q.weight": (-8.423e-07, 0.02459, (4096, 4096)),
    "layers.*.self_attn.to_v.weight": (4.141e-06, 0.02757, (1024, 4096)),
    "lidar_proj_in.bias": (7.597e-05, 0.003357, (4096,)),
    "lidar_proj_in.weight": (0.000138, 0.07623, (4096, 128)),
    "lidar_proj_out.bias": (0.0003182, 0.002617, (128,)),
    "lidar_proj_out.weight": (-2.19e-05, 0.02337, (128, 4096)),
    "lm_head.weight": (-0.0002202, 0.02474, (151936, 4096)),
    "norm.weight": (2.063, 0.4073, (4096,)),
    "norm_moe_gen.weight": (0.05536, 0.1787, (4096,)),
    "proj_in.bias": (-0.0008899, 0.01435, (4096,)),
    "proj_in.weight": (6.486e-06, 0.0173, (4096, 192)),
    "proj_out.bias": (0.0009288, 0.03258, (192,)),
    "proj_out.weight": (1.529e-05, 0.01665, (192, 4096)),
    "rig_view_embed.weight": (8.177e-05, 0.005223, (12, 4096)),
    "time_embedder.linear_1.bias": (-0.001973, 0.01077, (4096,)),
    "time_embedder.linear_1.weight": (-0.001842, 0.01133, (4096, 256)),
    "time_embedder.linear_2.bias": (-0.002134, 0.01101, (4096,)),
    "time_embedder.linear_2.weight": (7.458e-05, 0.007459, (4096, 4096)),
}

# 2-D groups that are embedding tables (rows looked up, not a matrix product): no fan-in.
_EMBEDDING_GROUPS = frozenset({"embed_tokens.weight", "rig_view_embed.weight"})


def _weight_group(key: str) -> str:
    group = re.sub(r"^layers\.\d+\.", "layers.*.", key)
    if group not in COSMOS3_TRANSFER_AUTO_WEIGHT_STATS:
        raise KeyError(
            f"No checkpoint statistics for tensor {key!r} (group {group!r}); add its group "
            "to COSMOS3_TRANSFER_AUTO_WEIGHT_STATS."
        )
    return group


def checkpoint_like_weights(
    shapes: Mapping[str, Sequence[int]], seed: int = 0
) -> Dict[str, torch.Tensor]:
    """Float32 random tensors of ``shapes`` (checkpoint keys) with checkpoint statistics.

    Each tensor is drawn from ``normal(mean, std)`` of its group in
    :data:`COSMOS3_TRANSFER_AUTO_WEIGHT_STATS` (``layers.<i>.`` keys use the ``layers.*.``
    group):

    * 1-D tensors (norm weights, biases) and the rows of embedding tables
      (``embed_tokens``, ``rig_view_embed``): the group's checkpoint mean and std.
    * 2-D linear weights ``[out, in]``: the group's checkpoint mean, and the checkpoint std
      scaled by ``sqrt(checkpoint_in / in)``, where ``checkpoint_in`` is the checkpoint's
      input width of that weight. A reduced test model then keeps the checkpoint's
      per-output magnitude (the std of one output of the product with a unit-variance
      input); at the checkpoint's input width the std is exactly the checkpoint's.

    Args:
        shapes: checkpoint tensor key -> shape, in the order the tensors are drawn.
        seed: seed of the one CPU generator all tensors are drawn from, in ``shapes`` order.

    Raises:
        KeyError: on a key whose group has no statistics (no fallback, so a new parameter
            needs an entry).
        ValueError: on a tensor that is neither 1-D nor 2-D, or whose number of dimensions
            differs from that of its group's checkpoint tensors.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = {}
    for key, shape in shapes.items():
        group = _weight_group(key)
        mean, std, checkpoint_shape = COSMOS3_TRANSFER_AUTO_WEIGHT_STATS[group]
        shape = tuple(shape)
        if len(shape) not in (1, 2):
            raise ValueError(f"Tensor {key!r} of shape {shape} is neither 1-D nor 2-D.")
        if len(shape) != len(checkpoint_shape):
            raise ValueError(
                f"Tensor {key!r} of shape {shape} is {len(shape)}-D, but its group {group!r} "
                f"is {len(checkpoint_shape)}-D in the checkpoint."
            )
        if len(shape) == 2 and group not in _EMBEDDING_GROUPS:
            std = std * (checkpoint_shape[1] / shape[1]) ** 0.5
        weights[key] = torch.randn(shape, generator=generator) * std + mean
    return weights


def multiview_checkpoint_shapes(cfg) -> Dict[str, Tuple[int, ...]]:
    """Every tensor of a multiview transformer checkpoint (diffusers key layout of the
    release) for the reduced transformer config ``cfg``, with its shape."""
    h, d = cfg.hidden_size, cfg.head_dim
    q_dim = cfg.num_attention_heads * d
    kv_dim = cfg.num_key_value_heads * d
    inter = cfg.intermediate_size
    lidar_dim = 128
    shapes = {
        "embed_tokens.weight": (cfg.vocab_size, h),
        "lm_head.weight": (cfg.vocab_size, h),
        "norm.weight": (h,),
        "norm_moe_gen.weight": (h,),
        "proj_in.weight": (h, cfg.patch_latent_dim),
        "proj_in.bias": (h,),
        "proj_out.weight": (cfg.patch_latent_dim, h),
        "proj_out.bias": (cfg.patch_latent_dim,),
        "time_embedder.linear_1.weight": (h, 256),
        "time_embedder.linear_1.bias": (h,),
        "time_embedder.linear_2.weight": (h, h),
        "time_embedder.linear_2.bias": (h,),
        "rig_view_embed.weight": (cfg.multiview["rig_view_embedding"]["num_embeddings"], h),
        "lidar_proj_in.weight": (h, lidar_dim),
        "lidar_proj_in.bias": (h,),
        "lidar_proj_out.weight": (lidar_dim, h),
        "lidar_proj_out.bias": (lidar_dim,),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        shapes.update(
            {
                f"{p}.self_attn.to_q.weight": (q_dim, h),
                f"{p}.self_attn.to_k.weight": (kv_dim, h),
                f"{p}.self_attn.to_v.weight": (kv_dim, h),
                f"{p}.self_attn.to_out.weight": (h, q_dim),
                f"{p}.self_attn.norm_q.weight": (d,),
                f"{p}.self_attn.norm_k.weight": (d,),
                f"{p}.self_attn.add_q_proj.weight": (q_dim, h),
                f"{p}.self_attn.add_k_proj.weight": (kv_dim, h),
                f"{p}.self_attn.add_v_proj.weight": (kv_dim, h),
                f"{p}.self_attn.to_add_out.weight": (h, q_dim),
                f"{p}.self_attn.norm_added_q.weight": (d,),
                f"{p}.self_attn.norm_added_k.weight": (d,),
                f"{p}.input_layernorm.weight": (h,),
                f"{p}.input_layernorm_moe_gen.weight": (h,),
                f"{p}.post_attention_layernorm.weight": (h,),
                f"{p}.post_attention_layernorm_moe_gen.weight": (h,),
                f"{p}.mlp.gate_proj.weight": (inter, h),
                f"{p}.mlp.up_proj.weight": (inter, h),
                f"{p}.mlp.down_proj.weight": (h, inter),
                f"{p}.mlp_moe_gen.gate_proj.weight": (inter, h),
                f"{p}.mlp_moe_gen.up_proj.weight": (inter, h),
                f"{p}.mlp_moe_gen.down_proj.weight": (h, inter),
            }
        )
    return shapes


def checkpoint_like_multiview_weights(cfg, seed: int = 0) -> Dict[str, torch.Tensor]:
    """A complete synthetic multiview checkpoint for ``cfg`` with checkpoint-like weights
    (:func:`checkpoint_like_weights` of :func:`multiview_checkpoint_shapes`)."""
    return checkpoint_like_weights(multiview_checkpoint_shapes(cfg), seed=seed)
