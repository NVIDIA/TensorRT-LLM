# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remove the large constant part of the keys before an FP8 KV cache stores them.

The K projection of the Qwen2 and Qwen2.5 models has a bias of up to 432 in a few RoPE pairs. These
pairs rotate slowly, so the bias adds almost the same vector to all keys of a head. E4M3 has a step
of 32 above 256. An FP8 KV cache then rounds away the small differences between the keys.

A constant vector ``c`` that is subtracted from all keys of a head adds ``-q . c`` to all scores of
a query. Softmax ignores such a constant, so the attention output does not change.
``Fp8KeyShiftMixin`` uses the mean of the rotated bias as ``c``. It changes the keys before the
RoPE, so every RoPE implementation works. The rotated key at position ``p`` is
``R(p) (k - R(-p) c) = R(p) k - c``.
"""

import dataclasses
import os
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from tensorrt_llm.logger import logger

from ..utils import maybe_compile

if TYPE_CHECKING:
    from tensorrt_llm.models.modeling_utils import QuantConfig

    from .backends import AttentionMetadata
    from .backends.interface import PositionalEmbeddingParams

FP8_KEY_SHIFT_ENV = "TRTLLM_FP8_KV_KEY_SHIFT"

# The mean of the rotated bias covers at most this many positions. The number does not depend on the
# max_seq_len of a server, because servers that exchange KV caches need the same shift.
MAX_MEAN_POSITIONS = 2048

# The bias turns away from its mean at larger positions. If a coordinate differs from the mean by
# more than this, the output of the FP8 KV cache can differ clearly from a BF16 KV cache.
MAX_BIAS_REMAINDER = 96.0

# Distance between the positions at which the remainder is computed.
REMAINDER_POSITION_STEP = 64

# Names the shift for servers and stores that exchange KV caches. Use another name when a change
# gives other shifts.
FP8_KEY_SHIFT_ID = f"key_shift_mean{MAX_MEAN_POSITIONS}"


def fp8_key_shift_enabled() -> bool:
    """Whether ``TRTLLM_FP8_KV_KEY_SHIFT`` permits the shift: ``auto`` (default) or ``off``."""
    mode = os.environ.get(FP8_KEY_SHIFT_ENV, "auto")
    if mode not in ("auto", "off"):
        raise ValueError(f"{FP8_KEY_SHIFT_ENV} must be 'auto' or 'off', got {mode!r}")
    return mode == "auto"


def rotate_bias(
    k_bias: torch.Tensor, inv_freq: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Apply the RoPE of each position to the bias.

    Args:
        k_bias: Bias of the K projection, ``[num_kv_heads, 2, head_dim / 2]``. The second dimension
            holds the two coordinates of a RoPE pair.
        inv_freq: Rotation of each RoPE pair from one position to the next, ``[head_dim / 2]``.
        positions: ``[num_positions]``.

    Returns:
        ``[num_positions, num_kv_heads, 2, head_dim / 2]``, in FP64.
    """
    angles = torch.outer(positions.double(), inv_freq.double())[:, None]
    cos, sin = angles.cos(), angles.sin()
    first, second = k_bias.double().unbind(dim=1)
    return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=2)


def tree_position_ids(
    position_ids: torch.Tensor, attn_metadata: "AttentionMetadata"
) -> torch.Tensor:
    """Return the positions that the attention kernels use for the tokens of a dynamic draft tree.

    The position of a tree token is the position of the root plus the depth of the token.
    ``position_ids`` counts the tokens of a request instead. The result is ``position_ids`` if the
    batch has no such tree.
    """
    if not (
        getattr(attn_metadata, "is_spec_dec_dynamic_tree", False)
        and getattr(attn_metadata, "use_spec_decoding", False)
    ):
        return position_ids
    num_contexts = attn_metadata.num_contexts
    num_gens = attn_metadata.num_seqs - num_contexts
    if num_gens == 0:
        return position_ids
    tree_size = int(attn_metadata.seq_lens[num_contexts])
    start, num_tokens = attn_metadata.num_ctx_tokens, num_gens * tree_size
    depths = attn_metadata.spec_decoding_position_offsets[:num_tokens].view(num_gens, tree_size)
    # The drafter reads the original position_ids after the target model.
    position_ids = position_ids.clone()
    positions = position_ids[..., start : start + num_tokens].unflatten(-1, (num_gens, tree_size))
    positions.copy_(positions[..., :1] + depths)
    return position_ids


def subtract_before_rope_(
    keys: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    shift: torch.Tensor,
    turned_shift: torch.Tensor,
) -> None:
    """Subtract ``R(-p) shift`` from the keys in place, so that the RoPE gives ``R(p) k - shift``.

    Args:
        keys: Keys before the RoPE, ``[num_tokens, num_kv_heads, 2, head_dim / 2]``.
        positions: ``[num_tokens, 1]``, or ``[num_tokens, head_dim / 2]`` for a position per pair.
        inv_freq: Rotation of each RoPE pair from one position to the next, ``[head_dim / 2]``.
        shift: Constant to remove from the rotated keys, ``[num_kv_heads, 2, head_dim / 2]``.
        turned_shift: ``shift`` with each pair ``(x, y)`` replaced by ``(y, -x)``.
    """
    angles = (positions * inv_freq)[:, None, None]
    keys.sub_(shift * angles.cos() + turned_shift * angles.sin())


compiled_subtract_before_rope_ = maybe_compile(subtract_before_rope_, dynamic=True)


class KeyShift(NamedTuple):
    """Tensor arguments of ``subtract_before_rope_`` that do not depend on the batch."""

    inv_freq: torch.Tensor
    shift: torch.Tensor
    turned_shift: torch.Tensor


class Fp8KeyShiftMixin:
    """Shift the keys of an ``Attention`` subclass that has a K bias, if its KV cache uses FP8.

    Put the mixin before the ``Attention`` class in the list of base classes. The scores must go
    through a softmax over all keys. Do not use the mixin for a layer that normalizes its keys or
    that has attention sinks. The RoPE must cover the full head, with the pairs
    ``(i, i + head_dim / 2)``.
    """

    # Attributes of ``Attention``.
    quant_config: Optional["QuantConfig"]
    pos_embd_params: "PositionalEmbeddingParams"
    qkv_proj: torch.nn.Module
    num_key_value_heads: int
    head_dim: int
    kv_size: int

    # None in a layer that keeps its keys.
    _key_shift: Optional[KeyShift] = None

    # Whether a CUDA graph runs the current batch. The compiled subtraction has fewer kernels, but
    # each call takes more host time. A CUDA graph pays the host time only at the capture.
    _in_cuda_graph: bool = False

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def cache_derived_state(self) -> None:
        """Derive the shift from the loaded bias. A weight update calls this again."""
        quant_config = self.quant_config
        if quant_config is None or not quant_config.layer_quant_mode.has_fp8_kv_cache():
            return
        if not fp8_key_shift_enabled():
            return
        key_shift = self._derive_key_shift()
        if key_shift is None:
            logger.warning_once(
                "The FP8 KV cache stores the keys without a shift, because this RoPE type has no "
                "constant inverse frequencies. The accuracy can be low.",
                key="fp8_key_shift_unsupported_rope",
            )
            return
        if self._key_shift is None:
            self._key_shift = key_shift
            return
        # Captured CUDA graphs read these tensors, so write the new values in place.
        with torch.inference_mode():
            for tensor, new_tensor in zip(self._key_shift, key_shift, strict=True):
                tensor.copy_(new_tensor)

    def forward(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        *args,
        **kwargs,
    ) -> torch.Tensor:
        if self._key_shift is not None:
            self._in_cuda_graph = attn_metadata.is_cuda_graph
            if position_ids is not None:
                position_ids = tree_position_ids(position_ids, attn_metadata)
        return super().forward(position_ids, hidden_states, attn_metadata, *args, **kwargs)

    def preprocess_qkv(
        self,
        qkv: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: Optional["AttentionMetadata"] = None,
    ):
        if self._key_shift is not None:
            if position_ids is None:
                raise ValueError("The key shift of an FP8 KV cache needs position_ids.")
            keys = qkv[..., -2 * self.kv_size : -self.kv_size]
            subtract = (
                compiled_subtract_before_rope_ if self._in_cuda_graph else subtract_before_rope_
            )
            subtract(
                keys.view(-1, self.num_key_value_heads, 2, self.head_dim // 2),
                self._rope_positions(position_ids),
                *self._key_shift,
            )
        return super().preprocess_qkv(qkv, position_ids, attn_metadata)

    def first_uncovered_position(self, max_positions: int) -> Optional[int]:
        """Return the first position with a remainder above ``MAX_BIAS_REMAINDER``, if any."""
        if self._key_shift is None:
            return None
        inv_freq, shift, _ = self._key_shift
        positions = torch.arange(0, max_positions, REMAINDER_POSITION_STEP, device=shift.device)
        remainder = (rotate_bias(self._k_bias(), inv_freq, positions) - shift).abs()
        uncovered = positions[remainder.flatten(1).amax(dim=1) > MAX_BIAS_REMAINDER]
        return int(uncovered[0]) if len(uncovered) else None

    def _k_bias(self) -> torch.Tensor:
        k_bias = self.qkv_proj.bias.data[-2 * self.kv_size : -self.kv_size]
        return k_bias.view(self.num_key_value_heads, 2, self.head_dim // 2)

    def _derive_key_shift(self) -> Optional[KeyShift]:
        """Return the shift, or None if the RoPE has no constant inverse frequencies."""
        rope = self.pos_embd_params.rope
        assert rope is not None, "The key shift needs a RoPE."
        # The inverse frequencies do not depend on the number of positions. One position keeps the
        # table that comes with them small.
        inv_freq, _ = dataclasses.replace(rope, max_positions=1).create_rope_const_params()
        if inv_freq is None:
            return None
        num_positions = min(MAX_MEAN_POSITIONS, rope.max_positions)
        positions = torch.arange(num_positions, device=inv_freq.device)
        shift = rotate_bias(self._k_bias(), inv_freq, positions).mean(dim=0).float()
        first, second = shift.unbind(dim=1)
        return KeyShift(inv_freq, shift, torch.stack((second, -first), dim=1))

    def _rope_positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Return the ``positions`` argument of ``subtract_before_rope_``.

        MRoPE splits the pairs into sections for the temporal, height and width positions.
        """
        section = self.pos_embd_params.mrope_section
        if section is None or position_ids.ndim < 3:
            return position_ids.reshape(-1, 1)
        axes = position_ids.reshape(len(section), -1, 1)
        return torch.cat([axis.expand(-1, size) for axis, size in zip(axes, section)], dim=1)


def key_transform_of(model: torch.nn.Module) -> Optional[str]:
    """Name the change that the layers of ``model`` apply to the keys in the KV cache, if any."""
    for module in model.modules():
        if isinstance(module, Fp8KeyShiftMixin) and module._key_shift is not None:
            return FP8_KEY_SHIFT_ID
    return None


def warn_about_uncovered_positions(model: torch.nn.Module, max_seq_len: int) -> None:
    """Log a warning if the shift does not cover all positions of a server."""
    positions = [
        module.first_uncovered_position(max_seq_len)
        for module in model.modules()
        if isinstance(module, Fp8KeyShiftMixin)
    ]
    uncovered = [position for position in positions if position is not None]
    if uncovered:
        logger.warning_once(
            f"The FP8 KV cache of this model can lose accuracy from position {min(uncovered)}, "
            f"and max_seq_len is {max_seq_len}. The K bias turns too far for one key shift. Set "
            "kv_cache_config.dtype to 'auto' for longer sequences.",
            key="fp8_key_shift_uncovered_positions",
        )
