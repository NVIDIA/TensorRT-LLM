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
"""PLP attention for VisualGen: full attention on NVFP4 or FP8 queries and keys.

The CuTe DSL kernels take contiguous BF16 Q [B, S_q, H, 128] and K/V [B, S_k, H_kv, 128] and
quantize them inside the call. The backend hands them the tensors of the call as they are and
allocates the output; it neither copies nor casts an operand.

A call the kernels do not take runs unquantized on another backend. A call with an attention
mask, and every call of a layer with another head dimension, runs on the dense CUTEDSL
kernels. A call with a key padding mask runs on VANILLA, which honours the mask.
"""

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import PlpQuantAttentionConfig

from .....attention.backends.interface import PredefinedAttentionMask
from ..interface import AttentionBackend, AttentionTensorLayout
from ..vanilla import VanillaAttention
from .fmha import CuTeDSLAttention


class PlpAttention(AttentionBackend):
    """Run full attention on the PLP kernels of the configured Q/K format and delegate the
    calls they do not take to the dense CUTEDSL kernels or to VANILLA."""

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        dtype: torch.dtype | None = None,
        quant_attention_config: PlpQuantAttentionConfig | None = None,
        **kwargs,
    ):
        if not isinstance(quant_attention_config, PlpQuantAttentionConfig):
            raise ValueError(
                "PlpAttention needs a PlpQuantAttentionConfig (algorithm='plp_attention') as "
                "quant_attention_config."
            )
        if kwargs.get("sparse_params") is not None:
            raise ValueError("PLP attention takes no sparse attention parameters.")
        # The kernel modules import this package for its CuTe DSL runtime checks, so they load
        # with the first layer instead of with this module.
        self._nvfp4 = quant_attention_config.qk_dtype == "nvfp4"
        if self._nvfp4:
            from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import (
                nvfp4 as kernels,
            )
        else:
            from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import fp8 as kernels
        num_kv_heads = num_kv_heads or num_heads
        if num_heads % num_kv_heads:
            raise ValueError(
                "Attention takes a number of query heads that is a multiple of the K/V heads, "
                f"got {num_heads} and {num_kv_heads} in layer {layer_idx}."
            )
        self._has_kernel_head_dim = head_dim == kernels.HEAD_DIM
        if not self._has_kernel_head_dim:
            logger.warning_once(
                f"PLP attention runs the attention layers with head_dim {head_dim} unquantized "
                f"on the dense CUTEDSL kernels (first seen in layer {layer_idx}); its kernels "
                f"take head_dim {kernels.HEAD_DIM}.",
                key=f"plp_attention_head_dim_{head_dim}",
            )
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.dtype = dtype
        self.quant_attention_config = quant_attention_config
        self._kernels = kernels
        self._noted_unquantized = False
        self._dense = CuTeDSLAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            dtype=dtype,
        )
        self._vanilla = VanillaAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            dtype=dtype,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_mask: PredefinedAttentionMask = PredefinedAttentionMask.FULL,
        **kwargs,
    ) -> torch.Tensor:
        """Return the attention of Q [B, S_q, H, D] over K and V [B, S_k, H_kv, D] in the
        shape of Q.

        Full attention on contiguous BF16 Q, K and V of one CUDA device runs on the PLP
        kernels and returns BF16. A call with an attention mask or a key padding mask, and
        every call of a layer whose head dimension the kernels do not take, runs unquantized
        on another backend.

        Raises:
            ValueError: for a valid sequence length or a K/V cache plan, and for operands of a
                full attention call that the kernels do not take.
        """
        for name in ("valid_seq_len", "kv"):
            if kwargs.get(name) is not None:
                raise ValueError(
                    f"PLP attention takes no {name} (layer {self.layer_idx}), and neither does "
                    "a backend it delegates to."
                )
        if kwargs.get("key_padding_mask") is not None:
            if not self._noted_unquantized:
                self._note_unquantized("a key padding mask", "VANILLA")
            # VANILLA takes [B, H, S, D].
            return self._vanilla.forward(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attention_mask=attention_mask,
                **kwargs,
            ).transpose(1, 2)
        if not self._has_kernel_head_dim:
            return self._dense.forward(q, k, v, attention_mask=attention_mask, **kwargs)
        if attention_mask != PredefinedAttentionMask.FULL:
            if not self._noted_unquantized:
                self._note_unquantized("an attention mask", "the dense CUTEDSL kernels")
            return self._dense.forward(q, k, v, attention_mask=attention_mask, **kwargs)
        kernels = self._kernels
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        if self._nvfp4:
            kernels.cute_dsl_fmha_plp_fwd(kernels.plp_prepare(q, k, v), out)
        else:
            kernels.cute_dsl_fmha_plp_fp8_fwd(q, k, v, out)
        return out

    @torch.compiler.disable
    def _note_unquantized(self, reason: str, backend: str) -> None:
        self._noted_unquantized = True
        logger.warning_once(
            f"PLP attention runs attention unquantized on {backend} because of {reason} (first "
            f"seen in layer {self.layer_idx}); its kernels compute full attention without a "
            "mask.",
            key=f"plp_attention_unquantized_{reason}",
        )

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return AttentionTensorLayout.NHD
