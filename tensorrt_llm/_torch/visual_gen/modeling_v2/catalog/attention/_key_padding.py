# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import enum

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper


class KeyPadding(enum.Enum):
    """The padded key rows an attention op can exclude.

    ``NONE``: the op attends every key row. ``PREFIX``: each sample's tokens come first and its
    padding follows them. ``MASK``: any boolean key mask.
    """

    NONE = "none"
    PREFIX = "prefix"
    MASK = "mask"


class AttentionOpWrapper(OpWrapper):
    """Catalog attention op declaring its key-padding contract."""

    KEY_PADDING: KeyPadding = KeyPadding.NONE

    def key_padding(
        self,
        *,
        qk_dtype: str | None = None,
        v_dtype: str | None = None,
        is_causal: bool = False,
    ) -> KeyPadding:
        """Return which padded keys this op excludes under the given configuration.

        Args:
            qk_dtype: Optional Q/K quantization dtype.
            v_dtype: Optional V quantization dtype.
            is_causal: Whether causal masking is enabled.
        """
        del qk_dtype, v_dtype, is_causal
        return self.KEY_PADDING
