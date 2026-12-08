# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import enum

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper


class KeyPadding(enum.Enum):
    """The padded key rows an attention op can exclude.

    ``NONE``: the op attends every key row. ``PREFIX``: each sample's tokens come first and its
    padding follows them, passed via a device ``key_padding_mask``. ``HOST_PREFIX``: every sample
    shares one trailing-padding boundary passed as a host ``valid_seq_len`` integer. ``MASK``: any
    boolean ``key_padding_mask``.
    """

    NONE = "none"
    PREFIX = "prefix"
    HOST_PREFIX = "host_prefix"
    MASK = "mask"


class AttentionOpWrapper(OpWrapper):
    """Catalog attention op declaring its key-padding contract."""

    def key_padding(
        self,
        *,
        qk_dtype: str | None = None,
        v_dtype: str | None = None,
        is_causal: bool = False,
    ) -> KeyPadding:
        del qk_dtype, v_dtype, is_causal
        return KeyPadding.NONE
