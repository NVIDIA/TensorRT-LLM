# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed KDA prefill and replay slots for Kimi K3.1."""

from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata


class KdaMetadata(KimiK3MambaMetadata):
    """K3.1 runs its own verify kernel, which reads aligned indices even for MTP."""

    _uses_mtp_slot_pairs = False
