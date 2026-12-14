# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention op entry of the target's MLA fallback paths.

The target's MLA layers run the CuTe DSL decode on the generation server. The attention op entry
serves only paths this deployment does not reach: context attention (the target serves
generation-only steps) and the generation fallback of the FP8-cache MLA layers when the CuTe DSL
decode does not apply. This tree has no such entry, so reaching it is an error that names the
path.
"""

from typing import NoReturn

STANDARD, MLA_CONTEXT, MLA_GENERATION = 0, 1, 2

_PHASES = {STANDARD: "standard", MLA_CONTEXT: "MLA context", MLA_GENERATION: "MLA generation"}


def thop_attention(*, attention_input_type: int, **kwargs) -> NoReturn:
    """Raise: the attention op entry of the target's fallback paths is not available here."""
    del kwargs
    phase = _PHASES.get(attention_input_type, str(attention_input_type))
    raise NotImplementedError(
        f"The Kimi K3 Helix16 generation target reached the attention op fallback ({phase} "
        "phase). It serves generation steps with the CuTe DSL MLA decode only; check that the "
        "deployment runs SM107 with the CuTe DSL FP4/FP8 MLA decode and generation-only steps."
    )


__all__ = ["MLA_CONTEXT", "MLA_GENERATION", "STANDARD", "thop_attention"]
