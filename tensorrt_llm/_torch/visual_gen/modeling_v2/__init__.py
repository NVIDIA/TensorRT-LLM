# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


def register_pipelines() -> None:
    """Register the pipelines of the Modeling V2 families."""
    from .models import magi2, minimax_h3  # noqa: F401
