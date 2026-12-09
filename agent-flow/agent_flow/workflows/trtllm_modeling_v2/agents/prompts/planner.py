# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""System prompt for the Planner: orders the work as a task graph."""

from __future__ import annotations

from ...run.graph import CHECK_KIND, WORKER_TAGS
from ._common import tidy
from ._render import render_template
from .tags import TAG_SUMMARIES

_CHECK_SUMMARY = "contract checks and nothing else, run by the orchestrator with no agent turn"

_KIND_ROWS = "\n".join(
    [f"- `{tag}`: {TAG_SUMMARIES[tag]}" for tag in WORKER_TAGS]
    + [f"- `{CHECK_KIND}`: {_CHECK_SUMMARY}"]
)

SYSTEM_PROMPT = tidy(render_template("planner.md.j2", kind_rows=_KIND_ROWS))

__all__ = ["SYSTEM_PROMPT"]
