# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rs_fast's settings that the lever table configures (``lever_settings.apply``), read by ``target_head``.

* ``FAST_TOP_K`` (lever ``rs_fast_top_k_grid``, on by default): in a filtered verify (``has_sampling_filters``), the
  rows with top_k alone (no min_p, top_p 1, e.g. ``generation_config: auto``'s top_k 64) find their top-k threshold
  with ``rsx_b1``'s count descent spread over many CTAs per row (``topkHistKernel`` / ``topkDescendKernel``) instead
  of one CTA per row (``strictFilterKernel``). The descent counts integers, so the threshold and every row parameter
  are the same bits either way; the knob ``MUSESPARK_OPEN_LEVER_RS_FAST_TOP_K_GRID=off`` selects the one-CTA path.

This module imports nothing, so the lever settings can configure it without loading the sampler.
"""

FAST_TOP_K = True


def configure(*, fast_top_k: bool = True) -> None:
    global FAST_TOP_K
    FAST_TOP_K = bool(fast_top_k)
