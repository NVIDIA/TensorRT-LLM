# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed-MoE operations ported from cz-inference-engine (czie) main 04989526.

* ``weights_raw_scales``: the routed experts' FP4 weight views and raw (unswizzled) UE8M0 scale
  copies, shared by every czie-ported routed-MoE path.
* ``prefill_mx`` / ``prefill_native`` / ``prefill``: routed MoE for prefill and mixed steps
  (T * top_k > 2048), see INTEGRATION_PREFILL.md.
* decode (T * top_k <= 2048), router and shared-expert TP split, see INTEGRATION.md:
  ``router`` (gate_bf16, gate_route), ``decode`` (routed_moe_decode -> ``pairs`` / ``persist``, warmup),
  ``shared_tp`` (shared_tp_partial), ``combine`` (partials_to_bf16), ``weights`` (RoutedExpertWeights,
  SharedTPWeights), helpers ``route``, ``pdl``, ``helpers``.
"""
