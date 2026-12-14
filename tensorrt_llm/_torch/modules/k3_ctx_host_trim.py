# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Default-off switches for the host-side trims of the Kimi K3 context eager breaks.

Every trim removes Python work from a break of the breakable prefill CUDA graph without
changing which kernels launch, their arguments or their output bytes: validation verdicts
that depend only on tensor metadata are computed once instead of on every layer call, and
no-op dtype / layout conversions are skipped.

``TRTLLM_K3_CTX_HOST_TRIM=1`` (read once at import) enables these items; unset or ``0`` leaves
every code path as it was:

* ``KDA_VALIDATE``: the FlashInfer KDA prefill break validates the state pool and the batch
  metadata once per (metadata buffers, request count) / per pool layout.
* ``KDA_CONST``: the FlashInfer KDA prefill break skips ``beta.to(bfloat16)`` and
  ``.float().contiguous()`` on operands that already have that dtype and layout.
* ``KDA_DIRECT``: the KDA prefill break calls the registered CUDA implementations of
  ``trtllm::kda_prefill_conv`` / ``trtllm::kda_prefill_flashinfer`` directly instead of through the
  torch dispatcher (outside ``torch.compile``).
* ``KDA_LAUNCH``: the KDA prefill break launches the convolution and the Small-BH recurrence through
  ``kimi_kda/_kda_trusted_launch.py``: the same compiled kernels and arguments, with the operand
  checks and launch constants taken from verdicts cached per layer layout and per batch plan.
* ``MLA_STATIC``: the MLA context forward evaluates its per-layer static conditions once.

Each item is a constant of this module, equal to its master; the item's code branches on it.

With the master on, each process logs one INFO line at its first KDA prefill.
"""

import os

HOST_TRIM = os.environ.get("TRTLLM_K3_CTX_HOST_TRIM", "0") == "1"

KDA_VALIDATE = HOST_TRIM
KDA_CONST = HOST_TRIM
KDA_DIRECT = HOST_TRIM
KDA_LAUNCH = HOST_TRIM
MLA_STATIC = HOST_TRIM
