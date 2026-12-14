# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3 Helix16 generation target's adapter to this tree's runtime.

The target was written against a runtime with other module paths and a few other interfaces. Its
modules import those names from here instead; each module below says what it maps and how:

* ``attention``: the attention metadata classes;
* ``fp4_mla_contract``: the FP4 MLA KV-cache layout contract and the ``fp4_mla_state`` view of the
  attention metadata;
* ``mnnvl``: the multi-node NVLink memory classes;
* ``kv``: the KV cache manager classes;
* ``kda_cache``: the KDA replay state and the hybrid cache manager the target's worker expects;
* ``runtime`` and ``step_inputs``: the step-loop hooks and the step-input pack (this tree's engine
  has neither: inert declarations);
* ``thop_attention``: the attention op entry of the FP8 MLA fallback (not available here);
* ``compat``: single helpers and constants.

Nothing imports this package unless the target is selected.
"""
