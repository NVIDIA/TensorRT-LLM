# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode-step megakernel regions of the DEP target.

A DEP rank's decode step runs three regions on their own kernels: ``front`` (a decoder layer's
QKV projection with the folded decode prep, and the FFN-side residual join with the next
prenorm), ``attn`` (the full-attention decode) and the step-level ``glue`` outside the layers.
Each region lives in ``mk/<region>/`` with its installer ``mk_<region>.py`` next to this
package, and is part of the decode fast paths (``dispatch.MK_PATHS``).

Shared by every region and frozen once written:

* ``common/``: the device helpers (PTX, the Lamport data-as-flag protocol, ``tcgen05``, TMA and
  mbarrier, PDL) as headers;
* ``build.py``: the run-time ``torch.utils.cpp_extension`` builder (``sm_107a``), one extension
  per region and compile mode, loaded through ``ctypes``, with a prebuilt read-only directory
  that deployed ranks load without compiling;
* ``registry.py``: which installer serves which region lever.
"""
