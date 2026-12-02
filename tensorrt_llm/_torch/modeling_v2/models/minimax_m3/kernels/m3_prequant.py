# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hand-off of an MXFP8-quantized activation from the kernel that produced it to the next MXFP8 GEMM.

A producer that already holds a BF16 row in registers (the multicast all-reduce + RMSNorm, the split-K attention
merge) also writes its MXFP8 form (E4M3 rows + UE8M0 scales in the 128x4-swizzled layout of
``trtllm::mxfp8_quantize(x, True)``) and publishes it here keyed by the BF16 tensor. The MXFP8 linear whose input
is that tensor takes it and skips its own quantize kernel. Every take clears the slot, so a hand-off is only ever
consumed by the first MXFP8 linear that runs after the producer.

Module state shared across files (one instance each per process):

* ``SLOT`` (PrequantSlot): published by ``m3_mc_allreduce`` (``quant=True``), the sparse-decode merge and the fused
  decode attention (MXFP8 output); cleared by the sparse decode before it runs; taken by the MXFP8 linear dispatch
  and by the one-launch QKV + attention + o_proj path (which also peeks ``pending``).
* ``AR_PUSH`` (ArPushSlot): armed by the fast forward around the attention call; the o_proj GEMV takes the target
  and marks ``pushed``; the fast forward checks ``take_pushed`` before the attention boundary all-reduce.
* ``MOE_PUSH`` (MoePushSlot): armed by the fast forward before the MoE; the routed-expert engine takes ``engine``
  and the shared expert's down projection takes ``shared``, each marks its pushed output; the fast forward
  checks ``take_pushed`` before the MoE boundary all-reduce.
"""

from ..ops.gemm.prequant import ArPushSlot, MoePushSlot, PrequantSlot

SLOT = PrequantSlot()
AR_PUSH = ArPushSlot()
MOE_PUSH = MoePushSlot()
