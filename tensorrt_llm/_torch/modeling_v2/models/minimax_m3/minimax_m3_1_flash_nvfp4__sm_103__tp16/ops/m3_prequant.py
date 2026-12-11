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
"""


class PrequantSlot:
    def __init__(self):
        self.pending = None  # (data_ptr, rows, width, e4m3 [rows, width], scales)

    def publish(self, x, xq, xsf):
        self.pending = (x.data_ptr(), x.shape[0], x.shape[-1], xq, xsf)

    def clear(self):
        self.pending = None

    def take(self, x):
        """(e4m3 [x.shape[0], width], scales) if x is the published tensor, else None."""
        pending, self.pending = self.pending, None
        if (
            pending is None
            or x.dim() != 2
            or x.data_ptr() != pending[0]
            or x.shape[0] != pending[1]
            or x.shape[1] != pending[2]
        ):
            return None
        return pending[3], pending[4]


SLOT = PrequantSlot()
