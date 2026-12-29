# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complete outstanding execution-stream grids before admitting the next TP protocol."""

import cutlass.cute as cute
from cuda.bindings import driver as cu


class K31DraftContextBoundary:
    @cute.jit
    def __call__(self, stream: cu.CUstream):
        self.kernel().launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=False)

    @cute.kernel
    def kernel(self):
        cute.arch.sync_warp()


K31DraftContextBoundary.kernel.set_name_prefix(
    K31DraftContextBoundary.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
