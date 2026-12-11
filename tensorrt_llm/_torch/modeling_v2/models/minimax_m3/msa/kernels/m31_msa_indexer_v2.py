# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3 MSA backend's `m31_msa_indexer_v2`, under this package's name.

The module object is the backend's, so its state (armed plans, built extensions, registered tables) is shared by
every importer.
"""

import sys

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import (
    m31_msa_indexer_v2 as _impl,
)

sys.modules[__name__] = _impl
