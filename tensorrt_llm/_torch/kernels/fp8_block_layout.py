# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""E4M3 activations and packed UE8M0 scales for block-scale GEMM."""

import torch


def allocate_packed_fp8(x: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack four UE8M0 scales per word. Pad the column stride for 16-byte TMA alignment."""
    rows = x.shape[0]
    ld = (rows + 3) // 4 * 4
    quant = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty_strided((ld, width // 512), (1, ld), dtype=torch.int32, device=x.device)
    return quant, scales[:rows]
