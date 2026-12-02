# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

# torch.ops.trtllm MiniMax-M3 ops that shared code calls:
# minimax_m3_fp8_indexer_qk_norm_rope (the Modeling V1 model),
# minimax_m3_select_blocks (the MSA attention backend), and step_inputs_scatter
# (pyexecutor; kernel in kernels/minimaxM3/). The Modeling V2 minimax_m3 family's
# own ops are in its library. The parent defines th_common_attention.
file(GLOB SRC_CPP CONFIGURE_DEPENDS *.cpp)
target_sources(th_common_attention PRIVATE ${SRC_CPP})
