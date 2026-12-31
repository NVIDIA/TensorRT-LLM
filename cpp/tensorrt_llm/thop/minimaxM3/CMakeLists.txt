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

# torch.ops.trtllm MiniMax-M3 ops (kernels in kernels/minimaxM3/). The parent
# defines th_common_attention.
file(GLOB SRC_CPP CONFIGURE_DEPENDS *.cpp)
target_sources(th_common_attention PRIVATE ${SRC_CPP})

tllm_extend_th_common_family(
  th_common_attention LINK_LIBRARIES tllm::kernel_minimax_m3 OBJECT_LIBRARIES
  minimax_m3_attn_src minimax_m3_sm107_src)
