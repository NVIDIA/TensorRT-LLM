#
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
#

# qwen4_exp native code: the block-major decode MoE (fp8BlockMoeTpb*) here,
# shared by the FP8 ModelCores; a ModelCore's own code in <model_core>/csrc/.
# See the modeling_v2 README.
add_modeling_v2_family(qwen4_exp)

add_modeling_v2_shared(
  qwen4_exp
  ARCHS 103a 107a
  SOURCES fp8BlockMoeTpb.cu fp8BlockMoeTpbOp.cpp fastSplitTopKSample.cu
          fastSplitTopKSampleOp.cpp)

# The Qwen3.8 FP8 ModelCore serves SM103 and SM107 (its kernels need only SM90+
# features). Its hyper-connection all-reduce uses the stock all-reduce's IPC
# workspace, which exists only in multi-device builds.
add_modeling_v2_target(
  qwen4_exp qwen3_8_flash_next_fp8__sm_10x__default
  ARCHS 103a 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)

# The Qwen4 FP8 ModelCore runs only the shared code, on SM103.
add_modeling_v2_target(qwen4_exp qwen4_35b_a3b_fp8__sm_103__default ARCHS 103a)
