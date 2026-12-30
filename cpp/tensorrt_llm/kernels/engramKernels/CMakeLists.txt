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

add_library(engram_sm103_src OBJECT engramZeroKernels.cu ep2EngramP2pKernels.cu)

# SM103-specific 256-bit Grace C2C UVA gather, 1-ahead Engram gate/mHC fusion,
# and zero-copy EP=2 NVLink-5 P2P kernels. Non-SM103 builds compile trapping
# placeholders and isSm103Supported() returns false.
set_cuda_architectures(engram_sm103_src 103)

set_property(TARGET engram_sm103_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET engram_sm103_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
