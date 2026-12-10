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

add_library(csa2_sm103_kernels_src OBJECT csa2AuxSm103.cu)

# SM103-specific CSA2 auxiliary kernels (prefix gather, worklist shared-bank
# staging, and BF16 D=512 gather-RMSNorm). Without sm_103a in the build targets,
# this compiles trapping placeholders and isSupported() returns false.
set_cuda_architectures(csa2_sm103_kernels_src 103)

set_property(TARGET csa2_sm103_kernels_src PROPERTY POSITION_INDEPENDENT_CODE
                                                    ON)
set_property(TARGET csa2_sm103_kernels_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                    ON)
