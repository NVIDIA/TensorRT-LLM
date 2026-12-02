#
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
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

add_library(groupRmsNormKernels_src OBJECT groupRmsNormKernels.cu)

add_cuda_architectures(groupRmsNormKernels_src 89)

set_property(TARGET groupRmsNormKernels_src PROPERTY POSITION_INDEPENDENT_CODE
                                                     ON)
set_property(TARGET groupRmsNormKernels_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                     ON)

target_link_libraries(groupRmsNormKernels_src PRIVATE tllm::common_environment)
