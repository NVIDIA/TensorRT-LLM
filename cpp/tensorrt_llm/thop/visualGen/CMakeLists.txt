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

# Torch bindings of the VisualGen Modeling V2 kernels (kernels/visualGen): the
# catalog ops in the vg_catalog namespace, the FLUX.3 family ops in vg_flux3.
target_sources(th_common_visual_gen PRIVATE fp8AttentionOp.cpp
                                            catalogGemmOps.cpp flux3Ops.cpp)

# The FP8 attention launcher is compiled with the generated sm_120 context FMHA
# kernels, so it exists only in builds that include the sm_120 family
# (contextFusedMultiHeadAttention/CMakeLists.txt sets the property). Without it
# the binding registers its schemas and raises when called, instead of failing
# to link. (A source-file property would not reach th_common_visual_gen, which
# is created in thop/: source properties apply to targets of the directory that
# sets them.)
get_property(VG_FP8_FMHA_SM120 GLOBAL PROPERTY TLLM_VG_FP8_FMHA_SM120)
if(VG_FP8_FMHA_SM120)
  target_compile_definitions(th_common_visual_gen
                             PRIVATE TLLM_VG_FP8_FMHA_SM120=1)
endif()
