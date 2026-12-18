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

# Direct peer copy tests. The host tests cover the export format, the copy plan
# and the handle server; the GPU test runs two processes on one GPU. Its cases
# run serially: some of them read the free memory of the whole device.
add_tllm_gtest(
  directPeerCopyExportBlobTest
  OWNER
  executor
  SOURCES
  exportBlobTest.cpp
  LINK_LIBRARIES
  tllm::executor_direct_peer_copy
  LABELS
  "unit;executor;host")
add_tllm_gtest(
  directPeerCopyPlanTest
  OWNER
  executor
  SOURCES
  copyPlanTest.cpp
  LINK_LIBRARIES
  tllm::executor_direct_peer_copy
  LABELS
  "unit;executor;host")
add_tllm_gtest(
  directPeerCopyHandleServerTest
  OWNER
  executor
  SOURCES
  handleServerTest.cpp
  LINK_LIBRARIES
  tllm::executor_direct_peer_copy
  LABELS
  "unit;executor;host")
add_tllm_gtest(
  directPeerCopyGpuTest
  OWNER
  executor
  NO_GTEST_MAIN
  RUN_SERIAL
  TIMEOUT
  120
  SOURCES
  directPeerCopyGpuTest.cpp
  LINK_LIBRARIES
  tllm::executor_direct_peer_copy
  tllm::common_cuda
  CUDA::cudart
  LABELS
  "unit;executor;gpu")
