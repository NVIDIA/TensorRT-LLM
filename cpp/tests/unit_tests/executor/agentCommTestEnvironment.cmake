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

# This runs after gtest discovery has created the test, unlike configure-time
# test-property commands with PRE_TEST discovery. NO_PRETTY_VALUES keeps this
# exact discovered name stable even for non-numeric parameter values.
set_tests_properties(
  "AvailableBackends/AgentCommTest.RequestBoundCompletionDoesNotUseStandaloneNotify/nixl"
  PROPERTIES ENVIRONMENT "TRTLLM_NIXL_ENABLE_REQUEST_BOUND_COMPLETION=1")
