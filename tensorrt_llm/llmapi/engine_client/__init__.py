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
"""The LLM API's client of the engine host.

Houses the frontend-side execution clients and result/post-processing helpers
(``GenerationExecutor``, ``GenerationExecutorProxy``,
``GenerationExecutorRpcProxy``, ``RayExecutor``, ``GenerationResult``,
``PostprocWorker``, and ``postprocessor_hook``). It uses the requests, responses and queues defined by
``tensorrt_llm.executor``; the remaining engine-to-frontend imports are
tracked explicitly in ``tests/unittest/executor/test_layering.py``. Import the
submodules directly.
"""
