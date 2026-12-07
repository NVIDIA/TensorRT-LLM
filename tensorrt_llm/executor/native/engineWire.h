/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <nanobind/nanobind.h>

namespace tensorrt_llm::nanobind::engine_wire
{

//! Registers the native codec of the trtllm.engine.v1 wire on \p m:
//! columnar output Frame encode/decode and the ClientMessage / ServerMessage
//! envelopes used over the ZeroMQ IPC. Exposed to Python as
//! tensorrt_llm.bindings.internal.engine_wire.
void initBindings(::nanobind::module_& m);

} // namespace tensorrt_llm::nanobind::engine_wire
