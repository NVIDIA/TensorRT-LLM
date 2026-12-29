/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <Python.h>
#include <cstddef>

namespace nanobind_call_observer
{
struct Observer
{
    static void* enter(PyObject* function, PyObject* const* args, std::size_t nargs, PyObject* keywords) noexcept;
    static void leave(void* token, PyObject* result) noexcept;
};

Observer const* current() noexcept;
} // namespace nanobind_call_observer

namespace nanobind_property_observer
{
// Called once when a descriptor is installed, including static and enum properties.
void installed(PyObject* owner, char const* name, PyObject* getter, PyObject* setter) noexcept;
} // namespace nanobind_property_observer
