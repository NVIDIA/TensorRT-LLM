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

#include "callObserver.h"

#include <nanobind/nanobind.h>

namespace
{
// All dispatcher specializations in nb_func.cpp share this guard. Suppress calls
// from the observer itself, but allow nested binding calls made by the workload.
thread_local bool inObserverCallback = false;

template <auto dispatch>
PyObject* nb_observed_dispatch(
    PyObject* function, PyObject* const* args, std::size_t nargsf, PyObject* keywords) noexcept
{
    auto const* observer = nanobind_call_observer::current();
    if (NB_LIKELY(!observer) || inObserverCallback)
    {
        return dispatch(function, args, nargsf, keywords);
    }

    void* token;
    inObserverCallback = true;
    {
        nanobind::error_scope preserve;
        token = observer->enter(function, args, static_cast<std::size_t>(NB_VECTORCALL_NARGS(nargsf)), keywords);
    }
    inObserverCallback = false;

    PyObject* result = dispatch(function, args, nargsf, keywords);
    if (token)
    {
        inObserverCallback = true;
        {
            nanobind::error_scope preserve; // Keep the binding's exception when result is null.
            observer->leave(token, result);
        }
        inObserverCallback = false;
    }
    return result;
}
} // namespace
