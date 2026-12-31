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

#include "callObserver.h"
#include "tensorrt_llm/common/profiler.h"

#include <torch/csrc/autograd/python_variable.h>
#include <torch/version.h>

#include <cstdlib>
#include <cstring>
#include <nanobind/nanobind.h>

#include <memory>
#include <stdexcept>

// Include after Torch, before using the pinned dispatcher's func_data.
#include "nb_internals.h"

#if TORCH_VERSION_MAJOR < 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 14)
#error "ENABLE_NANOBIND_PROFILING requires PyTorch 2.14 or newer for the private Tensor API"
#endif
#if defined(Py_LIMITED_API) || defined(NB_FREE_THREADED)
#error "ENABLE_NANOBIND_PROFILING requires the CPython GIL and full Python API"
#endif

namespace nb = nanobind;
namespace tc = tensorrt_llm::common;

namespace
{
using nb::detail::func_flags;
// This pin uses bits 0 through 17; keep PR6's private marker and accessor storage layout.
constexpr std::uint32_t kHasPropertyLabel = 1u << 31;

std::string utf8(nb::handle value)
{
    Py_ssize_t size = 0;
    auto* text = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
    if (!text)
    {
        throw std::runtime_error("nanobind profiler name is not UTF-8");
    }
    return {text, static_cast<std::size_t>(size)};
}

nb::object attribute(PyObject* owner, char const* key)
{
    return nb::steal(PyObject_GetAttrString(owner, key));
}

std::string traceName(PyObject* function)
{
    auto const& f = *nb::detail::nb_func_data(function);
    std::string label = "trtllm::nanobind::";
    if (f.flags & kHasPropertyLabel)
    {
        return label + (f.name + std::strlen(f.name) + 1);
    }
    bool const named = f.flags & static_cast<std::uint32_t>(func_flags::has_name);
    if (f.flags & static_cast<std::uint32_t>(func_flags::has_scope))
    {
        auto module = attribute(f.scope, PyModule_Check(f.scope) ? "__name__" : "__module__");
        if (!module.is_valid())
        {
            throw std::runtime_error("nanobind profiler qualified name unavailable");
        }
        if (!module.is_none())
        {
            label += utf8(module) + ".";
        }
        if (named)
        {
            auto owner = attribute(f.scope, "__qualname__");
            if (owner.is_valid())
            {
                label += utf8(owner) + ".";
            }
            else
            {
                PyErr_Clear(); // Module scopes normally have no __qualname__.
            }
        }
    }
    return label + (named ? f.name : "<anonymous>");
}

void setAccessorLabel(PyObject* accessor, char const* label)
{
    auto* internals = nb::detail::internals;
    if (!accessor || (Py_TYPE(accessor) != internals->nb_func && Py_TYPE(accessor) != internals->nb_method))
    {
        return;
    }
    auto* overload = nb::detail::nb_func_data(accessor);
    for (Py_ssize_t i = 0; i < Py_SIZE(accessor); ++i)
    {
        auto& f = overload[i];
        if (!(f.flags & static_cast<std::uint32_t>(func_flags::has_name)))
        {
            continue;
        }
        // The pin owns/free()s f.name and moves it with its overload. Store the trace
        // label after the public name's NUL to retain its lifetime without retaining
        // the callable or changing its Python attributes, overloads or binary layout.
        std::string packed(f.name);
        packed.push_back('\0');
        packed += label;
        auto* storage = static_cast<char*>(std::malloc(packed.size() + 1));
        if (!storage)
        {
            throw std::bad_alloc{};
        }
        std::memcpy(storage, packed.c_str(), packed.size() + 1);
        std::free(const_cast<char*>(f.name));
        f.name = storage;
        f.flags |= kHasPropertyLabel;
    }
}

void addTensorMetadata(tc::ProfilerMetadata& metadata, PyObject* const* args, std::size_t count)
{
    std::int64_t tensors = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        // Use the concrete PyTorch subtype check without calling Python __instancecheck__.
        if (!args[i] || !THPVariableClass
            || !PyObject_TypeCheck(args[i], reinterpret_cast<PyTypeObject*>(THPVariableClass)))
        {
            continue;
        }
        auto const& tensor = THPVariable_Unpack(args[i]);
        auto prefix = "nanobind.tensor." + std::to_string(tensors++);
        metadata.add(prefix + ".shape", tensor.sizes().vec());
        if (tensor.layout() == c10::kStrided)
        {
            metadata.add(prefix + ".stride", tensor.strides().vec());
        }
        metadata.add(prefix + ".dtype", c10::toString(tensor.scalar_type()));
        metadata.add(prefix + ".device", tensor.device().str());
    }
    metadata.add("nanobind.tensor_count", tensors);
}
} // namespace

void nanobind_property_observer::installed(
    PyObject* owner, char const* name, PyObject* getter, PyObject* setter) noexcept
{
    try
    {
        auto module = attribute(owner, "__module__");
        auto qualname = attribute(owner, "__qualname__");
        if (!module.is_valid() || !qualname.is_valid() || !PyUnicode_Check(module.ptr())
            || !PyUnicode_Check(qualname.ptr()))
        {
            throw std::runtime_error("nanobind property profiler scope unavailable");
        }
        auto label = nb::steal(PyUnicode_FromFormat("%U.%U.%s", module.ptr(), qualname.ptr(), name));
        char const* text = label.is_valid() ? PyUnicode_AsUTF8(label.ptr()) : nullptr;
        if (!text)
        {
            throw std::runtime_error("nanobind property profiler name unavailable");
        }
        setAccessorLabel(getter, text);
        setAccessorLabel(setter, text);
    }
    catch (std::exception const& e)
    {
        tc::reportProfilerFailure(e.what());
    }
    catch (...)
    {
        tc::reportProfilerFailure("non-standard exception naming a nanobind property");
    }
}

nanobind_call_observer::Observer const* nanobind_call_observer::current() noexcept
{
    static constexpr Observer observer{};
    try
    {
        return tc::customRegionEnabled(tc::ProfilerRegion::kNanobind) && at::hasCallbacks() ? &observer : nullptr;
    }
    catch (...)
    {
        tc::reportProfilerFailure("exception checking nanobind profiler callbacks");
        return nullptr;
    }
}

void* nanobind_call_observer::Observer::enter(
    PyObject* function, PyObject* const* args, std::size_t nargs, PyObject* keywords) noexcept
{
    try
    {
        auto scope = std::make_unique<tc::RecordFunctionWithMetadata>(tc::ProfilerRegion::kNanobind);
        scope->startWithLazyName([&] { return traceName(function); },
            [&](tc::ProfilerMetadata& metadata)
            { addTensorMetadata(metadata, args, nargs + (keywords ? PyTuple_GET_SIZE(keywords) : 0)); });
        return scope->isActive() ? scope.release() : nullptr;
    }
    catch (std::exception const& e)
    {
        tc::reportProfilerFailure(e.what());
    }
    catch (...)
    {
        tc::reportProfilerFailure("non-standard exception observing a nanobind call");
    }
    return nullptr;
}

void nanobind_call_observer::Observer::leave(void* token, PyObject*) noexcept
{
    delete static_cast<tc::RecordFunctionWithMetadata*>(token);
}
