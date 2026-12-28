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

// A small C ABI over the Mooncake store client that mounts a caller-owned GPU buffer as a store segment, for
// store_host_donor.hbm_lend_size_per_gpu (tensorrt_llm/_torch/pyexecutor/store_hbm_lend.py). It allocates nothing
// itself. It reaches the native client through the typed PyClient capsule of
// mooncake.store.MooncakeDistributedStore, so it must be compiled against the headers of the exact Mooncake release
// whose store library it links (build_bridge.sh).
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "pyclient.h"

struct _object;
using PyObject = _object;
extern "C" int PyCapsule_IsValid(PyObject*, char const*);
extern "C" void* PyCapsule_GetPointer(PyObject*, char const*);

namespace
{
constexpr char const* kCapsuleName = "mooncake.PyClient.shared_ptr";

// Segments whose graceful retirement finished: the master removed them and the client deregistered their memory.
std::mutex gReleasedMutex;
std::set<std::pair<uint64_t, uint64_t>> gReleased;

std::shared_ptr<mooncake::PyClient> getClient(PyObject* capsule)
{
    if (!PyCapsule_IsValid(capsule, kCapsuleName))
    {
        throw std::runtime_error("Expected typed Mooncake PyClient capsule");
    }
    auto* holder = static_cast<std::shared_ptr<mooncake::PyClient>*>(PyCapsule_GetPointer(capsule, kCapsuleName));
    if (!holder || !*holder || !(*holder)->client_)
    {
        throw std::runtime_error("Uninitialized Mooncake client");
    }
    return *holder;
}

void message(char* out, size_t capacity, std::string const& text)
{
    if (out && capacity)
    {
        std::snprintf(out, capacity, "%s", text.c_str());
    }
}
} // namespace

// Mount [address, address + bytes) as a store segment over `protocol` and return its segment id.
// The caller must keep the allocation and the capsule alive until gpu_lend_retire succeeds.
// ctypes.PyDLL keeps the GIL held while the Python capsule is validated.
extern "C" int gpu_lend_mount(PyObject* capsule, uint64_t address, uint64_t bytes, char const* protocol, uint64_t* high,
    uint64_t* low, char* error, size_t errorSize) noexcept
{
    try
    {
        if (!address || !bytes || !high || !low)
        {
            throw std::runtime_error("Missing address, size or identity output");
        }
        auto owner = getClient(capsule);
        if (!protocol || (std::string(protocol) != "rdma" && std::string(protocol) != "nvlink"))
        {
            throw std::runtime_error("Unsupported transport");
        }
        if (!owner->client_->HasClassicTransport(protocol))
        {
            throw std::runtime_error("Requested transport is not installed");
        }
        auto result
            = owner->client_->MountSegmentAndGetId(reinterpret_cast<void const*>(address), bytes, protocol, "*");
        if (!result)
        {
            message(error, errorSize, "Native GPU segment mount failed");
            return -2;
        }
        *high = result->first;
        *low = result->second;
        return 0;
    }
    catch (std::exception const& e)
    {
        message(error, errorSize, e.what());
        return -1;
    }
    catch (...)
    {
        message(error, errorSize, "Unknown native mount exception");
        return -3;
    }
}

// Unmount a segment mounted by gpu_lend_mount. With graceMs 0 it is gone when this returns 0. With graceMs > 0 the
// master stops placing objects in it, keeps it readable for graceMs, then removes it; the client deregisters the memory
// once the master no longer lists it, and gpu_lend_released then reports it. Mooncake reports that release even when
// the deregistration failed, so the caller keeps the allocation until the process exits.
// On failure the caller must keep the allocation alive.
extern "C" int gpu_lend_retire(
    PyObject* capsule, uint64_t high, uint64_t low, uint64_t graceMs, char* error, size_t errorSize) noexcept
{
    try
    {
        auto owner = getClient(capsule);
        std::function<void(mooncake::UUID const&)> released;
        if (graceMs)
        {
            released = [](mooncake::UUID const& id)
            {
                std::lock_guard<std::mutex> lock(gReleasedMutex);
                gReleased.insert({id.first, id.second});
            };
        }
        auto result = owner->client_->UnmountSegmentById({high, low}, graceMs, std::move(released));
        if (!result)
        {
            message(error, errorSize, "Native retire failed: retain allocation");
            return -2;
        }
        return 0;
    }
    catch (std::exception const& e)
    {
        message(error, errorSize, e.what());
        return -1;
    }
    catch (...)
    {
        message(error, errorSize, "Unknown native retire exception: retain allocation");
        return -3;
    }
}

// 1 once Mooncake reported the release of a segment that gpu_lend_retire retired with a grace period, else 0.
// Reports each release once.
extern "C" int gpu_lend_released(uint64_t high, uint64_t low) noexcept
{
    std::lock_guard<std::mutex> lock(gReleasedMutex);
    return gReleased.erase({high, low}) ? 1 : 0;
}

// The transfer endpoint of the client that owns the mounted segments.
extern "C" int gpu_lend_endpoint(
    PyObject* capsule, char* endpoint, size_t capacity, char* error, size_t errorSize) noexcept
{
    try
    {
        auto owner = getClient(capsule);
        auto text = owner->client_->GetTransportEndpoint();
        if (!endpoint || capacity <= text.size())
        {
            throw std::runtime_error("Endpoint output is too small");
        }
        message(endpoint, capacity, text);
        return 0;
    }
    catch (std::exception const& e)
    {
        message(error, errorSize, e.what());
        return -1;
    }
    catch (...)
    {
        message(error, errorSize, "Unknown endpoint exception");
        return -3;
    }
}
