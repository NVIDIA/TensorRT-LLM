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

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace nb = nanobind;

namespace
{
//! Track streams whose initial parameters have reached the postprocessing queue.
class StreamingClients
{
public:
    //! Register a client after the worker queues its parameters.
    void add(std::uint64_t client)
    {
        std::lock_guard lock(mMutex);
        mClients.insert(client);
    }

    //! Remove a client when its stream ends.
    void discard(std::uint64_t client)
    {
        std::lock_guard lock(mMutex);
        mClients.erase(client);
    }

    //! Check a whole peer bucket without creating Python integers on rank zero.
    bool accepts(nb::bytes const& metadata, std::uint64_t lane, std::uint64_t lanes) const
    {
        auto const size = metadata.size();
        constexpr auto kWidth = sizeof(std::uint64_t);
        if (lane >= lanes || size == 0 || size % kWidth != 0)
        {
            return false;
        }
        // The argument owns immutable storage for the duration of this call.
        auto const* data = static_cast<unsigned char const*>(metadata.data());
        // Metadata contains one little-endian uint64 per response (packed_postproc._ID).
        // Free-threaded Python needs the mutex. On GIL builds, keep the GIL
        // to avoid a thread handoff for each bucket in a response drain.
        std::lock_guard lock(mMutex);
        for (std::size_t offset = 0; offset < size; offset += kWidth)
        {
            std::uint64_t client = 0;
            for (std::size_t i = 0; i < kWidth; ++i)
            {
                client |= static_cast<std::uint64_t>(data[offset + i]) << (8 * i);
            }
            if (client % lanes != lane || mClients.find(client) == mClients.end())
            {
                return false;
            }
        }
        return true;
    }

private:
    mutable std::mutex mMutex;
    std::unordered_set<std::uint64_t> mClients;
};
} // namespace

NB_MODULE(_postproc, module)
{
    nb::class_<StreamingClients>(module, "StreamingClients")
        .def(nb::init<>())
        .def("add", &StreamingClients::add)
        .def("discard", &StreamingClients::discard)
        .def("accepts", &StreamingClients::accepts);
}
