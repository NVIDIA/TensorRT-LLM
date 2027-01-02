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

#include <grpcpp/grpcpp.h>

#if defined(__linux__)
#include <cerrno>
#include <sys/random.h>
#else
#include <random>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::executor::direct_grpc
{

//! Copy all slices of a gRPC ByteBuffer into a contiguous std::string.
[[nodiscard]] inline std::string byteBufferToString(grpc::ByteBuffer const& buf)
{
    std::vector<grpc::Slice> slices;
    (void) buf.Dump(&slices);
    std::string out;
    out.reserve(buf.Length());
    for (auto const& s : slices)
    {
        out.append(reinterpret_cast<char const*>(s.begin()), s.size());
    }
    return out;
}

//! Wrap a byte view into a single-slice gRPC ByteBuffer (copies data into the gRPC slice).
[[nodiscard]] inline grpc::ByteBuffer stringToByteBuffer(std::string_view data)
{
    grpc::Slice slice(data.data(), data.size());
    return grpc::ByteBuffer(&slice, 1);
}

//! Generate a thread-safe, cryptographically unpredictable, non-zero 64-bit identifier masked by `mask`.
[[nodiscard]] inline uint64_t randomNonZeroId64(uint64_t mask = ~uint64_t{0U})
{
    uint64_t const effectiveMask = (mask != 0U) ? mask : ~uint64_t{0U};
    uint64_t id = 0U;
    do
    {
#if defined(__linux__)
        auto* dst = reinterpret_cast<uint8_t*>(&id);
        size_t got = 0U;
        while (got < sizeof(id))
        {
            ssize_t const n = ::getrandom(dst + got, sizeof(id) - got, /*flags=*/0U);
            if (n > 0)
            {
                got += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR)
            {
                continue;
            }
            throw std::runtime_error("getrandom(2) failed while generating direct gRPC identifier");
        }
#else
        std::random_device rd;
        id = (static_cast<uint64_t>(rd()) << 32U) | static_cast<uint64_t>(rd());
#endif
        id &= effectiveMask;
    } while (id == 0U);
    return id;
}

} // namespace tensorrt_llm::executor::direct_grpc
