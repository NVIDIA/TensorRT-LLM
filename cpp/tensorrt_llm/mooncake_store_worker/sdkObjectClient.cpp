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

#include "sdkObjectClient.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace tensorrt_llm::mooncake_store_worker
{
namespace
{

std::vector<uintptr_t> addressesOf(std::vector<void*> const& buffers)
{
    std::vector<uintptr_t> out;
    out.reserve(buffers.size());
    for (void* buffer : buffers)
    {
        out.push_back(reinterpret_cast<uintptr_t>(buffer));
    }
    return out;
}

std::vector<std::vector<uintptr_t>> addresses(mirror::RowBuffers const& buffers)
{
    std::vector<std::vector<uintptr_t>> rows;
    rows.reserve(buffers.size());
    for (auto const& row : buffers)
    {
        auto& out = rows.emplace_back();
        for (void* buffer : row)
        {
            out.push_back(reinterpret_cast<uintptr_t>(buffer));
        }
    }
    return rows;
}

class SdkObjectClient final : public mirror::PyClient
{
public:
    explicit SdkObjectClient(nb::object sdk)
        : mSdk(std::move(sdk))
    {
    }

    ~SdkObjectClient() override
    {
        nb::gil_scoped_acquire gil;
        mSdk.reset();
    }

    int register_buffer(void* buffer, size_t size) override
    {
        return callAs<int>("register_buffer", reinterpret_cast<uintptr_t>(buffer), size);
    }

    int unregister_buffer(void* buffer) override
    {
        return callAs<int>("unregister_buffer", reinterpret_cast<uintptr_t>(buffer));
    }

    std::vector<int64_t> batch_get_into(
        mirror::Keys const& keys, std::vector<void*> const& buffers, std::vector<size_t> const& sizes) override
    {
        return callAs<std::vector<int64_t>>("batch_get_into", keys, addressesOf(buffers), sizes);
    }

    // The replicate config goes as the two keywords a store level sets: its preferred segments and hard pin.
    std::vector<int> batch_upsert_from(mirror::Keys const& keys, std::vector<void*> const& buffers,
        std::vector<size_t> const& sizes, mirror::ReplicateConfig const& config) override
    {
        return underGil<std::vector<int>>(
            [&]
            {
                return mSdk.attr("batch_upsert_from")(keys, addressesOf(buffers), sizes,
                    nb::arg("preferred_segments") = config.preferredSegments,
                    nb::arg("with_hard_pin") = config.withHardPin);
            });
    }

    long removeByRegex(std::string const& str, bool force) override
    {
        return callAs<long>("remove_by_regex", str, force);
    }

    std::vector<int> batch_get_into_multi_buffers(mirror::Keys const& keys, mirror::RowBuffers const& all_buffers,
        mirror::RowSizes const& all_sizes, bool /*prefer_same_node*/) override
    {
        return call("batch_get_into_multi_buffers", keys, addresses(all_buffers), all_sizes);
    }

    // Of the replicate config only the preferred segments and the hard pin differ from the SDK's default; each
    // is passed as a keyword only when set, so a fake that never prefers a segment or pins need not take it.
    std::vector<int> batch_put_session_start(
        mirror::Keys const& keys, std::vector<size_t> const& sizes, mirror::ReplicateConfig const& config) override
    {
        if (config.preferredSegments.empty() && !config.withHardPin)
        {
            return call("batch_put_session_start", keys, sizes);
        }
        // The keywords' values become Python objects: made under the GIL.
        return underGil<std::vector<int>>(
            [&]
            {
                nb::kwargs keywords;
                if (!config.preferredSegments.empty())
                {
                    keywords["preferred_segments"] = nb::cast(config.preferredSegments);
                }
                if (config.withHardPin)
                {
                    keywords["with_hard_pin"] = true;
                }
                return mSdk.attr("batch_put_session_start")(keys, sizes, **keywords);
            });
    }

    std::vector<int> batch_put_from_multi_buffer_ranges(mirror::Keys const& keys, mirror::RowBuffers const& all_buffers,
        mirror::RowSizes const& all_sizes, mirror::RowSizes const& all_dst_offsets) override
    {
        return call("batch_put_from_multi_buffer_ranges", keys, addresses(all_buffers), all_sizes, all_dst_offsets);
    }

    std::vector<int> batch_put_session_end(mirror::Keys const& keys) override
    {
        return call("batch_put_session_end", keys);
    }

    std::vector<int> batch_put_session_revoke(mirror::Keys const& keys) override
    {
        return call("batch_put_session_revoke", keys);
    }

    std::vector<int> batchRemove(mirror::Keys const& keys, bool force) override
    {
        return call("batch_remove", keys, force);
    }

    std::vector<int> batchIsExist(mirror::Keys const& keys) override
    {
        return call("batch_is_exist", keys);
    }

private:
    //! The Python method's answers; a Python raise becomes a std::runtime_error carrying its repr.
    template <typename... Args>
    std::vector<int> call(char const* method, Args const&... args)
    {
        return callAs<std::vector<int>>(method, args...);
    }

    template <typename Result, typename... Args>
    Result callAs(char const* method, Args const&... args)
    {
        return underGil<Result>([&] { return mSdk.attr(method)(args...); });
    }

    //! The answer of the Python call `makeCall` makes, run under the GIL with every argument it converts.
    template <typename Result, typename MakeCall>
    Result underGil(MakeCall&& makeCall)
    {
        nb::gil_scoped_acquire gil;
        try
        {
            return nb::cast<Result>(makeCall());
        }
        catch (nb::python_error const& error)
        {
            throw std::runtime_error(nb::repr(error.value()).c_str());
        }
    }

    nb::object mSdk;
};

} // namespace

std::shared_ptr<mirror::PyClient> clientOverSdkObject(nb::object sdk)
{
    return std::make_shared<SdkObjectClient>(std::move(sdk));
}

} // namespace tensorrt_llm::mooncake_store_worker
