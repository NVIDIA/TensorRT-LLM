/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cstdlib>

TRTLLM_NAMESPACE_BEGIN

class DebugConfig
{
public:
    //! Return whether TLLM_DEBUG_MODE=1 is active.
    //! Initialized once via C++17 inline static const (ordered before any subsequent
    //! dynamic initializer in every TU that includes this header, avoiding SIOF) so
    //! hot TLLM_CHECK_DEBUG* gates compile to a single hoistable const-bool load
    //! with no out-of-line call or link dependency.
    static bool isCheckDebugEnabled() noexcept
    {
        return kCheckDebugEnabled;
    }

private:
    static bool initCheckDebugEnabled() noexcept
    {
#if defined(_MSC_VER)
        char* debugEnabled = nullptr;
        size_t len = 0;
        bool const enabled = (_dupenv_s(&debugEnabled, &len, "TLLM_DEBUG_MODE") == 0 && debugEnabled != nullptr
            && debugEnabled[0] == '1');
        std::free(debugEnabled);
        return enabled;
#else
        auto const* const debugEnabled = std::getenv("TLLM_DEBUG_MODE");
        return debugEnabled != nullptr && debugEnabled[0] == '1';
#endif
    }

    static inline bool const kCheckDebugEnabled = initCheckDebugEnabled();
};

TRTLLM_NAMESPACE_END

#define TLLM_CHECK(val)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!static_cast<bool>(val)) [[unlikely]]                                                                      \
        {                                                                                                              \
            tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val);                                         \
        }                                                                                                              \
    } while (0)

#define TLLM_CHECK_WITH_INFO(val, info, ...)                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!static_cast<bool>(val)) [[unlikely]]                                                                      \
        {                                                                                                              \
            tensorrt_llm::common::throwRuntimeError(                                                                   \
                __FILE__, __LINE__, tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__).c_str());                        \
        }                                                                                                              \
    } while (0)

#define TLLM_CHECK_DEBUG(val)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        if (tensorrt_llm::DebugConfig::isCheckDebugEnabled()) [[unlikely]]                                             \
        {                                                                                                              \
            if (!static_cast<bool>(val)) [[unlikely]]                                                                  \
            {                                                                                                          \
                tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val);                                     \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

#define TLLM_CHECK_DEBUG_WITH_INFO(val, info, ...)                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if (tensorrt_llm::DebugConfig::isCheckDebugEnabled()) [[unlikely]]                                             \
        {                                                                                                              \
            if (!static_cast<bool>(val)) [[unlikely]]                                                                  \
            {                                                                                                          \
                tensorrt_llm::common::throwRuntimeError(                                                               \
                    __FILE__, __LINE__, tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__).c_str());                    \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
