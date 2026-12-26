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

#if !defined(_WIN32)
#include <csignal>

namespace tensorrt_llm::testing
{

class ScopedSigchldIgnore
{
public:
    ScopedSigchldIgnore()
    {
        struct sigaction ignoreAction
        {
        };

        ignoreAction.sa_handler = SIG_IGN;
        sigemptyset(&ignoreAction.sa_mask);
        ignoreAction.sa_flags = 0;
        mSaved = (::sigaction(SIGCHLD, &ignoreAction, &mPrevAction) == 0);
    }

    ~ScopedSigchldIgnore()
    {
        if (mSaved)
        {
            (void) ::sigaction(SIGCHLD, &mPrevAction, nullptr);
        }
    }

    ScopedSigchldIgnore(ScopedSigchldIgnore const&) = delete;
    ScopedSigchldIgnore& operator=(ScopedSigchldIgnore const&) = delete;

private:
    struct sigaction mPrevAction
    {
    };

    bool mSaved{false};
};

} // namespace tensorrt_llm::testing
#endif
