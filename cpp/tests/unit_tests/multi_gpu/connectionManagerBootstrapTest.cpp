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

#define UCX_WRAPPER_LIB_NAME "tensorrt_llm_ucx_wrapper"

#if defined(_WIN32)
#include <windows.h>
#define dllOpen(name) LoadLibrary(name ".dll")
#define dllClose(handle) FreeLibrary(static_cast<HMODULE>(handle))
#define dllGetSym(handle, name) static_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name))
#else
#include <dlfcn.h>
#define dllOpen(name) dlopen("lib" name ".so", RTLD_LAZY)
#define dllClose(handle) dlclose(handle)
#define dllGetSym(handle, name) dlsym(handle, name)
#endif // defined(_WIN32)

#include "tensorrt_llm/batch_manager/cacheTransBuffer.h"
#include "tensorrt_llm/batch_manager/kvCacheManager.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/executor/cache_transmission/agent_utils/connection.h"
#include "tensorrt_llm/executor/dataTransceiverState.h"
#include "tensorrt_llm/runtime/common.h"
#include "tensorrt_llm/runtime/cudaStream.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"

#include <gtest/gtest.h>

#if ENABLE_MULTI_DEVICE && defined(BUILD_PYT)
#include <c10/cuda/CUDAGuard.h>
#endif

#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace tr = tensorrt_llm::runtime;
namespace texec = tensorrt_llm::executor;
using SizeType32 = tensorrt_llm::runtime::SizeType32;
using namespace tensorrt_llm::batch_manager;
using namespace tensorrt_llm::batch_manager::kv_cache_manager;

#if ENABLE_MULTI_DEVICE && defined(BUILD_PYT)
namespace
{

class ScopedDllHandle
{
public:
    explicit ScopedDllHandle(void* handle)
        : mHandle(handle)
    {
    }

    ~ScopedDllHandle()
    {
        if (mHandle != nullptr)
        {
            dllClose(mHandle);
        }
    }

    [[nodiscard]] void* get() const
    {
        return mHandle;
    }

    ScopedDllHandle(ScopedDllHandle const&) = delete;
    ScopedDllHandle& operator=(ScopedDllHandle const&) = delete;

private:
    void* mHandle{nullptr};
};

class ConnectionManagerBootstrapTest : public ::testing::Test
{
protected:
    void TearDown() override
    {
        mDeviceGuard.reset();
    }

    template <typename PrepareBackendFn, typename MakeManagerFn, typename VerifyValidFn>
    void runTwoRankBootstrapChecks(
        PrepareBackendFn&& prepareBackend, MakeManagerFn&& makeManager, VerifyValidFn&& verifyValid)
    {
        auto const& world = tensorrt_llm::mpi::MpiComm::world();
        if (world.getSize() != 2)
        {
            GTEST_SKIP() << "mpirun with 2 processes is required to run this test.";
        }

        int const worldRank = world.getRank();
        int localSetupOk = 1;
        std::string localError;
        try
        {
            auto const& session = tensorrt_llm::mpi::MpiComm::session();
            TLLM_CHECK_WITH_INFO(
                session.getSize() == 2, "Expected unmodified 2-rank MPI session, got size %d", session.getSize());

            int deviceCount = 0;
            TLLM_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
            TLLM_CHECK_WITH_INFO(deviceCount > 0, "No CUDA devices available");
            mDeviceGuard.emplace(static_cast<c10::DeviceIndex>(worldRank % deviceCount));
            prepareBackend();
        }
        catch (std::exception const& e)
        {
            localSetupOk = 0;
            localError = e.what();
        }

        int allSetupOk = 0;
        world.allreduce(
            &localSetupOk, &allSetupOk, 1, tensorrt_llm::mpi::MpiType::kINT32, tensorrt_llm::mpi::MpiOp::MIN);
        if (allSetupOk == 0)
        {
            FAIL() << (localError.empty() ? "Bootstrap prerequisite setup failed on a peer rank." : localError);
        }

        // Valid 2-rank MPI bootstrap control.
        int localValidOk = 0;
        std::string validError;
        try
        {
            auto mgr = makeManager();
            TLLM_CHECK_WITH_INFO(mgr != nullptr, "ConnectionManager factory returned nullptr");
            verifyValid(*mgr);
            localValidOk = 1;
        }
        catch (std::exception const& e)
        {
            validError = e.what();
        }

        int allValidOk = 0;
        world.allreduce(
            &localValidOk, &allValidOk, 1, tensorrt_llm::mpi::MpiType::kINT32, tensorrt_llm::mpi::MpiOp::MIN);
        if (allValidOk == 0)
        {
            FAIL() << (validError.empty() ? "Valid 2-rank MPI bootstrap failed on a peer rank." : validError);
        }

        // Negative peer size rejected before payload allgatherv.
        if (worldRank == 0)
        {
            try
            {
                auto mgr = makeManager();
                ADD_FAILURE() << "Expected TllmException for negative gathered size";
            }
            catch (tensorrt_llm::common::TllmException const& e)
            {
                EXPECT_NE(std::string(e.what()).find("non-negative"), std::string::npos) << e.what();
            }
            catch (std::exception const& e)
            {
                ADD_FAILURE() << "Expected TllmException, got: " << e.what();
            }
        }
        else
        {
            auto const& session = tensorrt_llm::mpi::MpiComm::session();
            session.barrier();
            SizeType32 invalidSize = std::numeric_limits<SizeType32>::min();
            std::vector<SizeType32> gathered(2, 0);
            session.allgather(&invalidSize, gathered.data(), 1, tensorrt_llm::mpi::MpiType::kINT32);
        }
        world.barrier();
    }

private:
    std::optional<c10::cuda::CUDAGuard> mDeviceGuard;
};

} // namespace

TEST_F(ConnectionManagerBootstrapTest, UcxMpiBootstrapValidatesGatheredSizes)
{
#ifndef TEST_UCX_BACKEND
    GTEST_SKIP() << "Built without UCX wrapper support.";
#else
    std::optional<ScopedDllHandle> ucxHandle;
    using MakeUcxFn = std::unique_ptr<texec::kv_cache::ConnectionManager> (*)();
    MakeUcxFn makeUcx = nullptr;
    runTwoRankBootstrapChecks(
        [&]()
        {
            ucxHandle.emplace(dllOpen(UCX_WRAPPER_LIB_NAME));
            TLLM_CHECK_WITH_INFO(ucxHandle->get() != nullptr, "Failed to open UCX wrapper library.");
            makeUcx = reinterpret_cast<MakeUcxFn>(dllGetSym(ucxHandle->get(), "makeUcxConnectionManager"));
            TLLM_CHECK_WITH_INFO(
                makeUcx != nullptr, "Failed to resolve makeUcxConnectionManager from UCX wrapper library.");
        },
        [&]() { return makeUcx(); },
        [](texec::kv_cache::ConnectionManager const& mgr)
        {
            auto const& states = mgr.getCommState().getSocketState();
            EXPECT_EQ(states.size(), 2u);
            if (states.size() == 2u)
            {
                EXPECT_FALSE(states[0] == states[1]);
            }
        });
#endif
}

TEST_F(ConnectionManagerBootstrapTest, NixlMpiBootstrapValidatesGatheredSizes)
{
#ifndef TEST_NIXL_BACKEND
    GTEST_SKIP() << "Built without NIXL wrapper support.";
#else
    std::unique_ptr<KVCacheManager> cacheManager;
    std::unique_ptr<CacheTransBufferManager> transBufferManager;
    std::unique_ptr<texec::kv_cache::CacheState> cacheState;
    runTwoRankBootstrapChecks(
        [&]()
        {
            using CreateNixlFn
                = std::unique_ptr<texec::kv_cache::BaseTransferAgent> (*)(texec::kv_cache::BaseAgentConfig const*);
            auto* createNixl = texec::kv_cache::DynLibLoader::getInstance().getFunctionPointer<CreateNixlFn>(
                "libtensorrt_llm_nixl_wrapper.so", "createNixlTransferAgent");
            TLLM_CHECK_WITH_INFO(
                createNixl != nullptr, "Failed to resolve createNixlTransferAgent from NIXL wrapper library.");

            constexpr int numLayers = 2;
            constexpr int numHeads = 2;
            constexpr int sizePerHead = 64;
            constexpr int tokensPerBlock = 8;
            constexpr int maxBlocksPerSeq = 4;
            constexpr int maxNumSequences = 2;
            auto const stream = std::make_shared<tr::CudaStream>();
            auto const maxAttentionWindow = tokensPerBlock * maxBlocksPerSeq;
            using BlocksPerWindow = std::map<SizeType32, std::tuple<SizeType32, SizeType32>>;
            BlocksPerWindow const blocksPerWindow{
                {maxAttentionWindow, std::make_tuple(maxNumSequences * maxBlocksPerSeq, 0)}};
            cacheManager = std::make_unique<KVCacheManager>(numLayers, numHeads, sizePerHead, tokensPerBlock,
                blocksPerWindow, maxNumSequences, 1, std::vector<BlockManager::SizeType32>{maxAttentionWindow},
                tensorrt_llm::DataType::kHALF, 0, stream, maxAttentionWindow, maxAttentionWindow, false,
                CacheType::kSELF, std::nullopt, nullptr, true);
            cacheManager->allocatePools(false);
            transBufferManager = std::make_unique<CacheTransBufferManager>(cacheManager.get(), maxAttentionWindow);
            cacheState = std::make_unique<texec::kv_cache::CacheState>(numLayers, numHeads, sizePerHead, tokensPerBlock,
                1, 1, 1, std::vector<SizeType32>{numLayers}, tensorrt_llm::DataType::kHALF);
        },
        [&]()
        {
            std::vector<BaseTransBufferManager*> managers{transBufferManager.get()};
            return std::make_unique<texec::kv_cache::AgentConnectionManager>(managers, *cacheState, "nixl");
        },
        [](texec::kv_cache::ConnectionManager const& mgr)
        {
            auto const& states = mgr.getCommState().getAgentState();
            EXPECT_EQ(states.size(), 2u);
            if (states.size() == 2u)
            {
                EXPECT_FALSE(states[0] == states[1]);
            }
        });
#endif
}
#endif // ENABLE_MULTI_DEVICE && defined(BUILD_PYT)
