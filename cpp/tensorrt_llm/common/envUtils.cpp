/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "envUtils.h"
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/stringUtils.h"
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <fstream>

#ifndef _WIN32
#include <pwd.h>
#include <unistd.h>
#endif
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#if ENABLE_MULTI_DEVICE
#include <nccl.h>
#endif

#ifndef TRTLLM_NCCL_SYSTEM_CONFIG_FILE
#define TRTLLM_NCCL_SYSTEM_CONFIG_FILE "/etc/nccl.conf"
#endif

TRTLLM_NAMESPACE_BEGIN

namespace common
{

std::optional<int32_t> getIntEnv(char const* name)
{
    char const* const env = std::getenv(name);
    if (env == nullptr)
    {
        return std::nullopt;
    }
    int32_t const val = std::stoi(env);
    return {val};
};

std::optional<size_t> getUInt64Env(char const* name)
{
    char const* const env = std::getenv(name);
    if (env == nullptr)
    {
        return std::nullopt;
    }
    size_t const val = std::stoull(env);
    return {val};
};

std::optional<float> getFloatEnv(char const* name)
{
    char const* const env = std::getenv(name);
    if (env == nullptr)
    {
        return std::nullopt;
    }
    float const val = std::stof(env);
    return {val};
}

std::optional<std::string> getStrEnv(char const* name)
{
    char const* const env = std::getenv(name);
    if (env == nullptr)
    {
        return std::nullopt;
    }
    return std::string(env);
}

// Returns true if the env variable exists and is set to "1"
bool getBoolEnv(char const* name)
{
    char const* env = std::getenv(name);
    return env && env[0] == '1' && env[1] == '\0';
}

namespace
{
std::optional<std::string> readNcclConfigValue(std::string const& path, std::string const& name)
{
    std::ifstream config{path};
    std::string line;
    while (std::getline(config, line))
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        if (line.empty() || line.front() == '#')
        {
            continue;
        }
        auto const separator = line.find('=');
        if (separator != std::string::npos && line.substr(0, separator) == name)
        {
            // NCCL uses the first definition, without trimming names or values.
            return line.substr(separator + 1, 1023);
        }
    }
    return std::nullopt;
}

std::optional<std::string> getNcclUserConfig()
{
#if ENABLE_MULTI_DEVICE
    int version = 0;
    TLLM_CHECK_WITH_INFO(ncclGetVersion(&version) == ncclSuccess, "Cannot resolve NCCL runtime version");
    if (version < NCCL_VERSION(2, 30, 0))
    {
#ifndef _WIN32
        constexpr size_t kInitialBufferSize = 16384;
        std::vector<char> buffer(kInitialBufferSize);
        passwd entry{};
        passwd* user = nullptr;
        int error;
        while ((error = getpwuid_r(getuid(), &entry, buffer.data(), buffer.size(), &user)) == ERANGE)
        {
            buffer.resize(buffer.size() * 2);
        }
        TLLM_CHECK_WITH_INFO(error == 0, "Cannot resolve NCCL user configuration: getpwuid_r failed (%d)", error);
        if (user)
        {
            return std::string(user->pw_dir) + "/.nccl.conf";
        }
#endif
        return std::nullopt;
    }
#endif
    if (auto const home = getStrEnv("HOME"))
    {
        return *home + "/.nccl.conf";
    }
    return std::nullopt;
}

std::optional<std::string> getNcclConfigValue(char const* name)
{
    if (auto const value = getStrEnv(name))
    {
        return value;
    }
    auto userConfig = getStrEnv("NCCL_CONF_FILE");
    if (!userConfig || userConfig->empty())
    {
        userConfig = getNcclUserConfig();
    }
    if (userConfig && !userConfig->empty())
    {
        if (auto const value = readNcclConfigValue(*userConfig, name))
        {
            return value;
        }
    }
    return readNcclConfigValue(TRTLLM_NCCL_SYSTEM_CONFIG_FILE, name);
}
} // namespace

namespace
{
struct NcclGraphPolicyState
{
    std::mutex mutex;
    bool nvlinkOnly = false;
    std::optional<NcclGraphPolicy> selected;
};

NcclGraphPolicyState& ncclGraphPolicyState()
{
    static NcclGraphPolicyState state;
    return state;
}
} // namespace

void configureNcclGraphDefault(bool nvlinkOnly)
{
    auto& state = ncclGraphPolicyState();
    std::lock_guard<std::mutex> lock(state.mutex);
    TLLM_CHECK_WITH_INFO(!state.selected || getStrEnv("TRTLLM_NCCL_GRAPH_POLICY") || state.nvlinkOnly == nvlinkOnly,
        "NCCL graph policy is already frozen; configure the communication topology before creating graph runners "
        "or NCCL communicators, and use compatible topologies for executors sharing a process");
    state.nvlinkOnly = nvlinkOnly;
}

bool ncclGraphLocalTransportAllowed(bool multiNode)
{
    for (auto const* name : {"NCCL_P2P_DISABLE", "NCCL_P2P_DIRECT_DISABLE", "NCCL_COLLNET_ENABLE"})
    {
        auto const value = getNcclConfigValue(name);
        if (value && *value != "0")
        {
            return false;
        }
    }
    auto const p2pLevel = getNcclConfigValue("NCCL_P2P_LEVEL");
    auto const mixing = getNcclConfigValue("NCCL_GRAPH_MIXING_SUPPORT");
    auto const algorithm = getNcclConfigValue("NCCL_ALGO");
    if (p2pLevel || (mixing && *mixing != "0") || (algorithm && algorithm->find("Collnet") != std::string::npos))
    {
        return false;
    }
    // Cross-node bypass requires explicitly enabled MNNVL, rather than assuming a fabric-capable GPU uses it.
    auto const mnnvl = getNcclConfigValue("NCCL_MNNVL_ENABLE");
    return !multiNode || (mnnvl && *mnnvl == "1");
}

NcclGraphPolicy getEnvNcclGraphPolicy()
{
    static auto const policy = []()
    {
        auto& state = ncclGraphPolicyState();
        std::lock_guard<std::mutex> lock(state.mutex);
        auto const value
            = getStrEnv("TRTLLM_NCCL_GRAPH_POLICY").value_or(state.nvlinkOnly ? "none" : kDefaultNcclGraphPolicy);
        TLLM_CHECK_WITH_INFO(value == "none" || value == "sync" || value == "nccl_graph_mixing" || value == "split",
            "TRTLLM_NCCL_GRAPH_POLICY must be 'none', 'sync', 'nccl_graph_mixing' or 'split', got '%s'", value.c_str());
        auto const result = value == "none" ? NcclGraphPolicy::kNone
            : value == "nccl_graph_mixing"  ? NcclGraphPolicy::kNcclGraphMixing
            : value == "split"              ? NcclGraphPolicy::kSplit
                                            : NcclGraphPolicy::kSync;
        TLLM_CHECK_WITH_INFO(result == NcclGraphPolicy::kNone || result == NcclGraphPolicy::kNcclGraphMixing
                || (result == NcclGraphPolicy::kSync && kNcclGraphSyncSupported)
                || (result == NcclGraphPolicy::kSplit && kNcclGraphSplitSupported),
            "TRTLLM_NCCL_GRAPH_POLICY=%s is not supported by this build", value.c_str());
        auto const mixing = getNcclConfigValue("NCCL_GRAPH_MIXING_SUPPORT");
        TLLM_CHECK_WITH_INFO(!mixing || (result == NcclGraphPolicy::kNcclGraphMixing && *mixing == "1")
                || (result == NcclGraphPolicy::kNone && *mixing == "0"),
            "Remove NCCL_GRAPH_MIXING_SUPPORT from the environment and NCCL configuration files; "
            "only 'nccl_graph_mixing' with NCCL_GRAPH_MIXING_SUPPORT=1 or 'none' with 0 is compatible");
        if (result == NcclGraphPolicy::kSplit)
        {
            auto const splitShare = getNcclConfigValue("NCCL_COMM_SPLIT_SHARE_RESOURCES");
            TLLM_CHECK_WITH_INFO(!splitShare || *splitShare == "0",
                "Isolated graph communicators require NCCL_COMM_SPLIT_SHARE_RESOURCES to be unset or 0 "
                "in the environment and NCCL configuration files");
        }
        TLLM_LOG_INFO("TRTLLM_NCCL_GRAPH_POLICY=%s (startup-only)", value.c_str());
        state.selected = result;
        return result;
    }();
    return policy;
}

static std::string trim(std::string const& str)
{
    size_t start = str.find_first_not_of(" \t\n\r");
    size_t end = str.find_last_not_of(" \t\n\r");
    return (start == std::string::npos || end == std::string::npos) ? "" : str.substr(start, end - start + 1);
}

// Parse memory size
static size_t parseMemorySize(std::string const& input)
{
    std::string str = trim(input);

    size_t unitPos = 0;
    while (unitPos < str.size() && (std::isdigit(str[unitPos]) || str[unitPos] == '.'))
    {
        ++unitPos;
    }

    // Split the numeric part and the unit part
    std::string numberPart = str.substr(0, unitPos);
    std::string unitPart = str.substr(unitPos);

    double value = 0;
    try
    {
        value = std::stod(numberPart);
    }
    catch (std::invalid_argument const& e)
    {
        throw std::invalid_argument("Invalid number format in memory size: " + input);
    }

    toLower(unitPart);
    size_t multiplier = 1;
    if (unitPart == "b")
    {
        multiplier = 1;
    }
    else if (unitPart == "kb")
    {
        multiplier = 1024;
    }
    else if (unitPart == "mb")
    {
        multiplier = 1024 * 1024;
    }
    else if (unitPart == "gb")
    {
        multiplier = 1024 * 1024 * 1024;
    }
    else if (unitPart == "tb")
    {
        multiplier = static_cast<size_t>(pow(1024.0, 4));
    }
    else
    {
        throw std::invalid_argument("Unknown unit in memory size: " + unitPart);
    }

    return static_cast<size_t>(value * multiplier);
}

// XQA kernels (optimized kernels for generation phase).
bool forceXQAKernels()
{
    static bool const forceXQA
        = (getIntEnv("TRTLLM_FORCE_XQA").value_or(0) != 0) || getEnvForceDeterministicAttention();
    return forceXQA;
}

std::optional<int> getEnvXqaBlocksPerSequence()
{
    static auto const xqaBlocksPerSeq = []()
    {
        auto const val = getIntEnv("TRTLLM_XQA_BLOCKS_PER_SEQUENCE");
        return (val.has_value() && *val <= 0) ? std::nullopt : val;
    }();
    return xqaBlocksPerSeq;
}

// Tune the number of blocks per sequence for accuracy/performance purpose.
bool getEnvMmhaMultiblockDebug()
{
    static std::once_flag flag;
    static bool forceMmhaMaxSeqLenTile = false;
    std::call_once(flag,
        [&]
        {
            char const* enable_mmha_debug_var = std::getenv("TRTLLM_ENABLE_MMHA_MULTI_BLOCK_DEBUG");
            if (enable_mmha_debug_var)
            {
                if (enable_mmha_debug_var[0] == '1' && enable_mmha_debug_var[1] == '\0')
                {
                    forceMmhaMaxSeqLenTile = true;
                }
            }
        });
    return forceMmhaMaxSeqLenTile;
}

int getEnvMmhaBlocksPerSequence()
{
    static std::once_flag flag;
    static int mmhaBlocksPerSequence = 0;
    std::call_once(flag,
        [&]()
        {
            char const* mmhaBlocksPerSequenceEnv = std::getenv("TRTLLM_MMHA_BLOCKS_PER_SEQUENCE");
            if (mmhaBlocksPerSequenceEnv)
            {
                mmhaBlocksPerSequence = std::atoi(mmhaBlocksPerSequenceEnv);
                if (mmhaBlocksPerSequence <= 0)
                {
                    TLLM_LOG_WARNING(
                        "Invalid value for TRTLLM_MMHA_BLOCKS_PER_SEQUENCE. Will use default values instead!");
                }
            }
        });

    return mmhaBlocksPerSequence;
}

int getEnvMmhaKernelBlockSize()
{
    static std::once_flag flag;
    static int mmhaKernelBlockSize = 0;

    std::call_once(flag,
        [&]()
        {
            char const* mmhaKernelBlockSizeEnv = std::getenv("TRTLLM_MMHA_KERNEL_BLOCK_SIZE");
            if (mmhaKernelBlockSizeEnv)
            {
                mmhaKernelBlockSize = std::atoi(mmhaKernelBlockSizeEnv);
                if (mmhaKernelBlockSize <= 0)
                {
                    TLLM_LOG_WARNING(
                        "Invalid value for TRTLLM_MMHA_KERNEL_BLOCK_SIZE. Will use default values instead!");
                }
            }
        });
    return mmhaKernelBlockSize;
}

bool getEnvUseTileSizeKv64ForTrtllmGen()
{
    static bool const useTileSizeKv64 = getBoolEnv("TRTLLM_GEN_ENABLE_TILE_SIZE_KV64");
    return useTileSizeKv64;
}

bool getEnvEnablePDL()
{
    static std::once_flag flag;
    static bool enablePDL = true;

    std::call_once(flag,
        [&]()
        {
            if (getSMVersion() >= 90)
            {
                // PDL will be enabled by setting the env variables `TRTLLM_ENABLE_PDL` to `1`
                char const* env = std::getenv("TRTLLM_ENABLE_PDL");
                if (env)
                {
                    if (env[0] == '1' && env[1] == '\0')
                    {
                        enablePDL = true;
                    }
                    else if (env[0] == '0' && env[1] == '\0')
                    {
                        enablePDL = false;
                    }
                };
            }
        });
    return enablePDL;
}

bool getEnvEnableCascadeMmha()
{
    static bool const enable = getBoolEnv("TRTLLM_ENABLE_CASCADE_MMHA");
    return enable;
}

bool getEnvEnableTrtllmgenMoeRoutingRenormPDL()
{
    static std::once_flag flag;
    static bool enabled = false;

    std::call_once(flag, [&]() { enabled = getBoolEnv("TRTLLM_ENABLE_TRTLLMGEN_MOE_ROUTING_RENORM_PDL"); });
    return enabled;
}

static std::atomic<bool> gFineGrainedSyncDisabledOverride{false};

void setFineGrainedSyncDisabledOverride(bool disabled)
{
    gFineGrainedSyncDisabledOverride.store(disabled, std::memory_order_relaxed);
}

bool getEnvUseFineGrainedSync()
{
    // Deliberately uncached: tests flip the env var between cases within one process.
    return !gFineGrainedSyncDisabledOverride.load(std::memory_order_relaxed)
        && getBoolEnv("TLLM_USE_FINE_GRAINED_SYNC");
}

bool getEnvUseUCXKvCache()
{
    static bool const useUCXKVCache = getBoolEnv("TRTLLM_USE_UCX_KVCACHE");
    return useUCXKVCache;
}

bool getEnvUseMPIKvCache()
{
    static bool const useMPIKVCache = getBoolEnv("TRTLLM_USE_MPI_KVCACHE");
    return useMPIKVCache;
}

bool getEnvUseNixlKvCache()
{
    static bool const useNixlKvCache = getBoolEnv("TRTLLM_USE_NIXL_KVCACHE");
    return useNixlKvCache;
}

bool getEnvUseMooncakeKvCache()
{
    static bool const useMooncakeKvCache = getBoolEnv("TRTLLM_USE_MOONCAKE_KVCACHE");
    return useMooncakeKvCache;
}

std::string getEnvUCXInterface()
{
    static std::once_flag flag;
    static std::string ucxInterface;

    std::call_once(flag,
        [&]()
        {
            char const* ucx_interface = std::getenv("TRTLLM_UCX_INTERFACE");
            if (ucx_interface)
            {
                ucxInterface = ucx_interface;
            }
        });
    return ucxInterface;
}

std::string getEnvNixlInterface()
{
    static std::once_flag flag;
    static std::string nixlInterface;

    std::call_once(flag,
        [&]()
        {
            char const* nixl_interface = std::getenv("TRTLLM_NIXL_INTERFACE");
            if (nixl_interface)
            {
                nixlInterface = nixl_interface;
            }
        });
    return nixlInterface;
}

std::string getEnvNixlBackend()
{
    static std::once_flag flag;
    static std::string nixlBackend;

    std::call_once(flag,
        [&]()
        {
            char const* nixl_backend = std::getenv("TRTLLM_NIXL_KVCACHE_BACKEND");
            if (nixl_backend)
            {
                nixlBackend = nixl_backend;
            }
            else
            {
                // Default to UCX if not specified
                nixlBackend = "UCX";
            }
        });
    return nixlBackend;
}

std::string getEnvMooncakeInterface()
{
    static std::once_flag flag;
    static std::string mooncakeInterface;

    std::call_once(flag,
        [&]()
        {
            char const* mooncake_interface = std::getenv("TRTLLM_MOONCAKE_INTERFACE");
            if (mooncake_interface)
            {
                mooncakeInterface = mooncake_interface;
            }
        });
    return mooncakeInterface;
}

bool getEnvDisaggLayerwise()
{
    static bool const disaggLayerwise = getBoolEnv("TRTLLM_DISAGG_LAYERWISE");
    return disaggLayerwise;
}

bool getEnvRequestKVCacheConcurrent()
{
    static bool const requestKVCacheConcurrent = getBoolEnv("TRTLLM_REQUEST_KV_CACHE_CONCURRENT");
    return requestKVCacheConcurrent;
}

bool getEnvDisableKVCacheTransferOverlap()
{
    static bool const disableKVCacheTransferOverlap = getBoolEnv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP");
    return disableKVCacheTransferOverlap;
}

bool getEnvEnableReceiveKVCacheParallel()
{
    static bool const enableReceiveParallel = getBoolEnv("TRTLLM_ENABLE_KVCACHE_RECEIVE_PARALLEL");
    return enableReceiveParallel;
}

bool getEnvTryZCopyForKVCacheTransfer()
{
    static bool const zcopyForSysmmetricKVCache = getBoolEnv("TRTLLM_TRY_ZCOPY_FOR_KVCACHE_TRANSFER");
    return zcopyForSysmmetricKVCache;
}

bool getEnvDisaggEnableInflightCancel()
{
    static bool const enabled = getBoolEnv("TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL");
    return enabled;
}

bool getEnvForceDeterministic()
{
    static bool const forceDeterministic = getBoolEnv("FORCE_DETERMINISTIC");
    return forceDeterministic;
}

bool getEnvForceDeterministicMOE()
{
    static bool const forceDeterministic = getBoolEnv("FORCE_MOE_KERNEL_DETERMINISTIC") || getEnvForceDeterministic();
    return forceDeterministic;
}

bool getEnvMOEDisableFinalizeFusion()
{
    static bool const moeDisableFinalizeFusion = getBoolEnv("TRTLLM_MOE_DISABLE_FINALIZE_FUSION");
    return moeDisableFinalizeFusion;
}

bool getEnvForceDeterministicAttention()
{
    static bool const forceDeterministic
        = getBoolEnv("FORCE_ATTENTION_KERNEL_DETERMINISTIC") || getEnvForceDeterministic();
    return forceDeterministic;
}

bool getEnvForceDeterministicAllReduce()
{
    static bool const forceDeterministic = getBoolEnv("FORCE_ALL_REDUCE_DETERMINISTIC") || getEnvForceDeterministic();
    return forceDeterministic;
}

size_t getEnvAllReduceWorkspaceSize()
{
    static size_t const workspaceSize
        = getUInt64Env("FORCE_ALLREDUCE_KERNEL_WORKSPACE_SIZE").value_or(1000 * 1000 * 1000);
    return workspaceSize;
}

std::string const& getEnvKVCacheTimeOutputPath()
{
    static std::string outputPath = getStrEnv("TRTLLM_KVCACHE_TIME_OUTPUT_PATH").value_or("");
    return outputPath;
}

bool getEnvKVCacheTransferUseAsyncBuffer()
{

    static bool const useAsyncBuffer = getBoolEnv("TRTLLM_KVCACHE_TRANSFER_USE_ASYNC_BUFFER");
    return useAsyncBuffer;
}

bool getEnvKVCacheTransferUseSyncBuffer()
{
    static bool const useSyncBuffer = getBoolEnv("TRTLLM_KVCACHE_TRANSFER_USE_SYNC_BUFFER");
    return useSyncBuffer;
}

size_t getEnvKVCacheSendMaxConcurrenceNum()
{

    static size_t const maxConcurrenceNum = getUInt64Env("TRTLLM_KVCACHE_SEND_MAX_CONCURRENCY_NUM").value_or(1);
    return maxConcurrenceNum;
}

size_t getEnvKVCacheRecvBufferCount()
{
    static size_t const recvBufferCount = getUInt64Env("TRTLLM_KVCACHE_RECV_BUFFER_COUNT").value_or(2);
    return recvBufferCount;
}

size_t getEnvMemSizeForKVCacheTransferBuffer()
{
    static std::once_flag flag;
    static size_t memSizeForKVCacheTransferBuffer = 0;

    std::call_once(flag,
        [&]()
        {
            char const* memSizeForKVCacheTransferBufferEnv = std::getenv("TRTLLM_KVCACHE_TRANSFER_BUFFER_SIZE");
            if (memSizeForKVCacheTransferBufferEnv)
            {
                memSizeForKVCacheTransferBuffer = parseMemorySize(memSizeForKVCacheTransferBufferEnv);
            }
            else
            {
                memSizeForKVCacheTransferBuffer = parseMemorySize("512MB");
            }
        });

    return memSizeForKVCacheTransferBuffer;
}

bool getEnvKVCacheTransferAllBlocksForWindow()
{
    static bool const allBlocksForWindow = getBoolEnv("TRTLLM_KVCACHE_TRANSFER_ALL_BLOCKS_FOR_WINDOW");
    return allBlocksForWindow;
}

bool getEnvKVCachePoolUseFabricMemory()
{
    static bool const useFabricMemory = getBoolEnv("TRTLLM_KVCACHE_POOL_USE_FABRIC_MEMORY");
    return useFabricMemory;
}

bool getEnvNixlDisableCoalesce()
{
    static bool const disableCoalesce = getBoolEnv("TRTLLM_NIXL_DISABLE_COALESCE");
    return disableCoalesce;
}

bool getEnvDisaggBenchmarkGenOnly()
{
    return getBoolEnv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY");
}

bool getEnvDisableChunkedAttentionInGenPhase()
{
    return getBoolEnv("TRTLLM_DISABLE_CHUNKED_ATTENTION_IN_GEN_PHASE");
}

bool getEnvEplbForceGdrcopy()
{
    return getBoolEnv("TRTLLM_EPLB_FORCE_GDRCOPY");
}

bool getEnvPrintSkipSoftmaxStat()
{
    return getBoolEnv("TRTLLM_PRINT_SKIP_SOFTMAX_STAT");
}

} // namespace common

TRTLLM_NAMESPACE_END
