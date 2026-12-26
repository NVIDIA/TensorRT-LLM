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

#include "tensorrt_llm/nanobind/common/customCasters.h"
#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/bind_vector.h>
#include <nanobind/stl/chrono.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <torch/extension.h>
#include <vector>

#include "direct_grpc/ringBridge.h"
#if defined(TRTLLM_ENABLE_ENGINE_GRPC) && TRTLLM_ENABLE_ENGINE_GRPC
#include "direct_grpc/grpcServer.h"
#endif
#include "engineWire.h"
#include "tensorrt_llm/batch_manager/peftCacheManagerConfig.h"
#include "tensorrt_llm/common/cudaArchitectures.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/optionalGilRelease.h"
#include "tensorrt_llm/common/quantization.h"
#if defined(TORCH_CUDA)
#include "tensorrt_llm/common/profiler.h"
#endif
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/kernels/gptKernels.h"
#include "tensorrt_llm/kernels/mlaKernels.h"
#include "tensorrt_llm/nanobind/batch_manager/algorithms.h"
#include "tensorrt_llm/nanobind/batch_manager/bindings.h"
#include "tensorrt_llm/nanobind/batch_manager/cacheTransceiver.h"
#include "tensorrt_llm/nanobind/batch_manager/kvCacheConnector.h"
#include "tensorrt_llm/nanobind/batch_manager/kvCacheManager.h"
#include "tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.h"
#include "tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2Utils.h"
#include "tensorrt_llm/nanobind/common/tllmExceptions.h"
#include "tensorrt_llm/nanobind/csa2HostPrep/csa2HostPrep.h"
#include "tensorrt_llm/nanobind/executor/bindings.h"
#include "tensorrt_llm/nanobind/executor/shmRing.h"
#include "tensorrt_llm/nanobind/genHost/genHost.h"
#include "tensorrt_llm/nanobind/kvCacheCompression/bindings.h"
#include "tensorrt_llm/nanobind/process_group/bindings.h"
#include "tensorrt_llm/nanobind/runtime/bindings.h"
#include "tensorrt_llm/nanobind/specHost/specHost.h"
#include "tensorrt_llm/nanobind/suffixAutomaton/bindings.h"
#include "tensorrt_llm/nanobind/testing/kvCacheManagerTestUtilBinding.h"
#include "tensorrt_llm/nanobind/thop/bindings.h"
#include "tensorrt_llm/nanobind/userbuffers/bindings.h"
#include "tensorrt_llm/nanobind/visual_gen/coordinatorWatchdog.h"
#include "tensorrt_llm/runtime/common.h"
#include "tensorrt_llm/runtime/cudaStream.h"
#include "tensorrt_llm/runtime/ipcNvlsMemory.h"
#include "tensorrt_llm/runtime/memoryCounters.h"
#include "tensorrt_llm/runtime/modelConfig.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#include "tensorrt_llm/runtime/worldConfig.h"

namespace nb = nanobind;
namespace tb = tensorrt_llm::batch_manager;
namespace tpb = tensorrt_llm::nanobind::batch_manager;
namespace tc = tensorrt_llm::common;
namespace tk = tensorrt_llm::kernels;
namespace tr = tensorrt_llm::runtime;
namespace tle = tensorrt_llm::executor;
using SizeType32 = tr::SizeType32;
using TokenIdType = tr::TokenIdType;
template <typename T>
using OptVec = std::optional<std::vector<T>>;

namespace
{
// Check Py_IsInitialized() and the current thread state instead of PyGILState_Check().
// After any subinterpreter runs, PyGILState_Check() returns 1 on threads without the GIL,
// which makes PyEval_SaveThread() abort the process.
void* releaseGilIfHeld() noexcept
{
    if (Py_IsInitialized() == 0)
    {
        return nullptr;
    }
#if PY_VERSION_HEX >= 0x030D0000
    PyThreadState* const tstate = PyThreadState_GetUnchecked();
#else
    PyThreadState* const tstate = _PyThreadState_UncheckedGet();
#endif
    return tstate != nullptr ? PyEval_SaveThread() : nullptr;
}

void restoreGil(void* token) noexcept
{
    PyEval_RestoreThread(static_cast<PyThreadState*>(token));
}

constexpr tc::GilHooks kGilHooks{&releaseGilIfHeld, &restoreGil};
} // namespace

#if not defined(TRTLLM_NB_MODULE)
#error "TRTLLM_NB_MODULE must be defined"
#endif

//! Initialize runtime bindings and report profiler selection diagnostics without requiring a CUDA device.
NB_MODULE(TRTLLM_NB_MODULE, m)
{
#if defined(TORCH_CUDA)
    // Native Logger rank filtering may query CUDA before any device is available.
    auto const diagnostic = tc::initializeProfilerRegions();
    if (diagnostic)
    {
        std::fprintf(stderr, "TensorRT-LLM profiler warning: %s\n", diagnostic->c_str());
    }
    if (char const* selection = std::getenv("TLLM_PROFILE_CUSTOM_REGIONS"); !diagnostic && selection != nullptr
        && std::string_view{selection}.find_first_not_of(" \t\r\n") != std::string_view::npos)
    {
        //! Explain an explicitly selected but unavailable native probe without constructing Logger.
        auto warnUnavailable = [](tc::ProfilerRegion region, bool available, char const* name, char const* option)
        {
            if (!available && tc::customRegionEnabled(region))
            {
                std::fprintf(stderr,
                    "TensorRT-LLM profiler warning: TLLM_PROFILE_CUSTOM_REGIONS selects %s, "
                    "but this build omits its probes (%s=OFF)\n",
                    name, option);
            }
        };
        warnUnavailable(tc::ProfilerRegion::kNanobind, TRTLLM_ENABLE_NANOBIND_PROFILING != 0, "nanobind",
            "ENABLE_NANOBIND_PROFILING");
        warnUnavailable(tc::ProfilerRegion::kNccl, TRTLLM_ENABLE_NCCL_PROFILING != 0, "nccl", "ENABLE_NCCL_PROFILING");
    }
#endif
    m.doc() = "TensorRT LLM Python bindings for C++ runtime";
    nb::set_leak_warnings(false);
    tc::setGilHooks(&kGilHooks);

    // Create MpiComm binding first since it's used in the executor bindings
    nb::class_<tensorrt_llm::mpi::MpiComm>(m, "MpiComm")
        .def_static("rank",
            []()
            {
                auto& session = tensorrt_llm::mpi::MpiComm::session();
                return session.tensorrt_llm::mpi::MpiComm::getRank();
            })
        .def_static("size",
            []()
            {
                auto& session = tensorrt_llm::mpi::MpiComm::session();
                return session.tensorrt_llm::mpi::MpiComm::getSize();
            })
        .def_static("local_size",
            []()
            {
                auto& session = tensorrt_llm::mpi::MpiComm::localSession();
                return session.tensorrt_llm::mpi::MpiComm::getSize();
            })
        .def_static("local_init", []() { tensorrt_llm::mpi::MpiComm::localSession(); })
        .def_static("set_raw_mpi_session_by_fortran_handle",
            [](int64_t fortran_handle) { tensorrt_llm::mpi::MpiComm::setRawSessionByFortran(fortran_handle); })
        .def_static("split",
            [](size_t color, size_t rank)
            {
                auto& world = tensorrt_llm::mpi::MpiComm::world();
                tensorrt_llm::mpi::MpiComm::setSession(world.split(color, rank));
            });

    nb::class_<tensorrt_llm::mpi::MpiProgressThread>(m, "MpiProgressThread",
        "Native thread that issues a non-matching MPI_Iprobe every interval to keep the MPI progress engine "
        "running without the GIL. Requires MPI_THREAD_MULTIPLE; stop it before MPI is finalized.")
        .def(
            "__init__",
            [](tensorrt_llm::mpi::MpiProgressThread* self, int64_t fortran_handle, int64_t interval_us, int probe_tag)
            {
                new (self) tensorrt_llm::mpi::MpiProgressThread(
                    tensorrt_llm::mpi::MpiProgressThread::commFromFortranHandle(fortran_handle),
                    std::chrono::microseconds(interval_us), probe_tag);
            },
            nb::arg("fortran_handle"), nb::arg("interval_us"), nb::arg("probe_tag"))
        .def("stop", &tensorrt_llm::mpi::MpiProgressThread::stop, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("is_running", &tensorrt_llm::mpi::MpiProgressThread::isRunning)
        .def_prop_ro("num_probes", &tensorrt_llm::mpi::MpiProgressThread::getNumProbes);

    nb::class_<tr::CudaStream>(m, "CudaStream")
        .def(
            "__init__",
            [](tr::CudaStream* self, nb::object py_stream)
            {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(nb::cast<uintptr_t>(py_stream));
                new (self) tr::CudaStream{stream};
            },
            nb::arg("stream_ptr"))
        .def("get_device", &tr::CudaStream::getDevice);

    // Create submodule for executor bindings.
    auto mExecutor = m.def_submodule("executor", "Executor bindings");
    auto mInternal = m.def_submodule("internal", "Internal submodule of TRTLLM runtime");
    auto mInternalProcessGroup = mInternal.def_submodule("process_group", "PyTorch ProcessGroup internal bindings");
    auto mInternalRuntime = mInternal.def_submodule("runtime", "Runtime internal bindings");
    auto mInternalTesting = mInternal.def_submodule("testing", "Testing internal bindings");
    auto mInternalBatchManager = mInternal.def_submodule("batch_manager", "Batch manager internal bindings");
    auto mInternalBatchManagerKvCacheV2Utils
        = mInternalBatchManager.def_submodule("kv_cache_manager_v2_utils", "KV Cache Manager V2 Utils bindings");
    auto mInternalBatchManagerKvCacheV2
        = mInternalBatchManager.def_submodule("kv_cache_manager_v2", "KV Cache Manager V2 bindings");
    auto mInternalKvCacheCompression
        = mInternal.def_submodule("kv_cache_compression", "KV cache compression internal bindings");
    tensorrt_llm::nanobind::batch_manager::KvCacheManagerV2Bindings::initBindings(mInternalBatchManagerKvCacheV2);
    auto mInternalThop = mInternal.def_submodule("thop", "Torch op internal bindings");
    auto mExceptions = m.def_submodule("exceptions", "Exceptions internal bindings");

    mInternal.def("start_coordinator_watchdog", &tensorrt_llm::nanobind::visual_gen::startCoordinatorWatchdog,
        nb::arg("coordinator_pid"), "Terminate this process when its coordinator exits.");
    mInternalTesting.def("start_coordinator_watchdog_with_pidfd_error",
        &tensorrt_llm::nanobind::visual_gen::testing::startCoordinatorWatchdogWithPidfdError,
        nb::arg("coordinator_pid"), nb::arg("pidfd_error_code"),
        "Test coordinator supervision when pidfd_open returns an error.");

    tensorrt_llm::nanobind::executor::initBindings(mExecutor);
    tensorrt_llm::nanobind::runtime::initBindingsEarly(mInternalRuntime);
    tensorrt_llm::nanobind::common::initExceptionsBindings(mExceptions);
    tensorrt_llm::nanobind::kv_cache_compression::initBindings(mInternalKvCacheCompression);
    tensorrt_llm::nanobind::thop::initBindings(mInternalThop);

    auto buildInfo = m.def_submodule("BuildInfo");
    buildInfo.attr("ENABLE_MULTI_DEVICE") = nb::int_(ENABLE_MULTI_DEVICE);
    buildInfo.attr("ENABLE_TORCH_DIST_NVLS") = nb::bool_(ENABLE_MULTI_DEVICE && !ENABLE_NVSHMEM);
    buildInfo.attr("ENABLE_NCCL_PROFILING") = nb::bool_(TRTLLM_ENABLE_NCCL_PROFILING);
    buildInfo.attr("ENABLE_NANOBIND_PROFILING") = nb::bool_(TRTLLM_ENABLE_NANOBIND_PROFILING != 0);

    auto const toTuple = [](std::vector<int> const& architectures)
    {
        nb::list list;
        for (int const sm : architectures)
        {
            list.append(sm);
        }
        return nb::tuple(list);
    };
    buildInfo.attr("CUDA_ARCHITECTURES") = toTuple(tensorrt_llm::common::getBuiltCudaArchitectures());
    buildInfo.attr("SUPPORTED_CUDA_ARCHITECTURES") = toTuple(tensorrt_llm::common::getSupportedCudaArchitectures());
    buildInfo.def("is_cuda_architecture_built", &tensorrt_llm::common::isCudaArchitectureBuilt, nb::arg("sm_version"),
        "Whether a GPU of SM version `sm_version` (e.g. 90) is one this build was configured for.");
    buildInfo.def("is_cuda_architecture_supported", &tensorrt_llm::common::isCudaArchitectureSupported,
        nb::arg("sm_version"),
        "Whether a GPU of SM version `sm_version` (e.g. 90) is one TensorRT-LLM provides optimized kernels for.");
    buildInfo.def("check_cuda_architecture_supported", &tensorrt_llm::common::checkCudaArchitectureSupported,
        nb::arg("device"),
        "Raises if the GPU `device` is not one of the CUDA architectures this build was configured for.");

    nb::class_<tb::PeftCacheManagerConfig>(m, "PeftCacheManagerConfig")
        .def(nb::init<SizeType32, SizeType32, SizeType32, SizeType32, SizeType32, SizeType32, SizeType32, SizeType32,
                 SizeType32, std::optional<float>, std::optional<size_t>, std::optional<std::string>>(),
            nb::arg("num_host_module_layer") = 0, nb::arg("num_device_module_layer") = 0,
            nb::arg("optimal_adapter_size") = 8, nb::arg("max_adapter_size") = 64, nb::arg("num_put_workers") = 1,
            nb::arg("num_ensure_workers") = 1, nb::arg("num_copy_streams") = 1,
            nb::arg("max_pages_per_block_host") = 24, nb::arg("max_pages_per_block_device") = 8,
            nb::arg("device_cache_percent") = std::nullopt, nb::arg("host_cache_size") = std::nullopt,
            nb::arg("lora_prefetch_dir") = std::nullopt)
        .def_rw("num_host_module_layer", &tb::PeftCacheManagerConfig::numHostModuleLayer)
        .def_rw("num_device_module_layer", &tb::PeftCacheManagerConfig::numDeviceModuleLayer)
        .def_rw("optimal_adapter_size", &tb::PeftCacheManagerConfig::optimalAdapterSize)
        .def_rw("max_adapter_size", &tb::PeftCacheManagerConfig::maxAdapterSize)
        .def_rw("num_put_workers", &tb::PeftCacheManagerConfig::numPutWorkers)
        .def_rw("num_ensure_workers", &tb::PeftCacheManagerConfig::numEnsureWorkers)
        .def_rw("num_copy_streams", &tb::PeftCacheManagerConfig::numCopyStreams)
        .def_rw("max_pages_per_block_host", &tb::PeftCacheManagerConfig::maxPagesPerBlockHost)
        .def_rw("max_pages_per_block_device", &tb::PeftCacheManagerConfig::maxPagesPerBlockDevice)
        .def_rw("device_cache_percent", &tb::PeftCacheManagerConfig::deviceCachePercent)
        .def_rw("host_cache_size", &tb::PeftCacheManagerConfig::hostCacheSize)
        .def_rw("lora_prefetch_dir", &tb::PeftCacheManagerConfig::loraPrefetchDir);

    nb::enum_<tensorrt_llm::DataType>(m, "DataType")
        .value("FLOAT", tensorrt_llm::DataType::kFLOAT)
        .value("HALF", tensorrt_llm::DataType::kHALF)
        .value("INT8", tensorrt_llm::DataType::kINT8)
        .value("INT32", tensorrt_llm::DataType::kINT32)
        .value("BOOL", tensorrt_llm::DataType::kBOOL)
        .value("UINT8", tensorrt_llm::DataType::kUINT8)
        .value("FP8", tensorrt_llm::DataType::kFP8)
        .value("BF16", tensorrt_llm::DataType::kBF16)
        .value("INT64", tensorrt_llm::DataType::kINT64)
        .value("NVFP4", tensorrt_llm::DataType::kFP4)
        .export_values();

    nb::enum_<tk::AttentionMaskType>(m, "AttentionMaskType", nb::is_arithmetic())
        .value("PADDING", tk::AttentionMaskType::PADDING)
        .value("CAUSAL", tk::AttentionMaskType::CAUSAL)
        .value("SLIDING_WINDOW_CAUSAL", tk::AttentionMaskType::SLIDING_WINDOW_CAUSAL)
        .value("BIDIRECTIONAL", tk::AttentionMaskType::BIDIRECTIONAL)
        .value("BIDIRECTIONALGLM", tk::AttentionMaskType::BIDIRECTIONALGLM)
        .value("BLOCKSPARSE", tk::AttentionMaskType::BLOCKSPARSE)
        .value("CUSTOM_MASK", tk::AttentionMaskType::CUSTOM_MASK);

    nb::enum_<tk::PositionEmbeddingType>(m, "PositionEmbeddingType", nb::is_arithmetic())
        .value("LEARNED_ABSOLUTE", tk::PositionEmbeddingType::kLEARNED_ABSOLUTE)
        .value("ROPE_GPTJ", tk::PositionEmbeddingType::kROPE_GPTJ)
        .value("ROPE_GPT_NEOX", tk::PositionEmbeddingType::kROPE_GPT_NEOX)
        .value("LONG_ROPE", tk::PositionEmbeddingType::kLONG_ROPE)
        .value("ALIBI", tk::PositionEmbeddingType::kALIBI)
        .value("ALIBI_WITH_SCALE", tk::PositionEmbeddingType::kALIBI_WITH_SCALE)
        .value("RELATIVE", tk::PositionEmbeddingType::kRELATIVE)
        .value("CHATGLM", tk::PositionEmbeddingType::kCHATGLM)
        .value("YARN", tk::PositionEmbeddingType::kYARN)
        .value("ROPE_M", tk::PositionEmbeddingType::kROPE_M)
        .value("DEFERRED", tk::PositionEmbeddingType::kDEFERRED);

    nb::enum_<tk::RotaryScalingType>(m, "RotaryScalingType", nb::is_arithmetic())
        .value("NONE", tk::RotaryScalingType::kNONE)
        .value("LINEAR", tk::RotaryScalingType::kLINEAR)
        .value("DYNAMIC", tk::RotaryScalingType::kDYNAMIC)
        .value("LONG", tk::RotaryScalingType::kLONG)
        .value("LLAMA3", tk::RotaryScalingType::kLLAMA3)
        .value("YARN", tk::RotaryScalingType::kYARN)
        .value("MROPE", tk::RotaryScalingType::kMROPE);

    nb::class_<tk::BlockSparseParams>(m, "BlockSparseParams")
        .def(nb::init<>())
        .def_rw("block_size", &tk::BlockSparseParams::block_size)
        .def_rw("homo_head_pattern", &tk::BlockSparseParams::homo_head_pattern)
        .def_rw("num_local_blocks", &tk::BlockSparseParams::num_local_blocks)
        .def_rw("vertical_stride", &tk::BlockSparseParams::vertical_stride);

    nb::class_<tk::MlaMetaParams>(m, "MlaMetaParams")
        .def(nb::init<>())
        .def_rw("q_lora_rank", &tk::MlaMetaParams::q_lora_rank)
        .def_rw("kv_lora_rank", &tk::MlaMetaParams::kv_lora_rank)
        .def_rw("qk_nope_head_dim", &tk::MlaMetaParams::qk_nope_head_dim)
        .def_rw("qk_rope_head_dim", &tk::MlaMetaParams::qk_rope_head_dim)
        .def_rw("v_head_dim", &tk::MlaMetaParams::v_head_dim)
        .def_rw("predicted_tokens_per_seq", &tk::MlaMetaParams::predicted_tokens_per_seq)
        .def_rw("num_layers", &tk::MlaMetaParams::num_layers)
        .def_rw("rope_append", &tk::MlaMetaParams::rope_append);

    nb::enum_<tr::ModelConfig::ModelVariant>(m, "GptModelVariant")
        .value("GPT", tr::ModelConfig::ModelVariant::kGpt)
        .value("GLM", tr::ModelConfig::ModelVariant::kGlm)
        .value("CHATGLM", tr::ModelConfig::ModelVariant::kChatGlm)
        .value("MAMBA", tr::ModelConfig::ModelVariant::kMamba)
        .value("RECURRENTGEMMA", tr::ModelConfig::ModelVariant::kRecurrentGemma);

    nb::enum_<tr::ModelConfig::KVCacheType>(m, "KVCacheType")
        .value("CONTINUOUS", tr::ModelConfig::KVCacheType::kCONTINUOUS)
        .value("PAGED", tr::ModelConfig::KVCacheType::kPAGED)
        .value("DISABLED", tr::ModelConfig::KVCacheType::kDISABLED)
        .def("from_string", tr::ModelConfig::KVCacheTypeFromString);

    nb::enum_<tr::ModelConfig::LayerType>(m, "LayerType")
        .value("ATTENTION", tr::ModelConfig::LayerType::kATTENTION)
        .value("RECURRENT", tr::ModelConfig::LayerType::kRECURRENT);

    nb::enum_<tr::LoraModule::ModuleType>(m, "LoraModuleType")
        .value("INVALID", tr::LoraModule::ModuleType::kINVALID)
        .value("ATTN_QKV", tr::LoraModule::ModuleType::kATTN_QKV)
        .value("ATTN_Q", tr::LoraModule::ModuleType::kATTN_Q)
        .value("ATTN_K", tr::LoraModule::ModuleType::kATTN_K)
        .value("ATTN_V", tr::LoraModule::ModuleType::kATTN_V)
        .value("ATTN_DENSE", tr::LoraModule::ModuleType::kATTN_DENSE)
        .value("MLP_H_TO_4H", tr::LoraModule::ModuleType::kMLP_H_TO_4H)
        .value("MLP_4H_TO_H", tr::LoraModule::ModuleType::kMLP_4H_TO_H)
        .value("MLP_GATE", tr::LoraModule::ModuleType::kMLP_GATE)
        .value("CROSS_ATTN_QKV", tr::LoraModule::ModuleType::kCROSS_ATTN_QKV)
        .value("CROSS_ATTN_Q", tr::LoraModule::ModuleType::kCROSS_ATTN_Q)
        .value("CROSS_ATTN_K", tr::LoraModule::ModuleType::kCROSS_ATTN_K)
        .value("CROSS_ATTN_V", tr::LoraModule::ModuleType::kCROSS_ATTN_V)
        .value("CROSS_ATTN_DENSE", tr::LoraModule::ModuleType::kCROSS_ATTN_DENSE)
        .value("MOE_H_TO_4H", tr::LoraModule::ModuleType::kMOE_H_TO_4H)
        .value("MOE_4H_TO_H", tr::LoraModule::ModuleType::kMOE_4H_TO_H)
        .value("MOE_GATE", tr::LoraModule::ModuleType::kMOE_GATE)
        .value("MOE_ROUTER", tr::LoraModule::ModuleType::kMOE_ROUTER)
        .value("MLP_ROUTER", tr::LoraModule::ModuleType::kMLP_ROUTER)
        .value("MLP_GATE_UP", tr::LoraModule::ModuleType::kMLP_GATE_UP)
        .value("SHARED_EXPERT_H_TO_4H", tr::LoraModule::ModuleType::kSHARED_EXPERT_H_TO_4H)
        .value("SHARED_EXPERT_4H_TO_H", tr::LoraModule::ModuleType::kSHARED_EXPERT_4H_TO_H)
        .value("SHARED_EXPERT_GATE", tr::LoraModule::ModuleType::kSHARED_EXPERT_GATE)
        .value("MAMBA_IN_PROJ", tr::LoraModule::ModuleType::kMAMBA_IN_PROJ)
        .value("MAMBA_OUT_PROJ", tr::LoraModule::ModuleType::kMAMBA_OUT_PROJ)
        .value("MOE_LATENT_FC1", tr::LoraModule::ModuleType::kMOE_LATENT_FC1)
        .value("MOE_LATENT_FC2", tr::LoraModule::ModuleType::kMOE_LATENT_FC2);

    nb::class_<tr::LoraModule>(m, "LoraModule")
        .def(nb::init<tr::LoraModule::ModuleType, SizeType32, SizeType32, bool, bool, SizeType32, SizeType32>(),
            nb::arg("module_type"), nb::arg("in_dim"), nb::arg("out_dim"), nb::arg("in_dim_first"),
            nb::arg("out_dim_first"), nb::arg("in_tp_split_dim"), nb::arg("out_tp_split_dim"))
        .def_prop_ro("module_type", &tr::LoraModule::name)
        .def_prop_ro("in_dim", &tr::LoraModule::inDim)
        .def_prop_ro("out_dim", &tr::LoraModule::outDim)
        .def_prop_ro("in_dim_first", &tr::LoraModule::inDimFirst)
        .def_prop_ro("out_dim_first", &tr::LoraModule::outDimFirst)
        .def_prop_ro("in_tp_split_dim", &tr::LoraModule::inTpSplitDim)
        .def_prop_ro("out_tp_split_dim", &tr::LoraModule::outTpSplitDim)
        .def_static("create_lora_modules", &tr::LoraModule::createLoraModules, nb::arg("lora_module_names"),
            nb::arg("hidden_size"), nb::arg("mlp_hidden_size"), nb::arg("num_attention_heads"),
            nb::arg("num_kv_attention_heads"), nb::arg("attention_head_size"), nb::arg("tp_size") = 1,
            nb::arg("num_experts") = 0, nb::arg("shared_expert_hidden_size") = 0, nb::arg("moe_hidden_size") = 0,
            nb::arg("mamba_in_proj_size") = 0, nb::arg("mamba_inner_size") = 0, nb::arg("moe_latent_size") = 0);

    nb::class_<tc::QuantMode>(m, "QuantMode")
        .def(nb::init<tc::QuantMode::BaseType>(), nb::arg("value"))
        .def_static("none", &tc::QuantMode::none)
        .def_static("int4_weights", &tc::QuantMode::int4Weights)
        .def_static("int8_weights", &tc::QuantMode::int8Weights)
        .def_static("activations", &tc::QuantMode::activations)
        .def_static("per_channel_scaling", &tc::QuantMode::perChannelScaling)
        .def_static("per_token_scaling", &tc::QuantMode::perTokenScaling)
        .def_static("per_group_scaling", &tc::QuantMode::perGroupScaling)
        .def_static("int8_kv_cache", &tc::QuantMode::int8KvCache)
        .def_static("fp8_kv_cache", &tc::QuantMode::fp8KvCache)
        .def_static("fp8_qdq", &tc::QuantMode::fp8Qdq)
        .def_prop_ro("value", &tc::QuantMode::value)
        .def("is_set", &tc::QuantMode::isSet, nb::arg("mode"))
        .def_prop_ro("has_int4_weights", &tc::QuantMode::hasInt4Weights)
        .def_prop_ro("has_int8_weights", &tc::QuantMode::hasInt8Weights)
        .def_prop_ro("has_activations", &tc::QuantMode::hasActivations)
        .def_prop_ro("has_per_channel_scaling", &tc::QuantMode::hasPerChannelScaling)
        .def_prop_ro("has_per_token_scaling", &tc::QuantMode::hasPerTokenScaling)
        .def_prop_ro("has_per_group_scaling", &tc::QuantMode::hasPerGroupScaling)
        .def_prop_ro("has_static_activation_scaling", &tc::QuantMode::hasStaticActivationScaling)
        .def_prop_ro("has_int8_kv_cache", &tc::QuantMode::hasInt8KvCache)
        .def_prop_ro("has_fp4_kv_cache", &tc::QuantMode::hasFp4KvCache)
        .def_prop_ro("has_fp8_kv_cache", &tc::QuantMode::hasFp8KvCache)
        .def_prop_ro("has_fp8_qdq", &tc::QuantMode::hasFp8Qdq)
        .def_prop_ro("has_nvfp4", &tc::QuantMode::hasNvfp4)
        .def_prop_ro("has_w4a8_mxfp4_fp8", &tc::QuantMode::hasW4a8Mxfp4Fp8)

        .def_prop_ro("has_w4a8_mxfp4_mxfp8", &tc::QuantMode::hasW4a8Mxfp4Mxfp8)
        .def_prop_ro("has_w4a16_mxfp4", &tc::QuantMode::hasW4a16Mxfp4)

        .def_prop_ro("has_kv_cache_quant", &tc::QuantMode::hasKvCacheQuant)
        .def_static("from_description", &tc::QuantMode::fromDescription, nb::arg("quantize_weights"),
            nb::arg("quantize_activations"), nb::arg("per_token"), nb::arg("per_channel"), nb::arg("per_group"),
            nb::arg("use_int4_weights"), nb::arg("use_int8_kv_cache"), nb::arg("use_fp8_kv_kache"),
            nb::arg("use_fp8_qdq"), nb::arg("use_fp8_rowwise"), nb::arg("use_w4a8_qserve"), nb::arg("use_nvfp4"),
            nb::arg("use_fp8_block_scales"), nb::arg("use_w4a8_mxfp4_fp8"), nb::arg("use_w4a8_mxfp4_mxfp8"),
            nb::arg("use_w4a16_mxfp4"))
        .def_static("use_smooth_quant", &tc::QuantMode::useSmoothQuant, nb::arg("per_token") = false,
            nb::arg("per_channel") = false)
        .def_static("use_weight_only", &tc::QuantMode::useWeightOnly, nb::arg("use_int4_weights") = false,
            nb::arg("per_group") = false)
        .def_static("from_quant_algo", &tc::QuantMode::fromQuantAlgo, nb::arg("quant_algo") = nb::none(),
            nb::arg("kv_cache_quant_algo") = nb::none())
        .def(nb::self + nb::self)
        .def(nb::self += nb::self)
        .def(nb::self - nb::self)
        .def(nb::self -= nb::self)
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    // Python's QuantMode is an IntFlag, so let its value cross as one.
    nb::implicitly_convertible<tc::QuantMode::BaseType, tc::QuantMode>();

    nb::class_<tr::ModelConfig>(m, "ModelConfig")
        .def(nb::init<SizeType32, SizeType32, SizeType32, SizeType32, SizeType32, SizeType32, tensorrt_llm::DataType>(),
            nb::arg("vocab_size"), nb::arg("num_layers"), nb::arg("num_attention_layers"), nb::arg("num_rnn_layers"),
            nb::arg("num_heads"), nb::arg("hidden_size"), nb::arg("data_type"))
        .def_prop_ro("vocab_size", &tr::ModelConfig::getVocabSize)
        .def("vocab_size_padded", &tr::ModelConfig::getVocabSizePadded, nb::arg("world_size"))
        .def("num_layers", &tr::ModelConfig::getNbLayers, nb::arg("pipeline_parallelism") = 1,
            nb::arg("pipeline_parallelism_rank") = 0)
        .def("num_attention_layers", &tr::ModelConfig::getNbAttentionLayers, nb::arg("pipeline_parallelism") = 1,
            nb::arg("pipeline_parallelism_rank") = 0)
        .def("num_rnn_layers", &tr::ModelConfig::getNbRnnLayers, nb::arg("pipeline_parallelism") = 1,
            nb::arg("pipeline_parallelism_rank") = 0)
        .def("num_kv_heads", &tr::ModelConfig::getNbKvHeads, nb::arg("layer_idx"))
        .def("set_num_kv_heads", &tr::ModelConfig::setNbKvHeads, nb::arg("num_kv_heads"))
        .def_prop_ro("num_heads", &tr::ModelConfig::getNbHeads)
        .def_prop_ro("hidden_size", &tr::ModelConfig::getHiddenSize)
        .def_prop_ro("size_per_head", &tr::ModelConfig::getSizePerHead)
        .def_prop_ro("data_type", &tr::ModelConfig::getDataType)
        .def_prop_rw("head_size", &tr::ModelConfig::getSizePerHead, &tr::ModelConfig::setSizePerHead)
        .def_prop_rw(
            "num_kv_heads_per_layer", &tr::ModelConfig::getNumKvHeadsPerLayer, &tr::ModelConfig::setNumKvHeadsPerLayer)
        .def_prop_rw("use_gpt_attention_plugin",
            nb::overload_cast<>(&tr::ModelConfig::useGptAttentionPlugin, nb::const_),
            nb::overload_cast<bool>(&tr::ModelConfig::useGptAttentionPlugin))
        .def_prop_rw("use_packed_input", nb::overload_cast<>(&tr::ModelConfig::usePackedInput, nb::const_),
            nb::overload_cast<bool>(&tr::ModelConfig::usePackedInput))
        .def_prop_rw("kv_cache_type", nb::overload_cast<>(&tr::ModelConfig::getKVCacheType, nb::const_),
            nb::overload_cast<tr::ModelConfig::KVCacheType>(&tr::ModelConfig::setKVCacheType))
        .def_prop_rw("tokens_per_block", &tr::ModelConfig::getTokensPerBlock, &tr::ModelConfig::setTokensPerBlock)
        .def_prop_rw("quant_mode", &tr::ModelConfig::getQuantMode, &tr::ModelConfig::setQuantMode)
        .def_prop_ro("supports_inflight_batching", &tr::ModelConfig::supportsInflightBatching)
        .def_prop_rw("max_batch_size", &tr::ModelConfig::getMaxBatchSize, &tr::ModelConfig::setMaxBatchSize)
        .def_prop_rw("max_beam_width", &tr::ModelConfig::getMaxBeamWidth, &tr::ModelConfig::setMaxBeamWidth)
        .def_prop_rw("max_input_len", &tr::ModelConfig::getMaxInputLen, &tr::ModelConfig::setMaxInputLen)
        .def_prop_rw("max_seq_len", &tr::ModelConfig::getMaxSequenceLen, &tr::ModelConfig::setMaxSequenceLen)
        .def_prop_rw("max_num_tokens", &tr::ModelConfig::getMaxNumTokens, &tr::ModelConfig::setMaxNumTokens)
        .def_prop_rw("max_prompt_embedding_table_size", &tr::ModelConfig::getMaxPromptEmbeddingTableSize,
            &tr::ModelConfig::setMaxPromptEmbeddingTableSize)
        .def_prop_ro("use_prompt_tuning", &tr::ModelConfig::usePromptTuning)
        .def_prop_ro("use_mrope", &tr::ModelConfig::useMrope)
        .def_prop_rw("use_lora_plugin", nb::overload_cast<>(&tr::ModelConfig::useLoraPlugin, nb::const_),
            nb::overload_cast<bool>(&tr::ModelConfig::useLoraPlugin))
        .def_prop_rw("layer_types", &tr::ModelConfig::getLayerTypes, &tr::ModelConfig::setLayerTypes)
        .def_prop_rw("compute_context_logits", nb::overload_cast<>(&tr::ModelConfig::computeContextLogits, nb::const_),
            nb::overload_cast<bool>(&tr::ModelConfig::computeContextLogits))
        .def_prop_rw("compute_generation_logits",
            nb::overload_cast<>(&tr::ModelConfig::computeGenerationLogits, nb::const_),
            nb::overload_cast<bool>(&tr::ModelConfig::computeGenerationLogits))
        .def_prop_rw("model_variant", &tr::ModelConfig::getModelVariant, &tr::ModelConfig::setModelVariant)
        .def_prop_rw("use_cross_attention", &tr::ModelConfig::useCrossAttention, &tr::ModelConfig::setUseCrossAttention)
        .def_prop_rw("lora_modules", &tr::ModelConfig::getLoraModules, &tr::ModelConfig::setLoraModules)
        .def_prop_rw("max_lora_rank", &tr::ModelConfig::getMaxLoraRank, &tr::ModelConfig::setMaxLoraRank)
        .def_prop_rw("mlp_hidden_size", &tr::ModelConfig::getMlpHiddenSize, &tr::ModelConfig::setMlpHiddenSize)
        .def("num_lora_layers", &tr::ModelConfig::getNbLoraLayers, nb::arg("pipeline_parallelism") = 1,
            nb::arg("pipeline_parallelism_rank") = 0)
        .def("first_lora_layer", &tr::ModelConfig::getFirstLoraLayer, nb::arg("pipeline_parallelism") = 1,
            nb::arg("pipeline_parallelism_rank") = 0)
        .def("set_num_lora_layers", &tr::ModelConfig::setNbLoraLayers, nb::arg("num_lora_layers"))
        .def_prop_rw("size_per_head", &tr::ModelConfig::getSizePerHead, &tr::ModelConfig::setSizePerHead);

    nb::class_<tr::WorldConfig>(m, "WorldConfig")
        .def(nb::init<SizeType32, SizeType32, SizeType32, SizeType32, SizeType32,
                 std::optional<std::vector<SizeType32>> const&, bool>(),
            nb::arg("tensor_parallelism") = 1, nb::arg("pipeline_parallelism") = 1, nb::arg("context_parallelism") = 1,
            nb::arg("rank") = 0, nb::arg("gpus_per_node") = tr::WorldConfig::kDefaultGpusPerNode,
            nb::arg("device_ids") = nb::none(), nb::arg("enable_attention_dp") = false)
        .def_prop_ro("size", &tr::WorldConfig::getSize)
        .def_prop_ro("tensor_parallelism", &tr::WorldConfig::getTensorParallelism)
        .def_prop_ro("pipeline_parallelism", &tr::WorldConfig::getPipelineParallelism)
        .def_prop_ro("context_parallelism", &tr::WorldConfig::getContextParallelism)
        .def_prop_ro("is_tensor_parallel", &tr::WorldConfig::isTensorParallel)
        .def_prop_ro("is_pipeline_parallel", &tr::WorldConfig::isPipelineParallel)
        .def_prop_ro("is_context_parallel", &tr::WorldConfig::isContextParallel)
        .def_prop_ro("rank", &tr::WorldConfig::getRank)
        .def_prop_ro("local_rank", &tr::WorldConfig::getLocalRank)
        .def_prop_ro("node_rank", &tr::WorldConfig::getNodeRank)
        .def_prop_ro("gpus_per_node", &tr::WorldConfig::getGpusPerNode)
        .def_prop_ro("gpus_per_group", &tr::WorldConfig::getGpusPerGroup)
        .def_prop_ro("device", &tr::WorldConfig::getDevice)
        .def_prop_ro("pipeline_parallel_rank", &tr::WorldConfig::getPipelineParallelRank)
        .def_prop_ro("tensor_parallel_rank", &tr::WorldConfig::getTensorParallelRank)
        .def_prop_ro("context_parallel_rank", &tr::WorldConfig::getContextParallelRank)
        .def_prop_ro("enable_attention_dp", &tr::WorldConfig::enableAttentionDP)
        .def_static("mpi",
            nb::overload_cast<SizeType32, std::optional<SizeType32>, std::optional<SizeType32>,
                std::optional<SizeType32>, std::optional<std::vector<SizeType32>> const&, bool>(&tr::WorldConfig::mpi),
            nb::arg("gpus_per_node") = tr::WorldConfig::kDefaultGpusPerNode, nb::arg("tensor_parallelism") = nb::none(),
            nb::arg("pipeline_parallelism") = nb::none(), nb::arg("context_parallelism") = nb::none(),
            nb::arg("device_ids") = nb::none(), nb::arg("enable_attention_dp") = false);

    // `tensorrt_llm.bindings.SamplingConfig` used to be a distinct runtime type that wrapped
    // every executor sampling parameter in a one-element vector for the batched C++ decoder.
    // That decoder is gone and LlmRequest now holds an executor::SamplingConfig directly, so
    // the name is kept as an alias to avoid breaking `from tensorrt_llm.bindings import SamplingConfig`.
    m.attr("SamplingConfig") = mExecutor.attr("SamplingConfig");

    nb::enum_<tb::LlmRequestState>(m, "LlmRequestState")
        .value("UNKNOWN", tb::LlmRequestState::kUNKNOWN)
        .value("ENCODER_INIT", tb::LlmRequestState::kENCODER_INIT)
        .value("CONTEXT_INIT", tb::LlmRequestState::kCONTEXT_INIT)
        .value("GENERATION_IN_PROGRESS", tb::LlmRequestState::kGENERATION_IN_PROGRESS)
        .value("GENERATION_TO_COMPLETE", tb::LlmRequestState::kGENERATION_TO_COMPLETE)
        .value("GENERATION_COMPLETE", tb::LlmRequestState::kGENERATION_COMPLETE)
        .value("DISAGG_GENERATION_INIT", tb::LlmRequestState::kDISAGG_GENERATION_INIT)
        .value("DISAGG_CONTEXT_TRANS_IN_PROGRESS", tb::LlmRequestState::kDISAGG_CONTEXT_TRANS_IN_PROGRESS)
        .value("DISAGG_CONTEXT_COMPLETE", tb::LlmRequestState::kDISAGG_CONTEXT_COMPLETE)
        .value("DISAGG_GENERATION_TRANS_IN_PROGRESS", tb::LlmRequestState::kDISAGG_GENERATION_TRANS_IN_PROGRESS)
        .value("DISAGG_GENERATION_TRANS_COMPLETE", tb::LlmRequestState::kDISAGG_GENERATION_TRANS_COMPLETE)
        .value("DISAGG_CONTEXT_INIT_AND_TRANS", tb::LlmRequestState::kDISAGG_CONTEXT_INIT_AND_TRANS)
        .value("DISAGG_TRANS_ERROR", tb::LlmRequestState::kDISAGG_TRANS_ERROR)
        .value("DISAGG_CONTEXT_WAIT_SCHEDULER", tb::LlmRequestState::kDISAGG_CONTEXT_WAIT_SCHEDULER)
        .value("DISAGG_GENERATION_WAIT_TOKENS", tb::LlmRequestState::kDISAGG_GENERATION_WAIT_TOKENS);

    nb::class_<tr::MemoryCounters>(m, "MemoryCounters")
        .def_static("instance", &tr::MemoryCounters::getInstance, nb::rv_policy::reference)
        .def_prop_ro("gpu", &tr::MemoryCounters::getGpu)
        .def_prop_ro("cpu", &tr::MemoryCounters::getCpu)
        .def_prop_ro("pinned", &tr::MemoryCounters::getPinned)
        .def_prop_ro("uvm", &tr::MemoryCounters::getUVM);

    tensorrt_llm::nanobind::process_group::initBindings(mInternalProcessGroup);
    tensorrt_llm::nanobind::runtime::initBindings(mInternalRuntime);
    tensorrt_llm::nanobind::testing::initKvCacheTestUtilBindings(mInternalTesting);
    tpb::initBindings(mInternalBatchManager);

    tb::kv_cache_manager::KVCacheManagerConnectorBindings::initBindings(mInternalBatchManager);
    tb::kv_cache_manager::KVCacheManagerBindings::initBindings(mInternalBatchManager);
    tb::BasePeftCacheManagerBindings::initBindings(mInternalBatchManager);
    tb::CacheTransceiverBindings::initBindings(mInternalBatchManager);
    tb::kv_cache_manager_v2::KVCacheManagerV2UtilsBindings::initBindings(mInternalBatchManagerKvCacheV2Utils);

    auto mInternalAlgorithms = mInternal.def_submodule("algorithms", "Algorithms internal bindings");
    tpb::algorithms::initBindings(mInternalAlgorithms);

    auto mUserbuffers = mInternal.def_submodule("userbuffers", "User buffers internal bindings");
    tensorrt_llm::kernels::userbuffers::UserBufferBindings::initBindings(mUserbuffers);

    auto mSuffixAutomaton = mInternal.def_submodule("suffix_automaton", "Suffix automaton internal bindings");
    tensorrt_llm::nanobind::suffix_automaton::initBindings(mSuffixAutomaton);

    auto mSpecHost = mInternal.def_submodule("spec_host", "Speculative sampler and PyExecutor host loop bindings");
    tensorrt_llm::nanobind::spec_host::initBindings(mSpecHost);

    auto mEngineWire = mInternal.def_submodule("engine_wire", "Native codec of the trtllm.engine.v1 wire");
    tensorrt_llm::nanobind::engine_wire::initBindings(mEngineWire);

    auto mDirectRing = mInternal.def_submodule("_direct_ring", "Lock-free ring bridge for direct rank-0 gRPC");
    tensorrt_llm::nanobind::direct_ring::initDirectRingBindings(mDirectRing);
#if defined(TRTLLM_ENABLE_ENGINE_GRPC) && TRTLLM_ENABLE_ENGINE_GRPC
    auto mDirectEngineService
        = mInternal.def_submodule("_direct_engine_service", "Zero-GIL C++20 gRPC server for direct rank-0 serving");
    tensorrt_llm::nanobind::direct_grpc_service::initDirectEngineServiceBindings(mDirectEngineService);
#endif

    auto mCsa2HostPrep
        = mInternal.def_submodule("csa2_host_prep", "CSA2 and forward host preparation internal bindings");
    tensorrt_llm::nanobind::csa2_host_prep::initBindings(mCsa2HostPrep);
    auto mGenHost = mInternal.def_submodule("gen_host", "Generation host scheduling");
    tensorrt_llm::nanobind::gen_host::initBindings(mGenHost);

    auto mShmRing = mInternal.def_submodule("shm_ring", "POSIX shared-memory SPSC ring internal bindings");
    tensorrt_llm::nanobind::shm_ring::initBindings(mShmRing);

    // NVLS allocators
    nb::class_<tr::IpcNvlsHandle>(m, "IpcNvlsHandle")
        .def(nb::init<>())
        .def_rw("uc_ptr", &tr::IpcNvlsHandle::uc_ptr)
        .def_rw("mc_ptr", &tr::IpcNvlsHandle::mc_ptr)
        .def_rw("size", &tr::IpcNvlsHandle::size)
        .def("get_ipc_ptrs",
            [](tr::IpcNvlsHandle& self) { return reinterpret_cast<uintptr_t>(self.ipc_uc_ptrs.data()); });

    // Adding the McastGroupComm overload made this an unresolved overload set. Bind the MPI one so
    // the exported signature stays unchanged; the other takes a shared_ptr<McastGroupComm>, which
    // has no Python-facing counterpart.
    m.def(
        "ipc_nvls_allocate", nb::overload_cast<size_t, std::set<int>>(&tr::ipcNvlsAllocate), nb::rv_policy::reference);
    m.def("ipc_nvls_free", &tr::ipcNvlsFree);
    m.def("ipc_nvls_supported", &tr::ipcNvlsSupported);
    m.def("set_nccl_env_defaults", &tr::setNcclEnvDefaults,
        "Set TRTLLM's NCCL environment defaults, keeping any value that is already set. Call it before the "
        "first NCCL communicator of the process is created.\n It caches default value computation, "
        "so OK to call it a second time with no perf impact.");

    m.def("steady_clock_now", []() { return std::chrono::steady_clock::now(); });
    // Global (offset-normalized) steady clock, matching what
    // LlmRequest::setKvCacheTransferStart/End expect. Reads the process-global
    // steady clock offset, set by PyExecutor at startup.
    m.def("global_steady_clock_now", []() { return tb::LlmRequest::getSteadyClockNow(); });
}
